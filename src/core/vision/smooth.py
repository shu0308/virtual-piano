"""关键点平滑与掉点处理。

两个东西，目的完全不同，别混：

1. 平滑（One-Euro / EMA）
   压掉 MediaPipe 逐帧的抖动，让画面不闪、让 B 的速度估计可用。

2. 掉点处理
   手被遮挡或快速移动时，模型会短暂丢几帧。这里做「保持」，并把
   `HandFrame.interpolated` 打成 True。

   **保持 ≠ 外推。** 保持是把上一帧原样沿用（画面不闪），外推是按速度往后推
   （画面更顺，但会凭空造出一段根本不存在的轨迹）。判定侧用外推出来的点，
   会凭空多出敲击，而漏几帧最多是漏一个音。所以这里只保持，不外推。
   超过 hold_s（默认 0.5 s，与《分工与计划》的"连续掉帧超 0.5s 重置"一致）就
   彻底清空，让下游明确知道"人真的走了"。
"""

from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np

from .schema import FINGER_TIPS, Hand, HandFrame, hand_key  # noqa: F401

# 拇指链（腕点之外）的四个关键点。拇指横向摆幅大、常被手掌遮挡，
# 用默认的强平滑会明显滞后，单独给一组更“跟手”的滤波参数。
THUMB_LANDMARKS = (1, 2, 3, 4)


class OneEuroFilter:
    """One-Euro 滤波器：慢速时强平滑（去抖），快速时弱平滑（不拖尾）。"""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = float(t)
            return x.copy()

        dt = float(t) - self._t_prev
        if dt <= 1e-9:
            return self._x_prev.copy()
        dt = min(dt, 1.0)  # 长时间掉点后不要把 dt 放大成离谱的值

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        # cutoff 是向量时 alpha 也是向量，逐坐标用各自的自适应带宽
        tau = 1.0 / (2.0 * np.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(t)
        return x_hat

    def call_scalar(self, x: float, t: float) -> float:
        """单坐标快路径：与 `__call__` 逐位相同，只是把长度 1 的 ndarray 换成 float。

        为什么需要它：`LandmarkSmoother` 每帧要为 21 个点 × 2 轴各调一次本滤波器，
        而每次只管一个数。走 numpy 时每帧要建四百多个长度 1 的临时数组、派发四百
        多次算子——实测平滑阶段 0.81ms/帧，其中约六成是这层开销，不是滤波本身。
        Python 的 float 就是 C 的 double，下面每一步的舍入都与 numpy 的 float64
        逐位相同（整段录屏逐帧比对过关键点字节，前后一致）。

        同一个实例不要两种入口混用：`__call__` 把状态存成 ndarray，这里存成 float。
        """
        x = float(x)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x
            self._dx_prev = 0.0
            self._t_prev = float(t)
            return x

        dt = float(t) - self._t_prev
        if dt <= 1e-9:
            return self._x_prev
        dt = min(dt, 1.0)  # 长时间掉点后不要把 dt 放大成离谱的值

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        tau = 1.0 / (2.0 * np.pi * cutoff)
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = float(t)
        return x_hat


class LandmarkSmoother:
    """21 个关键点各自一套滤波器，按 visibility 加权。

    和旧版的区别（都是实测抖动/漏键的直接原因）：

    1. **分轴参数**：手指敲击主要发生在竖直方向。x 需要强平滑（横向抖动会让
       指尖在两个键之间来回跳），y 必须弱平滑（过度平滑会把下压速度削掉，
       敲击检测器就看不到"快速下压"）。旧版 x/y 共用一组很小的参数，
       结果 x 没压住、y 又被拖慢。
    2. **x 方向可选中值（默认关，`median_window=1`）**：MediaPipe 偶尔会单帧跳
       10~20px，OneEuro 对这种孤立尖峰不敏感。窗口 ≥3 时先用中值把尖峰剔掉，再做
       OneEuro。中值的历史必须是**同一个关键点跨帧**的序列——这一点见 `_history`
       的注释，写成「逐关键点循环里往同一个 deque 里 append」就变成了空间中值，是错的。
       第 16 轮用四档实测（`tools.night.median_study` → `_output/median_study.json`）
       把它关掉了，理由与复核条件见 `docs/NIGHT_SHIFT_20261208.md` §13：窗口 ≥3
       确实能把单帧尖峰吃到 0（41.8% → 100%），但在这段真实录屏上它**一个键都没救回**，
       代价是 +1 帧滞后、少 2 个事件、多 1 个错键。留着这个参数是为了以后换机位/换
       摄像头能一键打开，不是为了现在的默认值好看。
    3. **单帧最大位移钳制**：物理上 30~60fps 内指尖不可能瞬移超过画面 18%，
       超过就按最大步长截断，防止一次误检把滤波状态带跑偏。
    4. **断流重置**：手离开画面超过 reset_after_s，旧的滤波状态已经没有意义；
       继续沿用会让手重新出现时先"飞"回旧位置，造成假下压。
    """

    def __init__(
        self,
        min_cutoff: float = 2.5,
        beta: float = 8.0,
        d_cutoff: float = 1.0,
        *,
        y_min_cutoff: float = 10.0,
        y_beta: float = 20.0,
        median_window: int = 1,
        max_step: float = 0.18,
        reset_after_s: float = 0.5,
        thumb_min_cutoff: float | None = None,
        thumb_beta: float | None = None,
        thumb_y_min_cutoff: float | None = None,
        thumb_y_beta: float | None = None,
        thumb_median_window: int = 1,
    ):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.y_min_cutoff = float(y_min_cutoff)
        self.y_beta = float(y_beta)
        self.median_window = max(1, int(median_window))
        self.max_step = float(max_step)
        self.reset_after_s = float(reset_after_s)
        # 未显式配置时退回主参数，保持旧行为不变。
        self.thumb_min_cutoff = float(min_cutoff if thumb_min_cutoff is None else thumb_min_cutoff)
        self.thumb_beta = float(beta if thumb_beta is None else thumb_beta)
        self.thumb_y_min_cutoff = float(
            y_min_cutoff if thumb_y_min_cutoff is None else thumb_y_min_cutoff)
        self.thumb_y_beta = float(y_beta if thumb_y_beta is None else thumb_y_beta)
        self.thumb_median_window = max(1, int(thumb_median_window))
        self._filters: dict[str, tuple[list[OneEuroFilter], list[OneEuroFilter]]] = {}
        self._prev: dict[str, np.ndarray] = {}
        # 中值历史的键是 **手**，每个值是一张「21 个关键点各自一条 deque」的表。
        #
        # 为什么必须按 (手, 关键点) 分开存：
        # 中值滤波的前提是窗口里装的是「同一个量在不同时刻的取值」。同一个 deque
        # 如果在 21 点的循环里每点 append 一次，那么对 i>=2 来说，窗口里装的是
        # **同一帧里 i-2 / i-1 / i 三个相邻关键点**的 x——它们长在手指的不同关节
        # 上（实测相邻关节的 x 能差 0.02~0.05），中值于是把指尖的 x 拉向旁边那个
        # 关节，i<2 时还要混进上一帧尾巴（18、19 号点）。结果不是「去掉尖峰」，
        # 而是「把整只手的键位横向拉偏」，且单帧尖峰照样能穿过窗口污染 5/6/7 号点。
        # 所以历史只能按点分：每个点一条 deque，每帧对这个点 append 一次。
        self._history: dict[str, list[deque[float]]] = {}
        self._last_t: dict[str, float] = {}

    def reset(self) -> None:
        self._filters.clear()
        self._prev.clear()
        self._history.clear()
        self._last_t.clear()

    def _reset_key(self, key: str) -> None:
        """清掉某只手的全部滤波状态（手断流/重新出现时调用）。"""
        self._filters.pop(key, None)
        self._prev.pop(key, None)
        self._history.pop(key, None)
        self._last_t.pop(key, None)

    def _ensure(self, key: str) -> tuple[list[OneEuroFilter], list[OneEuroFilter]]:
        if key not in self._filters:
            fx, fy = [], []
            for index in range(21):
                if index in THUMB_LANDMARKS:
                    # 拇指：更高的截止频率/ beta = 更少平滑、更跟手，减少拖动滞后。
                    fx.append(OneEuroFilter(self.thumb_min_cutoff, self.thumb_beta,
                                            self.d_cutoff))
                    fy.append(OneEuroFilter(self.thumb_y_min_cutoff, self.thumb_y_beta,
                                            self.d_cutoff))
                else:
                    fx.append(OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff))
                    fy.append(OneEuroFilter(self.y_min_cutoff, self.y_beta, self.d_cutoff))
            self._filters[key] = (fx, fy)
        return self._filters[key]

    def update(self, hand: Hand, ts: float) -> Hand:
        # 按“槽位→手别”取 key：两只手被标成同一侧时必须各有一套滤波器，
        # 否则它们的点会被同一个 OneEuro 状态拉在一起（静止的那只被拖得来回晃）。
        key = hand_key(hand)
        last_t = self._last_t.get(key)
        # 手消失太久：旧状态全部作废，避免重新出现时沿旧轨迹"瞬移"
        if last_t is not None and float(ts) - last_t > self.reset_after_s:
            self._reset_key(key)

        fx, fy = self._ensure(key)
        lm = np.asarray(hand.landmarks, dtype=np.float64)
        vis = np.asarray(hand.visibility, dtype=np.float64)
        histories = self._history.get(key)
        if histories is None:
            # 拇指用 thumb_median_window、其余点用 median_window；窗口为 1 的 deque
            # 里只有一个数，中值就是它本身，因此「不做中值」= maxlen 1，无需另开分支。
            histories = [
                deque(maxlen=(self.thumb_median_window if index in THUMB_LANDMARKS
                              else self.median_window))
                for index in range(21)
            ]
            self._history[key] = histories

        filtered = np.empty_like(lm)
        for i in range(21):
            # 每帧每个点只 append 一次，窗口里装的才是这个点最近 N 帧的 x。
            histories[i].append(float(lm[i, 0]))
            # x：先中值去尖峰，再 OneEuro；y：直接 OneEuro，保留敲击速度。
            # 中值默认关（median_window=1）——为什么关、什么条件下该打开，见 §13。
            # 拇指一直是 1（thumb_median_window）：中值会额外滞后一帧，而拇指本来就
            # 因为摆动大而更容易“拖尾”。
            mx = float(np.median(list(histories[i])))
            filtered[i, 0] = fx[i].call_scalar(mx, ts)
            filtered[i, 1] = fy[i].call_scalar(float(lm[i, 1]), ts)
            filtered[i, 2] = lm[i, 2]  # z 不参与键位/敲击判定，保持原值

        prev = self._prev.get(key)
        if prev is not None:
            # 单帧位移过大：按最大步长截断，防止误检点把轨迹带飞
            delta = filtered[:, :2] - prev[:, :2]
            dist = np.linalg.norm(delta, axis=1)
            too_far = dist > self.max_step
            if np.any(too_far):
                scale = np.ones_like(dist)
                scale[too_far] = self.max_step / dist[too_far]
                filtered[:, :2] = prev[:, :2] + delta * scale[:, None]
            # visibility 低时降权：更信任上一帧，别把噪点直接放进结果
            w = np.clip(vis, 0.25, 1.0)[:, None]
            filtered = w * filtered + (1.0 - w) * prev
            filtered[:, 2] = lm[:, 2]

        self._prev[key] = filtered.copy()
        self._last_t[key] = float(ts)
        out = copy.copy(hand)
        out.landmarks = filtered.astype(np.float32)
        out.visibility = hand.visibility
        out.score = hand.score
        return out


class DropoutHandler:
    """掉点保持 / 超时重置。"""

    def __init__(self, hold_s: float = 0.5):
        self.hold_s = float(hold_s)
        self._last: list[Hand] | None = None
        self._last_ts: float | None = None

    def reset(self) -> None:
        self._last = None
        self._last_ts = None

    def update(self, hands: list[Hand], ts: float) -> tuple[list[Hand], bool]:
        """返回 (hands, interpolated)。interpolated=True 表示这批点是保持出来的。"""
        if hands:
            self._last = [copy.copy(h) for h in hands]
            self._last_ts = float(ts)
            return hands, False

        if self._last is None or self._last_ts is None:
            return [], False

        elapsed = float(ts) - self._last_ts
        if elapsed <= self.hold_s:
            decay = max(0.2, 1.0 - elapsed / self.hold_s)
            held = []
            for h in self._last:
                hh = copy.copy(h)
                hh.visibility = (np.asarray(h.visibility, dtype=np.float32) * decay).astype(np.float32)
                held.append(hh)
            return held, True

        self.reset()
        return [], False


class VisionSmoother:
    """把手列表变成 HandFrame：掉点处理 → 平滑。"""

    def __init__(
        self,
        min_cutoff: float = 2.5,
        beta: float = 8.0,
        hold_s: float = 0.5,
        d_cutoff: float = 1.0,
        *,
        y_min_cutoff: float = 10.0,
        y_beta: float = 20.0,
        median_window: int = 1,
        max_step: float = 0.18,
        reset_after_s: float = 0.5,
        thumb_min_cutoff: float | None = None,
        thumb_beta: float | None = None,
        thumb_y_min_cutoff: float | None = None,
        thumb_y_beta: float | None = None,
        thumb_median_window: int = 1,
    ) -> None:
        self.smoother = LandmarkSmoother(
            min_cutoff=min_cutoff,
            beta=beta,
            d_cutoff=d_cutoff,
            y_min_cutoff=y_min_cutoff,
            y_beta=y_beta,
            median_window=median_window,
            max_step=max_step,
            reset_after_s=reset_after_s,
            thumb_min_cutoff=thumb_min_cutoff,
            thumb_beta=thumb_beta,
            thumb_y_min_cutoff=thumb_y_min_cutoff,
            thumb_y_beta=thumb_y_beta,
            thumb_median_window=thumb_median_window,
        )
        self.dropout = DropoutHandler(hold_s=hold_s)

    def reset(self) -> None:
        self.smoother.reset()
        self.dropout.reset()

    def process(self, hands: list[Hand], ts: float) -> HandFrame:
        ts = float(ts)
        held, interpolated = self.dropout.update(hands, ts)
        if interpolated:
            # 保持出来的帧不再过滤波器，否则会被"平滑"成一段假的慢速运动
            return HandFrame(ts=ts, hands=held, interpolated=True)
        if not held:
            return HandFrame(ts=ts, hands=[], interpolated=False)
        smoothed = [self.smoother.update(h, ts) for h in held]
        return HandFrame(ts=ts, hands=smoothed, interpolated=False)
