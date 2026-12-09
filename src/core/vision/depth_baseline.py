"""深度自适应零点：把“手指悬停时的常驻深度”从下压深度里减掉。

为什么需要这一层
----------------
`src/core/vision/depth.py` 给出的深度是**绝对量**：“指尖沿掌面法向低于自己 MCP 多少毫米”。
它回答“这根手指相对掌面蜷了多少”，却不知道“这根手指此刻静止时的读数是多少”。
`src/core/tap_detector.py` 的阈值（`press_depth_enter=6mm` / `press_depth_exit=2.5mm`）
其实是相对静止姿态的，检测器自己用 `rest_y` 估一个静止基线来对齐，但 `rest_y` 有两个口子：

1. **跟随的死区**：`rest_y` 只在 `depth < press_depth_enter*0.5`（< 3mm）时慢速跟随
   （`baseline_alpha=0.02`）。读数落在 3~6mm 之间时基线**完全冻结**——正好是“手指慢慢
   蜷起来”经过的那一段。于是读数被冻在 3~6mm 里，任何一点抖动就越过 6mm 触发一次空响；
   空响之后 `prev_depth >= press_depth_enter` 会把这根手指后续所有下压全部否决，
   用户感知为“碰到了却不响”。这是本轮要治的那个静默零点偏差。
2. **分不清“姿态变了”和“在敲”**：一阶跟随的跟随速度与抖动幅度同量级。

做法
----
每（手，手指）维护一个零点 `zero`，输出 `max(0, depth - zero)`：

- 零点候选值 = 最近 `window_s`（默认 2.5s）内**未按压**样本的 `quantile` 分位（默认 p20）。
  取低分位而不是最小值：最小值对单帧噪声极敏感（一帧偏低就一直偏，等于抬高灵敏度），
  p20 把单帧噪声摊到 20% 的样本上，在“敲击占约 1/3 帧”的窗口里仍然落在悬停带上。
- **只有无按压时才收样本**（`learn` 条件见下），否则会把一次长按或一串连击“抹平”，
  零点被自己推上去，之后的真按压全部被吞掉（正反馈）。

“无按压”的定义与代价
--------------------
定义（每个手指各自判）：**快+深**才算按压——同一帧同时满足

- `corrected >= hold_enter_mm`（默认 4.0mm，比检测器的 6mm 更低，见下），且
- 这一帧的**上升速度** `>= press_speed_mm_s`（默认 30mm/s）。

进入按压后，直到 `corrected <= hold_exit_mm`（默认 2.0mm）才退出（滞回）。

为什么要加**速度**这一条：只看电平的话，一个“慢慢蜷起来”的姿态漂移会和
“按住不放”长得一模一样，零点要么把慢漂当按压而**永远学不上去**（我第一版就是这么
死的：7mm 的慢漂里，零点在 4mm 的门口被自己的电平闸挡住，S1b 两边都是 0 次），
要么反过来把长按抹平。速度是这两件事唯一稳定的区别：真实敲击的下压速度在
`min_down_velocity`（60mm/s）以上，姿态漂移实测在 5mm/s 量级。这里取 **30mm/s =
检测器门槛的一半**：低于 30mm/s 的“按压”检测器本来也不会响（它要 60mm/s），
所以把它让给零点去学是**零代价**的；而慢漂永远撞不到这条线。

为什么不直接问 `tap_detector` 的状态：检测器的入阈是 6mm——等它翻成 PRESSING 时，
4~6mm 那几帧已经进了窗口；而且它有 `hold_commit_seconds` 的提前结算，PRESESSING
期间并不连续。这一层必须能独立单测，不该反向依赖检测器的状态机（红线）。

代价（必须写在明处）：

- **长按期间零点完全不学习**。用户按住不放 2 秒，这 2 秒里的姿态变化不会被零点吸收；
  松手后读数若已经变了，需要约一个窗口（2.5s）重新收敛。
- **一次快的整体蜷曲（甩一下手、握成拳停住）会被当成一次长按**，零点在被判为
  “按压”的整段时间里冻结。这期间零点不学、检测器自己的 `rest_y` 也无从跟随。
  好在它不影响“这期间有没有声音”，只影响“松手之后的头几拍”。

两道防“零点跳动”的闸
--------------------
- **死区**（`deadband_mm=0.6`）：候选值与零点的差不到 0.6mm 就一步都不动。悬停抖动
  （±1mm 量级）传导到 p20 上的摆动远小于这个量，零点因此完全静止。
- **限速**（`max_step_mm=0.5` / 次）+ **一阶跟随**（`alpha=0.10`）：候选值突变时零点每帧
  最多走 0.5mm（30fps 下 15mm/s），够跟上真实的姿态漂移（实测慢蜷约 5mm/s），
  又不会让一次跳变把零点整块搬走。

输出夹到不小于 0 的代价
-----------------------
`max(0, ...)` 让“手指抬得比零点还高”读成 0 而不是负数。`tap_detector` 的
`baseline_lift_mm`（抬得比基线高就快速跟随）那条路径因此变成空转——零点层自己承担了
“跟随悬停高度”这件事，检测器的 `rest_y` 只会停在 0 附近。代价是“抬高手指”这件事
在深度里看不见了；但检测器只关心深度是否**向上**越过 6mm，抬高本来也不产生事件。

默认关闭
--------
配置 `vision.world_depth_baseline`（默认 false）。关掉时 `from_config()` 返回 None，
`PalmDepthEstimator` 走原来的分支、输出逐位不变（由 `tests/test_depth_baseline.py` 钉住）。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

# 零点候选值的滑窗长度（秒）。2.5s：30fps 下 75 个样本，够盖住一次连击之间的悬停间隙，
# 又不至于把“几秒前的另一个姿态”当成现在。窗口太短 → 零点跟着连击的节奏跳；
# 太长 → 用户换了手势后要很久才对齐。
WINDOW_S = 2.5
# 取第 20 百分位。为什么不是最小值/中位数：
# - 最小值：单帧噪声（3D 估计偶尔偏低 2~3mm）会把零点永久压下去；
# - 中位数：敲击样本一旦超过窗口的一半，零点就骑到按压上去了；
# - p20：只要“悬停占窗口 20% 以上”就仍然读在悬停带上，而真实连击里悬停帧通常占一半以上。
QUANTILE = 0.20
# 本地“按压中”的滞回阈值（毫米）。比检测器的 6.0/2.5 更低：要在检测器触发**之前**
# 就停止学习，否则进入按压的那几帧会污染窗口。
HOLD_ENTER_MM = 4.0
HOLD_EXIT_MM = 2.0
# 判“按压”的上升速度门槛（毫米/秒）。取检测器 `min_down_velocity`（60mm/s）的一半：
# 比它慢的动作检测器本来就不响，让零点把它当姿态漂移学掉是零代价；姿态漂移实测
# 在 5mm/s 量级，撞不到 30mm/s。**这条是防“零点把慢漂当长按、于是永远学不上去”。
PRESS_SPEED_MM_S = 30.0
# “按压”最长算多久（秒）。超过就认定这不是敲击、而是**换了姿态**（快速蜷起、握拳停住），
# 丢掉窗口从当前电平重建零点。3.0s 的依据：检测器自己的 `max_press_duration` 是 1.2s，
# 真人最长的“按住”也很难超过 2s；留到 3s 是为了不误伤真长按（S4 场景 2s 不触发）。
# 没有这道闸，一次快速换姿态会把零点永久冻在旧姿态上（旧姿态下读数看起来永远是“按着”），
# 这个手指就彻底哑了——只比原来多一层坏法，不合算。
MAX_HOLD_S = 3.0
# 零点单次移动上限（毫米）。0.5mm/帧 @30fps = 15mm/s，比实测的姿态漂移（约 5mm/s）快 3 倍。
MAX_STEP_MM = 0.5
# 死区（毫米）：候选值与零点的差在这个量以内完全不更新。
DEADBAND_MM = 0.6
# 一阶跟随系数：每次最多走 10% 的差值（再被 MAX_STEP_MM 截一刀）。
ALPHA = 0.10
# 建立零点所需的最少样本数（默认 8 个 ≈ 0.27s @30fps）。
MIN_SAMPLES = 8


def quantile(values, q: float) -> float | None:
    """线性插值分位数（与 numpy 默认口径一致），忽略 None/NaN/±inf；无有效值返回 None。"""
    data = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    q = min(1.0, max(0.0, float(q)))
    position = q * (len(data) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(data) - 1)
    fraction = position - low
    return data[low] + (data[high] - data[low]) * fraction


def slew(current: float, target: float, *, alpha: float, max_step: float,
         deadband: float) -> float:
    """把 `current` 朝 `target` 挪一步：先过死区，再乘 alpha，最后按 `max_step` 截断。

    纯函数，`DepthBaseline` 的“限速 + 死区”全靠它，单测可以直接钉住。
    """
    delta = float(target) - float(current)
    if not math.isfinite(delta) or abs(delta) <= max(0.0, float(deadband)):
        return float(current)
    step = min(1.0, max(0.0, float(alpha))) * delta
    limit = max(0.0, float(max_step))
    if abs(step) > limit:
        step = limit if step > 0 else -limit
    return float(current) + step


@dataclass
class _Finger:
    """单根手指的零点状态。"""

    samples: deque = field(default_factory=deque)  # (ts, depth) 的**未按压**样本
    zero: float | None = None
    pressing: bool = False
    last_ts: float | None = None
    last_depth: float | None = None
    press_since: float | None = None


@dataclass
class DepthBaseline:
    """逐指自适应零点。`apply()` 是唯一入口，返回校正后的深度（毫米，≥ 0）。

    `keys` 的粒度与 `PalmDepthEstimator` 一致：`(slot 或 side, 手指名)`，两只手、
    五根手指各自一份零点，互不影响（一只手蜷曲不会改变另一只手的零点）。
    """

    window_s: float = WINDOW_S
    quantile: float = QUANTILE
    hold_enter_mm: float = HOLD_ENTER_MM
    hold_exit_mm: float = HOLD_EXIT_MM
    press_speed_mm_s: float = PRESS_SPEED_MM_S
    max_hold_s: float = MAX_HOLD_S
    max_step_mm: float = MAX_STEP_MM
    deadband_mm: float = DEADBAND_MM
    alpha: float = ALPHA
    min_samples: int = MIN_SAMPLES
    # 关掉只是让 `apply()` 原样返回；保留这个字段是为了让 A/B 实验能拿同一个对象开关，
    # 而不用在两个构造点之间倒手。
    enabled: bool = True
    _fingers: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.window_s = max(1e-3, float(self.window_s))
        self.quantile = min(1.0, max(0.0, float(self.quantile)))
        self.min_samples = max(1, int(self.min_samples))
        # 滞回带必须单调（enter > exit），否则按压状态会在同一帧反复翻。
        enter = float(self.hold_enter_mm)
        exit_mm = float(self.hold_exit_mm)
        if exit_mm > enter:
            raise ValueError(f"hold_exit_mm({exit_mm}) 不能大于 hold_enter_mm({enter})")

    # ------------------------------------------------------------------
    # 对外
    # ------------------------------------------------------------------

    def apply(self, key, finger: str, depth: float, ts: float, *,
              reset: bool = False) -> float:
        """喂一帧深度，返回校正后的深度。

        `reset=True`（检测器断流/口径切换）会丢掉这根手指的窗口与按压状态：
        断流期间手可能换了姿态，旧窗口里的样本不再代表“现在”。
        """
        if not self.enabled:
            return float(depth)
        try:
            value = float(depth)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value):
            # 非有限值不参与学习，也不让零点被污染：这一帧当作“深度为 0”交出去，
            # 下游检测器本来也会把 NaN 拒掉，这里只是保证不会把 NaN 传下去。
            return 0.0
        state_key = (key, finger)
        state = self._fingers.get(state_key)
        if state is None or reset:
            state = _Finger(samples=deque())
            self._fingers[state_key] = state
        ts = float(ts)
        corrected = self._correct(state, value)
        # 0) 长按超时：超过 `max_hold_s` 还“按着”，那不是敲击而是换了姿态。
        #    丢掉窗口、清零点，从当前电平重建——否则这个手指会被永久冻在旧姿态上。
        if (state.pressing and state.press_since is not None
                and ts - state.press_since > float(self.max_hold_s)):
            state.pressing = False
            state.press_since = None
            state.samples.clear()
            state.zero = None
            corrected = self._correct(state, value)
        # 1) 先用**这一帧的校正深度 + 上升速度**更新本地按压状态（滞回）。
        speed = self._rise_speed(state, value, ts)
        if state.pressing:
            if corrected <= float(self.hold_exit_mm):
                state.pressing = False
                state.press_since = None
        elif (corrected >= float(self.hold_enter_mm)
              and speed >= float(self.press_speed_mm_s)):
            # 只有“又快又深”才算按压：快 = 上升速度到了门槛，深 = 电平到了门槛。
            # 缺任何一条都不冻结（慢漂靠这个才学得上去）。
            state.pressing = True
            state.press_since = ts
        state.last_ts = ts
        state.last_depth = value
        # 2) 只有“无按压”才学习。按压中连样本都不收：窗口里不该出现按压深度，
        #    否则长按/连击会把 p20 抬上去，之后真按压全被吞掉。
        if not state.pressing:
            state.samples.append((ts, value))
            self._trim(state, ts)
            self._learn(state)
        return max(0.0, value - self._zero(state))

    def zero(self, key, finger: str) -> float | None:
        """当前零点（毫米）；还没建立时为 None。诊断/测试用。"""
        state = self._fingers.get((key, finger))
        return None if state is None else state.zero

    def pressing(self, key, finger: str) -> bool:
        """当前是否处于“按压中”（因此不学习）。诊断/测试用。"""
        state = self._fingers.get((key, finger))
        return bool(state is not None and state.pressing)

    def zeros(self) -> dict:
        """所有已建立零点的快照 `{(key, finger): 毫米}`（新字典）。"""
        return {key: state.zero for key, state in self._fingers.items()
                if state.zero is not None}

    def reset(self) -> None:
        """清空全部零点（会话重建、检测器整体重置时用）。"""
        self._fingers.clear()

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _zero(self, state: _Finger) -> float:
        return 0.0 if state.zero is None else float(state.zero)

    def _rise_speed(self, state: _Finger, value: float, ts: float) -> float:
        """这一帧相对上一帧的**上升**速度（毫米/秒，向下为正，负值截到 0）。

        时间不前进（重复帧/乱序）或断流太久时返回 0——那种“速度”没有物理意义，
        不能让一次时钟抖动把某一帧判成长按。
        """
        last_ts, last_depth = state.last_ts, state.last_depth
        if last_ts is None or last_depth is None:
            return 0.0
        dt = float(ts) - float(last_ts)
        if dt <= 0.0 or dt > self.window_s:
            return 0.0
        return max(0.0, (float(value) - float(last_depth)) / dt)

    def _correct(self, state: _Finger, value: float) -> float:
        return max(0.0, float(value) - self._zero(state))

    def _trim(self, state: _Finger, ts: float) -> None:
        """丢掉早于 `ts - window_s` 的样本（按时间而不是按个数：帧率变了也成立）。"""
        horizon = ts - self.window_s
        samples = state.samples
        while samples and samples[0][0] < horizon:
            samples.popleft()

    def _learn(self, state: _Finger) -> None:
        """无按压样本够多时，把零点朝 p20 挪一步。"""
        if len(state.samples) < self.min_samples:
            return
        values = [value for _, value in state.samples]
        if state.zero is None:
            # 首次建立：取**最小值**。等价于检测器预热期的 `warmup_min_y`（“见过的最抬起
            # 的一帧”），对“一进来就已经按着”最保守；p20 会略高一点，起步阶段更容易
            # 把悬停读成按压。建立之后就走 p20 + 限速跟随。
            state.zero = min(values)
            return
        target = quantile(values, self.quantile)
        if target is None:
            return
        state.zero = slew(state.zero, target, alpha=self.alpha,
                          max_step=self.max_step_mm, deadband=self.deadband_mm)


def from_config(vision_cfg) -> DepthBaseline | None:
    """按 `config["vision"]` 造零点层；`world_depth_baseline` 为假时返回 None。

    返回 None 是“整层不存在”，不是“这层存在但关着”——`PalmDepthEstimator` 据此走
    与改动前**完全相同**的分支（输出逐位相同由测试钉住）。
    """
    cfg = vision_cfg or {}
    if not bool(cfg.get("world_depth_baseline", False)):
        return None
    return DepthBaseline(
        window_s=float(cfg.get("world_depth_baseline_window_s", WINDOW_S)),
        quantile=float(cfg.get("world_depth_baseline_quantile", QUANTILE)),
        hold_enter_mm=float(cfg.get("world_depth_baseline_hold_enter", HOLD_ENTER_MM)),
        hold_exit_mm=float(cfg.get("world_depth_baseline_hold_exit", HOLD_EXIT_MM)),
        press_speed_mm_s=float(cfg.get("world_depth_baseline_press_speed", PRESS_SPEED_MM_S)),
        max_hold_s=float(cfg.get("world_depth_baseline_max_hold_s", MAX_HOLD_S)),
        max_step_mm=float(cfg.get("world_depth_baseline_max_step", MAX_STEP_MM)),
        deadband_mm=float(cfg.get("world_depth_baseline_deadband", DEADBAND_MM)),
        alpha=float(cfg.get("world_depth_baseline_alpha", ALPHA)),
        min_samples=int(cfg.get("world_depth_baseline_min_samples", MIN_SAMPLES)),
    )
