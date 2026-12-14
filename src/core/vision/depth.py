"""与机位角度无关的“手指下压深度”。

问题
----
`src/core/tap_detector.py` 原来只用一个量：指尖的**图像纵坐标**相对静止基线的偏移，
再乘单应性给出的“每归一化 y 多少毫米”。这个量其实是“指尖在纸面上的**投影位移**”：

- 相机越斜，同样的水平位移投到图像上越短，而毫米/像素的换算系数又越大，
  两者相乘的结果随俯角变化可达 5 倍以上（见 `tools/night/tilt_model.py`）；
- 真正“直上直下”的敲击（指尖沿纸面法线下落）几乎不产生纸面投影位移，
  于是判定阈值形同虚设——这就是“要动作特别夸张才响”的几何原因。

做法
----
MediaPipe 除了图像归一化的 21 点，还会给出 `hand_world_landmarks`：**以手为中心的
米制 3D 坐标**。它不含相机投影，因此不受机位角度影响。把指尖投影到掌面法向上：

    depth = (P_tip − P_mcp) · n_palm

手指蜷曲下压时，指尖沿掌面法向朝掌心侧移动，这个量单调增大，且与相机怎么摆无关。
掌面法向由腕点与食指/小指 MCP 三点叉乘得到，再乘上一个**自适应符号**：静止时五指
指尖都略朝掌心侧，因此五指平均投影的符号就是“掌心方向”，不需要额外标定。

数据缺失时（老版本 MediaPipe、或手别置信度过低）返回 None，检测器自动退回图像口径，
行为与改动前完全一致——这条回退路径由 `tests/test_tap_detector_world.py` 覆盖。

门控的可观测性
--------------
`PalmDepthEstimator.stats` 只统计**最近 N 次调用**（滑窗，默认 240 帧 ≈ 4 秒 @60fps）：
整局累计的计数会把开局几帧的误判一直挂在状态带上，让人误以为现在还在走图像口径。
两个分母要分开看——`calls` 是门控被调用了几次，`world_present` 才是“这一帧真的有
世界坐标”的次数；`world_use_rate = used / world_present` 才回答“有 3D 时用上了多少”。

读数的时效
---------
只有滑窗还不够：手离开画面（或手别置信度 < 0.35）时 `depths()` **不会被调用**，
窗口会停在旧数据上，状态带上的百分比会长期显示几秒前的读数。因此：
每帧（哪怕没有手）调用一次 `advance(ts)` 推进“现在”，`world_use_rate` 距最近一次
world_present 超过 `stale_after_s`（默认 1.5s）时返回 None（界面显示“—”）；断流超过
同样时长后 `advance()` 还会丢掉滑窗里的过期计数，旧帧不会再被当成新帧计入。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from src.core.vision.depth_baseline import DepthBaseline

# MediaPipe 21 点：腕、五指 MCP、五指指尖
WRIST = 0
MCPS = {"thumb": 2, "index": 5, "middle": 9, "ring": 13, "pinky": 17}
# 指尖相对哪个关节量"下压"：默认各指 MCP，拇指改用更近端的 CMC 拇指腕掌关节（点 1），
# 因为拇指敲击时整根拇指会一起动，用 MCP 当参照会减掉这个共同运动（见 raw_depths_mm）。
THUMB_CMC_ANCHOR = {"thumb": 1}
TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

# 掌长合理区间（毫米）。超出的多半是 3D 估计崩了，宁可退回图像口径。
# 上界依据（真机像素回放，tools/night/live_check.py --video <录屏>，20s）：
# 世界坐标可用率 100%，掌长 p50=90.8mm、p95=116.4mm（n=851），另一段回放 n=887
# 的尾部实测为 130.8 / 133.9 / 136.0mm——即原上界 130 切掉的是**正常手**，那几帧会
# 静默退回图像口径，现场完全无感。成人腕 → 食指 MCP 实际约 60~120mm，留出尺度抖动
# （手离相机远近变化时 MediaPipe 的米制估计会整体缩放百分之十几）后取 160mm。
MIN_PALM_MM = 45.0
MAX_PALM_MM = 160.0
# 掌长门控的滞回带：**首次**接受仍要落在 [MIN, MAX]，但一旦接受，后续只要还在
# [MIN*0.90, MAX*1.15] 就继续接受。没有滞回时，真手停在 160mm 附近会让“用 3D /
# 退回图像”逐帧翻脸，灵敏度跟着抖（3D 口径的下压阈值是毫米，图像口径的阈值不是同一把尺）。
# 上界 160*1.15=184mm 只比主区间宽 24mm：够压住“手稍微离近一点”，又不至于把
# “3D 估计整体崩了”的手也放进来。
# 下界从 0.85 收到 0.90（45*0.90=40.5mm）：3D 估计崩坏时掌长按**同一比例**整体缩水，
# 0.85 给出的 38.25mm 距离“0.4× 崩坏手”（90mm→36mm）只有 2mm 余量，一旦这只手被接受过，
# 崩掉的 3D 仍会继续放行；40.5mm 把这个口子收掉一半。
PALM_HYSTERESIS_SHRINK = 0.90
PALM_HYSTERESIS_GROW = 1.15
# 同一只手相邻两次调用（间隔 ≤ `gap_reset_s`）的掌长变化率上限。超限的帧按 `bad_shape`
# 拒掉——3D 估计整体崩坏时掌长会在几帧内整体缩/放几十个百分比，真人做手势不会这样跳。
#
# 数值按**实测分布**定，不拍脑袋。真机录放（`tools/night/live_check.py --video`，20s，
# 887 只有世界坐标的手）的相邻帧掌长变化率（JSON 里的 `palm_jump`，n=882 对）：
#     p50=2.5% / p90=23.3% / p95=26.9% / p99=35.2% / max=51.6%
# 第 5 轮先取 0.30，正好切在 p95 与 p99 之间，等于拿灵敏度换安全感：正常手势本来就能到
# 30% 上下，同一录屏 `depth_rate` 从 100% 掉到 97.1%（861/887），被拒的 26 只几乎都是正常手。
#
# 现取 **0.45**：≈ p99(35.2%) × 1.28，正常手势（含 25%~30% 的大挥动）全部放行，同一录屏
# `depth_rate` 回到 99.8%（885/887）；剩下的 2 只跳变是 51.6% / 45.9%，确实是 3D 崩坏。
# 再往上放就没意义了——**一跳超过 45% 基本可认定是 3D 估计崩了或中途换了一只手**
# （成人掌长 60~120mm，45% 的跳变对应 90→130mm 或 90→50mm 这种一帧位移，真人手腕做不到，
# MediaPipe 却会在手进出画面、遮挡、尺度重估时给出）。现场若还要调，改配置
# `vision.world_depth_max_jump`，但上界别超过 0.60：0.4× 崩坏手（90→36mm，跳 60%）
# 是这条门最后还能挡住的典型。
MAX_PALM_JUMP = 0.45
# 读数过期时间：这么久没有新的世界坐标，`world_use_rate` 就返回 None（界面显示“—”）。
# 手离开画面、或手别置信度 < 0.35 时 `depths()` 根本不会被调用，滑窗会冻结在旧数据上，
# 状态带上的百分比会长期显示几秒前的读数，现场看着像“此刻还在用 3D”。
STALE_AFTER_S = 1.5
# 单根手指相对掌面的深度不该超过这个量级（成年人手指总长 < 120mm）。
# 超出的多半是 3D 估计崩了，只排掉**那一根**，别连坐其他手指。
MAX_FINGER_DEPTH_MM = 150.0
# 门控计数的滑窗长度（调用次数）。240 帧在 60fps 下约 4 秒，够看出“现在”的状况，
# 又不会被一次停手抹平。
STATS_WINDOW = 240

# `PalmDepthEstimator.depths()` 返回空字典的原因分类。现场最怕的是“3D 口径悄悄退回
# 图像口径而没人发现”，所以每次拒绝都要能归到一个原因上。
REJECT_REASONS = ("no_world", "bad_shape", "palm_small", "palm_large", "depth_outlier")


def _empty_reason_counts() -> dict[str, int]:
    return {reason: 0 for reason in REJECT_REASONS}


def palm_normal(world_mm: np.ndarray) -> np.ndarray | None:
    """掌面法向（单位向量）。点不足/退化时返回 None。"""
    wrist = world_mm[WRIST]
    a = world_mm[MCPS["index"]] - wrist
    b = world_mm[MCPS["pinky"]] - wrist
    normal = np.cross(a, b)
    norm = float(np.linalg.norm(normal))
    if not np.isfinite(norm) or norm < 1e-9:
        return None
    return normal / norm


def raw_depths_mm(world_mm: np.ndarray, anchors: dict[str, int] | None = None) -> dict[str, float]:
    """五指指尖“沿掌面法向低于各自参照关节”的距离（毫米，符号未校正）。

    静止时五指这个值同号（都略朝掌心），调用方据此确定掌心方向。

    `anchors` 让每根手指可以换参照点。传 None 走默认表 `THUMB_CMC_ANCHOR`（拇指用 CMC，
    其余四指各自的 MCP）；显式传 `{}` 可以复现"全用 MCP"的旧口径，`tests/test_thumb.py`
    靠它把改参照点前后的差别钉住。**拇指默认用 CMC（点 1）**：
    拇指敲击时整根拇指（含 MCP）会一起走，用 MCP 当参照会把这个共同运动减掉，
    实测相对位移只剩其他手指的一半（`_output/thumb_motion_axes.json`：
    拇指 3.67mm/帧 vs 食指 7.82mm/帧）；换成 CMC 后读数从 p50 11.77mm 回到 22.18mm
    （`_output/thumb_anchor_compare.json`）。其余四指解剖上确实是绕着 MCP 屈曲，
    保持 MCP 不变。
    """
    normal = palm_normal(world_mm)
    if normal is None:
        return {}
    table = THUMB_CMC_ANCHOR if anchors is None else anchors
    out = {}
    for finger, tip_index in TIPS.items():
        anchor = world_mm[table.get(finger, MCPS[finger])]
        out[finger] = float(np.dot(world_mm[tip_index] - anchor, normal))
    return out


def palm_size_mm(world_mm: np.ndarray) -> float:
    """腕 → 食指 MCP 的距离，用来判断这组 3D 点是否可信。"""
    return float(np.linalg.norm(world_mm[MCPS["index"]] - world_mm[WRIST]))


@dataclass
class PalmDepthEstimator:
    """把 21 点 3D 世界坐标变成“五指下压深度（毫米）”，带符号自适应与轻量平滑。

    - `smoothing`：对深度做一阶低通，压掉 3D 估计的帧间抖动（0 表示不滤波）；
    - `sign`：掌心方向，按五指平均符号自适应，弱信号时沿用上一次结果，避免翻来覆去。
    - `stats_window`：门控计数的滑窗长度（最近多少次调用）。
    - `max_palm_jump`：掌长帧间变化率上限，超了按 `bad_shape` 拒掉并重来。
    - `stale_after_s`：多久没有 world_present 就把 `world_use_rate` 判为过期（None）。
    - `baseline`：可选的**逐指自适应零点**（`vision.depth_baseline`，默认 None = 不装）。
      装了之后 `depths()` 返回的是“扣掉该手指零点”的深度，且只在无按压时学习零点；
      装与不装的差别只在这一层的输出，平滑、符号、门控完全一致。

    另带一组**只读计数**（`stats`）：最近 `stats_window` 次 `depths()` 里，`calls` 是调用
    次数、`world_present` 是其中真的拿到世界坐标的次数、`used` 是门控放行的次数，返回空
    则按 `REJECT_REASONS` 归原因。计数不影响任何返回值、平滑与符号逻辑。
    """

    smoothing: float = 0.55
    # 掌心方向按**每只手**分别记忆：两只手一只握拳一只伸开时，五指平均符号可能不同，
    # 用一个全局符号会让另一只手的深度整体反号。
    sign: dict[str, float] = field(default_factory=dict)
    _state: dict[tuple[str, str], float] = field(default_factory=dict)
    _last_t: dict[tuple[str, str], float] = field(default_factory=dict)
    gap_reset_s: float = 0.35
    max_palm_jump: float = MAX_PALM_JUMP
    stale_after_s: float = STALE_AFTER_S
    stats_window: int = STATS_WINDOW
    # 逐指自适应零点（默认 None：整层不存在，输出与没有这一层时逐位相同）。
    baseline: DepthBaseline | None = None
    _calls: int = field(default=0, init=False, repr=False)
    _used: int = field(default=0, init=False, repr=False)
    _world_present: int = field(default=0, init=False, repr=False)
    _rejections: dict[str, int] = field(default_factory=_empty_reason_counts,
                                       init=False, repr=False)
    # (这一帧有世界坐标, 放行, 原因)；deque 的 maxlen 就是窗口
    _window: deque = field(default_factory=deque, init=False, repr=False)
    # 掌长门控的滞回状态：按**每只手**各自记忆，换手/断流后必须重来。
    _palm_ok: dict[str, bool] = field(default_factory=dict, init=False, repr=False)
    _seen_at: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    # 最近一次**被接受**的掌长（帧间跳变的基准）。只认可信的尺度：被拒的帧不更新它，
    # 否则一次越界读数会把基准带偏，下一帧反而把正常手判成跳变。
    _last_palm: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    # “现在”与“最近一次拿到世界坐标”的时刻，都用调用方传入的 ts（不用 time.time()）
    _now: float | None = field(default=None, init=False, repr=False)
    _last_world_ts: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.stats_window = max(1, int(self.stats_window))
        self._window = deque(maxlen=self.stats_window)

    def reset(self) -> None:
        self._state.clear()
        self._last_t.clear()
        self.sign.clear()
        self._palm_ok.clear()
        self._seen_at.clear()
        self._last_palm.clear()
        if self.baseline is not None:
            self.baseline.reset()

    @property
    def stats(self) -> dict[str, int]:
        """滑窗计数快照：`{calls, used, world_present, window, <各拒绝原因>}`。
        返回新字典，改它不会影响计数器。"""
        out = {
            "calls": int(self._calls),
            "used": int(self._used),
            "world_present": int(self._world_present),
            "window": int(self._window.maxlen or 0),
        }
        out.update(self._rejections)
        return out

    @property
    def world_use_rate(self) -> float | None:
        """`used / world_present`：**有世界坐标时**用上了多少；读数过期时返回 None。

        分母不用 `calls`——拿不到世界坐标的帧（老模型、手别置信度过低）本来就用不了 3D，
        算进分母会把使用率显得比实际乐观。一次有世界坐标的调用都没有时返回 None，
        让界面显示“没有数据”而不是 0%。
        时效：距最近一次 world_present 超过 `stale_after_s` 也返回 None——手已经离开画面
        时滑窗里的旧读数不能继续冒充“此刻”。边界取**严格大于**：恰好 `stale_after_s`
        仍算新鲜（时钟抖动落在边界上时宁可多显示一帧，也不要闪一下“—”）。
        """
        if self._world_present <= 0:
            return None
        now, last = self._now, self._last_world_ts
        if now is None or last is None or now - last > self.stale_after_s:
            return None
        return self._used / self._world_present

    def advance(self, ts: float) -> None:
        """推进“现在”的时刻。**每帧都要调**，哪怕这一帧没有手。

        手离开画面或置信度不够时 `depths()` 不会被调用，滑窗会冻结在旧数据上。这里在
        断流超过 `stale_after_s` 后把过期计数一起丢掉：窗口里剩下的只会是“这段时间”
        的帧，旧帧不会被当成新帧继续算。
        """
        now = float(ts)
        last = self._now
        if last is not None and now - last > self.stale_after_s:
            self._drop_window()
        self._now = now

    def reset_stats(self) -> None:
        """清零门控计数（平滑状态、掌心符号与滞回状态不受影响）。"""
        self._drop_window()
        self._now = None
        self._last_world_ts = None

    def _drop_window(self) -> None:
        """丢掉滑窗里的全部计数（保留窗口大小与“现在”的时刻）。"""
        self._calls = 0
        self._used = 0
        self._world_present = 0
        self._rejections = _empty_reason_counts()
        self._window.clear()

    def _record(self, world_present: bool, used: bool, *reasons: str) -> None:
        """记一次调用；窗口满时先把最旧的一条从各个计数里减掉。"""
        window = self._window
        if window.maxlen is not None and len(window) >= window.maxlen:
            old_present, old_used, old_reasons = window.popleft()
            self._calls -= 1
            self._used -= int(old_used)
            self._world_present -= int(old_present)
            for reason in old_reasons:
                self._rejections[reason] = self._rejections.get(reason, 0) - 1
        window.append((bool(world_present), bool(used), tuple(reasons)))
        self._calls += 1
        self._used += int(bool(used))
        self._world_present += int(bool(world_present))
        for reason in reasons:
            self._rejections[reason] = self._rejections.get(reason, 0) + 1
        if world_present:
            # 这一帧真的拿到了世界坐标：记住时刻，供 `world_use_rate` 判时效。
            self._last_world_ts = self._now

    def _reject(self, reason: str, *, world_present: bool) -> dict[str, float]:
        self._record(world_present, False, reason)
        return {}

    def _palm_gate(self, side_key: str, palm: float, ts: float) -> str | None:
        """掌长门控（滞回 + 帧间跳变）。放行返回 None，否则返回拒绝原因。

        断流（`gap_reset_s` 内没有这只手）或换手时，滞回状态与跳变基准一起清掉：上一只手
        在宽区间里被接受的事实不能让下一只手掌长 175mm 也直接过关；断流之后的第一帧也没有
        “上一帧”可比。
        """
        seen_at = self._seen_at.get(side_key)
        if seen_at is None or float(ts) - seen_at > self.gap_reset_s:
            self._palm_ok[side_key] = False
            self._last_palm.pop(side_key, None)
        self._seen_at[side_key] = float(ts)
        previous = self._last_palm.get(side_key)
        if (previous is not None and previous > 0.0
                and abs(palm - previous) / previous > self.max_palm_jump):
            # 同一只手的掌长一帧之内跳了 `max_palm_jump`（默认 45%）以上：这是 3D 估计
            # 整体崩了，或者中途换了一只手掌长差很多的手。这一帧按 `bad_shape` 拒掉，
            # 并把滞回状态连同跳变基准一起清掉：下一帧必须重新落在首次区间，不能借滞回
            # 宽区间把这个坏掉的尺度蒙过去。
            self._palm_ok[side_key] = False
            self._last_palm.pop(side_key, None)
            return "bad_shape"
        if self._palm_ok.get(side_key, False):
            low = MIN_PALM_MM * PALM_HYSTERESIS_SHRINK
            high = MAX_PALM_MM * PALM_HYSTERESIS_GROW
            if low <= palm <= high:
                self._last_palm[side_key] = palm
                return None
            self._palm_ok[side_key] = False  # 跳出宽区间，回到“未接受”
        if palm < MIN_PALM_MM:
            return "palm_small"
        if palm > MAX_PALM_MM:
            return "palm_large"
        self._palm_ok[side_key] = True
        self._last_palm[side_key] = palm
        return None

    def depths(self, world, side: str, ts: float, *, slot: str | None = None) -> dict[str, float]:
        """返回 {手指: 深度毫米}。`world` 为 (21,3) 的米制坐标；不可用时返回 {}。

        `slot` 是这一帧里“第几只手”的稳定标识（见 `vision.schema.Hand.slot`）。本方法
        所有“按手记忆”的状态——掌心方向、掌长滞回、帧间跳变基准、深度平滑——都以
        `slot or side` 为 key：两只手被标成同一侧时，只有槽位能把它们分开，否则一只手的
        90mm 会成为另一只 130mm 的跳变基准，被 `bad_shape` 一直拒。不传 slot 时退回
        `side`，行为与改动前逐帧一致。
        """
        self.advance(ts)
        side_key = str(slot) if slot else str(side)
        if world is None:
            return self._reject("no_world", world_present=False)
        arr = np.asarray(world, dtype=np.float64)
        if arr.shape != (21, 3) or not np.all(np.isfinite(arr)):
            return self._reject("bad_shape", world_present=False)
        arr_mm = arr * 1000.0  # MediaPipe 世界坐标单位是米
        palm = palm_size_mm(arr_mm)
        if not np.isfinite(palm):
            return self._reject("bad_shape", world_present=False)
        # 到这里才算“这一帧拿到了世界坐标”——下面的拒绝都是“有但被门控拒了”。
        reason = self._palm_gate(side_key, palm, ts)
        if reason is not None:
            return self._reject(reason, world_present=True)
        raw = raw_depths_mm(arr_mm)
        if not raw:
            return self._reject("bad_shape", world_present=True)
        # 单指离谱只排掉那根手指：握拳时拇指常被估到 200mm+，旧逻辑“一根离谱就丢整帧”
        # 会把其余四指的正常读数一起扔掉，握拳手就整段退回图像口径。
        outliers = tuple(name for name, value in raw.items()
                         if abs(value) > MAX_FINGER_DEPTH_MM)
        kept = {name: value for name, value in raw.items() if name not in outliers}
        if not kept:
            return self._reject("depth_outlier", world_present=True)
        # 掌心方向：静止时五指同号。信号够强才更新符号，否则沿用上一次。
        # 均值的输入用**排掉异常指之后**的读数，免得一根崩掉的手指把整只手翻号。
        mean = float(np.mean(list(kept.values())))
        current = self.sign.get(side_key, 0.0)
        if abs(mean) > 1.5 or current == 0.0:
            current = -1.0 if mean < 0 else 1.0
            self.sign[side_key] = current
        out = {}
        for finger, value in kept.items():
            key = (side_key, finger)
            depth = value * current
            previous = self._state.get(key)
            last_t = self._last_t.get(key)
            gap = previous is None or last_t is None or ts - last_t > self.gap_reset_s
            if gap:
                smoothed = depth
            else:
                alpha = float(min(0.95, max(0.0, self.smoothing)))
                smoothed = previous + (1.0 - alpha) * (depth - previous)
            # 平滑状态里存的是**扣零点之前**的深度：零点只作用在输出上，不回灌进平滑，
            # 否则“减法 + 一阶低通”会互相拖动（零点一变，平滑值跟着变，零点再跟着变）。
            self._state[key] = smoothed
            self._last_t[key] = float(ts)
            out[finger] = (smoothed if self.baseline is None
                           else self.baseline.apply(key, finger, smoothed, ts, reset=gap))
        # 排掉单指但仍有读数的帧算“用上了 3D”，同时记一次 depth_outlier，
        # 这样状态带上既不会假装一切正常，也不会因为这根手指退回图像口径。
        if outliers:
            self._record(True, True, "depth_outlier")
        else:
            self._record(True, True)
        return out
