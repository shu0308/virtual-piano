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
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

# MediaPipe 21 点：腕、五指 MCP、五指指尖
WRIST = 0
MCPS = {"thumb": 2, "index": 5, "middle": 9, "ring": 13, "pinky": 17}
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
# [MIN*0.85, MAX*1.15] 就继续接受。没有滞回时，真手停在 160mm 附近会让“用 3D /
# 退回图像”逐帧翻脸，灵敏度跟着抖（3D 口径的下压阈值是毫米，图像口径的阈值不是同一把尺）。
# 上界 160*1.15=184mm 只比主区间宽 24mm：够压住“手稍微离近一点”，又不至于把
# “3D 估计整体崩了”的手也放进来。
PALM_HYSTERESIS_SHRINK = 0.85
PALM_HYSTERESIS_GROW = 1.15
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


def raw_depths_mm(world_mm: np.ndarray) -> dict[str, float]:
    """五指指尖“沿掌面法向低于各自 MCP”的距离（毫米，符号未校正）。

    静止时五指这个值同号（都略朝掌心），调用方据此确定掌心方向。
    """
    normal = palm_normal(world_mm)
    if normal is None:
        return {}
    out = {}
    for finger, tip_index in TIPS.items():
        mcp = world_mm[MCPS[finger]]
        out[finger] = float(np.dot(world_mm[tip_index] - mcp, normal))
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
    stats_window: int = STATS_WINDOW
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

    def __post_init__(self) -> None:
        self.stats_window = max(1, int(self.stats_window))
        self._window = deque(maxlen=self.stats_window)

    def reset(self) -> None:
        self._state.clear()
        self._last_t.clear()
        self.sign.clear()
        self._palm_ok.clear()
        self._seen_at.clear()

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
        """`used / world_present`：**有世界坐标时**用上了多少。

        分母不用 `calls`——拿不到世界坐标的帧（老模型、手别置信度过低）本来就用不了 3D，
        算进分母会把使用率显得比实际乐观。一次有世界坐标的调用都没有时返回 None，
        让界面显示“没有数据”而不是 0%。
        """
        if self._world_present <= 0:
            return None
        return self._used / self._world_present

    def reset_stats(self) -> None:
        """清零门控计数（平滑状态、掌心符号与滞回状态不受影响）。"""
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

    def _reject(self, reason: str, *, world_present: bool) -> dict[str, float]:
        self._record(world_present, False, reason)
        return {}

    def _palm_gate(self, side_key: str, palm: float, ts: float) -> str | None:
        """掌长门控（带滞回）。放行返回 None，否则返回拒绝原因。

        断流（`gap_reset_s` 内没有这只手）或换手时，滞回状态清掉：上一只手在宽区间里
        被接受的事实不能让下一只手掌长 175mm 也直接过关。
        """
        seen_at = self._seen_at.get(side_key)
        if seen_at is None or float(ts) - seen_at > self.gap_reset_s:
            self._palm_ok[side_key] = False
        self._seen_at[side_key] = float(ts)
        if self._palm_ok.get(side_key, False):
            low = MIN_PALM_MM * PALM_HYSTERESIS_SHRINK
            high = MAX_PALM_MM * PALM_HYSTERESIS_GROW
            if low <= palm <= high:
                return None
            self._palm_ok[side_key] = False  # 跳出宽区间，回到“未接受”
        if palm < MIN_PALM_MM:
            return "palm_small"
        if palm > MAX_PALM_MM:
            return "palm_large"
        self._palm_ok[side_key] = True
        return None

    def depths(self, world, side: str, ts: float) -> dict[str, float]:
        """返回 {手指: 深度毫米}。`world` 为 (21,3) 的米制坐标；不可用时返回 {}。"""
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
        reason = self._palm_gate(str(side), palm, ts)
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
        side_key = str(side)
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
            if previous is None or last_t is None or ts - last_t > self.gap_reset_s:
                smoothed = depth
            else:
                alpha = float(min(0.95, max(0.0, self.smoothing)))
                smoothed = previous + (1.0 - alpha) * (depth - previous)
            self._state[key] = smoothed
            self._last_t[key] = float(ts)
            out[finger] = smoothed
        # 排掉单指但仍有读数的帧算“用上了 3D”，同时记一次 depth_outlier，
        # 这样状态带上既不会假装一切正常，也不会因为这根手指退回图像口径。
        if outliers:
            self._record(True, True, "depth_outlier")
        else:
            self._record(True, True)
        return out
