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

import numpy as np

from .schema import FINGER_TIPS, Hand, HandFrame  # noqa: F401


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


class LandmarkSmoother:
    """21 个关键点各自一套滤波器，按 visibility 加权。"""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.012, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._filters: dict[str, list[OneEuroFilter]] = {}
        self._prev: dict[str, np.ndarray] = {}

    def reset(self) -> None:
        self._filters.clear()
        self._prev.clear()

    def _ensure(self, key: str) -> list[OneEuroFilter]:
        if key not in self._filters:
            self._filters[key] = [
                OneEuroFilter(self.min_cutoff, self.beta, self.d_cutoff) for _ in range(21)
            ]
        return self._filters[key]

    def update(self, hand: Hand, ts: float) -> Hand:
        key = hand.handedness
        filters = self._ensure(key)
        lm = np.asarray(hand.landmarks, dtype=np.float64)
        vis = np.asarray(hand.visibility, dtype=np.float64)

        filtered = np.empty_like(lm)
        for i in range(21):
            filtered[i] = filters[i](lm[i], ts)

        prev = self._prev.get(key)
        if prev is not None:
            # visibility 低时降权：更信任上一帧，别把噪点直接放进结果
            w = np.clip(vis, 0.05, 1.0)[:, None]
            filtered = w * filtered + (1.0 - w) * prev

        self._prev[key] = filtered.copy()
        out = copy.copy(hand)
        out.landmarks = filtered.astype(np.float32)
        out.visibility = hand.visibility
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
        min_cutoff: float = 1.0,
        beta: float = 0.012,
        hold_s: float = 0.5,
        d_cutoff: float = 1.0,
    ) -> None:
        self.smoother = LandmarkSmoother(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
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
