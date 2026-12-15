"""Separate a whole hand settling on the paper from a played chord."""
from dataclasses import dataclass, field
from statistics import median

from .config import DetectorConfig
from .detector_types import Landmark


@dataclass(slots=True)
class HandLanding:
    # This is NOT a waiting period: independent strokes pass immediately.
    stable_seconds = .12
    last_seen: float | None = None
    quiet_since: float = 0.
    palm_y: float = 0.
    tips_y: dict[str, float] = field(default_factory=dict)
    outside: bool = False
    landing: bool = False
    played: bool = False
    previous_mm: float = 0.

    def _anchor(self, now, palm, tips):
        self.quiet_since = now
        self.palm_y = palm
        self.tips_y = {name: p.y for name, p in tips.items()}
        self.previous_mm = 0.

    def observe(self, now: float, tips: dict[str, Landmark], cfg: DetectorConfig) -> bool:
        """True if this frame should become the new baseline, never a press."""
        if self.last_seen is not None and now <= self.last_seen:
            return False
        # PianoSession has already computed a robust palm reference. Include
        # off-key fingers: often only three fingertips actually land on keys.
        refs = [p.y - p.relative_y for p in tips.values() if p.relative_y is not None]
        if not refs:
            return False
        palm = median(refs)
        fresh = self.last_seen is None or now - self.last_seen > cfg.baseline_reset_gap
        self.last_seen = now
        keys = sum(p.key_id is not None for p in tips.values())
        returning = self.outside and keys >= 2
        self.outside = not keys
        if fresh or self.outside or returning:
            self.played = False
            self.landing = returning and not fresh
            self._anchor(now, palm, tips)
            return self.landing
        if self.played:
            self.landing = False
            return False

        # Measure travel from the last quiet pose, not just the last frame:
        # smoothing spreads a single placement across several camera frames.
        shift = palm - self.palm_y
        scale = median(p.depth_scale_mm for p in tips.values())
        travel = shift * scale
        previous, self.previous_mm = self.previous_mm, travel
        unit = cfg.press_depth_enter
        if travel <= -.45 * unit:
            self._anchor(now, palm, tips)
            return False
        settled = now - self.quiet_since >= self.stable_seconds
        if settled:
            self.landing = False
        if travel < .45 * unit:
            return False
        following = sum(p.y - self.tips_y.get(name, p.y) >= .5 * shift
                        for name, p in tips.items())
        # A hand can hover for a while before landing. Once settled, keep a
        # normal wrist chord, but rebase an unusually large or gradual descent
        # only if at least three tips follow and none flex independently.
        if settled:
            gradual = .15 * unit <= previous < .45 * unit and travel - previous < .35 * unit
            if following < 3 or (travel < 1.5 * unit and not gradual):
                return False
            if any((p.y - self.tips_y.get(name, p.y) - shift) * scale >= .8 * unit
                   for name, p in tips.items() if p.key_id is not None):
                return False
        if following < 2:
            return False
        self._anchor(now, palm, tips)
        self.landing = True
        return True
