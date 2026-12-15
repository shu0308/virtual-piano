"""Paper-key confirmation using capture timestamps. No access to the target score."""
from collections import deque
from dataclasses import dataclass
from statistics import median

from .detector_types import FINGERS, TIP_INDEX, Landmark, TapEvent
from .config import DetectorConfig


@dataclass
class _Pose:
    ts: float
    tips: dict[str, Landmark]


@dataclass
class _Strike:
    side: str
    finger: str
    key: int
    start: float
    onset: float
    base: Landmark
    base_time: float
    x: float
    peak: float = 0.
    active: float = 0.
    speed: float = 0.
    frames: int = 0
    supported: bool = False
    heard: bool = False
    released: bool = False
    last_down: float = 0.
    peak_y: float = 0.
    checked: bool = False
    qualified_at: float | None = None
    drift: float = 0.
    shared: float = 0.
    lift: float = 0.
    placement: float = 0.

    @property
    def strength(self):
        depth = min(self.peak, self.active * 1.25)
        return max(0., depth - .7*self.shared - .25*self.drift) * (1.12 if self.supported else 1.)


class StrokeWindow:
    """Wait for a landing before deciding which finger(s) played.

    Y is measured in the original camera frame, scaled at the tip. Projected
    desk X is used for key drift. A lift can leave the printed area, but the
    actual landing must have two in-key observations.
    """
    history_s = .24
    gap_s = .19
    confirm_s = .10

    def __init__(self, cfg: DetectorConfig, *, single_note=False):
        self.cfg = cfg
        self.single_note = single_note
        self.history: dict[str, deque[_Pose]] = {}
        self.pending: dict[tuple[str, str], _Strike] = {}
        self.held: dict[tuple[str, str], _Strike] = {}
        self.first_seen = {}
        self.last_notes = {}
        self.last_group = -10.
        self.onsets = deque(maxlen=6)
        self.fingers = tuple(f for f in FINGERS if f in cfg.active_fingers)

    def mark_key_tapped(self, key, timestamp):
        if key is not None:
            self.last_notes[key] = timestamp

    def _forget(self, side):
        self.history.pop(side, None)
        self.first_seen.pop(side, None)
        for finger in self.fingers:
            self.pending.pop((side, finger), None)
            self.held.pop((side, finger), None)

    def _unit(self, finger):
        return self.cfg.press_depth_enter * self.cfg.finger_enter_scale.get(finger, 1.)

    @staticmethod
    def _travel(base, tip):
        # Both tests matter: palm drift alone and a stationary fingertip with
        # a moving palm must not count as deliberate presses.
        dy = (tip.y - base.y) * tip.depth_scale_mm
        rel = (tip.relative_y - base.relative_y) * tip.depth_scale_mm
        return dy, rel

    def _begin(self, side, finger, tip, history, now):
        if tip.key_id is None or not history or finger not in history[-1].tips:
            return None
        unit = self._unit(finger)
        prev = history[-1].tips[finger]
        step, _ = self._travel(prev, tip)
        if step < .2 or abs(prev.desk_x - tip.desk_x) > 17.:
            return None
        # A short lift often projects just outside the front edge of the
        # keyboard. Retain its position, never its off-key key number.
        poses = []
        for sample in reversed(history):
            ref = sample.tips.get(finger)
            if ref is None or abs(ref.desk_x - tip.desk_x) > 17.:
                break
            if ref.key_id is not None and ref.key_id != tip.key_id:
                # The finger can cross a boundary on its way down. Only the
                # last pre-landing point may be borrowed from another key.
                if not poses and self._travel(ref, tip)[0] >= 3 * unit:
                    poses.append(sample)
                break
            poses.append(sample)
        if not poses:
            return None
        # Use the most recent trough. Reject a one-frame upward tracking jump.
        anchor = min(poses, key=lambda f: f.tips[finger].y)
        base = anchor.tips[finger]
        dy, rel = self._travel(base, tip)
        dt = now - anchor.ts
        if min(dy, rel) < .8 * unit or dy / dt < self.cfg.min_down_velocity * .55:
            return None
        if len(poses) >= 3 and now - history[-1].ts < .065:
            second = sorted(f.tips[finger].y for f in poses)[1]
            if (second - base.y) * tip.depth_scale_mm > max(3., dy * .65):
                return None
        # Ignore a large wrist shift with little finger flexion.
        drift = abs(base.desk_x - tip.desk_x)
        if rel < .48 * dy or drift > max(4., .72 * dy):
            return None
        crossing = history[-1].ts + (now - history[-1].ts) * max(
            0., min(1., (unit - dy + step) / step))
        return _Strike(side, finger, tip.key_id, now, crossing, base, anchor.ts, tip.desk_x,
                       speed=dy/dt, drift=drift)

    def _update(self, strike, tip, now, contact):
        dy, rel = self._travel(strike.base, tip)
        unit = self._unit(strike.finger)
        if tip.key_id is None or abs(tip.desk_x - strike.x) > 10.:
            return False
        if strike.released:
            return True
        # A sparse second frame may already be on the rebound. Require
        # measurable displacement on that frame, not another full peak.
        release = .42 * strike.peak if strike.frames >= 2 else min(.42 * strike.peak, .78 * unit)
        if min(dy, rel) < .5 * unit or dy < release:
            # A confirmed press can rebound before the group timer expires.
            strike.released = True
            return strike.frames >= 2 and strike.last_down - strike.start >= self.cfg.min_press_duration
        if tip.key_id != strike.key:
            return False
        if not strike.checked and contact is not None and dy < 2 * unit:
            strike.supported = bool(contact(strike.finger, tip))
            strike.checked = True
        strike.frames += 1
        strike.last_down = now
        if dy > strike.peak:
            strike.peak = dy
            strike.peak_y = tip.y
        strike.active = max(strike.active, rel)
        strike.drift = max(strike.drift, abs(tip.desk_x - strike.base.desk_x))
        strike.speed = max(strike.speed, dy / (now - strike.base_time))
        strike.heard |= any(abs(t - strike.start) <= .085 for t in self.onsets)
        if strike.qualified_at is None and (
                min(strike.peak, strike.active * 1.25) >= max(6.5, 2.25*unit)
                or strike.supported or (strike.heard and min(dy, rel) >= unit)):
            strike.qualified_at = now
        return True

    def _observe(self, hand, now, contact):
        side = hand.side
        since = self.first_seen.setdefault(side, now)
        history = self.history.setdefault(side, deque(maxlen=32))
        while history and now - history[0].ts > self.history_s:
            history.popleft()
        tips = {f: hand.landmarks[TIP_INDEX[f]] for f in self.fingers}
        tips = {f: t for f, t in tips.items() if t.is_trustworthy and t.relative_y is not None}
        if history:
            prev = history[-1].tips
            shifts = [tips[f].desk_x - prev[f].desk_x for f in tips.keys() & prev.keys()]
            moves = [self._travel(prev[f], tips[f])[0] for f in tips.keys() & prev.keys()]
            # Reject a group arriving together; keep a clearly stronger independent stroke.
            large = sorted(v for v in moves if v > 4.)
            returning = not any(t.key_id is not None for t in prev.values())
            entering = (len(large) >= 3 and large[-1] < 1.65 * large[-2]
                        and (returning or (self.single_note and now - since < .20)))
            sideways = (len(shifts) >= 3 and abs(median(shifts)) > 9.
                        and max(moves) < 2 * abs(median(shifts)))
            if entering or sideways:
                # Whole-hand lateral relocation, re-seed in the new position.
                self._forget(side)
                self.first_seen[side] = now
                self.history[side] = deque([_Pose(now, tips)], maxlen=32)
                return
        for finger in self.fingers:
            k = side, finger
            tip = tips.get(finger)
            if tip is None:
                self.pending.pop(k, None)
                self.held.pop(k, None)
                continue
            held = self.held.get(k)
            if held is not None:
                lift = (held.peak_y - tip.y) * tip.depth_scale_mm
                if lift < max(.75 * self._unit(finger), min(9., .35 * held.peak)) and tip.key_id == held.key:
                    held.peak_y = max(held.peak_y, tip.y)
                    continue
                del self.held[k]
                continue
            strike = self.pending.get(k)
            if strike is None:
                strike = self._begin(side, finger, tip, history, now)
                if strike is None:
                    continue
                self.pending[k] = strike
            if not strike.released:
                base = next((h for h in history if h.ts == strike.base_time), None)
                if base is not None:
                    others = [self._travel(base.tips[f], tips[f])[0]
                              for f in tips.keys() & base.tips.keys() if f != finger]
                    if len(others) >= 2:
                        strike.shared = max(strike.shared, median(others))
                        strike.lift = max(strike.lift, -min(others))
                        # A wrist descent carrying several fingers or a whole
                        # hand flattening is also a false chord in free play.
                        # Compare against the eventual peak so a finger which
                        # continues independently can still win.
                        dy, rel = self._travel(strike.base, tip)
                        palm_down = dy - rel >= max(3., .30 * dy)
                        needed = 3 if palm_down else max(3, self.cfg.palm_press_fingers)
                        if len(others) + 1 >= needed:
                            together = sorted(others, reverse=True)[needed - 2]
                            strike.placement = max(strike.placement, min(dy, together))
            if not self._update(strike, tip, now, contact):
                del self.pending[k]
        history.append(_Pose(now, tips))

    def _resolve(self, now):
        # A weak idle fluctuation cannot start the clock ahead of a real tap.
        for k, s in list(self.pending.items()):
            if s.qualified_at is None and (s.released or now - s.start > .19):
                del self.pending[k]
        qualified = [s for s in self.pending.values() if s.qualified_at is not None]
        if not qualified:
            return []
        start = min(s.qualified_at for s in qualified)
        if now - start < self.confirm_s - 1e-8:
            return []
        # Capture may advance by 100–150 ms per frame. Group by interpolated
        # attack times, not the later frame when motion became large enough.
        group = [s for s in qualified if s.onset - start <= .10 + 1e-8]
        best = max((s.strength for s in group if s.frames >= 2), default=0.)
        if now - start < .19 and any(s.frames < 2 and (
                not self.single_note or s.strength >= best * .55) for s in group):
            return []
        ready = []
        for s in group:
            k = s.side, s.finger
            del self.pending[k]
            if s.frames < 2 or s.last_down - s.start < self.cfg.min_press_duration:
                continue
            if not s.released:
                self.held[k] = s
            min_speed = self.cfg.min_down_velocity * (.55 if s.supported else 1.)
            if s.active < .48*s.peak or s.speed < min_speed or s.placement >= .65 * s.peak:
                continue
            if s.drift > max(5., .76*s.peak) or s.lift > 1.5*s.peak:
                continue
            if self.single_note and (s.shared > .60 * s.peak
                                     or (not (s.supported or s.heard) and s.strength < 5.5)):
                continue
            if s.onset - self.last_notes.get(s.key, -10.) < max(.14, self.cfg.refractory_seconds):
                continue
            ready.append(s)
        if not ready:
            return []
        ready.sort(key=lambda s: s.strength, reverse=True)
        winner = ready[0]
        if self.single_note:
            # Even a sub-threshold neighbor can make a marginal pair ambiguous.
            if not winner.supported and any(
                    s.key != winner.key and s.frames >= 2 and
                    s.strength >= .83 * winner.strength for s in self.pending.values()):
                return []
            if winner.start - self.last_group < .16:
                return []
            if len(ready) > 1 and ready[1].key != winner.key and ready[1].strength >= .83 * winner.strength:
                return []  # No clear winner in a single-note exercise.
            ready = [winner]
        events = []
        leaders = {}
        for s in ready:
            if any(e.key == s.key for e in events):
                continue
            if s.strength < .73 * leaders.setdefault(s.side, s.strength):
                continue
            self.last_group = max(self.last_group, s.start)
            self.mark_key_tapped(s.key, s.onset)
            events.append(TapEvent(s.key, s.onset, now, s.side, s.finger, s.peak,
                                   s.speed, min(1., .6 + s.strength / 30)))
        return sorted(events, key=lambda e: e.t_down)

    def process(self, frame, *, contact=None, onsets=()):
        now = frame.timestamp
        hands = [] if frame.interpolated else frame.hands
        sides = [h.side for h in hands]
        for side, history in list(self.history.items()):
            if sides.count(side) != 1 or (history and now - history[-1].ts > self.gap_s):
                self._forget(side)
        if not hands:
            self.onsets.clear()
            return []
        self.onsets.extend(onsets)
        for hand in hands:
            history = self.history.get(hand.side)
            if sides.count(hand.side) == 1 and (not history or now > history[-1].ts):
                self._observe(hand, now, contact)
        return self._resolve(now)
