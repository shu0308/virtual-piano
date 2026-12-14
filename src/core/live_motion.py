"""Short, per-finger motion histories for low-latency paper piano input."""
from collections import deque
from dataclasses import dataclass, replace
from itertools import combinations, permutations
from math import hypot

import numpy as np

from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import TIP_INDEX
from src.core.vision.fingertip_flow import FingertipFlow

PALM = [0, 5, 9, 13, 17]
TRACK_TTL = .18
STROKE_WINDOW = .105
FIRM_STROKE = .016


@dataclass(frozen=True, slots=True)
class _Sample:
    time: float
    x_mm: float
    y: float
    relative: float
    joint: float
    key: int | None


@dataclass(slots=True)
class Motion:
    key: int | None
    visible: bool = True
    stroke: float = 0.
    articulation: float = 0.
    can_start: bool = False


class LiveMotion:
    """Track two palms independently of MediaPipe's unstable handedness labels."""

    def __init__(self, layout):
        self.layout = layout
        self.key_width = layout.white_keys[0].right - layout.white_keys[0].left
        self._flow = FingertipFlow()
        self._palms = {}
        self._history = {}
        self._last_time = None
        self.tracked_hands = []

    def _match(self, hands, ts, aspect):
        # palm positions and distances in units of image height
        positions = [h.landmarks[PALM, :2] * (aspect, 1) for h in hands]

        def distance(a, b):
            # The wrist and knuckles can move in opposite directions. Their
            # mean position can be stationary even during a rapid wrist roll.
            return float(np.median(np.linalg.norm(a - b, axis=1)))

        self._palms = {side: track for side, track in self._palms.items()
                       if ts - track[0] <= TRACK_TTL}

        def cost(sides):
            total = 0.
            for side, hand, position in zip(sides, hands, positions):
                if side in self._palms:
                    total += min(.32, distance(position, self._palms[side][1]))
                else:
                    total += .22
                if side != hand.handedness.lower():
                    total += .04
            return total

        sides = min(permutations(("left", "right"), len(hands)), key=cost)
        moving = set()
        for side, position in zip(sides, positions):
            if side in self._palms:
                last, old = self._palms[side]
                # Sweeping across the keyboard or reaching for the camera
                # distorts all relative depths during the same frame.
                if distance(position, old) > max(.018, .70 * (ts - last)):
                    moving.add(side)
            self._palms[side] = ts, position
        return sides, moving

    def observe(self, hands, desks, ts, aspect, image=None):
        """Return assigned hands and motion evidence. Never infer a strike across a gap."""
        if self._last_time is not None and ts <= self._last_time:
            return []
        self._last_time = ts
        sides, moving = self._match(hands, ts, aspect)
        self.tracked_hands = [replace(hand, handedness=side.title())
                              for side, hand in zip(sides, hands)]
        observations = []
        tips = {}
        hidden = set()
        for side, hand, desk in zip(sides, hands, desks):
            lm = hand.landmarks
            palm_y = float(np.median(lm[PALM, 1]))
            span = hypot((lm[5, 0] - lm[17, 0]) * aspect, lm[5, 1] - lm[17, 1])
            observations.append((side, hand, desk, palm_y))
            for name, index in TIP_INDEX.items():
                finger = side, name
                if (not np.all(hand.visibility[index - 1:index + 1] >= DETECTOR_CONFIG.min_visibility)
                        or not np.isfinite(desk[index]).all()):
                    hidden.add(finger)
                    continue
                tips[finger] = lm[index, 0] * aspect, lm[index, 1], span

        # When two tips collapse onto one image location, neither inferred
        # trajectory is reliable. Keep existing voices, never extrapolate a hit.
        for a, b in combinations(tips, 2):
            x, y, span = tips[a]
            u, v, other_span = tips[b]
            if hypot(x - u, y - v) < .17 * min(span, other_span):
                hidden.update((a, b))

        for finger in list(self._history):
            if finger in hidden or finger not in tips or finger[0] in moving:
                del self._history[finger]
        result = []
        for side, hand, desk, palm_y in observations:
            moves = {}
            for name, index in TIP_INDEX.items():
                finger = side, name
                if finger in hidden:
                    moves[name] = Motion(None, visible=False)
                    continue
                x, y = desk[index]
                tip_y = float(hand.landmarks[index, 1])
                sample = _Sample(ts, x, tip_y, tip_y - palm_y,
                                 float(hand.landmarks[index - 2, 1]), self.layout.key_at((x, y)))
                moves[name] = self._motion(finger, sample, y)
            result.append((side, hand, palm_y, moves))
        flow = self._flow.update(image, result, ts)
        for side, _, _, moves in result:
            for name, move in moves.items():
                displacement = flow.get((side, name))
                if displacement is not None and displacement < .0035:
                    move.can_start = False
                    move.stroke = 0.
            self._suppress_followers(moves)
        return result

    def _motion(self, finger, current, desk_y):
        history = self._history.setdefault(finger, deque(maxlen=12))
        while history and current.time - history[0].time > STROKE_WINDOW:
            history.popleft()
        if history and abs(current.x_mm - history[-1].x_mm) > .55 * self.key_width:
            history.clear()
        move = Motion(current.key)
        if history and current.key is not None:
            prev = history[-1]
            # Allow a small amount of horizontal jitter at a key boundary.
            if (prev.key is not None and prev.key != current.key
                    and abs(current.x_mm - prev.x_mm) < .20 * self.key_width):
                x = .65 * prev.x_mm + .35 * current.x_mm
                move.key = self.layout.key_at((x, desk_y))

            # Both image and palm-relative descent are necessary. A rising palm
            # with a stationary tip, or a rigid translation, has near-zero stroke.
            origin = max(history, key=lambda p: min(current.y - p.y, current.relative - p.relative))
            descent = current.y - origin.y
            relative = current.relative - origin.relative
            move.stroke = max(0., min(descent, relative))
            move.articulation = descent - (current.joint - origin.joint)
            move.can_start = (
                move.stroke >= .009
                and current.y - prev.y >= .0015
                and abs(current.x_mm - origin.x_mm) <= .80 * self.key_width
                and relative >= .35 * descent
            )
        history.append(current)
        return move

    @staticmethod
    def _suppress_followers(moves):
        # Compare only anatomical neighbours on the same hand. Independently
        # flexed fingers and comparable strokes remain eligible as a chord.
        adjacent = list(moves.values())
        for a, b in zip(adjacent, adjacent[1:]):
            weak, strong = sorted((a, b), key=lambda m: m.stroke)
            if (strong.key is not None and strong.stroke >= FIRM_STROKE
                    and weak.stroke < .62 * strong.stroke
                    and (weak.stroke < FIRM_STROKE or weak.articulation < .45 * weak.stroke)):
                weak.can_start = False
