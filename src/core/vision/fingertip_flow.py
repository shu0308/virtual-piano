"""Check landmark motion against local image motion without waiting for future frames."""
from collections import deque

import cv2
import numpy as np

from src.core.detector_types import TIP_INDEX


class FingertipFlow:
    """Sparse Lucas-Kanade tracking. Missing texture means unknown, not stationary."""

    def __init__(self):
        self._gray = None
        self._points = {}
        self._time = None
        self._recent = {}

    def update(self, image, observations, ts):
        if image is None or not observations:
            self._gray = None
            self._recent.clear()
            return {}
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        points = {}
        for side, hand, _, moves in observations:
            for name, move in moves.items():
                if not move.visible:
                    continue
                i = TIP_INDEX[name]
                tip, joint = hand.landmarks[[i, i-1], :2] * (width, height)
                # Sample inside the finger as well as at its silhouette.
                points[side, name] = (tip, .5 * (tip + joint), joint)

        previous, old, last = self._gray, self._points, self._time
        self._gray, self._points, self._time = gray, points, ts
        if previous is None or previous.shape != gray.shape or ts - last > .105:
            self._recent.clear()
            return {}
        common = list(points.keys() & old.keys())
        self._recent = {k: v for k, v in self._recent.items() if k in common}
        if not common:
            return {}

        start = np.array([old[k] for k in common], dtype=np.float32).reshape(-1, 2)
        end, status, err = cv2.calcOpticalFlowPyrLK(
            previous, gray, start, None, winSize=(13, 13), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, .03),
        )
        delta = end - start
        valid = ((status[:, 0] == 1) & (err[:, 0] < 24)
                 & (np.abs(delta).max(axis=1) < height * .12))
        evidence = {}
        for k, offsets, mask in zip(common, delta.reshape(-1, 3, 2), valid.reshape(-1, 3)):
            if mask.sum() < 2:
                self._recent.pop(k, None)
                continue
            dx, dy = np.median(offsets[mask], axis=0) / height
            history = self._recent.setdefault(k, deque(maxlen=8))
            history.append((ts, float(dx), float(dy)))
            while ts - history[0][0] > .075:
                history.popleft()
            # A short trailing window tolerates a one-frame lag in MediaPipe.
            x = y = peak = 0.
            for _, dx, dy in reversed(history):
                x += dx
                y += dy
                peak = max(peak, y - .35 * abs(x))
            evidence[k] = peak
        return evidence
