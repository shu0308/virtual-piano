"""Hand tracking helpers: smoothing, dropout holding, and mirroring."""

import numpy as np
import pytest

from src.core.types import Hand, Landmark
from src.core.vision.hands import MODEL_PATH, DropoutFilter, HandTracker, Smoother, mirror_hands


def _hand(x=0.5, y=0.5, z=0.0, handedness="Right", count=1) -> Hand:
    """Build a hand with ``count`` identical landmarks."""
    return Hand([Landmark(x, y, z) for _ in range(count)], handedness, 1.0)


def test_smoother_reduces_jitter():
    smoother = Smoother(alpha=0.5)
    raw: list[float] = []
    smoothed: list[float] = []
    for i in range(40):
        x = 0.5 + (0.1 if i % 2 == 0 else -0.1)
        raw.append(x)
        smoothed.append(smoother.apply([_hand(x=x)])[0].landmarks[0].x)
    assert smoothed[0] == pytest.approx(raw[0])  # first sample passes through
    assert np.var(smoothed) < np.var(raw)


def test_smoother_reset_restores_passthrough():
    smoother = Smoother(alpha=0.5)
    for _ in range(5):
        smoother.apply([_hand(x=0.5)])
    smoother.reset()
    out = smoother.apply([_hand(x=0.7)])
    assert out[0].landmarks[0].x == pytest.approx(0.7)


def test_smoother_tolerates_hand_count_changes():
    smoother = Smoother(alpha=0.5)
    out = smoother.apply([_hand(x=0.2), _hand(x=0.8)])
    assert len(out) == 2
    for _ in range(3):
        smoother.apply([_hand(x=0.3), _hand(x=0.7)])
    assert len(smoother.apply([_hand(x=0.4)])) == 1
    two_again = smoother.apply([_hand(x=0.4), _hand(x=0.9)])
    assert len(two_again) == 2
    assert two_again[1].landmarks[0].x == pytest.approx(0.9)  # new index starts raw


def test_dropout_filter_holds_and_reports_stale():
    tracker = DropoutFilter(max_gap_s=0.5)
    hand = _hand()
    use, stale = tracker.feed([hand], 0.0)
    assert use == [hand] and stale is False
    use, stale = tracker.feed([], 0.3)
    assert use == [hand] and stale is False
    use, stale = tracker.feed([], 0.6)
    assert use == [hand] and stale is True
    fresh = _hand(x=0.9)
    use, stale = tracker.feed([fresh], 1.0)
    assert use == [fresh] and stale is False


def test_dropout_filter_without_history_returns_empty():
    tracker = DropoutFilter()
    use, stale = tracker.feed([], 0.0)
    assert use == [] and stale is False


def test_mirror_swaps_handedness():
    hands = [_hand(handedness="Left"), _hand(handedness="Right", x=0.7)]
    mirrored = mirror_hands(hands)
    assert [hand.handedness for hand in mirrored] == ["Right", "Left"]
    assert [hand.landmarks[0].x for hand in mirrored] == [0.5, 0.7]


def test_tracker_returns_no_hands_on_blank_image():
    if not MODEL_PATH.exists():
        pytest.skip("hand_landmarker.task model is not present")
    tracker = HandTracker()
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    try:
        assert tracker.detect(blank, 0) == []
    finally:
        tracker.close()
