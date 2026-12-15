"""Regression gestures for the paper keyboard, in calibrated millimeters."""
import pytest

from src.core.detector_types import Hand, HandFrame, Landmark, TIP_INDEX
from src.core.tap_detector import TapDetector


def run(poses, precision=True, fps=30):
    detector = TapDetector(calibrated=True, precision=precision)
    events = []
    for i, pose in enumerate(poses):
        hands = []
        if pose is not None:
            palm, depths, shift, outside = pose
            pts = [Landmark(.5, .5) for _ in range(21)]
            for j, idx in enumerate(TIP_INDEX.values()):
                depth = depths[j] if j < len(depths) else 0
                pts[idx] = Landmark(.2 + j * .09 + shift, .5 + (palm + depth) / 400,
                                    relative_y=depth / 400, key_id=None if outside or j>=3 else j*2)
            hands.append(Hand(pts, "right"))
        events.extend(detector.process(HandFrame(i/fps, hands)))
    return [e.key for e in events]


def pose(*depths, palm=0, shift=0, outside=False):
    return palm, depths, shift, outside


rest = [pose()] * 10
first = rest + [pose(0, 8)] * 4 + rest


@pytest.mark.parametrize("fps", [15, 30, 60])
def test_wrist_after_first_note_then_chord(fps):
    moves = first + [pose(palm=dy) for dy in (2, 6, 10, 10, 10, 10, 10, 10)]
    assert run(moves, fps=fps) == [2]
    assert sorted(run(moves + [pose(8, 9, 8, palm=10)] * 6, fps=fps)) == [0, 2, 2, 4]


def test_no_bounce_after_single_upward_tracking_spike():
    assert run(first + [pose(0, -12)] + rest) == [2]


def test_lift_does_not_play_neighbors_but_return_plays_index():
    assert run(rest + [pose(4, -9, 4)] * 6 + rest) == [2]


def test_sliding_off_paper_and_missing_hand_do_not_complete_pending_note():
    for end in [None, pose(outside=True), pose(shift=.05)]:
        assert run(first + [pose(0, 3.3)] * 2 + [end] * 8) == [2]


def test_same_finger_and_scale_still_play():
    poses = rest.copy()
    for depths in [(7,), (0, 7), (0, 0, 7), (0, 0, 7)]:
        poses += [pose(*depths)] * 4 + rest
    assert run(poses) == [0, 2, 4, 4]


def test_single_downward_glitch_and_recovery():
    assert run(first + [pose(0, 13)] + rest + [pose(0, 9)] * 3) == [2, 2]


def test_exposure_guard_only_disrupts_global_changes():
    import numpy as np
    from src.app.camera_play import ExposureGuard
    guard = ExposureGuard()
    frame = np.full((360, 640, 3), 120, np.uint8)
    assert not guard.changed(frame)
    frame[:, :180] = 30
    assert not guard.changed(frame)
    frame[:] = 225
    assert guard.changed(frame)
    assert not guard.changed(frame)
    frame[:] = 100
    assert guard.changed(frame)
