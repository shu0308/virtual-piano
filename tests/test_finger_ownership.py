"""Calibrated C4/D4/E4 gestures. No camera, microphone or audio device needed."""
import pytest

from src.core.detector_types import Hand, HandFrame, Landmark, TIP_INDEX
from src.core.tap_detector import TapDetector


def hand(relative=(0, 0, 0), palm=0, side="right"):
    points = [Landmark(.5, .5) for _ in range(21)]
    for i, (finger, depth) in enumerate(zip(("thumb", "index", "middle"), relative)):
        points[TIP_INDEX[finger]] = Landmark(
            .3 + .1 * i, .5 + (palm + depth) / 400,
            key_id=2 * i, relative_y=depth / 400, depth_scale_mm=400,
        )
    return Hand(points, side)


@pytest.fixture
def play():
    detector = TapDetector(calibrated=True)
    tick = 0

    def advance(relative=(0, 0, 0), palm=0, count=1, *, side="right"):
        nonlocal tick
        events = []
        for _ in range(count):
            frame = HandFrame(tick / 30, [hand(relative, palm, side)])
            events.extend((e.finger, e.key) for e in detector.process(frame))
            tick += 1
        return events

    assert not advance(count=12)
    return advance, detector


@pytest.mark.parametrize("depths,palm", [((.3, -8, .2), 3.5), ((2.8, -8, 3.2), 0)])
def test_lift_alone_cannot_play_thumb_or_middle(play, depths, palm):
    advance, detector = play
    assert not advance(depths, palm)
    assert not detector.can_assist("right", "thumb", 0)
    assert not detector.can_assist("right", "middle", 4)
    assert not advance(depths, palm, count=5)
    # The index comes back down to D. Releasing it must not emit another note.
    assert advance(count=5) == [("index", 2)]
    assert not advance((0, -8, 0), count=5)


def test_repeated_lifts_and_releases_do_not_rearm_the_neighbors(play):
    advance, _ = play
    for _ in range(3):
        assert not advance((.3, -8, .2), palm=3.5, count=5)
        assert advance(count=6) == [("index", 2)]


def test_release_while_another_finger_really_strikes(play):
    advance, _ = play
    for _ in range(2):
        assert advance((5, 0, 0), count=5) == [("thumb", 0)]
        assert advance((0, 5, 0), count=5) == [("index", 2)]
        assert advance((0, 0, 5), count=5) == [("middle", 4)]


def test_index_owns_its_stroke_even_when_thumb_is_checked_first(play):
    advance, detector = play
    depths = (2.1, 6.5, 2.1)
    assert not advance(depths, palm=1.1)
    assert detector.can_assist("right", "index", 2)
    assert not detector.can_assist("right", "index", 4)
    assert not detector.can_assist("left", "index", 2)
    assert not detector.can_assist("right", "thumb", 0)
    assert advance(depths, palm=1.1, count=5) == [("index", 2)]
    assert not advance(count=4)
    assert not detector.can_assist("right", "index", 2)


def test_free_play_keeps_chord_and_subsequent_scale(play):
    advance, _ = play
    assert sorted(advance((4, 5, 4), count=5)) == [
        ("index", 2), ("middle", 4), ("thumb", 0)]
    assert not advance(count=4)
    for depths, expected in [((5, 0, 0), ("thumb", 0)),
                             ((0, 5, 0), ("index", 2)),
                             ((0, 0, 5), ("middle", 4))]:
        assert advance(depths, count=4) == [expected]
        assert not advance(count=3)


def test_stationary_or_releasing_thumb_cannot_take_mic_onset(play):
    advance, detector = play
    assert not advance((2, 0, 0))
    assert detector.can_assist("right", "thumb", 0)
    assert not advance((2, 0, 0))
    assert not detector.can_assist("right", "thumb", 0)
    assert not advance((1.8, 0, 0))
    assert not detector.can_assist("right", "thumb", 0)
