"""Live camera regression cases with known note onsets, release and occlusion."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.core.audio.midi import NoteTrack
from src.core.audio.synth import Synth
from src.core.session import PianoSession
from src.core.vision.aruco import Calibration
from src.core.vision.schema import Hand, HandFrame


def hand(index=0, middle=0, ring=0, *, shift=0, label="Right", palm=0):
    # One pixel per mm. Tips on C4 D4 E4 F4 G4, below the black keys.
    points = np.zeros((21, 3))
    points[0, :2] = [92 + shift, 70 + palm]
    for i, dy in enumerate((0, index, middle, ring, 0)):
        x = 45 + i * 23.5 + shift
        points[4*i+1:4*i+5, 0] = x
        points[4*i+1:4*i+5, 1] = [105 + palm, 133 + .25*dy, 155 + .65*dy, 180 + dy]
    return Hand(points / (640, 480, 1), label)


@pytest.fixture
def piano():
    config = json.loads(Path("config/dev.json").read_text())
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    session = PianoSession(config, synth, NoteTrack(), Calibration(np.eye(3)), live=True)

    def play(*hands, image=None, dt=1/30):
        synth.clock.tick(round(44100 * dt))
        events = session.process(HandFrame(session.capture_timestamp(), list(hands)), 640, 480,
                                 image=image)
        return [event.key_id for event, _ in events]

    return session, play


def test_palm_lift_and_slow_hover_cannot_trigger_even_with_high_ai(piano):
    session, play = piano
    session.contact_model = SimpleNamespace(touch_probabilities=lambda crops: [1.] * len(crops))
    image = np.full((480, 640, 3), 200, np.uint8)
    for h in [hand(), hand(palm=-14), hand(), *(hand(i) for i in range(14)), hand(13)]:
        assert not play(h, image=image)
    assert not session.held_keys


def test_follower_suppressed_but_adjacent_chord_sustains_and_releases(piano):
    session, play = piano
    assert not play(hand())
    assert play(hand(7, 15)) == [4]
    assert not play(hand(8, 15))
    assert session.held_keys == {4}
    assert not play(hand())
    assert not play(hand())
    assert sorted(play(hand(10, 13))) == [2, 4]
    assert not play(hand(10))
    assert session.held_keys == {2}
    assert not play(hand())
    assert not session.held_keys


def test_duplicate_handedness_and_reordered_detections_keep_both_hands(piano):
    session, play = piano
    assert not play(hand(label="Left"), hand(shift=141))
    assert sorted(play(hand(12, shift=141), hand(12))) == [2, 12]
    assert not play(hand(12), hand(shift=141, label="Left"))
    assert session.held_keys == {2}
    assert not play(hand(label="Left"), hand(shift=141))
    assert not session.held_keys


def merged():
    h = hand(14, 13)
    h.landmarks[12, 0] = h.landmarks[8, 0] + 2 / 640
    return h


def test_overlap_freezes_only_ambiguous_fingers_and_rearms_after_separation(piano):
    session, play = piano
    assert not play(hand())
    h = merged()
    h.landmarks[16, 1] += 12 / 480
    assert play(h) == [5]
    assert not play(hand(14, 13))
    assert not session.held_keys
    assert not play(hand())
    assert play(hand(0, 14)) == [4]


def test_short_occlusion_sustains_but_long_occlusion_releases(piano):
    session, play = piano
    play(hand())
    assert play(hand(12)) == [2]
    for _ in range(5):
        assert not play(merged(), dt=1/60)
        assert session.held_keys == {2}
    assert not play(hand(12))
    assert session.held_keys == {2}
    for _ in range(7):
        assert not play(merged())
    assert not session.held_keys
    assert not play(hand(12))


def test_key_boundary_and_same_key_duplicate(piano):
    session, play = piano
    a, b = hand(), hand(12)
    a.landmarks[8, 0], b.landmarks[8, 0] = 79 / 640, 81 / 640
    play(a)
    assert play(b) == [2]
    play(hand())
    play(hand())
    first, second = hand(), hand(11, 14)
    for h in (first, second):
        h.landmarks[8, 0], h.landmarks[12, 0] = 60 / 640, 76 / 640
    play(first)
    assert play(second) == [2]
    assert session.held_keys == {2}


def test_rejected_light_motion_does_not_consume_subsequent_firm_tap(piano):
    session, play = piano
    session.contact_model = SimpleNamespace(touch_probabilities=lambda crops: [0.] * len(crops))
    image = np.full((480, 640, 3), 200, np.uint8)
    assert not play(hand(), image=image)
    assert not play(hand(6), image=image)
    assert play(hand(12), image=image) == [2]
    assert np.max(np.abs(session.synth.render_block(1024))) > .001


def test_optical_flow_vetoes_stationary_pixels_but_accepts_moving_tip(piano):
    session, play = piano
    rng = np.random.default_rng(21)
    texture = rng.integers(25, 145, (55, 20, 3), dtype=np.uint8)

    def image(y):
        pixels = np.full((480, 640, 3), 190, np.uint8)
        pixels[y:y+55, 59:79] = texture
        return pixels

    assert not play(hand(), image=image(135))
    assert not play(hand(12), image=image(135))
    assert not play(hand(), image=image(135))
    assert play(hand(10), image=image(145)) == [2]
    assert session.held_keys == {2}


@pytest.mark.parametrize("fps", [30, 60])
def test_fast_repeated_notes_with_real_lifts(piano, fps):
    session, play = piano
    events = []
    for _ in range(4):
        for y in (0, 0, 12, 12):
            for _ in range(fps // 30):
                events.extend(play(hand(y), dt=1/fps))
    assert events == [2] * 4
    assert not play(hand())
    assert not session.held_keys


def test_reaching_forward_does_not_strike_and_next_intentional_press_works(piano):
    session, play = piano
    play(hand())
    assert not play(hand(30, 35, 28, palm=16))
    assert not session.held_keys
    assert not play(hand())
    assert play(hand(12)) == [2]


def test_reappearing_hand_cannot_stitch_a_strike_across_a_gap(piano):
    session, play = piano
    play(hand())
    play()
    assert not play(hand(12))
    assert not session.held_keys
    assert not play(hand())
    assert play(hand(12)) == [2]


def test_louder_faster_attack_without_waiting_for_release(piano):
    session, play = piano
    play(hand())
    assert play(hand(7)) == [2]
    soft = session.synth.pending[-1][1]
    play(hand())
    play(hand())
    assert play(hand(16)) == [2]
    loud = session.synth.pending[-1][1]
    assert 0 < soft < loud <= 1


def test_wrist_roll_is_not_a_chord_even_if_palm_center_is_stationary(piano):
    session, play = piano
    play(hand())
    rolling = hand(15, 16, 18)
    rolling.landmarks[[0, 5, 9, 13, 17], 0] += np.array([-24, -12, 12, 12, 12]) / 640
    assert not play(rolling)
    assert not session.held_keys
