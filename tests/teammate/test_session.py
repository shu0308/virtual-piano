"""Exercise the calibrated A/B/C boundary without hardware."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.app.keyboard import KeyboardLayout
from src.core.audio.midi import NoteTrack
from src.core.audio.synth import Synth
from src.core.session import PianoSession
from src.core.types import Note
from src.core.vision.aruco import Calibration
from src.core.vision.schema import Hand, HandFrame


@pytest.mark.parametrize("key_id, release_outside", [(key, False) for key in range(25)] + [(0, True)])
def test_calibrated_press_routes_pitch_and_scoring(key_id, release_outside):
    config = json.loads(Path("config/dev.json").read_text())
    layout = KeyboardLayout(config["keyboard_paper"])
    key = next(k for k in layout.black_keys + layout.white_keys if k.key_id == key_id)
    x = (key.left + key.right) / 2
    y = layout.top - 3 if release_outside else layout.top + 8 if key.black else layout.bottom - 25
    # The synthetic calibration maps one image pixel to one millimeter.
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    track = NoteTrack([Note(0.11, key_id, 0.2)])
    session = PianoSession(config, synth, track, Calibration(np.eye(3)))
    assert not np.any(synth.render_block(256))
    results = []
    for dy in [0, 0, 0, 0, 8, 12, 12, 12, 0, 0]:
        points = np.tile([x / 420, y / 297, 0.0], (21, 1))
        points[8, 1] = (y + dy) / 297
        frame = HandFrame(session.capture_timestamp(), [Hand(points)])
        results.extend(session.process(frame, 420, 297))
        synth.clock.tick(1470)
    assert len(results) == 1
    event, judgement = results[0]
    assert event.key_id == key_id
    assert judgement.grade == "PERFECT"
    output = synth.render_block(2048)
    assert np.isfinite(output).all()
    assert np.max(np.abs(output)) > 0.001


def test_printed_markers_calibrate_and_agree_with_all_key_regions():
    import cv2

    from scripts.vision_demo import calibrate_paper, load_layout

    paper = json.loads(Path("config/dev.json").read_text())["keyboard_paper"]
    width, height = paper["page_mm"]
    scale = 4
    frame = np.full((height * scale, width * scale), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, paper["marker_dictionary"]))
    size = paper["marker_size_mm"] * scale
    for marker_id, (x, y) in paper["marker_centers_mm"].items():
        left, top = x * scale - size // 2, y * scale - size // 2
        frame[top:top + size, left:left + size] = cv2.aruco.generateImageMarker(
            dictionary, int(marker_id), size
        )
    physical_layout = KeyboardLayout(paper)
    calibration = calibrate_paper(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), paper, load_layout(paper))
    for key in physical_layout.black_keys + physical_layout.white_keys:
        x = (key.left + key.right) / 2
        y = key.bottom - 8
        assert calibration.key_at((x * scale, y * scale)) == key.key_id


def test_small_repeated_camera_presses_with_partial_lift():
    config = json.loads(Path("config/dev.json").read_text())
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    session = PianoSession(config, synth, NoteTrack(), Calibration(np.eye(3)))
    results = []
    # A compact keyboard in the frame: the tip moves six pixels at 480p.
    for movement in (0, 0, 0, 12, 12, 12, 6, 6, 6, 6, 6, 12, 12, 12, 6):
        points = np.tile([45 / 640, 174 / 480, 0.0], (21, 1))
        points[8, 1] += movement / 480
        results.extend(session.process(
            HandFrame(session.capture_timestamp(), [Hand(points)]), 640, 480,
        ))
        synth.clock.tick(1470)
    assert [event.key_id for event, _ in results] == [0, 0]
    assert np.max(np.abs(synth.render_block(2048))) > 0.001

def test_paper_chord_keeps_uneven_adjacent_taps_and_both_hands():
    config = json.loads(Path("config/dev.json").read_text())
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    session = PianoSession(config, synth, NoteTrack(), Calibration(np.eye(3)))
    results = []
    for down in (False, False, True, True, True, False):
        left = np.tile([45 / 640, 174 / 480, 0.0], (21, 1))
        right = np.tile([68 / 640, 174 / 480, 0.0], (21, 1))
        right[12, 0] = 92 / 640
        if down:
            left[8, 1] += 12 / 480
            right[8, 1] += 6 / 480
            right[12, 1] += 14 / 480
        frame = HandFrame(session.capture_timestamp(), [
            Hand(left, "Left"), Hand(right, "Right"),
        ])
        results.extend(session.process(frame, 640, 480))
        synth.clock.tick(1470)
    assert sorted(event.key_id for event, _ in results) == [0, 2, 4]


def test_live_paper_chord_sounds_on_press_and_releases_independently():
    config = json.loads(Path("config/dev.json").read_text())
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    session = PianoSession(config, synth, NoteTrack(), Calibration(np.eye(3)), live=True)

    def feed(left_down, right_down):
        hands = []
        for side, x, down in (("Left", 45, left_down), ("Right", 210, right_down)):
            points = np.tile([x / 640, 174 / 480, 0.0], (21, 1))
            if down:
                points[8, 1] += 12 / 480
            hands.append(Hand(points, side))
        synth.clock.tick(1470)
        return session.process(HandFrame(session.capture_timestamp(), hands), 640, 480)

    assert not feed(False, False)
    assert sorted(event.key_id for event, _ in feed(True, True)) == [0, 12]
    assert session.held_keys == {0, 12}
    # Keep both fingers down beyond the three-second one-shot sample.
    for _ in range(135):
        assert not feed(True, True)
        synth.render_block(1470)
    both = synth.render_block(1024).copy()
    assert np.max(np.abs(both)) > .01
    assert sum(voice.loop for voice in synth._voices) == 2
    assert not feed(False, True)
    synth.render_block(4096)
    assert session.held_keys == {12}
    assert [voice.finger for voice in synth._voices] == [("right", "index")]
    assert np.max(np.abs(synth.render_block(1024))) > .01
    assert not feed(False, False)
    synth.render_block(4096)
    assert not session.held_keys
    assert not np.any(synth.render_block(1024))


def test_live_paper_hover_and_hand_translation_do_not_trigger_a_tap():
    config = json.loads(Path("config/dev.json").read_text())
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    session = PianoSession(config, synth, NoteTrack(), Calibration(np.eye(3)), live=True)

    def feed(x, y, finger_down=0):
        points = np.tile([x / 640, y / 480, 0.0], (21, 1))
        points[8, 1] += finger_down / 480
        synth.clock.tick(1470)
        return session.process(HandFrame(session.capture_timestamp(), [Hand(points)]), 640, 480)

    for x, y in [(45, 174), (45, 175), (68, 174), (45, 186), (45, 186)]:
        assert not feed(x, y)
        assert not session.held_keys
    assert not np.any(synth.render_block(256))
    assert [event.key_id for event, _ in feed(45, 186, 12)] == [0]
    assert not feed(45, 186, 12)


def test_paper_contact_cnn_handles_hover_chords_and_release():
    from src.core.vision.paper_contact import PaperContactClassifier

    class Model:
        input_shape = (None, 40, 40, 3)
        output_shape = (None, 1)

        def __call__(self, batch, *, training):
            assert not training
            return batch[:, 20, 20, :1]

    config = json.loads(Path("config/dev.json").read_text())
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    session = PianoSession(config, synth, NoteTrack(), Calibration(np.eye(3)), live=True,
                           contact_model=PaperContactClassifier(Model()))

    def feed(left, right):
        image = np.full((480, 640, 3), 255, dtype=np.uint8)
        hands = []
        for side, x, touched in (("Left", 45, left), ("Right", 210, right)):
            if touched is None:
                continue
            points = np.tile([x / 640, 174 / 480, 0.0], (21, 1))
            points[8, 1] += 6 / 480 if touched else 0
            if touched:
                image[176:184, x - 4:x + 4, 0] = 0
            hands.append(Hand(points, side))
        synth.clock.tick(1470)
        return session.process(HandFrame(session.capture_timestamp(), hands), 640, 480, image=image)

    assert not feed(False, False)
    assert not feed(False, False)
    assert [event.key_id for event, _ in feed(True, True)] == [0, 12]
    assert session.held_keys == {0, 12}
    assert not feed(True, True)
    assert not feed(False, True)
    assert session.held_keys == {12}
    for _ in range(8):
        assert not feed(False, None)
    assert not session.held_keys


def test_shadow_veto_and_firm_tap_with_conflicting_ai_score():
    from types import SimpleNamespace

    config = json.loads(Path("config/dev.json").read_text())
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    ai_score = .95
    classifier = SimpleNamespace(touch_probabilities=lambda crops: [ai_score] * len(crops))
    session = PianoSession(config, synth, NoteTrack(), Calibration(np.eye(3)), live=True,
                           contact_model=classifier)
    def feed(image, down=0):
        points = np.tile([45 / 640, 174 / 480, 0.0], (21, 1))
        points[7, 1] -= 8 / 480
        points[8, 1] += down / 480
        synth.clock.tick(1470)
        return session.process(HandFrame(session.capture_timestamp(), [Hand(points)]), 640, 480,
                               image=image)

    clear = np.full((480, 640, 3), 220, dtype=np.uint8)
    shadow = clear.copy()
    shadow[195:208, 41:49] = 140
    printed = clear.copy()
    printed[195:208, 41:49] = 12
    assert not feed(clear)
    assert not feed(clear)  # A stationary fingertip cannot trigger even with high AI confidence.
    assert not feed(shadow, 12)  # A bright gap overrides a downstroke and high AI confidence.
    assert not session.held_keys
    assert not feed(clear)
    ai_score = .05
    assert [event.key_id for event, _ in feed(printed, 12)] == [0]
    assert not feed(printed, 12)
    assert session.held_keys == {0}
    assert not feed(shadow, 12)
    assert not session.held_keys
