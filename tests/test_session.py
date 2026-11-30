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


@pytest.mark.parametrize("key_id", [0, 1, 12, 24])
def test_calibrated_press_routes_pitch_and_scoring(key_id):
    config = json.loads(Path("config/dev.json").read_text())
    layout = KeyboardLayout(config["keyboard_paper"])
    key = next(k for k in layout.black_keys + layout.white_keys if k.key_id == key_id)
    x = (key.left + key.right) / 2
    y = layout.top + 8 if key.black else layout.bottom - 25
    # The synthetic calibration maps one image pixel to one millimeter.
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    track = NoteTrack([Note(0.11, key_id, 0.2)])
    session = PianoSession(config, synth, track, Calibration(np.eye(3)))
    results = []
    for i, dy in enumerate([0, 0, 0, 0, 8, 12, 12, 12, 0, 0]):
        points = np.tile([x / 420, y / 297, 0.0], (21, 1))
        points[8, 1] = (y + dy) / 297
        frame = HandFrame(session.capture_timestamp(), [Hand(points)])
        results.extend(session.process(frame, 420, 297))
        synth.clock.tick(1470)
    assert len(results) == 1
    event, judgement = results[0]
    assert event.key_id == key_id
    assert judgement.grade == "PERFECT"
