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
    # 保留原来只悬停 4 帧的输入，防止预热再次吞掉首音（25 键及键外回弹）。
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
