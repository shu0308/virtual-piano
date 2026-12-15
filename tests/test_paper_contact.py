"""Run the shipped numeric models through a calibrated synthetic press."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_taps import Recorder
from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.aruco import Calibration
from src.core.vision.paper_contact import ContactAssist
from src.core.vision.schema import Hand, HandFrame, FINGER_TIPS
from src.core.vision.smooth import VisionSmoother


def stroke(assist, finger, depth, intensity=40, *, palm=False, image=True, fps=None):
    config = json.loads(Path("config/dev.json").read_text(encoding="utf8"))
    smoother = VisionSmoother.from_config(config["vision"]) if fps else None
    sink = Recorder()
    session = PianoSession(config, sink, NoteTrack(), Calibration(np.eye(3)), contact_model=assist, precision=True)
    # Synthetic contrast patch tests pixel alignment and classifier wiring only.
    # Preserve the five-frame stroke and observe the remaining confirmation window.
    for i, dy in enumerate([0, 0] + [depth] * 5 + [0] * (2 + (fps or 30) // 10)):
        sink.ts = i / (fps or 30)
        points = np.tile([45.5/420, (180 + (dy if palm else 0))/297, 0.], (21, 1))
        points[list(FINGER_TIPS.values()), 0] = 0.0  # only the tested fingertip is on a key
        points[FINGER_TIPS[finger], 0] = 45.5 / 420
        points[FINGER_TIPS[finger], 1] = (180 + dy) / 297
        bgr = np.zeros((297, 420, 3), np.uint8)
        y = int(180 + dy)
        bgr[y-10:y+10, 35:55] = intensity
        hands = [Hand(points)]
        frame = smoother.process(hands, sink.ts) if smoother else HandFrame(sink.ts, hands)
        session.process(frame, 420, 297, image=bgr if image else None)
    return [key for key, _ in sink.notes]


@pytest.mark.parametrize("finger,depth", [
    ("thumb", 2.2), ("index", 2.7), ("middle", 2.7), ("ring", 2.2), ("pinky", 2.1)])
def test_light_stroke_needs_visual_contact(finger, depth):
    assist = ContactAssist()
    assert stroke(assist, finger, depth) == [0]
    assert assist.count == 1
    expected = .850027 if finger == "thumb" else .802729
    assert assist.last_score == pytest.approx(expected, abs=2e-5)
    assert stroke(assist, finger, depth, 180) == []
    assert assist.count == 2
    assert stroke(assist, finger, depth, image=False) == []
    assert stroke(assist, finger, depth, 0) == []
    assert stroke(assist, finger, 0) == []
    assert stroke(assist, finger, depth, palm=True) == []
    assert stroke(assist, finger, 9) == [0]
    assert assist.count == 2


def test_missing_disabled_and_broken_weights_keep_rules(tmp_path):
    for assist in (ContactAssist(False), ContactAssist(directory=tmp_path)):
        assert not assist.nets
        assert not stroke(assist, "index", 2.7)
        assert stroke(assist, "index", 8) == [0]
    assist = ContactAssist()
    assist.nets["thumb"] = SimpleNamespace(score=lambda crop: 1 / 0)
    assert stroke(assist, "thumb", 2.2) == []
    assert set(assist.nets) == {"other"}
    assert stroke(assist, "thumb", 8) == [0]
    assert stroke(assist, "index", 2.7) == [0]


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("finger, depth", [("thumb", 2.3), ("index", 2.8)])
def test_light_press_after_camera_smoothing(fps, finger, depth):
    assist = ContactAssist()
    assert stroke(assist, finger, depth, fps=fps) == [0]
    assert assist.count == 1
    assert stroke(assist, finger, depth, 180, fps=fps) == []
    assert assist.count == 2
