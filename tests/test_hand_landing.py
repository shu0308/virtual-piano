"""Calibrated paper-key entry regressions. No camera, audio device or model needed."""
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.bench_taps import Recorder
from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.aruco import Calibration
from src.core.vision.schema import Hand, HandFrame
from src.core.vision.smooth import VisionSmoother


def hand(dy, strokes=(0., 0., 0.), side="Right", *, outside=False):
    # Thumb, index and middle over C, D, E. Remaining fingertips outside the keys.
    marks = np.tile([0., (180 + dy) / 297, 0.], (21, 1))
    for i, stroke in enumerate(strokes):
        tip = 4 * (i + 1)
        if not outside:
            marks[tip, 0] = (45.5 + i * 23.5) / 420
        marks[tip, 1] += stroke / 297
    return Hand(marks, side)


class Replay:
    def __init__(self, fps=30, smooth=False):
        cfg = json.loads(Path("config/dev.json").read_text(encoding="utf8"))
        self.sink = Recorder()
        self.session = PianoSession(cfg, self.sink, NoteTrack(), Calibration(np.eye(3)))
        self.smoother = VisionSmoother.from_config(cfg["vision"]) if smooth else None
        self.fps = fps

    def play(self, *hands):
        ts = self.sink.ts
        frame = self.smoother.process(list(hands), ts) if self.smoother else HandFrame(ts, list(hands))
        self.session.process(frame, 420, 297)
        self.sink.ts += 1 / self.fps

    @property
    def keys(self):
        return [key for key, _ in self.sink.notes]


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("smooth", [False, True])
def test_hand_arrival_silent_then_first_and_repeat_notes(fps, smooth):
    run = Replay(fps, smooth)
    for dy in [0, 0, 2, 5, 9, 12] + [12] * fps:
        run.play(hand(dy, (.08 * dy, 0., -.05 * dy)))
    assert run.keys == []
    for _ in range(2):
        for d in [0, 5, 10, 10, 10, 0, 0] + [0] * (fps // 4):
            run.play(hand(12, (1, d, -.6)))
    assert run.keys == [2, 2]


def test_first_independent_three_note_chord_is_not_muted():
    run = Replay()
    for d in (0, 8, 10, 10, 0):
        run.play(hand(0, (d, d, d)))
    assert sorted(run.keys) == [0, 2, 4]


def test_entry_after_tracking_loss_or_return_from_outside_keys():
    run = Replay()
    for _ in range(12):
        run.play(hand(0))
    for _ in range(15):
        run.play()
    for dy in (0, 0, 7, 10, 10, 10, 10, 10):
        run.play(hand(dy))
    assert run.keys == []
    for _ in range(10):
        run.play(hand(0, outside=True))
    for dy in (5, 8, 10, 10, 10, 10, 10):
        run.play(hand(dy))
    assert run.keys == []


def test_landing_is_per_hand_and_does_not_poison_next_note():
    run = Replay()
    for dy in (0, 0, 7, 10):
        run.play(hand(dy), hand(0, (0, dy, 0), "Left"))
    detector = run.session.detector
    assert detector.is_landing("Right") and not detector.is_landing("Left")
    for d in (0, 0, 8, 10, 10, 0, 0, 0, 0, 0):
        run.play(hand(10, (0, 0, d)))
    assert run.keys == [2, 4]
    assert not detector.is_landing("right")


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("gradual", [False, True])
def test_large_or_gradual_placement_after_hover(fps, gradual):
    run = Replay(fps, smooth=True)
    travel = [i * .3 for i in range(41)] if gradual else [2, 5, 9, 12]
    for dy in [0] * fps + travel + [12] * fps:
        run.play(hand(dy))
    assert run.keys == []


def test_settled_wrist_chord_and_later_play_are_preserved():
    run = Replay()
    for dy in [0] * 8 + [4] * 6 + [0] * 6 + [10] * 6:
        run.play(hand(dy))
    assert sorted(run.keys) == [0, 0, 2, 2, 4, 4]
