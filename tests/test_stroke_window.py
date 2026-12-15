"""Multi-frame paper-key checks independent of the currently displayed score."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_taps import Recorder, trial
from src.app.keyboard import KeyboardLayout
from src.core.audio.mic import MicAssist
from src.core.audio.midi import NoteTrack
from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import Hand, HandFrame, Landmark, TIP_INDEX
from src.core.session import PianoSession
from src.core.stroke_window import StrokeWindow
from src.core.types import Note
from src.core.vision.aruco import Calibration
from src.core.vision.schema import Hand as CameraHand, HandFrame as CameraFrame

CONFIG = json.loads(Path("config/dev.json").read_text(encoding="utf8"))
LAYOUT = KeyboardLayout(CONFIG["keyboard_paper"])


def hand(depths=(), *, palm=0., side="right", shift=0., outside=False):
    pts = [Landmark(.5, .5) for _ in range(21)]
    for n, idx in enumerate(TIP_INDEX.values()):
        d = depths[n] if n < len(depths) else 0.
        pts[idx] = Landmark(.2 + n * .08, .5 + (palm + d)/400,
                            relative_y=d/400, desk_x=45.5 + 23.5*n + shift,
                            key_id=None if outside else (0, 2, 4, 5, 7)[n])
    return Hand(pts, side)


def play(poses, *, fps=30, single=True, heard=()):
    window = StrokeWindow(DETECTOR_CONFIG, single_note=single)
    events = []
    for i, hands in enumerate(poses):
        events += window.process(HandFrame(i/fps, hands), onsets=[i/fps] if i in heard else [])
    return [e.key for e in events]


@pytest.mark.parametrize("fps", [9, 10, 15, 30, 60])
def test_full_strokes_around_capture_boundaries(fps):
    delays = [trial(CONFIG, fps, phase=i/20) for i in range(20)]
    assert all(d is not None and 90 <= d <= 340 for d in delays)


@pytest.mark.parametrize("fps", [9, 15, 30, 60])
def test_adjacent_candidates_and_stationary_second_hand(fps):
    idle = [hand(), hand(side="left")]
    down = [hand((7, 19, 9)), hand((2, 1, 3), side="left")]
    assert play([idle]*6 + [down]*8 + [idle]*4 + [down]*8, fps=fps) == [2, 2]


def test_delayed_stronger_strike_wins_and_held_follower_stays_silent():
    poses = [[hand()]]*6 + [[hand((8,))]]*2 + [[hand((9, 21))]]*10 + [[hand((9,))]]*6
    assert play(poses) == [2]


def test_ambiguous_pair_and_independent_chords():
    poses = [[hand()]]*6 + [[hand((10, 10))]]*10
    assert play(poses) == []
    assert sorted(play(poses, single=False)) == [0, 2]
    rest = [hand(), hand(side="left")]
    chord = [hand((9, 10, 9)), hand((0, 0, 0, 10), side="left")]
    assert sorted(play([rest]*6 + [chord]*10, single=False)) == [0, 2, 4, 5]


def test_relocation_low_visibility_and_interrupted_attack_are_silent():
    rest = [[hand()]]*8
    assert not play(rest + [[hand(palm=n)] for n in (3, 7, 12, 12, 12)] + rest)
    assert not play(rest + [[hand((12,), shift=18)]]*6)
    assert not play(rest + [[hand((12,))]] + rest)
    hidden = hand((12,))
    hidden.tip("thumb").visibility = .1
    assert not play(rest + [[hidden]]*10)
    assert not play(rest + [[hand((10,))]]*2 + [[]]*3 + [[hand((10,))]]*8)
    assert not play(rest + [[hand((10,), outside=True)]]*8)
    assert not play(rest + [[hand((4, -12, 4))]]*6)


def test_sound_is_support_not_an_extra_note():
    rest = [[hand()]] * 10
    assert play(rest, heard=[2, 6]) == []
    light = rest + [[hand((0, 4))]]*10
    assert play(light) == []
    assert play(light, heard=[10]) == [2]
    assert play(light, heard=[1]) == []
    captured = SimpleNamespace(enabled=True, poll=lambda: [1., 1.01, 1.24, 2., float("nan")])
    mic = MicAssist(now=lambda: 1.25, capture=captured)
    mic.note_played(.99)
    assert mic.supporting_onsets() == [1.24]


def test_real_wrong_pitch_is_still_played_and_not_corrected_by_chart():
    sink = Recorder()
    chart = NoteTrack([Note(.1, 4, .3)])
    session = PianoSession(CONFIG, sink, chart, Calibration(np.eye(3)), precision=True, single_note=True)
    results = []
    for i in range(10):
        sink.ts = i/30
        pts = np.tile([45.5/420, 180/297, 0.], (21, 1))
        if i >= 3:
            pts[8, 1] += 12/297
        results += session.process(CameraFrame(sink.ts, [CameraHand(pts)]), 420, 297)
    assert [key for key, _ in sink.notes] == [0]
    assert sink.notes[0][1] >= .19
    assert len(results) == 1 and results[0][0].ts <= .1
    assert results[0][1] is None


# Approximate visible ring positions in the 20:07 recording, cropped to
# the preview. Unobservable palm is fixed. No image, score or audio is stored.
@pytest.mark.parametrize("samples,expected", [
    ([(0, 169, 240, 243, 267), (.100, 170, 236, 249, 260),
      (.200, 178, 220, 260, 217), (.300, 184, 217, 261, 216),
      (.400, 182, 228, 265, 258), (.5, 175, 235, 263, 274)], 7),
    ([(0, 203, 222, 295, 271), (.100, 201, 230, 294, 283),
      (.200, 207, 214, 303, 227), (.317, 219, 199, 302, 213),
      (.434, 209, 214, 299, 259), (.55, 202, 212, 297, 262)], 9),
])
def test_two_staggered_fingers_from_preview(samples, expected):
    window = StrokeWindow(DETECTOR_CONFIG, single_note=True)
    events = []
    for t, x1, y1, x2, y2 in samples:
        h = hand(side="left")
        for finger, x, y in (("middle", x1, y1), ("index", x2, y2)):
            mm = 33.75 + (x-37)*352.5/732
            key = LAYOUT.key_at((mm, 73.5 + (y-22)*150/233))
            h.landmarks[TIP_INDEX[finger]] = Landmark(
                (805-x)/805, 1-y/445, relative_y=(350-y)/445,
                depth_scale_mm=445*150/233, desk_x=mm, key_id=key)
        events += window.process(HandFrame(t, [h]))
    assert [(e.finger, e.key) for e in events] == [("index", expected)]


@pytest.mark.parametrize("single", [True, False])
def test_settling_all_fingers_or_landing_with_wrist_cannot_play_a_chord(single):
    rest = [[hand()]] * 10
    for depths, palm in [((9, 8, 10, 8, 7), 0), ((6, 6, 6), 6), ((9, 8, 10, 8, 7), 5)]:
        landing = [[hand(depths, palm=palm)]] * 8
        assert play(rest + landing, single=single, heard=[10]) == []
    # A later independent finger can still win after the hand arrives.
    assert play(rest + [[hand((7, 18, 7, 7, 7))]] * 8, single=single) == [2]
    assert not play(rest + [[hand((0, 8))]] * 2 + [[hand(outside=True)]] * 6,
                    single=single)


def test_independent_four_finger_chord_in_free_mode():
    rest = [[hand()]] * 10
    chord = [[hand((9, 9, 9, 9))]] * 8
    assert sorted(play(rest + chord, single=False)) == [0, 2, 4, 5]
