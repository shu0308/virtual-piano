"""Input-to-play regression checks. All timings use capture timestamps."""

import json
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_taps import Recorder, trial
from src.app.game_window import GameView
from src.app.render import PianoRenderer
from src.core.audio.mic import OnsetAnalyzer
from src.core.audio.midi import NoteTrack
from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import Hand, HandFrame, Landmark, TIP_INDEX
from src.core.session import PianoSession
from src.core.tap_detector import TapDetector
from src.core.types import Note, TapEvent
from src.core.vision.aruco import Calibration
from src.core.vision.capture import CameraCapture
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionFrame
from src.core.vision.smooth import VisionSmoother


@pytest.fixture
def config():
    return json.loads(Path("config/dev.json").read_text(encoding="utf-8"))


def test_live_uses_same_detector_defaults_as_simulator(config):
    for field, expected in config["detector"].items():
        actual = getattr(DETECTOR_CONFIG, field)
        assert (list(actual) if isinstance(actual, tuple) else actual) == expected, field
    assert DETECTOR_CONFIG.refractory_seconds * 1000 == config["mic"]["refractory_ms"]


@pytest.mark.parametrize("fps", [15, 30, 60])
@pytest.mark.parametrize("multi_frame", [False, True])
def test_first_press_short_hover_and_normal_timing(config, fps, multi_frame):
    config["multi_frame_confirmation"] = multi_frame
    # A single valid rest frame followed by a definite stroke is enough.
    for rest in range(1, 6):
        assert trial(config, fps, rest=rest) is not None
    delays = [trial(config, fps, phase=i/20) for i in range(20)]
    assert all(d is not None and d >= 0 for d in delays)
    if multi_frame:
        # New mode collects 100 ms of motion after a sufficiently strong candidate.
        assert min(delays) >= 95
        assert max(delays) <= 160 + 1000 / fps
    else:
        assert np.median(delays) < {15: 120, 30: 65, 60: 45}[fps]
        assert max(delays) < {15: 145, 30: 85, 60: 60}[fps]


def sample(ts, depth_mm, *, key=5, palm_mm=0, interpolated=False, visibility=1.0):
    points = [Landmark(.5, .5) for _ in range(21)]
    tip = points[TIP_INDEX["index"]]
    tip.key_id = key
    tip.y += depth_mm / tip.depth_scale_mm
    tip.relative_y = (depth_mm - palm_mm) / tip.depth_scale_mm
    tip.visibility = visibility
    return HandFrame(ts, [Hand(points, "right")], interpolated=interpolated)


def test_no_sound_on_static_entry_or_single_unconfirmed_frame():
    detector = TapDetector(calibrated=True)
    assert not detector.process_many([sample(i/30, 9) for i in range(9)])
    for invalid in ({"visibility": 0}, {"interpolated": True}):
        detector.reset()
        assert not detector.process(sample(0, 0, **invalid))
        assert not detector.process_many([sample(i/30, 8) for i in range(1, 9)])
    detector.reset()
    assert not detector.process(sample(0, 0))
    assert not detector.process(sample(.033, 10))
    assert not detector.process(HandFrame(.25, []))  # no second observation


def test_no_new_onset_without_release_even_after_debounce():
    detector = TapDetector(calibrated=True)
    # After the early attack, a dip between the two thresholds cannot retrigger.
    events = []
    for i, depth in enumerate([0, 8, 10, 9, 8, 2.5, 7, 8, 7, 5, 2.5, 6, 7]):
        events += detector.process(sample(i/30, depth))
        if i == 2:
            assert len(events) == 1
    assert len(events) == 1
    assert not detector.process(sample(13/30, 0))
    assert not detector.process(sample(14/30, 8))
    assert len(detector.process(sample(15/30, 9))) == 1


def test_first_stroke_after_gap_rebuilds_baseline():
    detector = TapDetector(calibrated=True)
    assert not detector.process(sample(0, 0))
    assert not detector.process(sample(.5, 10))  # changed pose after occlusion
    assert not detector.process(sample(.533, 18))
    assert [e.key for e in detector.process(sample(.567, 20))] == [5]


def test_no_early_sound_for_unstable_key_or_palm_on_entry():
    for palm, key in [(0, 6), (8, 5)]:
        detector = TapDetector(calibrated=True)
        assert not detector.process(sample(0, 0))
        assert not detector.process(sample(.033, 8, palm_mm=palm))
        assert not detector.process(sample(.067, 8, key=key, palm_mm=palm))


def test_median_history_is_per_joint_and_per_hand():
    smoother = VisionSmoother(median_window=3)
    for i in range(4):
        hands = []
        for side, x in (("Left", .20), ("Right", .80)):
            marks = np.full((21, 3), .5, dtype=np.float32)
            marks[8, 0] = .5 if i == 2 else x
            hands.append(VisionHand(marks, side))
        frame = smoother.process(hands, i/30)
        assert [h.landmarks[8, 0] for h in frame.hands] == pytest.approx([.20, .80])


def test_keyboard_never_waits_for_camera_frame(config):
    played = []
    view = GameView(PianoRenderer(config), SimpleNamespace(play=played.append), "free")
    view.camera = SimpleNamespace(commands=SimpleQueue())
    view.accept_tap(TapEvent(0, 1, 4, .65, 1))
    assert played == [4]
    assert view.camera.commands.get_nowait() == ("note_played", None)
    view.accept_tap(TapEvent(.2, 1, 5, .65, 1), camera=True)
    assert played == [4]  # camera sink has already played its note


def test_capture_waits_for_notification_and_only_returns_latest():
    from concurrent.futures import ThreadPoolExecutor
    capture = CameraCapture()
    assert capture.read(timeout=.001) is None
    image = np.zeros((10, 10, 3))
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(capture.read, 1)
        capture.slot.put(image, 1.0)
        assert waiter.result(timeout=2)[1] == 1.0
    capture.slot.put(image, 2.0)
    capture.slot.put(image, 3.0)
    assert capture.read(.1)[1] == 3.0 and capture.dropped == 1


def test_slow_camera_can_use_a_prethreshold_motion_sample():
    # At 15 fps, the hand may already have been moving for 2 frames at threshold crossing.
    for prior_key, prior_depth, should_play in [(5, 2, True), (6, 2, False), (5, 0, False)]:
        d = TapDetector(calibrated=True)
        assert not d.process(sample(0, 0))
        assert not d.process(sample(1/15, 0))
        assert not d.process(sample(2/15, prior_depth, key=prior_key))
        hits = d.process(sample(3/15, 10))
        assert bool(hits) == should_play
        hits += d.process(sample(4/15, 10))
        hits += d.process(sample(5/15, 0))
        assert [e.key for e in hits] == [5]


@pytest.mark.parametrize("interval_ms, hits", [(80, 1), (89, 1), (90, 2), (100, 2)])
def test_same_key_debounce_compares_interpolated_onsets(interval_ms, hits):
    # Identical strokes have identical interpolation offsets. Only the gap changes.
    detector = TapDetector(calibrated=True)
    events = []
    for offset in [0., interval_ms / 1000]:
        for i, depth in enumerate((0., 0., 8., 9., 0.)):
            events += detector.process(sample(offset + i*.015, depth))
    assert [e.key for e in events] == [5] * hits


def test_first_note_on_calibration_frame_is_retained(config):
    sink = Recorder()
    sink.ts = 1.010  # calibration was computed after the first frame at t=1.0
    session = PianoSession(config, sink, NoteTrack(), Calibration(np.eye(3)), start_ts=1.)
    for i, d in enumerate([0., 8., 12., 12., 0.]):
        points = np.tile([45.5 / 420, 180 / 297, 0.], (21, 1))
        points[8, 1] += d/297
        sink.ts = 1.010 + i/30
        session.process(VisionFrame(1. + i/30, [VisionHand(points)]), 420, 297)
    assert [key for key, _ in sink.notes] == [0]


def test_mic_time_is_the_capture_time_and_must_belong_to_this_round(config):
    sink = Recorder()
    sink.ts = 10.
    track = NoteTrack([Note(.15, 0, .2)])
    session = PianoSession(config, sink, track, Calibration(np.eye(3)))
    sink.ts = 10.30  # late video processing should not make the note 150 ms late
    for invalid in (9.98, 10.31, float("nan")):
        assert session.inject_tap(0, captured_at=invalid) is None
    assert sink.notes == []
    event, judge = session.inject_tap(0, captured_at=10.15)
    assert event.ts == pytest.approx(.15)
    assert judge.grade == "PERFECT"
    assert sink.notes == [(0, 10.30)]


@pytest.mark.parametrize("interval_ms, expected", [(80, 1), (89, 1), (90, 2), (100, 2)])
def test_mic_and_vision_use_the_same_onset_boundary(interval_ms, expected):
    analyzer = OnsetAnalyzer(44100)
    quiet = np.zeros(512, np.float32)
    spike = quiet.copy()
    spike[32:64] = .4
    for i in range(30):
        assert analyzer.push(quiet, i / 100) is None
    assert analyzer.push(spike, 4.) == 4.
    assert analyzer.push(quiet, 4.04) is None
    analyzer.push(spike, 4. + interval_ms / 1000)
    assert analyzer.onsets == expected
