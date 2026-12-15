"""Multi-frame calibration → timed round → audio, judgement and restart."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.app import camera_play
from src.app.practice import Song
from src.app.keyboard import KeyboardLayout
from src.core.vision.schema import Hand


@pytest.mark.parametrize("multi_frame", [False, True])
def test_camera_round_counts_hit_and_miss_and_restart(monkeypatch, multi_frame):
    config = json.loads(Path("config/dev.json").read_text(encoding="utf-8"))
    config["multi_frame_confirmation"] = multi_frame
    paper = config["keyboard_paper"]
    key = KeyboardLayout(paper).white_keys[0]
    x, y = (key.left + key.right) / 2, key.bottom - 25
    # Only the camera and marker/landmark detections are synthetic. Use the real
    # multi-frame aggregation, homography, smoothing, scoring and sound handoff.
    offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * paper["marker_size_mm"] / 2
    corners = {int(i): np.array(center) + offsets
               for i, center in paper["marker_centers_mm"].items()}
    samples = []

    def markers(image, dictionary):
        samples.append(dictionary)
        return corners

    monkeypatch.setattr(camera_play, "detect_markers", markers)
    now = 0.0
    clock = SimpleNamespace(started=True, now=lambda: now)
    played = []
    sink = camera_play._NoteSink(clock, lambda key, velocity: played.append((key, now)))
    player = camera_play.CameraPlay(config, Path("unused.task"))
    song = Song("Test", (0, 7), (1.0, 1.0))
    player.commands.put(("calibrate", None))
    player.commands.put(("round", song))
    snapshots = []
    frame = np.zeros((297, 420, 3), dtype=np.uint8)
    n = config["vision"]["calibrate_frames"]
    ticks = iter([i / 30 for i in range(1-n, 0)] +
                 [0, .033, 2.8, 2.84, 2.9, 2.97, 3, 3.033, 3.067, 3.10, 3.15, 3.20, 5.5, 5.6])

    class Source:
        def read(self, timeout):
            nonlocal now
            ts = next(ticks)
            now = ts + 1 + .004  # the thread reads a little after the captured timestamp
            if ts == 5.6:
                snapshots.append(player.snapshot)
                player.commands.put(("round", song))
                player.stop_event.set()
            return frame, ts + 1

        def stats(self):
            return {}

    def detect(_frame, ts):
        points = np.tile([x / 420, y / 297, 0.0], (21, 1))
        if 4 <= ts < 4.15:
            points[8, 1] += 12 / 297
        return [Hand(points)]

    player._frames(Source(), SimpleNamespace(detect=detect), clock, sink)
    assert len(samples) == n
    final = snapshots[0]
    assert final.calibrated and final.finished
    assert final.stats["perfect"] == 1
    assert final.stats["miss"] == 1
    assert final.decision_ms is not None
    assert [key for key, _ in played] == [0]
    if multi_frame:
        assert 100 <= final.decision_ms < 160
        assert 4.1 <= played[0][1] < 4.16
    else:
        assert 0 <= final.decision_ms < 70
        assert 4 <= played[0][1] < 4.07
    assert player.taps.get_nowait().key_id == 0
    assert player.taps.empty()
    assert player.snapshot.stats["judged"] == 0
    assert player.snapshot.frame_age_ms == pytest.approx(4.0)
    assert not player.snapshot.finished


def test_one_calibration_across_free_teaching_and_practice(monkeypatch):
    from src.app.game_window import GameView, MENU_CAMERA
    from src.app.render import PianoRenderer

    config = json.loads(Path("config/dev.json").read_text(encoding="utf-8"))
    paper = config["keyboard_paper"]
    offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * paper["marker_size_mm"] / 2
    corners = {int(i): np.array(center) + offsets for i, center in paper["marker_centers_mm"].items()}
    calls = []
    def markers(image, dictionary):
        calls.append(dictionary)
        return corners
    monkeypatch.setattr(camera_play, "detect_markers", markers)
    now = 0.
    clock = SimpleNamespace(started=True, now=lambda: now)
    hits, detected, mic_events = [], [], []
    player = camera_play.CameraPlay(config, Path("unused.task"),
                                    on_note=lambda key, velocity: hits.append((view.page, key)))
    view = GameView(PianoRenderer(config), SimpleNamespace(error=False), "free")
    view.camera = player
    sink = camera_play._NoteSink(clock, player._play_current)
    mic = SimpleNamespace(active=False, status="", close=lambda: mic_events.append("pause"),
                          start=lambda: mic_events.append("resume"), poll=lambda _: [],
                          vision_tap=lambda _: None, note_played=lambda _: None)
    player.commands.put(("calibrate", None))
    frame = np.zeros((297, 420, 3), np.uint8)
    count = config["vision"]["calibrate_frames"]
    depth = 0
    def frames():
        nonlocal depth
        for _ in range(count):
            yield frame
        assert player.snapshot.calibrated
        for mode in ("free", "teaching", "practice", "free"):
            if mode != "free":
                view.open_library(mode)
                assert MENU_CAMERA in view.controls()
                yield frame
                view.choose_song(0)
                assert view.practice.index == 0
            elif view.page != "free":
                view.enter("free")
            assert player.single_note == (mode != "free")
            assert player.taps.empty() and player.snapshot.calibrated
            assert view.camera is player and not player.stop_event.is_set()
            for depth in (0, 0, 8, 12, 12, 12, 0, 0):
                yield frame
            assert player.snapshot.confirmation == ("多帧确认 · 和弦" if mode == "free" else "多帧确认 · 单音")
            assert player.taps.qsize() == 1
            old = player.taps
            view.enter("home")
            assert MENU_CAMERA in view.controls()
            view.frame(now)
            player._play_current(24, 1.)
            assert player.taps is None
            yield frame
            assert player.snapshot.calibrated and player.snapshot.preview is None
            assert old.qsize() == 1
        player.stop_event.set()

    stream = frames()
    class Source:
        def read(self, timeout):
            nonlocal now
            image = next(stream, None)
            now += 1 / 30
            return None if image is None else (image, now)

        def stats(self):
            return {}

    def detect(image, ts):
        detected.append(view.page)
        points = np.tile([45.5 / 420, 180 / 297, 0.], (21, 1))
        points[8, 1] += depth / 297
        return [Hand(points)]

    player._frames(Source(), SimpleNamespace(detect=detect), clock, sink, mic)
    assert len(calls) == count
    assert set(detected) == {"free", "teaching", "practice"}
    assert hits == [("free", 0), ("teaching", 0), ("practice", 0), ("free", 0)]
    assert mic_events == ["pause", "resume"] * 3 + ["pause"]


def test_fast_navigation_blocks_inflight_audio_and_old_queue():
    notes = []
    camera = camera_play.CameraPlay({}, Path("unused.task"), lambda k, v: notes.append(k))
    old = camera.taps
    camera.set_playing(False)
    camera.set_playing(True)
    old.put("previous note")
    camera._play_current(3, 1.)
    assert not notes and camera.taps.empty()
