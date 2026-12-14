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


def test_camera_round_counts_hit_and_miss_and_restart(monkeypatch):
    config = json.loads(Path("config/dev.json").read_text(encoding="utf-8"))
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
    assert final.decision_ms is not None and 0 <= final.decision_ms < 70
    assert [key for key, _ in played] == [0]
    assert 4 <= played[0][1] < 4.07
    assert player.taps.get_nowait().key_id == 0
    assert player.taps.empty()
    assert player.snapshot.stats["judged"] == 0
    assert player.snapshot.frame_age_ms == pytest.approx(4.0)
    assert not player.snapshot.finished
