"""The same camera controller used by the desktop runs a complete synthetic round."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.app import camera_play
from src.app.practice import Song
from src.app.keyboard import KeyboardLayout
from src.core.audio.synth import Synth
from src.core.vision.aruco import Calibration
from src.core.vision.schema import Hand


def test_camera_round_counts_hit_and_miss_and_restart(monkeypatch):
    config = json.loads(Path("config/dev.json").read_text())
    layout = KeyboardLayout(config["keyboard_paper"])
    key = layout.white_keys[0]
    x, y = (key.left + key.right) / 2, key.bottom - 25
    player = camera_play.CameraPlay(config, Path("unused.task"))
    synth = Synth(backend="null", config=config)
    synth.clock.tick(44100)
    song = Song("Test", (0, 7), (1.0, 1.0))
    player.commands.put(("calibrate", None))
    player.commands.put(("round", song))
    def calibrate(_frame, _paper, geometry):
        nonlocal calibration_calls
        calibration_calls += 1
        return Calibration(np.eye(3), reproj_err_px=0.0, layout=geometry,
                           meta={"image_size": [420, 297]})

    monkeypatch.setattr(camera_play, "calibrate_paper", calibrate)
    snapshots = []
    calibration_calls = 0
    blank = np.zeros((297, 420, 3), dtype=np.uint8)

    class Source:
        def read(self, timeout):
            elapsed = synth.clock.now() - 1
            if elapsed >= 5.5 and not snapshots:
                snapshots.append(player.snapshot)
                player.commands.put(("input", False))
            elif elapsed >= 5.6 and len(snapshots) == 1:
                snapshots.append(player.snapshot)
                player.commands.put(("input", True))
                player.commands.put(("round", song))
            elif elapsed >= 5.8:
                player.stop_event.set()
            ts = synth.clock.now()
            synth.clock.tick(1470)
            return blank, ts

        def stats(self):
            return {}

    def detect(_frame, ts):
        points = np.tile([x / 420, y / 297, 0], (21, 1))
        if 3.03 <= ts - 1 <= 3.18:
            points[8, 1] += 12 / 297
        return [Hand(points)]

    player._frames(Source(), SimpleNamespace(detect=detect), synth)
    final = snapshots[0]
    assert final.finished
    assert calibration_calls == 1
    assert snapshots[1].calibrated and not snapshots[1].held_keys
    assert final.stats["perfect"] == 1
    assert final.stats["miss"] == 1
    assert player.snapshot.stats["judged"] == 0
    assert not player.snapshot.finished
