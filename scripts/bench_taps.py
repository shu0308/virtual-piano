"""Repeatable V8 latency probe. No hardware, audio output or recorded frames.

Run from the repository root with python -m scripts.bench_taps.
Delays are measured on the simulated capture clock, not wall-clock sound latency.
"""

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.aruco import Calibration
from src.core.vision.schema import Hand
from src.core.vision.smooth import VisionSmoother


class Recorder:
    started = True

    def __init__(self):
        self.clock = self
        self.ts = 0.0
        self.notes = []

    def now(self):
        return self.ts

    def play(self, key_id, velocity):
        self.notes.append((key_id, self.ts))


def trial(config, fps, *, rest=7, phase=0.0, costs=None):
    """One index-finger press, using 1 px/mm and a stationary palm."""
    sink = Recorder()
    session = PianoSession(config, sink, NoteTrack(), Calibration(np.eye(3)),
                           precision=config.get("precision_mode", True))
    smoother = VisionSmoother.from_config(config["vision"])
    # The finger travels 12 mm over 60 ms, holds for 120 ms, then lifts in 60 ms.
    start = (rest - 1 + phase) / fps
    threshold = start + config["detector"]["press_depth_enter"] / 200
    marks = np.tile([45.5 / 420, 180 / 297, 0.0], (21, 1))
    for i in range(rest + round(.36 * fps)):
        sink.ts = i / fps
        t = sink.ts - start
        distance = max(0.0, min(12.0, 200 * t, 200 * (.24 - t)))
        marks[8, 1] = (180 + distance) / 297
        hand = Hand(marks.copy())
        begin = perf_counter_ns()
        frame = smoother.process([hand], sink.ts)
        session.process(frame, 420, 297)
        if costs is not None:
            costs.append((perf_counter_ns() - begin) / 1e6)
    if [k for k, _ in sink.notes] != [0]:
        return None
    return (sink.notes[0][1] - threshold) * 1000


def main():
    config = json.loads(Path("config/dev.json").read_text(encoding="utf-8"))
    trial(config, 30)
    for fps in (8, 9, 10, 15, 30, 60):
        costs = []
        delays = [trial(config, fps, phase=i / 20, costs=costs) for i in range(20)]
        valid = [d for d in delays if d is not None]
        early = [trial(config, fps, rest=i) for i in range(1, 6)]
        print(f"{fps} fps | single hits {len(valid)}/20 | "
              f"threshold to play (ms) p50/p95: {np.round(np.percentile(valid or [np.nan], [50,95]),2)}"
              f" | early hits (1..5 rest frames): {[int(x is not None) for x in early]}"
              f" | smoothing + session elapsed p50 (ms): {np.median(costs):.3f}")


if __name__ == "__main__":
    main()
