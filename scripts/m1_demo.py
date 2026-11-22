"""M1 demo: replay -> judge -> synth, end to end without a camera.

A near-perfect virtual player is synthesised from a MIDI chart: every note
becomes a :class:`TapEvent` with gaussian timing jitter and a velocity in
``0.6..0.9``. The first ``--skip`` notes are dropped on purpose, so they expire
as ``MISS`` while the rest are fed to the :class:`Judge` and played through the
:class:`Synth` as the audio clock reaches them.

Exit codes: 0 = every note accounted for, 1 = incomplete run, 2 = load/device
failure.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.audio.midi import NoteTrack, load
from src.core.audio.synth import Synth
from src.core.judge.rules import Judge
from src.core.types import TapEvent

DEFAULT_CONFIG = Path("config/dev.json")
DEFAULT_CHART = Path("assets/charts/ode.mid")
SAMPLERATE = 44100
BLOCK = 256
SEED = 0


def build_events(track: NoteTrack, skip: int, jitter_ms: float,
                 rng: np.random.Generator) -> list[TapEvent]:
    """One jittered tap per note after the first ``skip`` notes."""
    events: list[TapEvent] = []
    for note_id, note in enumerate(track.notes):
        if note_id < skip:
            continue
        events.append(TapEvent(
            ts=note.ts + float(rng.normal(0.0, jitter_ms)) / 1000.0,
            finger=1,
            key_id=note.key_id,
            velocity=float(rng.uniform(0.6, 0.9)),
            confidence=1.0,
        ))
    events.sort(key=lambda event: event.ts)
    return events


def format_hud(ts: float, key_id: int, grade: str, delta_ms: float,
               combo: int, accuracy: float) -> str:
    """One HUD line; a MISS shows a dash placeholder and no accuracy."""
    delta = f"{delta_ms:+.0f}ms" if grade != "MISS" else "----"
    line = f"[{ts:6.3f}s] key={key_id:2d} {grade:<7}  ({delta})  combo={combo}"
    return line if grade == "MISS" else f"{line}  acc={accuracy:.1f}%"


def feed_due(synth: Synth, judge: Judge, events: list[TapEvent], cursor: int,
             now: float) -> int:
    """Play and judge every event whose time has arrived."""
    while cursor < len(events) and events[cursor].ts <= now:
        event = events[cursor]
        cursor += 1
        synth.play(event.key_id, event.velocity)
        result = judge.submit(event)
        if result is not None:
            stats = judge.stats()
            print(format_hud(event.ts, result.key_id, result.grade,
                             result.delta_ms, stats["combo"], stats["accuracy"]))
    return cursor


def expire_overdue(judge: Judge, now: float) -> None:
    """Turn overdue unjudged notes into MISSes and print each one."""
    for result in judge.expire(now):
        stats = judge.stats()
        print(format_hud(now, result.key_id, result.grade, result.delta_ms,
                         stats["combo"], stats["accuracy"]))


def complete(judge: Judge) -> bool:
    """True once every note has received a verdict (hit or miss)."""
    return judge.stats()["judged"] >= judge.stats()["total"]


def run_null(synth: Synth, judge: Judge, events: list[TapEvent],
             seconds_cap: float) -> None:
    """Drive the clock block by block, paced in real time, no sound card."""
    block = synth.block
    period = block / synth.samplerate
    cursor = 0
    deadline = time.monotonic() + period
    while synth.clock.now() < seconds_cap:
        synth.clock.tick(block)
        now = synth.clock.now()
        cursor = feed_due(synth, judge, events, cursor, now)
        expire_overdue(judge, now)
        synth.render_block(block)
        if complete(judge):
            break
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        deadline += period


def run_sounddevice(synth: Synth, judge: Judge, events: list[TapEvent],
                    seconds_cap: float) -> None:
    """Run in real time; the audio callback owns the clock."""
    cursor = 0
    synth.start()
    try:
        while synth.clock.now() < seconds_cap:
            now = synth.clock.now()
            cursor = feed_due(synth, judge, events, cursor, now)
            expire_overdue(judge, now)
            if complete(judge):
                break
            time.sleep(0.001)
    finally:
        synth.stop()


def print_summary(stats: dict) -> None:
    """Print the aggregate counts, combo, accuracy and score."""
    header = (f"{'perfect':>8}{'great':>7}{'good':>6}{'miss':>6}"
              f"{'combo':>7}{'max':>6}{'acc%':>8}{'score':>9}")
    print(header)
    print(f"{stats['perfect']:>8}{stats['great']:>7}{stats['good']:>6}"
          f"{stats['miss']:>6}{stats['combo']:>7}{stats['max_combo']:>6}"
          f"{stats['accuracy']:>8.2f}{stats['score']:>9}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, default=DEFAULT_CHART)
    parser.add_argument("--backend", choices=("sounddevice", "null"),
                        default="sounddevice")
    parser.add_argument("--jitter-ms", type=float, default=15.0)
    parser.add_argument("--skip", type=int, default=2)
    parser.add_argument("--seconds-cap", type=float, default=0.0,
                        help="safety limit; 0 means chart duration + 5 s")
    parser.add_argument("--fold", action="store_true",
                        help="Shift out-of-range notes by octaves")
    parser.add_argument("--melody", action="store_true",
                        help="Reduce to a single melodic line (skyline)")
    args = parser.parse_args()

    try:
        config = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"Could not load config {DEFAULT_CONFIG}: {error}")
        return 2

    try:
        track = load(args.chart, fold=args.fold, melody=args.melody)
    except Exception as error:  # noqa: BLE001 - CLI reports any parse failure
        print(f"Could not load chart {args.chart}: {error}")
        return 2

    rng = np.random.default_rng(SEED)
    events = build_events(track, args.skip, args.jitter_ms, rng)

    windows = (config.get("judge") or {}).get("windows_ms")
    offset_ms = float(config.get("offset_ms", 0.0))
    judge = Judge(track, windows_ms=windows, offset_ms=offset_ms)

    try:
        synth = Synth(SAMPLERATE, BLOCK, args.backend, config)
    except Exception as error:  # noqa: BLE001 - CLI reports any build failure
        print(f"Could not build the synth: {error}")
        return 2

    print(f"chart {args.chart} | notes {len(track.notes)} | skip {args.skip} | "
          f"jitter {args.jitter_ms} ms | backend {args.backend} | "
          f"bank {synth.bank_source} | melody {'on' if args.melody else 'off'}")

    # 0 means "run to the end of the chart, plus a tail for the last release".
    cap = args.seconds_cap if args.seconds_cap > 0 else track.duration + 5.0

    try:
        if args.backend == "null":
            run_null(synth, judge, events, cap)
        else:
            run_sounddevice(synth, judge, events, cap)
    except Exception as error:  # noqa: BLE001 - CLI reports any device failure
        print(f"Could not run the {args.backend} backend: {error}")
        return 2

    stats = judge.stats()
    print_summary(stats)

    # ``stats["judged"]`` bundles hits and misses, so "accounted for" means
    # hits + misses == total, i.e. every note received a verdict.
    hits = stats["judged"] - stats["miss"]
    accounted = hits + stats["miss"] == stats["total"]
    if accounted:
        print("Every note accounted for.")
        return 0
    print(f"Run incomplete: {stats['judged']}/{stats['total']} notes judged.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
