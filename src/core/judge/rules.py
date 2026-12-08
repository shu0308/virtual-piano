"""Timing-based note judgement for the virtual piano.

A tap event is matched to the nearest *unjudged* note that shares its ``key_id``
and falls within three concentric timing windows, each measured in milliseconds:

* ``abs(delta_ms) <= PERFECT`` -> ``PERFECT``;
* ``abs(delta_ms) <= GREAT``   -> ``GREAT``;
* ``abs(delta_ms) <= GOOD``    -> ``GOOD``;
* anything else is ignored here and later reported as a ``MISS``.

The gap is ``delta_ms = (event.ts - note.ts) * 1000 - offset_ms``. A positive
``offset_ms`` therefore compensates a detection pipeline that reports taps a
little late: a tap 40 ms late with a 40 ms offset looks perfectly on time.

Windows are read from ``config["judge"]["windows_ms"]`` when the CLI is used,
and fall back to :data:`DEFAULT_WINDOWS` otherwise.
"""

import argparse
import json
from pathlib import Path

from src.core.audio.midi import NoteTrack, load
from src.core.types import Judgement, TapEvent

DEFAULT_WINDOWS = {"PERFECT": 60, "GREAT": 110, "GOOD": 170}  # milliseconds
DEFAULT_CONFIG = Path("config/dev.json")
GRADE_WEIGHTS = {"PERFECT": 1.0, "GREAT": 0.7, "GOOD": 0.4, "MISS": 0.0}


class Judge:
    """Match :class:`TapEvent` objects to notes and grade them by timing error."""

    def __init__(self, track: NoteTrack, windows_ms: dict | None = None,
                 offset_ms: float = 0.0) -> None:
        self.track = track
        self.windows_ms = dict(DEFAULT_WINDOWS)
        if windows_ms:
            self.windows_ms.update(windows_ms)
        self.offset_ms = float(offset_ms)
        self._judged: set[int] = set()
        self._counts = {"PERFECT": 0, "GREAT": 0, "GOOD": 0, "MISS": 0}
        self._combo = 0
        self._max_combo = 0

    # -- helpers -----------------------------------------------------------
    def _delta_ms(self, event_ts: float, note_ts: float) -> float:
        """Signed timing error in milliseconds, with the pipeline offset removed."""
        return (event_ts - note_ts) * 1000.0 - self.offset_ms

    def _grade(self, abs_delta_ms: float) -> str:
        if abs_delta_ms <= self.windows_ms["PERFECT"]:
            return "PERFECT"
        if abs_delta_ms <= self.windows_ms["GREAT"]:
            return "GREAT"
        return "GOOD"

    # -- public API --------------------------------------------------------
    def submit(self, event: TapEvent) -> Judgement | None:
        """Match ``event`` to one note, judging it, or return ``None``.

        The nearest unjudged note with the same ``key_id`` wins, ties broken by
        note time then index. A note can be judged once; an event judges at most
        one note.
        """
        good = self.windows_ms["GOOD"]
        best: tuple[float, float, int, float] | None = None
        for note_id, note in enumerate(self.track.notes):
            if note_id in self._judged or note.key_id != event.key_id:
                continue
            delta_ms = self._delta_ms(event.ts, note.ts)
            error = abs(delta_ms)
            if error > good:
                continue
            candidate = (error, note.ts, note_id, delta_ms)
            if best is None or candidate < best:
                best = candidate
        if best is None:
            return None
        _, _, note_id, delta_ms = best
        grade = self._grade(abs(delta_ms))
        self._judged.add(note_id)
        self._counts[grade] += 1
        self._combo += 1
        self._max_combo = max(self._max_combo, self._combo)
        return Judgement(note_id=note_id, key_id=event.key_id, grade=grade, delta_ms=delta_ms)

    def expire(self, now: float) -> list[Judgement]:
        """Turn every unjudged note past its GOOD window into a MISS, in time order."""
        good = self.windows_ms["GOOD"]
        overdue: list[tuple[float, int, float]] = []
        for note_id, note in enumerate(self.track.notes):
            if note_id in self._judged:
                continue
            delta_ms = self._delta_ms(now, note.ts)
            if delta_ms > good:
                overdue.append((note.ts, note_id, delta_ms))
        overdue.sort(key=lambda item: (item[0], item[1]))

        results: list[Judgement] = []
        for _, note_id, delta_ms in overdue:
            note = self.track.notes[note_id]
            self._judged.add(note_id)
            self._counts["MISS"] += 1
            self._combo = 0
            results.append(Judgement(note_id=note_id, key_id=note.key_id, grade="MISS", delta_ms=delta_ms))
        return results

    def stats(self) -> dict:
        """Return aggregate counts, combo, accuracy and score for the chart."""
        total = len(self.track.notes)
        perfect = self._counts["PERFECT"]
        great = self._counts["GREAT"]
        good = self._counts["GOOD"]
        miss = self._counts["MISS"]
        judged = perfect + great + good + miss
        if total:
            accuracy = (perfect * GRADE_WEIGHTS["PERFECT"]
                        + great * GRADE_WEIGHTS["GREAT"]
                        + good * GRADE_WEIGHTS["GOOD"]) / total * 100.0
            score = round(1_000_000 * accuracy / 100.0)
        else:
            accuracy = 0.0
            score = 0
        return {
            "perfect": perfect,
            "great": great,
            "good": good,
            "miss": miss,
            "combo": self._combo,
            "max_combo": self._max_combo,
            "accuracy": accuracy,
            "score": score,
            "judged": judged,
            "total": total,
        }

    def reset(self) -> None:
        """Clear every judgement so the chart can be judged again from scratch."""
        self._judged.clear()
        self._counts = {"PERFECT": 0, "GREAT": 0, "GOOD": 0, "MISS": 0}
        self._combo = 0
        self._max_combo = 0


# -- CLI ------------------------------------------------------------------
def _load_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _windows_from_config(config: dict) -> dict:
    judge = config.get("judge") or {}
    windows = judge.get("windows_ms")
    if isinstance(windows, dict):
        merged = dict(DEFAULT_WINDOWS)
        merged.update(windows)
        return merged
    return dict(DEFAULT_WINDOWS)


def _synthesise_events(track: NoteTrack, late: set[int] = frozenset(),
                       delay_ms: float = 0.0) -> list[TapEvent]:
    """Synthesise one exact tap per note, delaying ``late`` notes by ``delay_ms``."""
    events: list[TapEvent] = []
    for note_id, note in enumerate(track.notes):
        ts = note.ts + (delay_ms / 1000.0 if note_id in late else 0.0)
        events.append(TapEvent(ts=ts, finger=1, key_id=note.key_id, velocity=1.0, confidence=1.0))
    return events


def _print_summary(exact: dict, late_run: dict, late_notes: tuple[int, ...]) -> None:
    header = (f"{'run':<14}{'perfect':>8}{'great':>7}{'good':>6}{'miss':>6}"
              f"{'combo':>7}{'max':>6}{'acc%':>8}{'score':>9}")
    print(header)
    for label, stats in (("exact", exact), ("200ms-late", late_run)):
        print(f"{label:<14}{stats['perfect']:>8}{stats['great']:>7}{stats['good']:>6}"
              f"{stats['miss']:>6}{stats['combo']:>7}{stats['max_combo']:>6}"
              f"{stats['accuracy']:>8.2f}{stats['score']:>9}")
    print(f"late notes (indices): {list(late_notes)}")


def _run_demo(track: NoteTrack, windows: dict, offset_ms: float) -> tuple[dict, dict, tuple[int, ...]]:
    """Judge the chart twice: exactly, then with two notes 200 ms late."""
    exact = Judge(track, windows, offset_ms)
    for event in _synthesise_events(track):
        exact.submit(event)
    exact_stats = exact.stats()

    late_notes = (0, 1)
    late_run = Judge(track, windows, offset_ms)
    for event in _synthesise_events(track, late=set(late_notes), delay_ms=200.0):
        late_run.submit(event)
    late_run.expire(track.duration + 1.0)
    late_stats = late_run.stats()
    return exact_stats, late_stats, late_notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, default=Path("fixtures/twinkle.mid"))
    parser.add_argument("--demo", action="store_true", help="Run the timing demo and self-check")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if not args.demo:
        parser.error("--demo is required (the only mode implemented)")

    try:
        track = load(args.chart)
    except Exception as error:  # noqa: BLE001 - CLI reports any parse failure
        print(f"Could not load chart {args.chart}: {error}")
        return 2
    try:
        config = _load_config(args.config)
    except (OSError, ValueError):
        config = {}

    windows = _windows_from_config(config)
    offset_ms = float(config.get("offset_ms", 0.0))
    exact, late_run, late_notes = _run_demo(track, windows, offset_ms)
    _print_summary(exact, late_run, late_notes)

    total = len(track.notes)
    checks = [
        (exact["miss"] == 0, "exact run has no misses"),
        (exact["perfect"] == total, "exact run is all perfect"),
        (exact["judged"] == total, "exact run judges every note"),
        (exact["combo"] == total, "exact run combo reaches total"),
        (exact["max_combo"] == total, "exact run max combo reaches total"),
        (abs(exact["accuracy"] - 100.0) < 1e-6, "exact run accuracy is 100"),
        (exact["score"] == 1_000_000, "exact run score is full"),
        (late_run["miss"] == 2, "late run has exactly two misses"),
        (late_run["judged"] == total, "late run judges every note"),
        (late_run["combo"] == 0, "late run combo resets after misses"),
        (late_run["max_combo"] == total - 2, "late run max combo is total - 2"),
        (abs(late_run["accuracy"] - (total - 2) * 100.0 / total) < 1e-6,
         "late run accuracy matches two misses"),
        (late_run["score"] == round(1_000_000 * (total - 2) / total),
         "late run score matches two misses"),
    ]
    for passed, label in checks:
        if not passed:
            print(f"FAIL: {label}")
            return 1
    print("Demo assertions hold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
