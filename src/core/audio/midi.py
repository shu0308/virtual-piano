"""Load MIDI charts into the project's NoteTrack representation.

MIDI stores time as ticks relative to the previous event, and the tick length
changes whenever a ``set_tempo`` message appears. Converting to absolute seconds
therefore needs a tempo map, not a single BPM. Three details that silently
corrupt naive parsers are handled here:

* ``note_on`` with velocity 0 is a note-off;
* tempo changes may appear anywhere, so every event is converted through the
  map segment that contains it;
* accompaniment tracks (drums, strings) are dropped by keeping only the
  busiest melodic track.
"""

import argparse
import bisect
from dataclasses import dataclass, field
from pathlib import Path

import mido

from src.core.types import Note

LOWEST_PITCH = 60
HIGHEST_PITCH = 71
DEFAULT_TEMPO = 500000  # microseconds per quarter note, i.e. 120 BPM


@dataclass
class NoteTrack:
    """A playable chart: notes already in seconds, plus metrical context."""

    notes: list[Note] = field(default_factory=list)
    bpm: float = 120.0
    beats_per_bar: int = 4
    duration: float = 0.0
    path: str = ""
    dropped: int = 0
    folded: int = 0
    melody: bool = False

    def __len__(self) -> int:
        return len(self.notes)

    def scale_rate(self, rate: float) -> "NoteTrack":
        """Return a copy stretched for a playback rate (0.5 = half speed)."""
        if rate <= 0:
            raise ValueError("rate must be positive")
        return NoteTrack(
            notes=[Note(note.ts / rate, note.key_id, note.duration / rate) for note in self.notes],
            bpm=self.bpm * rate,
            beats_per_bar=self.beats_per_bar,
            duration=self.duration / rate,
            path=self.path,
            dropped=self.dropped,
            folded=self.folded,
            melody=self.melody,
        )


def scale_rate(track: NoteTrack, rate: float) -> NoteTrack:
    """Module-level helper mirroring :meth:`NoteTrack.scale_rate`."""
    return track.scale_rate(rate)


def build_tempo_map(midi: mido.MidiFile) -> list[tuple[int, int]]:
    """Collect ``(absolute_tick, tempo)`` pairs from every track."""
    events: list[tuple[int, int]] = []
    for track in midi.tracks:
        tick = 0
        for message in track:
            tick += message.time
            if message.type == "set_tempo":
                events.append((tick, int(message.tempo)))
    events.sort()
    return events or [(0, DEFAULT_TEMPO)]


def tick_to_seconds(tick: int, tempo_map: list[tuple[int, int]], ticks_per_beat: int) -> float:
    """Convert an absolute tick to seconds through the tempo map.

    Kept for tests and one-off conversions; :class:`TempoTable` is the fast path
    used when a whole file is parsed.
    """
    seconds = 0.0
    previous_tick = 0
    tempo = DEFAULT_TEMPO
    for map_tick, map_tempo in tempo_map:
        if map_tick >= tick:
            break
        seconds += (map_tick - previous_tick) / ticks_per_beat * tempo / 1_000_000
        previous_tick = map_tick
        tempo = map_tempo
    seconds += (tick - previous_tick) / ticks_per_beat * tempo / 1_000_000
    return seconds


class TempoTable:
    """Pre-computed tempo map so each note lookup is O(log n)."""

    def __init__(self, tempo_map: list[tuple[int, int]], ticks_per_beat: int) -> None:
        self.ticks_per_beat = ticks_per_beat
        # Seed with tick 0: some files place their first set_tempo later, and a
        # table without a tick-0 entry extrapolates backwards with the wrong tempo.
        merged: dict[int, int] = {0: DEFAULT_TEMPO}
        for tick, tempo in tempo_map:
            merged[int(tick)] = int(tempo)
        entries = sorted(merged.items())
        self.ticks: list[int] = []
        self.seconds: list[float] = []
        self.tempos: list[int] = []
        elapsed = 0.0
        previous_tick = 0
        tempo = DEFAULT_TEMPO
        for map_tick, map_tempo in entries:
            elapsed += (map_tick - previous_tick) / ticks_per_beat * tempo / 1_000_000
            self.ticks.append(map_tick)
            self.seconds.append(elapsed)
            self.tempos.append(map_tempo)
            previous_tick = map_tick
            tempo = map_tempo
        if not self.ticks:
            self.ticks.append(0)
            self.seconds.append(0.0)
            self.tempos.append(DEFAULT_TEMPO)

    def at(self, tick: int) -> float:
        index = bisect.bisect_right(self.ticks, tick) - 1
        index = max(index, 0)
        return self.seconds[index] + (
            (tick - self.ticks[index]) / self.ticks_per_beat * self.tempos[index] / 1_000_000
        )


def _collect_note_spans(
    midi: mido.MidiFile,
) -> tuple[list[list[tuple[int, int, int, int]]], list[int]]:
    """Per track: ``(start_tick, end_tick, pitch, velocity)`` spans and its channel.

    Same-pitch overlap is invalid MIDI but appears in real files, so pending
    note-ons are kept in a FIFO list and a note-off closes the oldest one.
    """
    tracks: list[list[tuple[int, int, int, int]]] = []
    channels: list[int] = []
    for track in midi.tracks:
        tick = 0
        active: dict[tuple[int, int], list[tuple[int, int]]] = {}
        spans: list[tuple[int, int, int, int]] = []
        counter: dict[int, int] = {}
        for message in track:
            tick += message.time
            channel = getattr(message, "channel", 0)
            if message.type == "note_on" and getattr(message, "velocity", 0) > 0:
                active.setdefault((channel, message.note), []).append((tick, message.velocity))
                counter[channel] = counter.get(channel, 0) + 1
            elif message.type in ("note_off", "note_on"):
                pending = active.get((channel, message.note))
                if pending:
                    start, velocity = pending.pop(0)
                    spans.append((start, tick, message.note, velocity))
        for (channel, pitch), pending in active.items():
            for start, velocity in pending:
                spans.append((start, tick, pitch, velocity))
        tracks.append(spans)
        channels.append(max(counter, key=counter.get) if counter else 0)
    return tracks, channels


def _track_score(spans: list[tuple[int, int, int, int]], channel: int) -> float:
    """Prefer the melodic track that actually fits the 12-key keyboard."""
    if channel == 9:
        return -1.0  # General MIDI percussion channel, never a melody
    in_range = sum(1 for *_, pitch, _ in spans if LOWEST_PITCH <= pitch <= HIGHEST_PITCH)
    return in_range * 2.0 + (10.0 if channel == 0 else 0.0) - len(spans) * 0.1


def fold_pitch(pitch: int) -> int | None:
    """Shift a pitch by whole octaves until it fits C4..B4, else None."""
    while pitch < LOWEST_PITCH:
        pitch += 12
    while pitch > HIGHEST_PITCH:
        pitch -= 12
    return pitch if LOWEST_PITCH <= pitch <= HIGHEST_PITCH else None


def melody_only(notes: list[Note], overlap_s: float = 0.03) -> list[Note]:
    """Reduce a chordal texture to a single melodic line (skyline).

    Notes whose start times fall within ``overlap_s`` of one another are treated
    as a chord and collapsed to their highest pitch. Each kept note is then
    shortened so it ends when the next kept note begins, never below 0.05 s.
    """
    if not notes:
        return []
    ordered = sorted(notes, key=lambda note: note.ts)
    kept: list[Note] = []
    for note in ordered:
        if kept and note.ts - kept[-1].ts <= overlap_s:
            if note.key_id > kept[-1].key_id:
                kept[-1] = Note(kept[-1].ts, note.key_id, kept[-1].duration)
        else:
            kept.append(Note(note.ts, note.key_id, note.duration))
    for index in range(len(kept) - 1):
        gap = kept[index + 1].ts - kept[index].ts
        if kept[index].duration > gap:
            kept[index] = Note(kept[index].ts, kept[index].key_id, max(0.05, gap))
    return kept


def load(path: Path | str, fold: bool = False, melody: bool = False) -> NoteTrack:
    """Parse a MIDI file into seconds, keeping the best melodic track."""
    path = Path(path)
    midi = mido.MidiFile(path)
    tempo_map = build_tempo_map(midi)
    table = TempoTable(tempo_map, midi.ticks_per_beat)
    tracks, channels = _collect_note_spans(midi)
    if not tracks:
        raise ValueError(f"{path} has no note events")

    best = max(range(len(tracks)), key=lambda index: _track_score(tracks[index], channels[index]))
    melodic = tracks[best]
    notes: list[Note] = []
    dropped = 0
    folded = 0
    for start_tick, end_tick, pitch, _velocity in melodic:
        key_pitch = pitch
        if not LOWEST_PITCH <= pitch <= HIGHEST_PITCH:
            if not fold:
                dropped += 1
                continue
            folded_pitch = fold_pitch(pitch)
            if folded_pitch is None:
                dropped += 1
                continue
            key_pitch = folded_pitch
            folded += 1
        start = table.at(start_tick)
        end = table.at(end_tick)
        notes.append(Note(ts=start, key_id=key_pitch - LOWEST_PITCH,
                          duration=max(0.02, end - start)))
    notes.sort(key=lambda note: note.ts)
    if melody:
        notes = melody_only(notes)

    total = max((note.ts + note.duration for note in notes), default=0.0)
    beats_per_bar = _beats_per_bar(midi)
    first_tempo = tempo_map[0][1] if tempo_map else DEFAULT_TEMPO
    return NoteTrack(
        notes=notes,
        bpm=60_000_000 / first_tempo,
        beats_per_bar=beats_per_bar,
        duration=total,
        path=str(path),
        dropped=dropped,
        folded=folded,
        melody=melody,
    )


def _beats_per_bar(midi: mido.MidiFile) -> int:
    for track in midi.tracks:
        for message in track:
            if message.type == "time_signature":
                return int(message.numerator)
    return 4


def describe(track: NoteTrack) -> str:
    lines = [
        f"path: {track.path}",
        f"bpm: {track.bpm:.2f} | beats/bar: {track.beats_per_bar} | duration: {track.duration:.2f} s",
        f"notes: {len(track.notes)} | folded (octave shift): {track.folded} | dropped: {track.dropped} | melody: {'on' if track.melody else 'off'}",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--print", dest="print_all", action="store_true")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--fold", action="store_true", help="Shift out-of-range notes by octaves")
    parser.add_argument("--melody", action="store_true", help="Reduce to a single melodic line (skyline)")
    args = parser.parse_args()
    try:
        track = load(args.path, fold=args.fold, melody=args.melody)
    except Exception as error:  # noqa: BLE001 - CLI reports any parse failure
        print(f"Could not parse {args.path}: {error}")
        return 2
    if not args.print_all:
        print(describe(track))
    if args.print_all:
        print(describe(track))
        for index, note in enumerate(track.notes[: 40]):
            print(f"{index:3d}  ts={note.ts:7.3f}  key={note.key_id:2d}  dur={note.duration:.3f}")
        if len(track.notes) > 40:
            print(f"... {len(track.notes) - 40} more")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
