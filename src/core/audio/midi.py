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
    """Convert an absolute tick to seconds through the tempo map."""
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


def _collect_note_spans(midi: mido.MidiFile) -> list[list[tuple[int, int, int, int]]]:
    """Per track: ``(start_tick, end_tick, pitch, velocity)`` spans."""
    tracks: list[list[tuple[int, int, int, int]]] = []
    for track in midi.tracks:
        tick = 0
        active: dict[int, tuple[int, int]] = {}
        spans: list[tuple[int, int, int, int]] = []
        for message in track:
            tick += message.time
            if message.type == "note_on" and message.velocity > 0:
                active[message.note] = (tick, message.velocity)
            elif message.type == "note_off" or (message.type == "note_on" and message.velocity == 0):
                if message.note in active:
                    start, velocity = active.pop(message.note)
                    spans.append((start, tick, message.note, velocity))
        for pitch, (start, velocity) in active.items():
            spans.append((start, tick, pitch, velocity))
        tracks.append(spans)
    return tracks


def load(path: Path | str) -> NoteTrack:
    """Parse a MIDI file into seconds, keeping only the busy melodic track."""
    path = Path(path)
    midi = mido.MidiFile(path)
    tempo_map = build_tempo_map(midi)
    tracks = _collect_note_spans(midi)
    if not tracks:
        raise ValueError(f"{path} has no note events")

    melodic = max(tracks, key=len)
    notes: list[Note] = []
    dropped = 0
    for start_tick, end_tick, pitch, _velocity in melodic:
        if not LOWEST_PITCH <= pitch <= HIGHEST_PITCH:
            dropped += 1
            continue
        start = tick_to_seconds(start_tick, tempo_map, midi.ticks_per_beat)
        end = tick_to_seconds(end_tick, tempo_map, midi.ticks_per_beat)
        notes.append(Note(ts=start, key_id=pitch - LOWEST_PITCH, duration=max(0.02, end - start)))
    notes.sort(key=lambda note: note.ts)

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
        f"notes: {len(track.notes)} | dropped (out of C4..B4): {track.dropped}",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--print", dest="print_all", action="store_true")
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args()
    try:
        track = load(args.path)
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
