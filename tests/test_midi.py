"""MIDI parsing: tempo map, note_on velocity 0, range filtering, scaling."""

from pathlib import Path

import mido
import pytest

from src.core.audio.midi import NoteTrack, load, scale_rate, tick_to_seconds
from tests.conftest import ROOT


def _write(midi: mido.MidiFile, path: Path) -> Path:
    midi.save(path)
    return path


def test_tempo_map_changes_absolute_time(tmp_path):
    """Two identical gaps are longer after a slower tempo message."""
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))       # 120 BPM
    track.append(mido.Message("note_on", note=60, velocity=90, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, time=480))   # 0.5 s
    track.append(mido.MetaMessage("set_tempo", tempo=1000000, time=0))      # 60 BPM
    track.append(mido.Message("note_on", note=62, velocity=90, time=0))
    track.append(mido.Message("note_off", note=62, velocity=0, time=480))   # 1.0 s
    path = _write(midi, tmp_path / "tempo.mid")

    chart = load(path)
    assert len(chart.notes) == 2
    first, second = chart.notes
    assert first.ts == pytest.approx(0.0, abs=1e-6)
    assert second.ts == pytest.approx(0.5, abs=1e-3)
    assert second.ts - first.ts == pytest.approx(0.5, abs=1e-3)
    assert chart.bpm == pytest.approx(120.0)


def test_note_on_velocity_zero_closes_note(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.Message("note_on", note=64, velocity=80, time=0))
    track.append(mido.Message("note_on", note=64, velocity=0, time=480))
    path = _write(midi, tmp_path / "vel0.mid")

    chart = load(path)
    assert len(chart.notes) == 1
    assert chart.notes[0].duration == pytest.approx(0.5, abs=1e-3)


def test_out_of_range_notes_are_dropped(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    for pitch in (48, 60, 71, 84):
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    path = _write(midi, tmp_path / "range.mid")

    chart = load(path)
    assert [note.key_id for note in chart.notes] == [0, 11]
    assert chart.dropped == 2


def test_busiest_track_wins(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=480)
    drums = mido.MidiTrack()
    melody = mido.MidiTrack()
    midi.tracks.extend([drums, melody])
    drums.append(mido.Message("note_on", note=36, velocity=100, time=0))
    drums.append(mido.Message("note_off", note=36, velocity=0, time=120))
    for pitch in (60, 62, 64):
        melody.append(mido.Message("note_on", note=pitch, velocity=70, time=0))
        melody.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    path = _write(midi, tmp_path / "tracks.mid")

    chart = load(path)
    assert [note.key_id for note in chart.notes] == [0, 2, 4]


def test_scale_rate_stretches_time_and_bpm():
    chart = NoteTrack(notes=[], bpm=120.0, beats_per_bar=4, duration=2.0, path="x")
    from src.core.types import Note

    chart.notes = [Note(0.5, 3, 0.25)]
    slow = chart.scale_rate(0.5)
    assert slow.notes[0].ts == pytest.approx(1.0)
    assert slow.notes[0].duration == pytest.approx(0.5)
    assert slow.duration == pytest.approx(4.0)
    assert slow.bpm == pytest.approx(60.0)
    assert scale_rate(chart, 0.5).notes[0].ts == pytest.approx(1.0)


def test_fixture_chart_is_playable():
    path = ROOT / "fixtures" / "twinkle.mid"
    if not path.exists():
        pytest.skip("fixture missing")
    chart = load(path)
    assert len(chart.notes) >= 7
    assert chart.duration > 1.0
    assert all(0 <= note.key_id <= 11 for note in chart.notes)
    assert chart.notes == sorted(chart.notes, key=lambda note: note.ts)


def test_tick_to_seconds_handles_segments():
    tempo_map = [(0, 500000), (960, 1000000)]
    assert tick_to_seconds(960, tempo_map, 480) == pytest.approx(1.0)
    assert tick_to_seconds(1440, tempo_map, 480) == pytest.approx(2.0)
