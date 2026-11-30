"""MIDI parsing: tempo map, note_on velocity 0, range filtering, scaling."""

from pathlib import Path

import mido
import pytest

from src.core.audio.midi import NoteTrack, load, melody_only, scale_rate, tick_to_seconds
from src.core.types import Note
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


# -- batch 2: parser robustness --------------------------------------------

def test_drum_track_is_never_selected(tmp_path):
    from src.core.audio.midi import _track_score

    midi = mido.MidiFile(ticks_per_beat=480)
    drums = mido.MidiTrack()
    melody = mido.MidiTrack()
    midi.tracks.extend([drums, melody])
    for _ in range(20):
        drums.append(mido.Message("note_on", note=36, velocity=100, channel=9, time=0))
        drums.append(mido.Message("note_off", note=36, velocity=0, channel=9, time=60))
    for pitch in (60, 62):
        melody.append(mido.Message("note_on", note=pitch, velocity=70, time=0))
        melody.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    path = _write(midi, tmp_path / "drums.mid")

    chart = load(path)
    assert [note.key_id for note in chart.notes] == [0, 2]
    assert _track_score([], 9) == -1.0


def test_overlapping_same_pitch_keeps_both_notes(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.Message("note_on", note=60, velocity=80, time=0))
    track.append(mido.Message("note_on", note=60, velocity=90, time=120))   # illegal but common
    track.append(mido.Message("note_off", note=60, velocity=0, time=120))   # closes the first
    track.append(mido.Message("note_off", note=60, velocity=0, time=240))   # closes the second
    path = _write(midi, tmp_path / "overlap.mid")

    chart = load(path)
    assert len(chart.notes) == 2
    assert chart.notes[0].ts == pytest.approx(0.0)
    assert chart.notes[0].duration == pytest.approx(0.25, abs=1e-3)
    assert chart.notes[1].ts == pytest.approx(0.125, abs=1e-3)
    assert chart.notes[1].duration == pytest.approx(0.375, abs=1e-3)


def test_fold_brings_out_of_range_notes_back(tmp_path):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    for pitch in (48, 84, 96):
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
    path = _write(midi, tmp_path / "fold.mid")

    plain = load(path)
    assert plain.dropped == 3 and len(plain.notes) == 0

    folded = load(path, fold=True)
    assert folded.folded == 3 and folded.dropped == 0
    # C3/E6/C7 all fold down to C4 (60) because the keyboard spans one octave
    assert {note.key_id for note in folded.notes} == {0}


def test_fold_pitch_returns_none_when_impossible():
    from src.core.audio.midi import fold_pitch

    assert fold_pitch(48) == 60
    assert fold_pitch(60) == 60
    assert fold_pitch(84) == 60
    assert fold_pitch(59) == 71
    assert fold_pitch(74) == 62


def test_tempo_table_matches_reference():
    from src.core.audio.midi import TempoTable
    import random

    tempo_map = [(0, 500000), (480, 600000), (960, 400000), (1440, 1000000)]
    table = TempoTable(tempo_map, 480)
    random.seed(7)
    for _ in range(100):
        tick = random.randint(0, 3000)
        assert table.at(tick) == pytest.approx(tick_to_seconds(tick, tempo_map, 480), abs=1e-9)


def test_tempo_table_handles_missing_tick_zero():
    from src.core.audio.midi import TempoTable

    table = TempoTable([(480, 600000)], 480)      # first tempo only at beat 1
    assert table.at(0) == pytest.approx(0.0)
    assert table.at(120) == pytest.approx(0.125)  # still 120 BPM before the change
    assert table.at(480) == pytest.approx(0.5)
    assert table.at(600) == pytest.approx(0.65)   # 60 BPM afterwards


# -- batch 3: melody (skyline) reduction -----------------------------------

def test_melody_only_keeps_top_of_chord_and_preserves_order():
    notes = [
        Note(ts=0.0, key_id=0, duration=0.5),   # C
        Note(ts=0.0, key_id=4, duration=0.5),   # E
        Note(ts=0.0, key_id=7, duration=0.5),   # G (top)
        Note(ts=0.6, key_id=2, duration=0.5),   # D
        Note(ts=0.6, key_id=9, duration=0.5),   # A (top)
    ]
    result = melody_only(notes)
    assert len(result) == 2
    assert result[0].ts == pytest.approx(0.0)
    assert result[0].key_id == 7
    assert result[1].ts == pytest.approx(0.6)
    assert result[1].key_id == 9
    assert [note.ts for note in result] == sorted(note.ts for note in result)


def test_melody_only_shortens_overlapping_note_with_floor():
    notes = [
        Note(ts=0.0, key_id=0, duration=1.0),
        Note(ts=0.5, key_id=2, duration=0.5),
    ]
    result = melody_only(notes)
    assert len(result) == 2
    # shortened to end exactly where the next note begins
    assert result[0].duration == pytest.approx(0.5)
    assert result[1].duration == pytest.approx(0.5)  # last note untouched

    tight = [
        Note(ts=0.0, key_id=0, duration=1.0),
        Note(ts=0.04, key_id=2, duration=0.5),
    ]
    result = melody_only(tight)
    # 0.04 s apart but beyond overlap_s: the 0.05 s floor kicks in
    assert result[0].duration == pytest.approx(0.05)


def test_load_melody_skyline_on_ode():
    path = ROOT / "assets" / "charts" / "ode.mid"
    if not path.exists():
        pytest.skip("ode.mid missing")
    chart = load(path, melody=True)
    ts = [note.ts for note in chart.notes]
    assert ts == sorted(ts)
    assert len(ts) == len(set(ts))  # strictly increasing
    for current, following in zip(chart.notes, chart.notes[1:]):
        overlap = (current.ts + current.duration) - following.ts
        assert overlap <= 0.03


def test_load_without_melody_unchanged():
    path = ROOT / "assets" / "charts" / "ode.mid"
    if not path.exists():
        pytest.skip("ode.mid missing")
    chart = load(path)
    assert chart.melody is False
    assert len(chart.notes) == 107  # unchanged by the melody feature
