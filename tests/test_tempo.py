"""Tempo variants: pitch must not move when playback speed does."""

from pathlib import Path
import shutil

import numpy as np
import pytest
import soundfile

from src.core.audio.midi import NoteTrack
from src.core.audio.tempo import RATES, dominant_frequency, render_variants, set_rate, verify_pitch


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture()
def tone(tmp_path: Path) -> Path:
    rate = 44100
    time_axis = np.arange(int(rate * 1.5)) / rate
    data = (0.5 * np.sin(2.0 * np.pi * 440.0 * time_axis)).astype(np.float32)
    path = tmp_path / "tone.wav"
    soundfile.write(path, data, rate)
    return path


@needs_ffmpeg
def test_variants_keep_pitch_and_change_duration(tone: Path, tmp_path: Path):
    variants = render_variants(tone, tmp_path / "out", RATES)
    assert set(variants) == set(RATES)
    for level, path in variants.items():
        assert path.exists()
        data, rate = soundfile.read(path, dtype="float32", always_2d=False)
        assert len(data) / rate == pytest.approx(1.5 / level, abs=0.1)
        assert verify_pitch(tone, path, tolerance_hz=1.0)
        assert abs(dominant_frequency(path) - 440.0) < 2.0


@pytest.fixture
def playback_files(tone):
    """A 1.5 s WAV and its 3 s counterpart for set_rate, independent of the encoder."""
    data, sr = soundfile.read(tone, dtype="float32")
    half = tone.with_name("half_speed.wav")
    soundfile.write(half, np.tile(data, 2), sr)
    return {1.: tone, .5: half}


def test_set_rate_loads_accompaniment_and_scales_chart(playback_files):
    from src.core.audio.synth import Synth
    from src.core.types import Note
    import json

    from tests.conftest import CONFIG_PATH

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    synth = Synth(44100, 256, "null", config)
    chart = NoteTrack(notes=[Note(1.0, 0, 0.5)], bpm=120.0, beats_per_bar=4, duration=1.5, path="x")
    scaled = set_rate(0.5, synth, chart, playback_files)
    assert synth._accompaniment is not None
    assert len(synth._accompaniment.buffer) == 3 * 44100
    assert scaled.notes[0].ts == pytest.approx(2.0)


def test_missing_rate_raises(tone: Path, tmp_path: Path):
    from src.core.audio.synth import Synth
    import json

    from tests.conftest import CONFIG_PATH

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    synth = Synth(44100, 256, "null", config)
    with pytest.raises(KeyError):
        set_rate(0.25, synth, NoteTrack(), {1.0: tone})


# -- batch 3: precise pitch and clean rate switching -----------------------

def test_frequency_estimate_is_sub_hertz(tmp_path: Path):
    rate = 44100
    for target in (443.0, 447.0, 452.0):
        time_axis = np.arange(int(rate * 1.5)) / rate
        data = (0.5 * np.sin(2.0 * np.pi * target * time_axis)).astype(np.float32)
        path = tmp_path / f"{int(target)}.wav"
        soundfile.write(path, data, rate)
        assert abs(dominant_frequency(path) - target) < 0.2


def test_copy_at_original_rate_needs_no_ffmpeg(tone: Path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    variants = render_variants(tone, tone.parent, (1.0,))
    assert variants[1.0].read_bytes() == tone.read_bytes()
    with pytest.raises(RuntimeError, match="ffmpeg"):
        render_variants(tone, tone.parent, (.75,))


@needs_ffmpeg
def test_render_variants_tolerates_source_in_output_dir(tone: Path):
    variants = render_variants(tone, tone.parent, RATES)
    assert variants[1.0].exists()
    assert variants[0.5].exists()


def test_render_variants_rejects_unchained_rate(tone: Path, tmp_path: Path):
    with pytest.raises(ValueError):
        render_variants(tone, tmp_path / "out", (0.25,))


def test_set_rate_fades_and_resets_position(playback_files):
    import json

    from src.core.audio.synth import Synth
    from src.core.types import Note
    from tests.conftest import CONFIG_PATH

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    synth = Synth(44100, 256, "null", config)
    synth.load_accompaniment(playback_files[1.])
    synth.play(0, 1.0)
    synth.render_block(256)
    assert len(synth._voices) > 0

    chart = NoteTrack(notes=[Note(1.0, 0, 0.5)], bpm=120.0, beats_per_bar=4, duration=1.5, path="x")
    assert synth.accompaniment_position == 256
    scaled = set_rate(0.5, synth, chart, playback_files)
    assert synth.accompaniment_position == 0
    assert synth._release is not None            # release started, not an instant cut
    assert scaled.notes[0].ts == pytest.approx(2.0)
