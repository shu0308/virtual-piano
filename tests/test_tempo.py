"""Tempo variants: pitch must not move when playback speed does."""

from pathlib import Path
import shutil

import numpy as np
import pytest
import soundfile

from src.core.audio.midi import NoteTrack
from src.core.audio.tempo import RATES, dominant_frequency, render_variants, set_rate, verify_pitch


pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture()
def tone(tmp_path: Path) -> Path:
    rate = 44100
    time_axis = np.arange(int(rate * 1.5)) / rate
    data = (0.5 * np.sin(2.0 * np.pi * 440.0 * time_axis)).astype(np.float32)
    path = tmp_path / "tone.wav"
    soundfile.write(path, data, rate)
    return path


def test_variants_keep_pitch_and_change_duration(tone: Path, tmp_path: Path):
    variants = render_variants(tone, tmp_path / "out", RATES)
    assert set(variants) == set(RATES)
    for level, path in variants.items():
        assert path.exists()
        data, rate = soundfile.read(path, dtype="float32", always_2d=False)
        assert len(data) / rate == pytest.approx(1.5 / level, abs=0.1)
        assert verify_pitch(tone, path, tolerance_hz=1.0)
        assert abs(dominant_frequency(path) - 440.0) < 2.0


def test_set_rate_loads_accompaniment_and_scales_chart(tone: Path, tmp_path: Path):
    from src.core.audio.synth import Synth
    from src.core.types import Note
    import json

    from tests.conftest import CONFIG_PATH

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    synth = Synth(44100, 256, "null", config)
    chart = NoteTrack(notes=[Note(1.0, 0, 0.5)], bpm=120.0, beats_per_bar=4, duration=1.5, path="x")
    variants = render_variants(tone, tmp_path / "out", RATES)
    scaled = set_rate(0.5, synth, chart, variants)
    assert synth._accompaniment is not None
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


def test_render_variants_tolerates_source_in_output_dir(tone: Path):
    variants = render_variants(tone, tone.parent, RATES)
    assert variants[1.0].exists()
    assert variants[0.5].exists()


def test_render_variants_rejects_unchained_rate(tone: Path, tmp_path: Path):
    with pytest.raises(ValueError):
        render_variants(tone, tmp_path / "out", (0.25,))


def test_set_rate_fades_and_resets_position(tone: Path, tmp_path: Path):
    import json

    from src.core.audio.synth import Synth
    from src.core.types import Note
    from tests.conftest import CONFIG_PATH

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    synth = Synth(44100, 256, "null", config)
    variants = render_variants(tone, tmp_path / "out", RATES)
    synth.play(0, 1.0)
    synth.render_block(256)
    assert len(synth._voices) > 0

    chart = NoteTrack(notes=[Note(1.0, 0, 0.5)], bpm=120.0, beats_per_bar=4, duration=1.5, path="x")
    scaled = set_rate(0.5, synth, chart, variants)
    assert synth.accompaniment_position == 0
    assert synth._release_remaining > 0          # release started, not an instant cut
    assert scaled.notes[0].ts == pytest.approx(2.0)
