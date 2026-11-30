"""Synth behaviour: buffer hygiene, voice cap, velocity layers, accent mixing."""

import json

import numpy as np
import pytest

from src.core.audio.synth import SampleBank, Synth, synth_tone
from tests.conftest import CONFIG_PATH


@pytest.fixture(scope="module")
def config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def synth(config) -> Synth:
    return Synth(samplerate=44100, block=256, backend="null", config=config)


def test_bank_covers_every_key(config, synth):
    assert set(synth.bank.layers) == set(range(len(config["key_names"])))
    assert all(len(layers) == 2 for layers in synth.bank.layers.values())


def test_tone_edges_are_silent(synth):
    """A truncated sample must not start or end with a click."""
    buffer = synth.bank.layers[0][0]
    assert abs(float(buffer[0])) < 1e-3
    assert abs(float(buffer[-1])) < 1e-3
    assert np.max(np.abs(buffer)) <= 1.0


def test_tone_is_finite_and_decaying():
    tone = synth_tone(60, 1.0, 44100, brightness=0.8)
    assert np.all(np.isfinite(tone))
    head = float(np.max(np.abs(tone[:4410])))
    tail = float(np.max(np.abs(tone[-4410:])))
    assert head > tail


def test_render_block_is_bounded(synth):
    synth.stop_all()
    for key_id in range(25):
        synth.play(key_id, 1.0)
    block = synth.render_block(256)
    assert block.shape == (256,)
    assert np.all(np.isfinite(block))
    assert float(np.max(np.abs(block))) <= 1.0


def test_voice_cap_limits_polyphony(synth):
    synth.stop_all()
    synth.render_block(256)
    for _ in range(200):
        synth.play(0, 1.0)
    synth.render_block(256)
    assert len(synth._voices) <= synth.voice_cap


def test_velocity_selects_brighter_layer(synth):
    soft = synth.bank.pick(0, 0.0)
    hard = synth.bank.pick(0, 1.0)
    assert soft is not hard
    assert np.allclose(synth.bank.pick(0, 0.0), soft)


def test_accompaniment_is_mixed_and_advances(synth):
    synth.stop_all()
    tone = synth_tone(72, 1.0, 44100, brightness=0.7)
    synth.load_accompaniment(tone)
    block = synth.render_block(256)
    assert float(np.max(np.abs(block))) > 1e-3
    assert synth.accompaniment_position == 256
    synth.clear_accompaniment()
    assert synth._accompaniment is None


# -- batch 1: callback robustness -------------------------------------------

def test_out_of_range_keys_are_rejected(synth):
    synth.stop_all()
    synth.render_block(256)          # flush the pending release
    before = synth.rejected
    synth.play(len(synth.config["key_names"]), 1.0)
    synth.play(-1, 1.0)
    assert synth.rejected == before + 2
    assert len(synth.pending) == 0


def test_stop_all_fades_instead_of_clicking(synth):
    synth.stop_all()
    synth.render_block(256)
    synth.play(0, 1.0)
    baseline = 0.0
    for _ in range(20):
        block = synth.render_block(256).copy()
        baseline = max(baseline, float(np.max(np.abs(np.diff(block)))))
    last = synth.render_block(256).copy()
    synth.stop_all()
    previous = float(last[-1])
    jump = 0.0
    tails = []
    for _ in range(6):
        block = synth.render_block(256).copy()
        jump = max(jump, abs(float(block[0]) - previous))
        previous = float(block[-1])
        tails.append(float(np.max(np.abs(block))))
    assert jump < 0.3 * baseline, f"release step {jump:.4f} vs baseline {baseline:.4f}"
    assert tails[-1] == 0.0, "voices must be silent when the fade completes"
    assert len(synth._voices) == 0


def test_higher_velocity_is_louder(synth):
    peaks = {}
    for velocity in (0.1, 1.0):
        synth.stop_all()
        synth.render_block(256)
        synth.play(0, velocity)
        peak = 0.0
        for _ in range(16):
            peak = max(peak, float(np.max(np.abs(synth.render_block(256)))))
        peaks[velocity] = peak
    assert peaks[1.0] > peaks[0.1] * 1.5


def test_render_block_does_not_allocate(synth):
    import tracemalloc

    synth.stop_all()
    synth.render_block(256)
    for key_id in range(25):
        synth.play(key_id, 0.8)
    synth.render_block(256)

    tracemalloc.start()
    for _ in range(200):
        synth.render_block(256)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 200 * 1024, f"allocated {peak / 1024:.0f} KB in 200 blocks"


def test_callback_budget(synth):
    import time as _time

    synth.stop_all()
    synth.render_block(256)
    for key_id in range(25):
        synth.play(key_id, 1.0)
    synth.render_block(256)

    start = _time.perf_counter()
    for index in range(1000):
        if index % 40 == 0:
            for key_id in range(25):
                synth.play(key_id, 1.0)
        synth.render_block(256)
    per_block_us = (_time.perf_counter() - start) / 1000 * 1e6
    print(f"render_block(256) with voices: {per_block_us:.1f} us/block")
    assert per_block_us < 2000


# -- review fixes ----------------------------------------------------------

def test_note_played_during_release_is_not_swallowed(synth):
    synth.stop_all()
    synth.render_block(256)
    synth.play(0, 1.0)
    for _ in range(8):
        synth.render_block(256)
    synth.stop_all()                     # start a fade with a note ringing
    synth.render_block(256)
    synth.play(4, 1.0)                   # pressed while the fade is in flight
    peak = 0.0
    for _ in range(8):
        peak = max(peak, float(np.max(np.abs(synth.render_block(256)))))
    assert peak > 0.05, "a note queued during a release must still sound"


def test_release_state_is_a_single_snapshot(synth):
    synth.play(0, 1.0)
    synth.render_block(256)
    synth.stop_all()
    assert synth._release is not None
    total = synth._release.total
    assert total >= 1
    synth.render_block(256)
    # Finishing the fade must drop the release object, not leave a zeroed pair.
    for _ in range(8):
        synth.render_block(256)
    assert synth._release is None


# -- batch: sample bank and config robustness ------------------------------

def _write_fake_samples(directory, keys=12, layers=2, seconds=0.3):
    import soundfile

    rate = 44100
    time_axis = np.arange(int(rate * seconds)) / rate
    directory.mkdir(parents=True, exist_ok=True)
    for key_id in range(keys):
        for layer in range(layers):
            tone = 0.4 * np.sin(2 * np.pi * (261.6 * 2 ** (key_id / 12)) * time_axis)
            soundfile.write(directory / f"{key_id}_{layer}.wav",
                            tone.astype(np.float32), rate, subtype="PCM_16")


def test_wav_bank_is_used_when_complete(tmp_path, config):
    _write_fake_samples(tmp_path / "samples", keys=len(config["key_names"]))
    local = json.loads(json.dumps(config))
    local.setdefault("audio", {})["sample_dir"] = str(tmp_path / "samples")
    synth = Synth(backend="null", config=local)
    assert synth.bank_source == str(tmp_path / "samples")
    assert len(synth.bank.layers[0]) == 2
    synth.play(0, 0.8)
    assert float(np.max(np.abs(synth.render_block(256)))) > 0.01


def test_wav_bank_is_ignored_when_incomplete(tmp_path, config):
    _write_fake_samples(tmp_path / "partial", keys=3)
    local = json.loads(json.dumps(config))
    local.setdefault("audio", {})["sample_dir"] = str(tmp_path / "partial")
    synth = Synth(backend="null", config=local)
    assert synth.bank_source == "synthesised"


def test_config_fallback_defaults(config):
    bare = {"key_names": config["key_names"]}
    synth = Synth(backend="null", config=bare)
    assert (synth.samplerate, synth.block, synth.voice_cap) == (44100, 256, 64)
    assert synth.master_gain == 0.8


def test_start_stop_are_idempotent_on_null_backend(config):
    synth = Synth(backend="null", config=config)
    synth.start()
    synth.start()
    synth.stop()
    synth.stop()
    synth.play(0, 0.5)
    assert float(np.max(np.abs(synth.render_block(256)))) >= 0.0
