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
    for key_id in range(12):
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
