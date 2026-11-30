"""Clock behaviour: precision, monotonicity and the start-up epoch."""

import time

import pytest

from src.core.audio.clock import AudioClock


def test_not_started_reports_zero():
    clock = AudioClock(44100)
    assert clock.now() == 0.0
    assert clock.wall_now() is None
    assert clock.started is False


def test_tick_accumulates_exactly():
    clock = AudioClock(44100)
    for _ in range(1000):
        clock.tick(256)
    assert clock.now() == pytest.approx(1000 * 256 / 44100)


def test_epoch_matches_first_tick():
    clock = AudioClock(8000)
    before = time.monotonic()
    clock.tick(800)
    after = time.monotonic()
    wall = clock.wall_now()
    assert wall is not None
    # wall_now() is the epoch plus the produced audio time; the epoch itself
    # must fall inside the interval of the first tick.
    epoch = wall - clock.now()
    assert before <= epoch <= after


def test_monotonic_under_ticks():
    clock = AudioClock(48000)
    samples = []
    for _ in range(50):
        clock.tick(480)
        samples.append(clock.now())
    assert samples == sorted(samples)


def test_wall_now_advances_with_audio_time():
    clock = AudioClock(1000)
    clock.tick(1000)
    first = clock.wall_now()
    clock.tick(1000)
    second = clock.wall_now()
    assert first is not None and second is not None
    assert second - first == pytest.approx(1.0)


def test_reset_clears_state():
    clock = AudioClock(1000)
    clock.tick(500)
    clock.reset()
    assert clock.now() == 0.0
    assert clock.wall_now() is None
    assert clock.started is False


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        AudioClock(0)
    clock = AudioClock(44100)
    with pytest.raises(ValueError):
        clock.tick(-1)
