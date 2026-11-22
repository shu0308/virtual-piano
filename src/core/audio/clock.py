"""Audio-driven clock.

The audio callback owns the only trustworthy time source in this project: a
monotonically increasing sample counter. Vision timestamps, tap timestamps and
judgement windows all read :meth:`AudioClock.now` instead of the wall clock,
because frame timing jitters by several milliseconds while the sample counter
does not.

The first tick also records the wall-clock epoch. Without it every measurement
is offset by the stream start-up delay, which was measured at roughly 38 ms on
the reference machine, so ``now()`` alone cannot be compared with
``time.monotonic()``.
"""

import argparse
import threading
import time


class AudioClock:
    """Monotonic clock driven by audio callback frame counts."""

    def __init__(self, samplerate: int) -> None:
        if samplerate <= 0:
            raise ValueError("samplerate must be positive")
        self.samplerate = int(samplerate)
        self._frames = 0
        self._epoch: float | None = None
        self._lock = threading.Lock()

    @property
    def started(self) -> bool:
        with self._lock:
            return self._epoch is not None

    def tick(self, frames: int) -> None:
        """Advance the clock. Only the audio callback may call this."""
        if frames < 0:
            raise ValueError("frames must not be negative")
        stamp = time.monotonic()
        with self._lock:
            if self._epoch is None:
                self._epoch = stamp
            self._frames += frames

    def now(self) -> float:
        """Seconds of audio produced since the stream started."""
        with self._lock:
            return self._frames / self.samplerate

    def wall_now(self) -> float | None:
        """Wall-clock estimate of the current audio position, for logs only."""
        with self._lock:
            if self._epoch is None:
                return None
            return self._epoch + self._frames / self.samplerate

    def reset(self) -> None:
        with self._lock:
            self._frames = 0
            self._epoch = None


class _Probe:
    """Collects callback statistics for the self-test."""

    def __init__(self) -> None:
        self.intervals: list[float] = []
        self.underruns = 0
        self._last: float | None = None

    def mark(self, frames: int, samplerate: int) -> None:
        stamp = time.monotonic()
        if self._last is not None:
            self.intervals.append(stamp - self._last)
            expected = frames / samplerate
            if stamp - self._last > expected * 2.0:
                self.underruns += 1
        self._last = stamp


def _run_null(clock: AudioClock, seconds: float, block: int) -> _Probe:
    """Drive the clock from a paced loop, no sound card required."""
    probe = _Probe()
    period = block / clock.samplerate
    deadline = time.monotonic()
    deadline += period
    while clock.now() < seconds:
        clock.tick(block)
        probe.mark(block, clock.samplerate)
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        deadline += period
    return probe


def _run_sounddevice(clock: AudioClock, seconds: float, block: int) -> _Probe:
    import sounddevice as sd

    probe = _Probe()

    def callback(outdata, frames, time_info, status) -> None:
        if status:
            probe.underruns += 1
        clock.tick(frames)
        probe.mark(frames, clock.samplerate)
        outdata.fill(0)

    stream = sd.OutputStream(
        samplerate=clock.samplerate,
        channels=2,
        dtype="float32",
        blocksize=block,
        latency="low",
        callback=callback,
    )
    with stream:
        time.sleep(seconds)
    return probe


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--samplerate", type=int, default=44100)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--backend", choices=("sounddevice", "null"), default="sounddevice")
    args = parser.parse_args()
    if not 0.1 <= args.seconds <= 600:
        parser.error("--seconds must be between 0.1 and 600")

    clock = AudioClock(args.samplerate)
    started = time.monotonic()
    try:
        probe = (
            _run_null(clock, args.seconds, args.block)
            if args.backend == "null"
            else _run_sounddevice(clock, args.seconds, args.block)
        )
    except Exception as error:  # noqa: BLE001 - CLI reports any device failure
        print(f"Could not run the {args.backend} backend: {error}")
        return 2
    wall = time.monotonic() - started

    audio = clock.now()
    epoch = clock.wall_now()
    finished = time.monotonic()
    # Drift compares produced audio time with wall time since the first block.
    drift_ms = (audio - (finished - (epoch - audio))) * 1000 if epoch is not None else 0.0
    intervals = probe.intervals
    mean = sum(intervals) / len(intervals) if intervals else 0.0
    variance = (
        sum((value - mean) ** 2 for value in intervals) / len(intervals) if intervals else 0.0
    )

    print(f"Backend: {args.backend}")
    print(f"Samplerate: {args.samplerate} Hz | block {args.block} ({args.block / args.samplerate * 1000:.1f} ms)")
    print(f"Audio seconds: {audio:.3f} | wall seconds: {wall:.3f} | drift: {drift_ms:+.2f} ms")
    print(f"Callback interval: mean {mean * 1000:.2f} ms | sd {variance ** 0.5 * 1000:.2f} ms"
          f" | max {(max(intervals) * 1000 if intervals else 0):.2f} ms")
    print(f"Callbacks: {len(intervals)} | underruns: {probe.underruns}")

    # Audio time only advances in whole blocks, so a stopped stream can lag the
    # wall clock by up to one buffer. Allow that plus 2 ms of real drift.
    tolerance_ms = 2.0 + args.block / args.samplerate * 1000
    if probe.underruns:
        print("Clock target not met: underruns detected.")
        return 1
    if abs(drift_ms) > tolerance_ms:
        print(f"Clock target not met: drift above {tolerance_ms:.1f} ms.")
        return 1
    print(f"Clock target met (tolerance {tolerance_ms:.1f} ms).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
