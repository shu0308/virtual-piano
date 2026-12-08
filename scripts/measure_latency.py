"""Measure the acoustic round trip of the audio path (report material).

Plays a short chirp through the speakers while recording the microphone, then
cross-correlates the recording with the original. The peak lag is the combined
output + air + input delay, which is what a player actually hears. A trial only
counts when the correlation peak stands well above the noise floor (>= 18 dB,
the threshold used in the MLS latency literature).
"""

import argparse
import statistics
import time

import numpy as np
import sounddevice as sd

DEFAULT_SAMPLERATE = 44100
CHIRP_SECONDS = 0.2
FADE_SECONDS = 0.01
MIN_RATIO_DB = 18.0


def make_chirp(samplerate: int = DEFAULT_SAMPLERATE, gain: float = 0.5) -> np.ndarray:
    """200 ms linear sweep 1 kHz -> 4 kHz with short fades."""
    frames = int(CHIRP_SECONDS * samplerate)
    time_axis = np.arange(frames) / samplerate
    sweep = np.sin(2.0 * np.pi * (1000.0 + (3000.0 / CHIRP_SECONDS) * time_axis / 2.0) * time_axis)
    fade = int(FADE_SECONDS * samplerate)
    envelope = np.ones(frames)
    envelope[:fade] = np.linspace(0.0, 1.0, fade)
    envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    return (gain * sweep * envelope).astype(np.float32)


def cross_correlate(recording: np.ndarray, template: np.ndarray, samplerate: int):
    """Return (delay_seconds, peak_to_median_db)."""
    size = len(recording) + len(template)
    spectrum = np.fft.rfft(recording, n=size) * np.conj(np.fft.rfft(template, n=size))
    correlation = np.fft.irfft(spectrum, n=size)[: len(recording)]
    magnitude = np.abs(correlation)
    peak = int(np.argmax(magnitude))
    floor = float(np.median(magnitude)) + 1e-12
    ratio_db = 20.0 * np.log10(max(float(magnitude[peak]), 1e-12) / floor)
    return peak / samplerate, ratio_db


def run_trial(chirp: np.ndarray, samplerate: int, pad_seconds: float = 0.4) -> tuple[float, float]:
    """Play and record through ONE duplex stream so both share a clock.

    ``sd.playrec`` runs separate input and output streams; on PipeWire they can
    drift by hundreds of milliseconds, which makes the measurement meaningless.
    """
    total = len(chirp) + int(pad_seconds * samplerate)
    total = (total + 255) // 256 * 256          # whole blocks avoid a short tail
    output = np.zeros((total, 1), dtype=np.float32)
    output[: len(chirp), 0] = chirp
    recorded = np.zeros((total, 1), dtype=np.float32)
    position = 0

    def callback(indata, outdata, frames, _time_info, status):
        nonlocal position
        end = min(position + frames, total)
        count = end - position
        outdata[:count] = output[position:end]
        outdata[count:] = 0.0
        recorded[position:end] = indata[:count]
        position = end

    with sd.Stream(samplerate=samplerate, channels=(1, 1), dtype="float32",
                   blocksize=256, latency="low", callback=callback):
        while position < total:
            sd.sleep(10)
    return cross_correlate(recorded[:, 0], chirp, samplerate)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--samplerate", type=int, default=DEFAULT_SAMPLERATE)
    parser.add_argument("--gain", type=float, default=0.5, help="chirp amplitude, 0..1")
    args = parser.parse_args()

    chirp = make_chirp(args.samplerate, max(0.01, min(1.0, args.gain)))
    delays: list[float] = []
    rejected = 0
    print(f"{'trial':>5} {'delay_ms':>9} {'ratio_dB':>9}  verdict")
    try:
        for index in range(args.trials):
            delay, ratio = run_trial(chirp, args.samplerate)
            ok = ratio >= MIN_RATIO_DB
            if ok:
                delays.append(delay * 1000.0)
            else:
                rejected += 1
            print(f"{index:5d} {delay * 1000.0:9.2f} {ratio:9.1f}  {'ok' if ok else 'rejected'}")
            time.sleep(0.05)
    except Exception as error:  # noqa: BLE001 - device problems end the run
        print(f"Could not run the measurement: {error}")
        return 2

    if not delays:
        print("No valid trial: raise the volume, or use a quieter room.")
        return 1

    delays.sort()
    median = statistics.median(delays)
    low = delays[int(len(delays) * 0.25)]
    high = delays[int(len(delays) * 0.75)]
    print()
    print(f"audio_roundtrip_ms: median {median:.2f} | IQR {low:.2f}..{high:.2f} | "
          f"valid {len(delays)}/{args.trials} (rejected {rejected})")
    print("Note: this includes speaker, air and microphone. Compare it with the "
          "end-to-end number measured together with vision and judgement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
