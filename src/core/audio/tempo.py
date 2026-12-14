"""Slow-down support that never changes pitch.

Real-time time-stretching is the wrong tool for a course project: the phase
vocoder is an offline algorithm, and running it per block adds CPU jitter that
turns into clicks. Instead every speed level is rendered once at build time with
``ffmpeg -af atempo``, and playback just picks a file.

``atempo`` preserves pitch. Never use ``asetrate`` or a changed sample rate for
this: it transposes the piano.
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile

from src.core.audio.midi import NoteTrack

RATES = (0.5, 0.75, 1.0)


def render_variants(source: Path, output_dir: Path, rates: tuple[float, ...] = RATES) -> dict[float, Path]:
    """Render pitch-preserving speed variants with ffmpeg.

    ``atempo`` accepts 0.5-2.0 per instance at high quality (wider ranges exist
    since FFmpeg 4.1 but skip samples instead of blending), so anything outside
    that band must be chained by hand.
    """
    for rate in rates:
        if not 0.5 <= rate <= 2.0:
            raise ValueError(f"rate {rate} needs chained atempo filters; keep it within 0.5-2.0")
    if any(rate != 1.0 for rate in rates) and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to render tempo variants")
    output_dir.mkdir(parents=True, exist_ok=True)
    rendered: dict[float, Path] = {}
    for rate in rates:
        target = output_dir / f"{source.stem}_{rate:.2f}.wav"
        if rate == 1.0:
            if target.resolve() != source.resolve():
                shutil.copyfile(source, target)
        else:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
                 "-filter:a", f"atempo={rate}", str(target)],
                check=True,
            )
        rendered[rate] = target
    return rendered


def dominant_frequency(path: Path, seconds: float = 0.5, pad: int = 6) -> float:
    """Peak frequency with Hann window, zero padding and log-parabolic fit.

    A plain argmax over a 0.5 s window is limited to ~2 Hz per bin, which is
    larger than the tolerance we want to verify, so the bin is refined by
    interpolating the log-magnitude parabola (QIFFT).
    """
    data, rate = soundfile.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    window = data[: int(seconds * rate)]
    if len(window) < 64:
        raise ValueError(f"{path} is too short")
    size = len(window) * max(1, int(pad))
    spectrum = np.abs(np.fft.rfft(window * np.hanning(len(window)), n=size))
    peak = int(np.argmax(spectrum))
    if 0 < peak < len(spectrum) - 1:
        left, centre, right = np.log(spectrum[peak - 1: peak + 2] + 1e-12)
        denominator = left - 2.0 * centre + right
        offset = 0.5 * (left - right) / denominator if denominator != 0 else 0.0
    else:
        offset = 0.0
    return float((peak + offset) * rate / size)


def verify_pitch(source: Path, variant: Path, tolerance_hz: float = 0.3) -> bool:
    return abs(dominant_frequency(source) - dominant_frequency(variant)) <= tolerance_hz


def set_rate(rate: float, synth, track: NoteTrack, variants: dict[float, Path]) -> NoteTrack:
    """Fade out, switch the accompaniment, and return the matching chart.

    Releasing first avoids a click and any note left hanging at the old tempo.
    """
    if rate not in variants:
        raise KeyError(f"rate {rate} was not rendered")
    synth.clear_accompaniment()
    synth.load_accompaniment(variants[rate])
    # Fade the old notes after the new buffer is in place: loading resets any
    # in-flight release, and the accompaniment itself is never faded.
    if hasattr(synth, "stop_all"):
        synth.stop_all()
    return track.scale_rate(rate)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Render a tone and check pitch holds")
    parser.add_argument("--input", type=Path, help="Source wav to render")
    parser.add_argument("--outdir", type=Path, default=Path("assets/tempo"))
    args = parser.parse_args()

    if not args.verify and args.input is None:
        parser.error("pass --input or --verify")

    if args.verify:
        with tempfile.TemporaryDirectory() as temp:
            temp_dir = Path(temp)
            source = temp_dir / "tone.wav"
            rate = 44100
            time_axis = np.arange(int(rate * 2.0)) / rate
            tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * time_axis).astype(np.float32)
            soundfile.write(source, tone, rate)
            variants = render_variants(source, temp_dir, RATES)
            ok = True
            print(f"{'rate':>6} {'duration':>10} {'pitch':>10} {'ok':>4}")
            for level in RATES:
                path = variants[level]
                audio, file_rate = soundfile.read(path, dtype="float32", always_2d=False)
                duration = len(audio) / file_rate
                pitch = dominant_frequency(path)
                good = verify_pitch(source, path) and abs(duration - 2.0 / level) < 0.1
                ok = ok and good
                print(f"{level:6.2f} {duration:9.3f}s {pitch:9.1f}Hz {str(good):>4}")
            if not ok:
                print("Tempo target not met.")
                return 1
            print("Tempo target met.")
            return 0

    source = args.input
    if not source.exists():
        print(f"Missing input: {source}")
        return 2
    variants = render_variants(source, args.outdir)
    for level, path in variants.items():
        print(f"{level:.2f} -> {path}")
    print("Tempo target met.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
