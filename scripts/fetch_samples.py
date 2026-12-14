"""Build the 12-key sample bank from the CC0 VCSL Steinway B piano.

VCSL samples a minor third apart (C, D, E, F#, G#, A#), so half of the twelve
chromatic keys are produced by resampling the nearest recorded note. That is the
same trick every sampled instrument uses; the shift never exceeds one semitone.

Output: `assets/samples/<key_id>_<layer>.wav`, mono 44.1 kHz 16-bit, 2.5 s,
peak-normalised. Layer 0 is soft (vl2), layer 1 is bright (vl4).

Requires network access; the full download is about 60 MB. Use --selftest to
exercise the conversion path offline.
"""

import argparse
from pathlib import Path
import tempfile
import time
import urllib.parse
import urllib.request

import numpy as np
import soundfile

BASE_URL = ("https://raw.githubusercontent.com/sgossner/VCSL/master/"
            "Chordophones/Zithers/Grand%20Piano%2C%20Steinway%20B/NoSus/")
# VCSL records these pitches in this octave; everything else is pitch-shifted.
RECORDED = {"C4": 60, "D4": 62, "E4": 64, "F#4": 66, "G#4": 68, "A#4": 70}
LAYERS = {0: "vl2", 1: "vl4"}
TARGET_KEYS = list(range(60, 72))          # C4..B4
SAMPLERATE = 44100
SECONDS = 2.5
FADE = 0.02


def source_name(pitch_name: str, layer: str) -> str:
    return f"JHPiano_NoSus_Close_{pitch_name}_{layer}_rr1.wav"


def download(destination: Path, pitch_name: str, layer: str) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 100_000:
        return destination
    name = source_name(pitch_name, layer)
    url = BASE_URL + urllib.parse.quote(name)
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            print(f"  {pitch_name} {layer} (try {attempt}) ...", flush=True)
            with urllib.request.urlopen(url, timeout=180) as response:
                destination.write_bytes(response.read())
            return destination
        except Exception as error:  # noqa: BLE001 - network flakiness is expected
            last_error = error
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"could not download {name}: {last_error}")


def convert(source: Path, target_pitch: int, output: Path) -> Path:
    """Resample to the target pitch, trim, fade and normalise."""
    data, rate = soundfile.read(source, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if rate != SAMPLERATE:
        positions = np.arange(int(len(mono) * SAMPLERATE / rate)) * rate / SAMPLERATE
        mono = np.interp(positions, np.arange(len(mono)), mono).astype(np.float32)
    source_pitch = _nearest_recorded_pitch(target_pitch)
    ratio = 2.0 ** ((target_pitch - source_pitch) / 12.0)
    if abs(ratio - 1.0) > 1e-6:
        length = int(len(mono) / ratio)
        positions = np.arange(length) * ratio
        mono = np.interp(positions, np.arange(len(mono)), mono).astype(np.float32)
    mono = mono[: int(SECONDS * SAMPLERATE)]
    fade = int(FADE * SAMPLERATE)
    if len(mono) > 2 * fade:
        mono[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        mono[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
    peak = float(np.max(np.abs(mono))) or 1.0
    mono = (mono / peak * 0.9).astype(np.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(output, mono, SAMPLERATE, subtype="PCM_16")
    return output


def _nearest_recorded_pitch(pitch: int) -> int:
    return min(RECORDED.values(), key=lambda candidate: abs(candidate - pitch))


def build(dest: Path, force: bool = False) -> int:
    with tempfile.TemporaryDirectory() as temp:
        cache = Path(temp)
        for layer_index, layer in LAYERS.items():
            for pitch_name in RECORDED:
                download(cache / f"{pitch_name}_{layer}.wav", pitch_name, layer)
        for key_index, target in enumerate(TARGET_KEYS):
            for layer_index, layer in LAYERS.items():
                name = min(RECORDED, key=lambda candidate: abs(RECORDED[candidate] - target))
                source = cache / f"{name}_{layer}.wav"
                output = dest / f"{key_index}_{layer_index}.wav"
                if output.exists() and not force:
                    continue
                convert(source, target, output)
    write_credits(dest)
    print(f"wrote {len(TARGET_KEYS) * len(LAYERS)} samples to {dest}")
    return 0


def write_credits(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "CREDITS.txt").write_text(
        "Piano samples derived from the Versilian Community Sample Library (VCSL),\n"
        "Grand Piano, Steinway B (NoSus), by Versilian Studios LLC.\n"
        "License: Creative Commons Zero (CC0 1.0) - public domain, no attribution required.\n"
        "Source: https://github.com/sgossner/VCSL\n"
        "Modifications: trimmed to 2.5 s, mono 44.1 kHz 16-bit, peak normalised,\n"
        "and pitch-shifted by at most one semitone to fill the twelve chromatic keys.\n",
        encoding="utf-8",
    )


def selftest() -> int:
    """Exercise conversion offline with a synthetic tone."""
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source = root / "tone.wav"
        rate = SAMPLERATE
        time_axis = np.arange(int(rate * 3.0)) / rate
        soundfile.write(source, (0.5 * np.sin(2 * np.pi * 262.0 * time_axis)).astype(np.float32), rate)
        out = root / "0_0.wav"
        convert(source, 61, out)             # one semitone up
        data, out_rate = soundfile.read(out, dtype="float32", always_2d=False)
        peak = float(np.max(np.abs(data)))
        seconds = len(data) / out_rate
        print(f"selftest: {out_rate} Hz, {seconds:.2f} s, peak {peak:.3f}")
        assert abs(seconds - SECONDS) < 0.05
        assert 0.85 <= peak <= 0.95
    print("selftest ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("assets/samples"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--selftest", action="store_true", help="Run offline without network")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    return build(args.dest, args.force)


if __name__ == "__main__":
    raise SystemExit(main())
