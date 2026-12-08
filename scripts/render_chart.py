"""Render a MIDI chart to a backing-track wav, offline (no audio device).

Loads the chart, mixes every note from a ``SampleBank`` into a single float32
buffer, normalises to 0.9 peak and writes 44.1 kHz 16-bit mono. Optionally
renders the pitch-preserving slow-speed variants used by practice mode.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.audio.midi import load
from src.core.audio.synth import SampleBank
from src.core.audio.tempo import render_variants

SRATE = 44100
CONFIG_PATH = Path("config/dev.json")
SAMPLE_DIR = Path("assets/samples")
NOTE_GAIN = 0.8
NOTE_VELOCITY = 0.75
PEAK = 0.9


def build_bank(config: dict) -> tuple[SampleBank, str]:
    """Pick real samples when all twelve keys are present, else synthesise."""
    expected = {str(i) for i in range(len(config["key_names"]))}
    present = {p.stem.split("_")[0] for p in SAMPLE_DIR.glob("*.wav")} if SAMPLE_DIR.is_dir() else set()
    if SAMPLE_DIR.is_dir() and expected.issubset(present):
        return SampleBank.from_wav_dir(SAMPLE_DIR, SRATE), str(SAMPLE_DIR)
    return SampleBank.from_config(config, SRATE), "synthesised"


def mix_track(track, bank: SampleBank, tail: float) -> np.ndarray:
    """Add every note into one buffer, each clipped to the buffer length."""
    frames = int((track.duration + tail) * SRATE)
    out = np.zeros(frames, dtype=np.float32)
    for note in track.notes:
        sample = bank.pick(note.key_id, NOTE_VELOCITY)
        start = int(note.ts * SRATE)
        count = min(len(sample), frames - start)
        if count > 0:
            out[start: start + count] += NOTE_GAIN * sample[:count]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, default=Path("assets/charts/ode.mid"))
    parser.add_argument("--fold", action="store_true")
    parser.add_argument("--melody", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--tail", type=float, default=2.0)
    parser.add_argument("--rates", type=str, default=None, help="e.g. 0.5,0.75,1.0")
    args = parser.parse_args()

    out_path = args.out or Path("assets/tempo") / f"{args.chart.stem}.wav"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    track = load(args.chart, fold=args.fold, melody=args.melody)
    bank, source = build_bank(config)

    audio = mix_track(track, bank, args.tail)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.0:
        audio *= PEAK / peak
    soundfile.write(out_path, audio, SRATE, subtype="PCM_16")

    print(f"chart: {args.chart.name}")
    print(f"notes: {len(track.notes)}")
    print(f"duration: {track.duration:.2f}s")
    print(f"sample source: {source}")
    print(f"output: {out_path} ({out_path.stat().st_size} bytes)")

    if args.rates:
        rates = tuple(float(r) for r in args.rates.split(","))
        for rate, path in render_variants(out_path, out_path.parent, rates).items():
            print(f"variant {rate:.2f}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
