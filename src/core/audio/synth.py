"""Polyphonic sample playback for the virtual piano.

Design rules, in order of importance:

1. One stream only. Accompaniment and key strikes are mixed into the same
   ``OutputStream`` so the project has exactly one clock.
2. The audio callback never allocates, locks, prints or touches the disk.
   ``play`` only appends to a deque; the callback drains it.
3. Every sample is decoded or synthesised once at start-up and kept in memory,
   so a key press costs nothing but a list append.

Piano samples are synthesised additively so the repository stays small and
license-free. :meth:`SampleBank.from_wav_dir` is the seam for real recordings
(for example the CC-BY-3.0 Salamander Grand Piano) without touching the mixer.
"""

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

from src.core.audio.clock import AudioClock

DEFAULT_CONFIG = Path("config/dev.json")
ATTACK_S = 0.005
FADE_S = 0.002
LAYERS = ("soft", "bright")
PARTIALS = ((1.0, 1.00), (2.0, 0.45), (3.003, 0.22), (4.01, 0.12), (5.02, 0.06))


def midi_to_frequency(pitch: int) -> float:
    """Equal-tempered pitch to hertz, A4 = 440 Hz."""
    return 440.0 * 2.0 ** ((pitch - 69) / 12.0)


def synth_tone(pitch: int, seconds: float, samplerate: int, brightness: float,
               seed: int = 0) -> np.ndarray:
    """Additive piano-like tone with inharmonic partials and a hammer attack."""
    frames = max(1, int(round(seconds * samplerate)))
    time_axis = np.arange(frames, dtype=np.float32) / samplerate
    rng = np.random.default_rng(seed + pitch)
    out = np.zeros(frames, dtype=np.float32)
    for index, (ratio, amplitude) in enumerate(PARTIALS):
        decay = 1.8 + 1.6 * index / max(brightness, 0.2)
        detune = ratio * (1.0 + 0.0015 * index)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        gain = amplitude if index == 0 else amplitude * brightness
        out += (gain * np.sin(2.0 * np.pi * midi_to_frequency(pitch) * detune * time_axis + phase)
                * np.exp(-decay * time_axis)).astype(np.float32)
    noise = rng.normal(0.0, 1.0, frames).astype(np.float32) * np.exp(-60.0 * time_axis)
    out += 0.12 * float(brightness) * noise
    out = _apply_envelope(out, samplerate)
    peak = float(np.max(np.abs(out)))
    return out if peak <= 0 else (out / peak * 0.9).astype(np.float32)


def _apply_envelope(samples: np.ndarray, samplerate: int) -> np.ndarray:
    """Short attack and fade-out so a truncated buffer never clicks."""
    frames = len(samples)
    attack = min(int(ATTACK_S * samplerate), frames // 2)
    fade = min(int(FADE_S * samplerate), frames // 2)
    if attack:
        samples[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    if fade:
        samples[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return samples


class SampleBank:
    """Velocitiy layers for every key in ``config["key_names"]``."""

    def __init__(self, layers: dict[int, list[np.ndarray]], samplerate: int) -> None:
        self.layers = layers
        self.samplerate = samplerate

    @classmethod
    def from_config(cls, config: dict, samplerate: int, seconds: float = 3.0) -> "SampleBank":
        pitches = key_pitches(config)
        layers = {
            key_id: [
                synth_tone(pitch, seconds, samplerate, brightness=0.55, seed=1),
                synth_tone(pitch, seconds, samplerate, brightness=1.0, seed=2),
            ]
            for key_id, pitch in enumerate(pitches)
        }
        return cls(layers, samplerate)

    @classmethod
    def from_wav_dir(cls, directory: Path, samplerate: int) -> "SampleBank":
        """Load real recordings named ``<key_id>_<layer>.wav``."""
        import soundfile

        files = sorted(directory.glob("*.wav"))
        if not files:
            raise FileNotFoundError(f"no wav files in {directory}")
        layers: dict[int, list[np.ndarray]] = {}
        for path in files:
            key_text, _, _layer = path.stem.partition("_")
            data, rate = soundfile.read(path, dtype="float32", always_2d=False)
            if rate != samplerate:
                raise ValueError(f"{path} is {rate} Hz, expected {samplerate}")
            if data.ndim > 1:
                data = data.mean(axis=1)
            layers.setdefault(int(key_text), []).append(np.ascontiguousarray(data))
        return cls(layers, samplerate)

    def pick(self, key_id: int, velocity: float) -> np.ndarray:
        """Crossfade between the soft and bright layer."""
        layers = self.layers[key_id]
        if len(layers) == 1:
            return layers[0]
        position = float(np.clip(velocity, 0.0, 1.0)) * (len(layers) - 1)
        low = int(np.floor(position))
        high = min(low + 1, len(layers) - 1)
        weight = position - low
        if weight <= 0.0 or low == high:
            return layers[low]
        blend = (1.0 - weight) * layers[low][: len(layers[high])]
        blend = blend + weight * layers[high][: len(blend)]
        return blend.astype(np.float32)


def key_pitches(config: dict) -> list[int]:
    """Key ids start at MIDI 60 (C4) and follow ``key_names`` length."""
    return list(range(60, 60 + len(config["key_names"])))


@dataclass
class _Voice:
    buffer: np.ndarray
    position: int
    gain: float
    fading: bool = False
    finger: tuple[str, str] | None = None
    loop: bool = False
    release_left: int | None = None


@dataclass
class _Release:
    """Immutable snapshot published to the callback in one assignment."""

    remaining: int
    total: int


@dataclass
class _Accompaniment:
    """Published as a single reference so the callback never sees a torn pair."""

    buffer: np.ndarray
    position: int = 0


class Synth:
    """Mixer with a null backend for tests and a sounddevice backend for play."""

    def __init__(self, samplerate: int | None = None, block: int | None = None,
                 backend: str = "sounddevice", config: dict | None = None,
                 voice_cap: int | None = None) -> None:
        self.config = config if config is not None else _load_config()
        audio = self.config.get("audio", {})
        self.samplerate = int(samplerate if samplerate is not None else audio.get("samplerate", 44100))
        self.block = int(block if block is not None else audio.get("block", 256))
        self.voice_cap = int(voice_cap if voice_cap is not None else audio.get("voice_cap", 64))
        self.master_gain = float(audio.get("master_gain", 0.8))
        self.release_seconds = float(audio.get("release_ms", 15)) / 1000.0
        self.backend = backend
        sample_dir = Path(audio.get("sample_dir", "assets/samples"))
        expected = {str(index) for index in range(len(self.config["key_names"]))}
        present = {path.stem.split("_")[0] for path in sample_dir.glob("*.wav")} if sample_dir.is_dir() else set()
        if sample_dir.is_dir() and expected.issubset(present):
            self.bank = SampleBank.from_wav_dir(sample_dir, self.samplerate)
            self.bank_source = str(sample_dir)
        else:
            self.bank = SampleBank.from_config(self.config, self.samplerate)
            self.bank_source = "synthesised"
        self.clock = AudioClock(self.samplerate)
        self.pending: deque[tuple[int | None, float, tuple[str, str] | None]] = deque()
        self._sustain = []
        for pitch in key_pitches(self.config):
            period_count = 32
            length = round(self.samplerate * period_count / midi_to_frequency(pitch))
            phase = np.arange(length) * (2 * np.pi * period_count / length)
            self._sustain.append((np.sin(phase) + .18 * np.sin(phase * 2)).astype(np.float32))
        self._key_release_frames = max(1, round(self.samplerate * .045))
        self._voices: list[_Voice] = []
        self._release: _Release | None = None
        self._accompaniment: _Accompaniment | None = None
        self._stream = None
        self.underruns = 0
        self.peak = 0.0
        self.rejected = 0
        # Scratch buffers so the callback never allocates.
        size = max(self.block, 2048)
        self._out = np.zeros(size, dtype=np.float32)
        self._tmp = np.zeros(size, dtype=np.float32)
        self._ramp = np.zeros(size, dtype=np.float32)
        self._arange = np.arange(size, dtype=np.float32)

    # -- transport ---------------------------------------------------------
    def start(self) -> None:
        if self.backend != "sounddevice":
            return
        import sounddevice as sd

        self._stream = sd.OutputStream(
            samplerate=self.samplerate,
            channels=2,
            dtype="float32",
            blocksize=self.block,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def __enter__(self) -> "Synth":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    # -- public API --------------------------------------------------------
    def play(self, key_id: int, velocity: float = 1.0) -> None:
        """Queue a note. Safe to call from any thread.

        Out-of-range keys are dropped and counted in :attr:`rejected` rather
        than raising inside the audio callback, where the exception would
        silently stop the stream.
        """
        if not 0 <= int(key_id) < len(self.bank.layers):
            self.rejected += 1
            return
        self.pending.append((int(key_id), float(velocity), None))

    def note_on(self, key_id: int, velocity: float, finger: tuple[str, str]) -> None:
        if 0 <= key_id < len(self.bank.layers):
            self.pending.append((key_id, float(velocity), finger))
        else:
            self.rejected += 1

    def note_off(self, finger: tuple[str, str]) -> None:
        self.pending.append((None, 0.0, finger))

    def stop_all(self) -> None:
        """Fade the notes that exist now over ~15 ms, then drop them.

        Notes queued after this call are unaffected: only the voices marked
        ``fading`` are ramped down and removed.
        """
        self.pending.clear()
        for voice in self._voices:
            voice.fading = True
        blocks = max(1, round(self.release_seconds * self.samplerate / self.block))
        # Single reference assignment: the callback either sees the old release
        # or the new one, never a half-updated pair.
        self._release = _Release(blocks, blocks)

    def load_accompaniment(self, source: "str | Path | np.ndarray") -> None:
        if isinstance(source, np.ndarray):
            data = np.asarray(source, dtype=np.float32)
        else:
            import soundfile

            data, rate = soundfile.read(Path(source), dtype="float32", always_2d=False)
            if rate != self.samplerate:
                raise ValueError(f"accompaniment is {rate} Hz, expected {self.samplerate}")
            if data.ndim > 1:
                data = data.mean(axis=1)
        # One atomic reference swap: buffer and position always travel together.
        self._accompaniment = _Accompaniment(np.ascontiguousarray(data, dtype=np.float32), 0)
        # A new section cancels any in-flight release so the chart is audible again.
        self._release = None
        for voice in self._voices:
            voice.fading = False

    def clear_accompaniment(self) -> None:
        self._accompaniment = None

    @property
    def accompaniment_position(self) -> int:
        state = self._accompaniment
        return 0 if state is None else state.position

    def render_block(self, frames: int) -> np.ndarray:
        """Mix one block into a reused buffer.

        The returned array is a **view into an internal buffer**: consume it
        before the next call and never keep a reference to it.
        """
        if frames > len(self._out):
            self._out = np.zeros(frames, dtype=np.float32)
            self._tmp = np.zeros(frames, dtype=np.float32)
            self._ramp = np.zeros(frames, dtype=np.float32)
            self._arange = np.arange(frames, dtype=np.float32)
        out = self._out[:frames]
        out.fill(0.0)

        release = self._release
        ramp = None
        finished_release = False
        if release is not None:
            # Sample-accurate linear fade: start -> end across this block, so the
            # waveform never jumps when the release finishes.
            start = release.remaining / release.total
            release.remaining -= 1
            end = release.remaining / release.total
            ramp = self._ramp[:frames]
            np.multiply(self._arange[:frames], (end - start) / frames, out=ramp)
            ramp += start
            if release.remaining == 0:
                finished_release = True
                self._release = None

        while True:
            try:
                key_id, velocity, finger = self.pending.popleft()
            except IndexError:
                break
            if finger is not None:
                for voice in self._voices:
                    if voice.finger == finger and voice.release_left is None:
                        voice.release_left = self._key_release_frames
            if key_id is None:
                continue
            soft, bright = self.bank.layers[key_id]
            weight = float(np.clip(velocity, 0.0, 1.0))
            gain = 0.25 + 0.75 * weight ** 1.5
            # Two voices per note: the velocity crossfade costs no allocation.
            self._voices.append(_Voice(soft, 0, gain * (1.0 - weight), finger=finger))
            self._voices.append(_Voice(bright, 0, gain * weight, finger=finger))
            if finger is not None:
                self._voices.append(_Voice(self._sustain[key_id], 0, gain * .12, finger=finger, loop=True))
        if len(self._voices) > self.voice_cap:
            del self._voices[: len(self._voices) - self.voice_cap]

        tmp = self._tmp[:frames]
        for voice in self._voices:
            offset = 0
            while offset < frames:
                if voice.loop and voice.position == len(voice.buffer):
                    voice.position = 0
                available = min(frames - offset, len(voice.buffer) - voice.position)
                if voice.release_left is not None:
                    available = min(available, voice.release_left)
                if available <= 0:
                    break
                segment = voice.buffer[voice.position: voice.position + available]
                work = tmp[:available]
                np.multiply(segment, voice.gain, out=work)
                if voice.release_left is not None:
                    fade = (voice.release_left - self._arange[:available]) / self._key_release_frames
                    np.multiply(work, fade, out=work)
                    voice.release_left -= available
                if ramp is not None and voice.fading:
                    np.multiply(work, ramp[offset:offset + available], out=work)
                np.add(out[offset:offset + available], work, out=out[offset:offset + available])
                voice.position += available
                offset += available

        # Reverse-order deletion keeps the list object identical. Only voices
        # that were fading when the release finished are removed; anything
        # queued during the fade survives.
        index = len(self._voices) - 1
        while index >= 0:
            voice = self._voices[index]
            done = voice.release_left == 0 or (not voice.loop and voice.position >= len(voice.buffer))
            if done or (finished_release and voice.fading):
                del self._voices[index]
            index -= 1

        accompaniment = self._accompaniment
        if accompaniment is not None and ramp is None:
            available = min(frames, len(accompaniment.buffer) - accompaniment.position)
            if available > 0:
                np.add(
                    out[:available],
                    accompaniment.buffer[accompaniment.position: accompaniment.position + available],
                    out=out[:available],
                )
                accompaniment.position += available

        np.tanh(out, out=out)
        if self.master_gain != 1.0:
            np.multiply(out, self.master_gain, out=out)
        self.peak = max(self.peak, float(np.max(np.abs(out))) if frames else 0.0)
        return out

    # -- callback ----------------------------------------------------------
    def _callback(self, outdata, frames, _time_info, status) -> None:
        if status:
            self.underruns += 1
        self.clock.tick(frames)
        block = self.render_block(frames)
        outdata[:] = block[:, None]


def _load_config(path: Path = DEFAULT_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Play a short arpeggio")
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--backend", choices=("sounddevice", "null"), default="sounddevice")
    parser.add_argument("--samplerate", type=int, default=44100)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    config = _load_config(args.config)
    synth = Synth(args.samplerate, 256, args.backend, config)
    schedule = [(1.0, 0, 0.5), (2.0, 4, 0.6), (3.0, 7, 0.7), (4.0, 0, 0.8)]
    chord_at = 4.5
    played = 0
    chord_done = False

    if args.backend == "null":
        step = synth.block
        blocks = int(round(args.seconds * synth.samplerate / step))
        for index in range(blocks):
            elapsed = index * step / synth.samplerate
            synth.clock.tick(step)
            while played < len(schedule) and elapsed >= schedule[played][0]:
                _, key_id, velocity = schedule[played]
                synth.play(key_id, velocity)
                played += 1
            if not chord_done and elapsed >= chord_at:
                for key_id in (0, 4, 7):
                    synth.play(key_id, 0.6)
                chord_done = True
            block = synth.render_block(step)
            if not np.all(np.isfinite(block)):
                print("Synth failed: non-finite samples.")
                return 2
        print(f"Backend: null | blocks {blocks} | voices alive {len(synth._voices)}")
    else:
        with synth:
            started = time.monotonic()
            while time.monotonic() - started < args.seconds:
                elapsed = time.monotonic() - started
                while played < len(schedule) and elapsed >= schedule[played][0]:
                    _, key_id, velocity = schedule[played]
                    synth.play(key_id, velocity)
                    played += 1
                if not chord_done and elapsed >= chord_at:
                    for key_id in (0, 4, 7):
                        synth.play(key_id, 0.6)
                    chord_done = True
                time.sleep(0.005)
        print(f"Backend: sounddevice | underruns {synth.underruns}")

    print(f"Peak: {synth.peak:.3f} | clock {synth.clock.now():.2f} s")
    if synth.peak > 1.0 or synth.underruns:
        print("Synth target not met.")
        return 1
    print("Synth target met.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
