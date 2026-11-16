"""Low-latency synthesized piano tones for the desktop practice modes."""

from queue import Empty, SimpleQueue
import re

import numpy as np
import sounddevice as sd

PITCHES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def frequency(note: str) -> float:
    match = re.fullmatch(r"([A-G])([#b]?)(-?\d+)", note)
    if match is None:
        raise ValueError(f"无法识别音名：{note}")
    pitch, accidental, octave = match.groups()
    midi = (int(octave) + 1) * 12 + PITCHES[pitch] + {"#": 1, "b": -1, "": 0}[accidental]
    return 440 * 2 ** ((midi - 69) / 12)


def piano_tone(note: str, rate: int) -> np.ndarray:
    seconds = 0.72
    t = np.arange(round(seconds * rate)) / rate
    phase = 2 * np.pi * frequency(note) * t
    partials = sum(
        amplitude * np.sin(phase * harmonic) * np.exp(-decay * t)
        for harmonic, amplitude, decay in ((1, .62, 4), (2, .23, 6), (3, .11, 9), (4, .04, 13))
    )
    envelope = np.minimum(t / .008, 1) * np.minimum((seconds - t) / .055, 1)
    return (partials * envelope * .52).astype(np.float32)


class PianoSound:
    def __init__(self, names: list[str]):
        self.stream = None
        self.error = False
        self.pending = SimpleQueue()
        self.voices = []
        try:
            rate = int(sd.query_devices(kind="output")["default_samplerate"])
            self.tones = [piano_tone(name, rate) for name in names]
            self.stream = sd.OutputStream(
                samplerate=rate, channels=1, dtype="float32", latency="low", callback=self.mix
            )
            self.stream.start()
        except sd.PortAudioError:
            self.close()
            self.error = True

    def play(self, key_id: int) -> None:
        if self.stream is not None:
            self.pending.put(key_id)

    def mix(self, outdata, _frames, _time, _status) -> None:
        out = outdata[:, 0]
        out.fill(0)
        while True:
            try:
                key = self.pending.get_nowait()
            except Empty:
                break
            self.voices.append((self.tones[key], 0))
        remaining = []
        for tone, offset in self.voices[-12:]:
            count = min(len(out), len(tone) - offset)
            out[:count] += tone[offset:offset + count]
            if offset + count < len(tone):
                remaining.append((tone, offset + count))
        self.voices = remaining
        np.clip(out, -1, 1, out=out)

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None
