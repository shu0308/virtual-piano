"""Audio module: one clock, one stream, sample-accurate playback.

Exports are lazy so `python -m src.core.audio.<module>` does not import the
module twice (which triggers a runpy RuntimeWarning).
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from src.core.audio.clock import AudioClock
    from src.core.audio.midi import NoteTrack, load
    from src.core.audio.synth import SampleBank, Synth

__all__ = ["AudioClock", "NoteTrack", "SampleBank", "Synth", "load"]


def __getattr__(name: str):
    if name == "AudioClock":
        from src.core.audio.clock import AudioClock

        return AudioClock
    if name in ("NoteTrack", "load"):
        from src.core.audio import midi

        return getattr(midi, name)
    if name in ("SampleBank", "Synth"):
        from src.core.audio import synth

        return getattr(synth, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
