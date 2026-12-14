"""Data shared by vision, audio, judging, and the game UI."""
from dataclasses import dataclass


@dataclass
class Landmark:
    x: float
    y: float
    z: float


@dataclass
class Hand:
    landmarks: list[Landmark]
    handedness: str
    visibility: float


@dataclass
class HandFrame:
    ts: float
    hands: list[Hand]


@dataclass
class TapEvent:
    ts: float
    finger: int
    key_id: int
    velocity: float
    confidence: float


@dataclass
class Note:
    ts: float
    key_id: int
    duration: float


@dataclass
class Judgement:
    note_id: int
    key_id: int
    grade: str
    delta_ms: float
