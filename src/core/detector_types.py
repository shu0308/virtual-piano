"""Internal motion and diagnostic types used by the tap detector."""
from dataclasses import dataclass
from enum import Enum

NUM_LANDMARKS = 21
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TIP_INDEX = dict(zip(FINGERS, (4, 8, 12, 16, 20)))


def normalize_side(side: str) -> str:
    side = side.lower()
    if side not in {"left", "right"}:
        raise ValueError(side)
    return side


@dataclass
class Landmark:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0
    presence: float = 1.0
    interpolated: bool = False
    key_id: int | None = None
    # 该点处“图像归一化 y 的 1 个单位”等于多少毫米（由单应性给出）。
    # 检测器用它把像素深度换算成毫米，避免近处/远处灵敏度不一致。
    depth_scale_mm: float = 400.0
    # 相对掌心参考点的纵向坐标（图像归一化单位）。多指/和弦时整只手会一起下沉，
    # 只看“指尖自身的绝对高度”会把行程算少；两者取较大值才能既接住
    # “手腕整体落下”的和弦，也接住“手指弯曲下压”的单音。
    relative_y: float | None = None
    desk_x: float = 0.0  # 标定后纸面横坐标，毫米

    @property
    def is_trustworthy(self) -> bool:
        return not self.interpolated and min(self.visibility, self.presence) >= 0.5


@dataclass
class Hand:
    landmarks: list[Landmark]
    side: str
    score: float = 1.0
    interpolated: bool = False

    def __post_init__(self):
        self.side = normalize_side(self.side)
        if len(self.landmarks) != NUM_LANDMARKS:
            raise ValueError("Expected 21 hand landmarks")

    def tip(self, finger):
        return self.landmarks[TIP_INDEX[finger]]


@dataclass
class HandFrame:
    timestamp: float
    hands: list[Hand]
    interpolated: bool = False

    frame_index: int = 0
    image_width: int = 0
    image_height: int = 0

    def get_hand(self, side):
        side = normalize_side(side)
        return next((hand for hand in self.hands if hand.side == side), None)


@dataclass
class TapEvent:
    key: int
    t_down: float
    t_up: float
    hand: str
    finger: str
    peak_depth: float
    peak_velocity: float
    confidence: float

    @property
    def duration(self):
        return max(0.0, self.t_up - self.t_down)


@dataclass
class Note:
    key: int
    time: float
    duration: float = 0.0


class Judgment(str, Enum):
    PERFECT = "perfect"
    GREAT = "great"
    GOOD = "good"
    MISS = "miss"


@dataclass
class JudgedNote:
    note: Note
    judgment: Judgment
    tap: TapEvent | None = None
    timing_error: float | None = None

    @property
    def hit(self):
        return self.judgment != Judgment.MISS


@dataclass
class SessionResult:
    judgments: list[JudgedNote]
    extra_taps: list[TapEvent]
    counts: dict[Judgment, int]
    total_notes: int
    weighted_score: float
    accuracy: float
    max_combo: int
    final_combo: int
