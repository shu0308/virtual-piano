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
    # 与机位角度无关的下压深度（毫米，来自手部 3D 世界坐标的掌面法向投影）。
    # 为 None 时检测器退回上面的“图像纵坐标 × depth_scale_mm”口径。
    press_mm: float | None = None

    @property
    def is_trustworthy(self) -> bool:
        return not self.interpolated and min(self.visibility, self.presence) >= 0.5


@dataclass
class Hand:
    landmarks: list[Landmark]
    side: str
    score: float = 1.0
    interpolated: bool = False
    # 这一帧里“第几只手”的稳定标识（h0/h1…），由 A 侧 `HandTracker.detect` 按帧内序号赋。
    # 双手被标成同一侧时（MediaPipe 实测会这样），侧别不足以区分两只手，跟踪器/去重
    # 必须以槽位为 key；为 None 表示没有槽位，下游退回 side，行为与改动前一致。
    slot: str | None = None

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
    # 事件来自哪只手的槽位（见 `Hand.slot`）。`hand` 仍是解剖学手别，供下游显示；
    # 槽位只用于“同一只手”的内部去重（掌心下压抑制），不改变手别语义。
    slot: str | None = None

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
