"""A 模块对外数据结构。

与《分工与计划》第四节保持一致：`HandFrame` 是 A 唯一的对外出口，
B 的 tap.py 与 D 的渲染都只消费它，不允许任何模块自己开摄像头。

这里自带一份定义，好处是 `src/core/vision/` 可以独立导入、独立单测，
不依赖仓库里 `src/core/types.py` 当时是什么状态。若组里决定以
`src/core/types.py` 为唯一真相源，把下面两个 dataclass 原样搬过去即可，
字段名与顺序跟计划书一致，搬过去不会改任何调用方。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# MediaPipe 21 点里五个指尖的下标
FINGER_TIPS = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}


@dataclass
class Hand:
    """单只手的 21 个关键点。

    landmarks : (21, 3) float32，x/y/z 归一化到 [0, 1]（MediaPipe 原始尺度），
                已按使用者视角镜像，下游不要再翻一次。
    handedness: "Left" / "Right"，镜像后已校正为解剖学意义上的手别。
    visibility: (21,) float32 在 [0, 1]。
    score: MediaPipe 对这一只手“确实是手”的整体置信度（handedness 分类分数）。
           把它单独保留下来，下游可以用它给整只手加权/门控；之前的代码把这个
           分数丢掉了，低置信度的手和确定的手被同等对待，是抖动和误判的来源之一。
    world: (21, 3) float32，**以手为中心的米制 3D 坐标**（MediaPipe 的
           hand_world_landmarks）。它不含相机投影，与机位角度无关，是判断
           “手指是否蜷曲下压”最干净的一层信号；老版本/异常帧可能为 None。
    """

    landmarks: np.ndarray
    handedness: str = "Right"
    visibility: np.ndarray = field(default_factory=lambda: np.ones(21, dtype=np.float32))
    score: float = 1.0
    world: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.landmarks = np.asarray(self.landmarks, dtype=np.float32)
        if self.landmarks.shape != (21, 3):
            raise ValueError(f"landmarks 必须是 (21,3)，收到 {self.landmarks.shape}")
        self.visibility = np.asarray(self.visibility, dtype=np.float32)
        if self.visibility.shape != (21,):
            raise ValueError(f"visibility 必须是 (21,)，收到 {self.visibility.shape}")
        # 整体置信度钳制到 [0,1]，避免 MediaPipe 分数异常时污染下游加权
        self.score = float(min(1.0, max(0.0, float(self.score))))
        if self.world is not None:
            self.world = np.asarray(self.world, dtype=np.float32)
            if self.world.shape != (21, 3):
                self.world = None

    def point(self, idx: int) -> np.ndarray:
        return np.asarray(self.landmarks[idx], dtype=np.float64)

    def tip(self, finger: str = "index") -> np.ndarray:
        return self.point(FINGER_TIPS[finger])


@dataclass
class HandFrame:
    """一帧手部结果，A 的全部输出。"""

    ts: float
    hands: list[Hand] = field(default_factory=list)
    # 计划书里的 HandFrame 没有这个字段。用默认值追加不会破坏任何既有代码，
    # 语义是"本帧有点是掉点保持出来的，B 不应把这一帧当作真实敲击"。
    interpolated: bool = False

    def __bool__(self) -> bool:
        return bool(self.hands)

    def __len__(self) -> int:
        return len(self.hands)

    def hand(self, idx: int = 0) -> Hand | None:
        return self.hands[idx] if 0 <= idx < len(self.hands) else None

    def tip(self, finger: str = "index", idx: int = 0) -> np.ndarray | None:
        hand = self.hand(idx)
        return None if hand is None else hand.tip(finger)

    def tips(self, idx: int = 0) -> dict[str, np.ndarray]:
        hand = self.hand(idx)
        if hand is None:
            return {}
        return {name: hand.tip(name) for name in FINGER_TIPS}


def empty_frame(ts: float) -> HandFrame:
    """手不在画面里时该发的东西——不要发 None，下游少一次判空。"""
    return HandFrame(ts=float(ts), hands=[], interpolated=False)
