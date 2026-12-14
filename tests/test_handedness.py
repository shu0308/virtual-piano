"""左右手标签与图像/坐标镜像解耦的单元测试。

验收点（任务 1）：
- 未镜像输入、模型输出 Right → 最终标签 right；
- swap_handedness 只交换标签，不影响关键点坐标；
- mirror=True 时图像翻转只用于推理，返回的关键点坐标要反翻转回原图。
"""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.core.vision.hands import HandTracker


class _FakeLandmark:
    def __init__(self, x: float, y: float, z: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = z


class _FakeCategory:
    def __init__(self, name: str, score: float = 0.97) -> None:
        self.category_name = name
        self.score = score


class _FakeResult:
    def __init__(self, label: str) -> None:
        # 21 个关键点，x 从 0.10 到 0.30，便于验证是否被反翻转
        self.hand_landmarks = [
            [_FakeLandmark(0.10 + index * 0.01, 0.50, 0.0) for index in range(21)]
        ]
        self.handedness = [[_FakeCategory(label)]]


class _FakeImage:
    def __init__(self, image_format, data) -> None:
        self.image_format = image_format
        self.data = np.asarray(data)


class _FakeImageFormat:
    SRGB = "SRGB"


class _FakeMp:
    Image = _FakeImage
    ImageFormat = _FakeImageFormat


class _FakeLandmarker:
    """伪造 MediaPipe landmarker：记录收到的图像，返回固定手别。"""

    def __init__(self, label: str) -> None:
        self.label = label
        self.received = None

    def detect_for_video(self, mp_image, timestamp_ms):
        self.received = mp_image
        return _FakeResult(self.label)


def _tracker(label: str, *, mirror: bool, swap: bool):
    tracker = HandTracker(mirror=mirror, swap_handedness=swap)
    landmarker = _FakeLandmarker(label)
    tracker._landmarker = landmarker  # 跳过真实模型加载
    tracker._mp = _FakeMp
    return tracker, landmarker


class HandednessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.full((240, 320, 3), 30, dtype=np.uint8)

    def test_unmirrored_right_hand_stays_right(self) -> None:
        # 本机桌面相机的实际情况：输入不镜像，模型输出 Right，最终必须是 right
        tracker, _ = _tracker("Right", mirror=False, swap=False)
        hands = tracker.detect(self.frame, ts=0.0)
        self.assertEqual(len(hands), 1)
        self.assertEqual(hands[0].handedness, "Right")

    def test_swap_flag_only_changes_label(self) -> None:
        tracker, _ = _tracker("Right", mirror=False, swap=True)
        hands = tracker.detect(self.frame, ts=0.0)
        self.assertEqual(hands[0].handedness, "Left")
        # 标签交换不应改动关键点坐标
        self.assertAlmostEqual(float(hands[0].landmarks[0, 0]), 0.10, places=6)
        self.assertAlmostEqual(float(hands[0].landmarks[20, 0]), 0.30, places=6)

    def test_mirror_flip_and_unflip(self) -> None:
        # mirror=True：推理输入确实翻转，但返回坐标要翻回原图，标签不受 mirror 影响
        tracker, landmarker = _tracker("Right", mirror=True, swap=False)
        hands = tracker.detect(self.frame, ts=0.0)
        expected_input = cv2.cvtColor(cv2.flip(self.frame, 1), cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(landmarker.received.data, expected_input)
        # 模型在翻转图上返回 0.10 → 反翻转后原图应为 0.90
        self.assertAlmostEqual(float(hands[0].landmarks[0, 0]), 0.90, places=6)
        self.assertAlmostEqual(float(hands[0].landmarks[20, 0]), 0.70, places=6)
        self.assertEqual(hands[0].handedness, "Right")

    def test_mirror_and_swap_are_independent(self) -> None:
        tracker, _ = _tracker("Right", mirror=True, swap=True)
        hands = tracker.detect(self.frame, ts=0.0)
        self.assertEqual(hands[0].handedness, "Left")
        self.assertAlmostEqual(float(hands[0].landmarks[0, 0]), 0.90, places=6)


if __name__ == "__main__":
    unittest.main()
