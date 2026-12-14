"""敲击判定链路与多指高亮的单元测试（离线合成数据，不需要摄像头）。

覆盖：
- 悬停不触发、正常敲击触发、键床上沿触发、键缝不跳变；
- 启用指集合（detector.active_fingers）生效；
- 手掌整体下压时只保留一个事件；相邻指尖同键去重；
- 食指按下 → 换中指按下时，高亮跟随切换。
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from scripts.vision_demo import FingertipFocus, draw_overlay
from src.app.keyboard import KeyboardLayout as PaperLayout
from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import FINGERS, TIP_INDEX, Hand, HandFrame, Landmark
from src.core.tap_detector import TapDetector
from src.core.vision import VisionSmoother
from src.core.vision.schema import FINGER_TIPS, Hand as VisionHand, HandFrame as VisionHandFrame

ROOT = Path(__file__).resolve().parents[1]
DT = 1.0 / 30.0


def _landmarks(tips: dict[str, tuple[float, float, int | None]]) -> list[Landmark]:
    marks = [Landmark(0.5, 0.5) for _ in range(21)]
    for finger, (x, y, key) in tips.items():
        mark = marks[TIP_INDEX[finger]]
        mark.x, mark.y, mark.key_id = float(x), float(y), key
        mark.depth_scale_mm = 400.0
    return marks


def _frame(t: float, tips: dict[str, tuple[float, float, int | None]],
           side: str = "right") -> HandFrame:
    return HandFrame(timestamp=float(t), hands=[Hand(_landmarks(tips), side)])


def _feed(detector: TapDetector, frames: list[HandFrame]):
    events = []
    for frame in frames:
        events.extend(detector.process(frame))
    return events


def _hover_frames(t0: float, tips: dict[str, tuple[float, float, int | None]],
                  count: int = 5):
    return [_frame(t0 + index * DT, tips) for index in range(count)]


class TapDetectionTest(unittest.TestCase):
    def test_hover_does_not_trigger(self) -> None:
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"index": (0.50, 0.50, 5)})
        t += 5 * DT
        # 只在 1.6mm 内轻微浮动，低于 8mm 深度阈值与 90mm/s 速度阈值
        for value in (0.500, 0.504, 0.500, 0.504, 0.500, 0.504, 0.500, 0.504):
            frames.append(_frame(t, {"index": (0.50, value, 5)}))
            t += DT
        self.assertEqual(_feed(detector, frames), [])

    def test_normal_tap_triggers(self) -> None:
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"index": (0.50, 0.50, 5)})
        t += 5 * DT
        for y in (0.521, 0.541, 0.521, 0.500):
            frames.append(_frame(t, {"index": (0.50, y, 5)}))
            t += DT
        events = _feed(detector, frames)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].key, 5)
        self.assertEqual(events[0].finger, "index")

    def test_single_frame_fast_tap_at_low_fps(self) -> None:
        # 低处理帧率（15fps）时一次快速敲击可能只被采到 1 帧；
        # min_press_frames 仍要求 2 帧就会“几乎不响”。
        config = replace(DETECTOR_CONFIG, active_fingers=("index",),
                         min_press_frames=1)
        detector = TapDetector(config, calibrated=True)
        step = 1.0 / 15.0
        frames = [_frame(index * step, {"index": (0.50, 0.50, 5)}) for index in range(5)]
        t = 5 * step
        frames.append(_frame(t, {"index": (0.50, 0.56, 5)}))  # 一帧压到 24mm
        frames.append(_frame(t + step, {"index": (0.50, 0.50, 5)}))  # 下一帧已回弹
        events = _feed(detector, frames)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].key, 5)

    def test_hold_without_release_triggers_once(self) -> None:
        # 钢琴里手指按完常停在键上；旧逻辑只等回弹，会一直接不到事件。
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"index": (0.50, 0.50, 5)})
        t += 5 * DT
        frames.append(_frame(t, {"index": (0.50, 0.56, 5)}))
        t += DT
        # 保持压住 12 帧（约 0.4s），期间应在 hold_commit_seconds 后结算一次
        for _ in range(12):
            frames.append(_frame(t, {"index": (0.50, 0.56, 5)}))
            t += DT
        frames.append(_frame(t, {"index": (0.50, 0.50, 5)}))  # 最后抬起
        events = _feed(detector, frames)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].key, 5)

    def test_top_edge_can_start_with_no_key(self) -> None:
        # 触发阈值那一帧指尖还在键床上沿之外（key_id=None），
        # 不能在此时否决整次下压；后续落在键上应正常补票出事件。
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"index": (0.50, 0.50, None)})
        t += 5 * DT
        sequence = [(0.521, None), (0.541, 0), (0.521, 0), (0.500, 0)]
        for y, key in sequence:
            frames.append(_frame(t, {"index": (0.50, y, key)}))
            t += DT
        events = _feed(detector, frames)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].key, 0)

    def test_key_seam_keeps_previous_key(self) -> None:
        paper = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))["keyboard_paper"]
        layout = PaperLayout(paper)
        seam = layout.white_keys[0].right  # 第 1、2 个白键的交界
        # 取黑键下沿以下的区域，避免恰好命中覆盖在键缝上的黑键
        y = (layout.black_keys[0].bottom + layout.bottom) / 2
        self.assertEqual(layout.key_at_stable((seam - 0.2, y), last_key_id=0,
                                              hysteresis_mm=3.0), 0)
        # 刚越过键缝 0.05mm，仍在 3mm 滞回范围内 → 不跳变
        self.assertEqual(layout.key_at_stable((seam + 0.05, y), last_key_id=0,
                                              hysteresis_mm=3.0), 0)
        # 离开滞回范围后才允许切到右邻键（白键 id 顺序为 0,2,4...）
        self.assertEqual(layout.key_at_stable((seam + 3.5, y), last_key_id=0,
                                              hysteresis_mm=3.0), 2)

    def test_only_active_fingers_are_processed(self) -> None:
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"index": (0.4, 0.5, 3), "middle": (0.6, 0.5, 5)})
        t += 5 * DT
        for y in (0.521, 0.541, 0.521, 0.500):
            frames.append(_frame(t, {"index": (0.4, 0.5, 3), "middle": (0.6, y, 5)}))
            t += DT
        self.assertEqual(_feed(detector, frames), [])

    def test_adjacent_fingers_same_key_are_deduplicated(self) -> None:
        config = replace(DETECTOR_CONFIG, active_fingers=("index", "middle"))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        tips = {"index": (0.45, 0.5, 5), "middle": (0.55, 0.5, 5)}
        frames = _hover_frames(t, tips)
        t += 5 * DT
        for y in (0.521, 0.541, 0.521, 0.500):
            frames.append(_frame(t, {"index": (0.45, y, 5), "middle": (0.55, y, 5)}))
            t += DT
        events = _feed(detector, frames)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].key, 5)

    def test_palm_press_collapses_to_one_event(self) -> None:
        config = replace(DETECTOR_CONFIG,
                         active_fingers=("thumb", "index", "middle", "ring", "pinky"),
                         palm_press_fingers=3)
        detector = TapDetector(config, calibrated=True)
        base = {finger: (0.3 + 0.1 * index, 0.5, index)
                for index, finger in enumerate(FINGERS)}
        t = 0.0
        frames = _hover_frames(t, base)
        t += 5 * DT
        for y in (0.521, 0.541, 0.521, 0.500):
            tips = {finger: (x, y, key) for finger, (x, _y, key) in base.items()}
            frames.append(_frame(t, tips))
            t += DT
        events = _feed(detector, frames)
        self.assertEqual(len(events), 1)  # 手掌整体下压只算一声

    def test_default_active_fingers_include_thumb(self) -> None:
        # 默认必须包含拇指，否则“大拇指出力”根本不会进入检测器。
        self.assertIn("thumb", DETECTOR_CONFIG.active_fingers)

    def test_thumb_tap_triggers(self) -> None:
        config = replace(DETECTOR_CONFIG, active_fingers=("thumb",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"thumb": (0.50, 0.50, 4)})
        t += 5 * DT
        for y in (0.521, 0.541, 0.521, 0.500):
            frames.append(_frame(t, {"thumb": (0.50, y, 4)}))
            t += DT
        events = _feed(detector, frames)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].key, 4)
        self.assertEqual(events[0].finger, "thumb")

    def test_two_finger_chord_is_kept(self) -> None:
        config = replace(DETECTOR_CONFIG,
                         active_fingers=("index", "middle"),
                         palm_press_fingers=3)
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"index": (0.40, 0.5, 3), "middle": (0.60, 0.5, 5)})
        t += 5 * DT
        for y in (0.521, 0.541, 0.521, 0.500):
            frames.append(_frame(t, {"index": (0.40, y, 3), "middle": (0.60, y, 5)}))
            t += DT
        events = _feed(detector, frames)
        self.assertEqual({event.key for event in events}, {3, 5})


class _StubCalibration:
    """只按横坐标返回键号的假标定，用于测试高亮选择器。"""

    def key_at(self, point, last_key_id=None, hysteresis_mm=2.0):
        x = point[0]
        return int(x // 100) if 0 <= point[1] <= 480 else None


def _vision_hand(index_y: float, middle_y: float) -> VisionHand:
    groups = np.zeros((21, 3), dtype=np.float32)
    groups[:, 0] = 0.5
    groups[FINGER_TIPS["index"]] = (0.30, index_y, 0.0)
    groups[FINGER_TIPS["middle"]] = (0.60, middle_y, 0.0)
    return VisionHand(groups, "Right")


class FingertipFocusTest(unittest.TestCase):
    def test_highlight_follows_finger_switch(self) -> None:
        focus = FingertipFocus()
        calib = _StubCalibration()
        # 第 1 帧：食指下压，中指悬停
        frame1 = VisionHandFrame(ts=0.0, hands=[_vision_hand(0.70, 0.50)])
        picked = focus.pick(frame1, calib, 640, 480, "index")
        self.assertEqual(picked[1], "index")
        # 第 2 帧：食指抬起，中指下压
        frame2 = VisionHandFrame(ts=0.1, hands=[_vision_hand(0.50, 0.72)])
        picked = focus.pick(frame2, calib, 640, 480, "middle")
        self.assertEqual(picked[1], "middle")
        # 第 3 帧：没有本帧触发事件，按相对基线仍应选中压得更深的中指
        frame3 = VisionHandFrame(ts=0.2, hands=[_vision_hand(0.52, 0.73)])
        picked = focus.pick(frame3, calib, 640, 480, None)
        self.assertEqual(picked[1], "middle")

    def test_thumb_smoothing_is_more_responsive(self) -> None:
        # 拇指用更高的截止频率 + 不做中值，横向跳变应比默认参数更快跟上。
        def follow(smoother):
            landmarks = np.zeros((21, 3), dtype=np.float32)
            landmarks[:, 0] = 0.5
            landmarks[:, 1] = 0.5
            smoother.process([VisionHand(landmarks.copy(), "Right")], 0.0)
            moved = landmarks.copy()
            moved[FINGER_TIPS["thumb"], 0] = 0.6
            out = smoother.process([VisionHand(moved, "Right")], 1.0 / 30.0)
            return float(out.hands[0].landmarks[FINGER_TIPS["thumb"], 0]) - 0.5

        default = follow(VisionSmoother())
        thumb = follow(VisionSmoother(
            thumb_min_cutoff=100.0, thumb_beta=200.0,
            thumb_y_min_cutoff=200.0, thumb_y_beta=400.0, thumb_median_window=1))
        self.assertGreater(thumb, default + 0.03)

    def test_draw_overlay_puts_focus_ring_where_requested(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        hand_frame = VisionHandFrame(ts=0.0, hands=[_vision_hand(0.50, 0.72)])
        # 把光圈指定在中指指尖对应的像素位置
        focus_px = (int(0.60 * 640), int(0.72 * 480))
        draw_overlay(cv2, frame, hand_frame, None, None, None, 0, {}, focus_tip=focus_px)
        self.assertTrue(np.array_equal(frame[focus_px[1], focus_px[0]], (0, 255, 255)))


class VelocitySoftGateTest(unittest.TestCase):
    """为什么有这一项：旧的`速度 < 60mm/s 直接否决`会漏掉"慢而真的按压"。
    新增的 `velocity_floor_ratio` / `velocity_confidence_weight` 两个开关默认中性
    （1.0 / 0.0 → 与旧行为逐位相同），只在 A/B 配置里打开。"""

    @staticmethod
    def _slow_frames():
        # 每帧下压 0.8mm（≈24mm/s）：慢，但 9 帧走到 7.1mm，远超 6mm 深度阈值
        t = 0.0
        frames = _hover_frames(t, {"index": (0.50, 0.50, 5)})
        t += 5 * DT
        for k in range(1, 10):
            frames.append(_frame(t, {"index": (0.50, 0.50 + k * 0.002, 5)}))
            t += DT
        frames.append(_frame(t, {"index": (0.50, 0.50, 5)}))
        return frames

    def test_default_floor_keeps_the_old_hard_gate(self):
        detector = TapDetector(replace(DETECTOR_CONFIG, active_fingers=("index",)),
                               calibrated=True)
        self.assertEqual(_feed(detector, self._slow_frames()), [])

    def test_floor_ratio_lets_a_slow_press_through(self):
        config = replace(DETECTOR_CONFIG, active_fingers=("index",), velocity_floor_ratio=0.15)
        events = _feed(TapDetector(config, calibrated=True), self._slow_frames())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].key, 5)
        self.assertLess(events[0].peak_velocity, 60.0, msg="这一下本来就慢，旧硬门槛会拦掉")

    def test_velocity_weight_rescales_confidence(self):
        cfg0 = replace(DETECTOR_CONFIG, active_fingers=("index",), velocity_floor_ratio=0.15)
        cfg1 = replace(cfg0, velocity_confidence_weight=0.15)
        base = _feed(TapDetector(cfg0, calibrated=True), self._slow_frames())[0]
        weighted = _feed(TapDetector(cfg1, calibrated=True), self._slow_frames())[0]
        expected = 0.85 * base.confidence + 0.15 * min(1.0, weighted.peak_velocity / 60.0)
        self.assertAlmostEqual(weighted.confidence, expected, places=6)
        self.assertNotAlmostEqual(weighted.confidence, base.confidence, places=3)


if __name__ == "__main__":
    unittest.main()
