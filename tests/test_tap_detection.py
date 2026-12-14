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
        # 只在 1.6mm 内轻微浮动，低于 4mm 深度阈值；速度下限也挡不住悬停，
        # 因为深度始终没越阈。
        for value in (0.500, 0.504, 0.500, 0.504, 0.500, 0.504, 0.500, 0.504):
            frames.append(_frame(t, {"index": (0.50, value, 5)}))
            t += DT
        self.assertEqual(_feed(detector, frames), [])

    def test_fast_horizontal_slide_does_not_trigger(self) -> None:
        # 纯横向快速滑动：深度始终为 0，即使速度很快也不该触发。
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"index": (0.20, 0.50, 3)})
        t += 5 * DT
        for index in range(1, 7):  # 0.2 → 0.8，约 6 个键宽/200ms
            frames.append(_frame(t, {"index": (0.20 + 0.10 * index, 0.50, 3 + index)}))
            t += DT
        self.assertEqual(_feed(detector, frames), [])

    def test_slow_press_triggers(self) -> None:
        # 慢速下压：约 20mm/s、最终深度约 6mm，旧版 60mm/s 硬门槛会漏掉。
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        frames = _hover_frames(t, {"index": (0.50, 0.50, 5)})
        t += 5 * DT
        y = 0.50
        for _ in range(9):  # 每帧 0.68mm ≈ 20mm/s
            y += 0.0017
            frames.append(_frame(t, {"index": (0.50, y, 5)}))
            t += DT
        frames.append(_frame(t, {"index": (0.50, y, 5)}))  # 按住一帧
        t += DT
        frames.append(_frame(t, {"index": (0.50, 0.50, 5)}))  # 回弹
        events = _feed(detector, frames)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].key, 5)
        self.assertLess(events[0].peak_velocity, DETECTOR_CONFIG.min_down_velocity)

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

    def test_three_fingers_not_suppressed_by_default(self) -> None:
        # 默认 palm_press_fingers=5：拇指+食指+中指三指和弦是真实弹奏，
        # 不应被当成“手掌整体下压”压成一个音。
        self.assertGreaterEqual(DETECTOR_CONFIG.palm_press_fingers, 4)
        config = replace(DETECTOR_CONFIG,
                         active_fingers=("thumb", "index", "middle"))
        detector = TapDetector(config, calibrated=True)
        base = {"thumb": (0.35, 0.50, 4), "index": (0.50, 0.50, 5),
                "middle": (0.65, 0.50, 6)}
        t = 0.0
        frames = _hover_frames(t, base)
        t += 5 * DT
        for y in (0.521, 0.541, 0.500):
            tips = {finger: (x, y, key) for finger, (x, _y, key) in base.items()}
            frames.append(_frame(t, tips))
            t += DT
        events = _feed(detector, frames)
        self.assertEqual(sorted(event.key for event in events), [4, 5, 6])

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


class MultiFingerRecallTest(unittest.TestCase):
    """多指和弦召回：真实敲击的行程只有 2~3mm，旧阈值几乎必然漏响。"""

    @staticmethod
    def _palm_frame(t: float, tips: dict[str, tuple[float, int | None, float]],
                    palm_dy_mm: float = 0.0, visibility: float = 1.0) -> HandFrame:
        """tips: finger -> (x, key, depth_mm)。depth 是相对掌心的下压量。

        palm_dy_mm 模拟整只手一起上下移动：它同时改变指尖的绝对高度，
        但不会改变“指尖相对掌心”的下压量，正好用来区分两种深度口径。
        """
        marks = [Landmark(0.5, 0.5) for _ in range(21)]
        for finger, (x, key, depth) in tips.items():
            mark = marks[TIP_INDEX[finger]]
            mark.x = float(x)
            mark.key_id = key
            mark.depth_scale_mm = 400.0
            mark.visibility = visibility
            mark.y = 0.5 + (palm_dy_mm + depth) / 400.0
            mark.relative_y = depth / 400.0
        return HandFrame(timestamp=float(t), hands=[Hand(marks, "right")])

    def test_shallow_chord_emits_all_three_keys(self) -> None:
        # 三指和弦、每指只压 3.0~3.6mm（≈ 真实落纸行程）。
        # 旧版 4mm 阈值下这种和弦是 0 发声，新版应三指各出一声。
        config = replace(DETECTOR_CONFIG, active_fingers=("thumb", "index", "middle"))
        detector = TapDetector(config, calibrated=True)
        tips = {"thumb": (0.35, 4, 0.0), "index": (0.50, 5, 0.0), "middle": (0.65, 6, 0.0)}
        events, t = [], 0.0
        for _ in range(6):
            events += detector.process(self._palm_frame(t, tips))
            t += DT
        for depth in (3.0, 3.6, 3.4):
            tips = {finger: (x, key, depth) for finger, (x, key, _d) in tips.items()}
            events += detector.process(self._palm_frame(t, tips))
            t += DT
        for _ in range(2):
            tips = {finger: (x, key, 0.0) for finger, (x, key, _d) in tips.items()}
            events += detector.process(self._palm_frame(t, tips))
            t += DT
        self.assertEqual(sorted(event.key for event in events), [4, 5, 6])

    def test_wrist_up_finger_down_uses_palm_relative_depth(self) -> None:
        # 手腕抬起 4mm、手指相对掌心下压 3mm：绝对高度反而比悬停时更高，
        # 只看绝对深度会判成“没按”。开启 palm_relative 后应正常发声。
        tips = {"index": (0.50, 5, 0.0)}
        t = 0.0
        events = []
        detector = TapDetector(replace(DETECTOR_CONFIG, active_fingers=("index",)),
                               calibrated=True)
        for _ in range(6):
            events += detector.process(self._palm_frame(t, tips, palm_dy_mm=0.0))
            t += DT
        for depth in (2.4, 3.0, 2.4):
            events += detector.process(
                self._palm_frame(t, {"index": (0.50, 5, depth)}, palm_dy_mm=-4.0))
            t += DT
        for _ in range(2):
            events += detector.process(
                self._palm_frame(t, {"index": (0.50, 5, 0.0)}, palm_dy_mm=-4.0))
            t += DT
        self.assertEqual([event.key for event in events], [5])

        # 关掉相对深度后同样输入不该触发，证明上面确实来自“相对掌心”口径
        detector = TapDetector(
            replace(DETECTOR_CONFIG, active_fingers=("index",), palm_relative=False),
            calibrated=True)
        events, t = [], 0.0
        for _ in range(6):
            events += detector.process(self._palm_frame(t, tips, palm_dy_mm=0.0))
            t += DT
        for depth in (2.4, 3.0, 2.4):
            events += detector.process(
                self._palm_frame(t, {"index": (0.50, 5, depth)}, palm_dy_mm=-4.0))
            t += DT
        self.assertEqual(events, [])

    def test_lost_release_frames_still_sound(self) -> None:
        # 快速敲击只被拍到 2 帧（< hold_commit_seconds），随后回弹帧 visibility 掉线。
        # 旧逻辑会直接把整次按压丢掉 → “按下去了却没声音”。
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t, events = 0.0, []
        for _ in range(6):
            events += detector.process(self._palm_frame(t, {"index": (0.50, 5, 0.0)}))
            t += DT
        for _ in range(2):
            events += detector.process(self._palm_frame(t, {"index": (0.50, 5, 5.0)}))
            t += DT
        for _ in range(4):  # 回弹期指尖全部被判为不可见
            events += detector.process(
                self._palm_frame(t, {"index": (0.50, 5, 2.0)}, visibility=0.1))
            t += DT
        self.assertEqual([event.key for event in events], [5])

    def test_marked_key_suppresses_duplicate(self) -> None:
        # 麦克风辅助已经为这个键发声后，视觉链路同一次按压不应再响一次。
        config = replace(DETECTOR_CONFIG, active_fingers=("index",))
        detector = TapDetector(config, calibrated=True)
        t = 0.0
        for _ in range(6):
            detector.process(self._palm_frame(t, {"index": (0.50, 5, 0.0)}))
            t += DT
        detector.mark_key_tapped(5, t)
        events = []
        for _ in range(2):
            events += detector.process(self._palm_frame(t, {"index": (0.50, 5, 5.0)}))
            t += DT
        for _ in range(2):
            events += detector.process(self._palm_frame(t, {"index": (0.50, 5, 0.0)}))
            t += DT
        self.assertEqual(events, [])


class SideFingerTest(unittest.TestCase):
    """无名指/小指/拇指：必须能进入判定、能点亮键、能触发发声。"""

    @staticmethod
    def _palm_frame(t: float, tips: dict[str, tuple[float, int | None, float]]) -> HandFrame:
        """tips: finger -> (x, key, depth_mm)，深度相对掌心。"""
        marks = [Landmark(0.5, 0.5) for _ in range(21)]
        for finger, (x, key, depth) in tips.items():
            mark = marks[TIP_INDEX[finger]]
            mark.x = float(x)
            mark.key_id = key
            mark.depth_scale_mm = 400.0
            mark.y = 0.5 + depth / 400.0
            mark.relative_y = depth / 400.0
        return HandFrame(timestamp=float(t), hands=[Hand(marks, "right")])

    def _tap(self, tips: dict[str, tuple[float, int, float]], frames: int = 3):
        detector = TapDetector(DETECTOR_CONFIG, calibrated=True)
        hover = {finger: (x, key, 0.0) for finger, (x, key, _d) in tips.items()}
        events, t = [], 0.0
        for _ in range(6):
            events += detector.process(self._palm_frame(t, hover))
            t += DT
        for _ in range(frames):
            events += detector.process(self._palm_frame(t, tips))
            t += DT
        for _ in range(2):
            events += detector.process(self._palm_frame(t, hover))
            t += DT
        return events

    def test_default_active_fingers_include_ring_and_pinky(self) -> None:
        # 旧默认只开拇指/食指/中指 → 无名指、小指在判定层就被过滤掉
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            self.assertIn(finger, DETECTOR_CONFIG.active_fingers)

    def test_ring_and_pinky_trigger_notes(self) -> None:
        events = self._tap({
            "ring": (0.62, 7, 3.4),
            "pinky": (0.78, 8, 3.2),
        })
        self.assertEqual(sorted(event.key for event in events), [7, 8])

    def test_pinky_lower_threshold_than_index(self) -> None:
        # 2.6mm：小指阈值 3.0×0.76=2.28 应触发；食指阈值仍是 3.0 不该触发
        events = self._tap({
            "index": (0.45, 5, 2.6),
            "pinky": (0.78, 9, 2.6),
        }, frames=3)
        self.assertEqual([event.key for event in events], [9])

    def test_thumb_uses_scaled_threshold(self) -> None:
        # 拇指阈值 3.0×0.82=2.46mm：2.8mm 的拇指敲击应出声
        events = self._tap({"thumb": (0.30, 3, 2.8)})
        self.assertEqual([event.key for event in events], [3])

    def test_short_finger_still_blocked_when_too_shallow(self) -> None:
        # 控制误响：小指 1.4mm 的轻微抖动仍不应触发（阈值 2.28mm）
        events = self._tap({"pinky": (0.78, 9, 1.4)})
        self.assertEqual(events, [])


class FingerCouplingTest(unittest.TestCase):
    """相邻手指的被动联动：跟随指不出声，真实和弦仍然全部保留。"""

    @staticmethod
    def _frame(t: float, tips: dict[str, tuple[float, int, float]],
               palm_dy_mm: float = 0.0) -> HandFrame:
        """tips 中的 depth 是相对掌心的下压量；palm_dy_mm 是整只手的被动位移。"""
        marks = [Landmark(0.5, 0.5) for _ in range(21)]
        for finger, (x, key, relative_depth) in tips.items():
            mark = marks[TIP_INDEX[finger]]
            mark.x = float(x)
            mark.key_id = key
            mark.depth_scale_mm = 400.0
            # 指尖总位移 = 整只手位移 + 手指主动下压；相对掌心量只含后者。
            mark.y = 0.5 + (palm_dy_mm + relative_depth) / 400.0
            mark.relative_y = relative_depth / 400.0
        return HandFrame(timestamp=float(t), hands=[Hand(marks, "right")])

    def _run(self, tips: dict[str, tuple[float, int, float]], palm_dy_mm: float):
        detector = TapDetector(DETECTOR_CONFIG, calibrated=True)
        hover = {finger: (x, key, 0.0) for finger, (x, key, _depth) in tips.items()}
        events, t = [], 0.0
        for _ in range(6):
            events += detector.process(self._frame(t, hover))
            t += DT
        # 保持 5 帧，覆盖 hold_commit；被抑制的跟随指也不能在窗口过后补响。
        for _ in range(5):
            events += detector.process(self._frame(t, tips, palm_dy_mm))
            t += DT
        for _ in range(2):
            events += detector.process(self._frame(t, hover))
            t += DT
        return events

    def test_ring_leader_suppresses_passive_pinky(self) -> None:
        # 无名指主动弯曲 4.2mm，小指只主动动 0.4mm；整只手同时下沉 2.2mm，
        # 小指总深度 2.6mm 已越过自身阈值，旧逻辑会误响，现在只保留无名指。
        events = self._run({
            "ring": (0.62, 7, 4.2),
            "pinky": (0.78, 8, 0.4),
        }, palm_dy_mm=2.2)
        self.assertEqual([event.key for event in events], [7])
        self.assertEqual(events[0].finger, "ring")

    def test_middle_leader_suppresses_ring_and_pinky_chain(self) -> None:
        # 中指→无名指→小指的连续带动：小指与中指并不直接相邻，
        # 应通过与“被抑制的无名指”相邻比较，沿联动链追溯到中指。
        events = self._run({
            "middle": (0.50, 6, 4.5),
            "ring": (0.65, 7, 0.5),
            "pinky": (0.80, 8, 0.3),
        }, palm_dy_mm=2.4)
        self.assertEqual([event.key for event in events], [6])
        self.assertEqual(events[0].finger, "middle")

    def test_deep_but_passive_pinky_is_still_suppressed(self) -> None:
        # 小指被带到 8.2mm 总深度（大于主动无名指的 68%），但主动相对量仅
        # 0.2mm：按澄清后的口径仍算被动，不能因为“被带得很深”就发声。
        events = self._run({
            "ring": (0.62, 7, 4.0),
            "pinky": (0.78, 8, 0.2),
        }, palm_dy_mm=8.0)
        self.assertEqual([event.key for event in events], [7])

    def test_soft_but_active_chord_tone_is_kept(self) -> None:
        # 小指 2.4mm 比无名指浅，但已经超过自身阈值、且相对主动量达到主动指
        # 的 60%：这是真实的轻音和弦，不能只按总深度比例把它删掉。
        events = self._run({
            "ring": (0.62, 7, 4.0),
            "pinky": (0.78, 8, 2.4),
        }, palm_dy_mm=0.0)
        self.assertEqual(sorted(event.key for event in events), [7, 8])

    def test_real_three_finger_chord_is_not_suppressed(self) -> None:
        # 三指都主动发力，深度与相对掌心量接近：必须三声全出。
        events = self._run({
            "middle": (0.50, 6, 3.6),
            "ring": (0.65, 7, 3.4),
            "pinky": (0.80, 8, 3.3),
        }, palm_dy_mm=0.0)
        self.assertEqual(sorted(event.key for event in events), [6, 7, 8])

    def test_wrist_down_chord_is_not_suppressed(self) -> None:
        # 手腕整体下压型和弦：各指相对掌心都几乎不动，不能用相对量误伤。
        events = self._run({
            "middle": (0.50, 6, 0.0),
            "ring": (0.65, 7, 0.0),
            "pinky": (0.80, 8, 0.0),
        }, palm_dy_mm=4.0)
        self.assertEqual(sorted(event.key for event in events), [6, 7, 8])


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

    def test_ring_and_pinky_can_take_focus(self) -> None:
        """中指不动、只有无名指/小指在动时，黄色光圈必须转移过去。"""
        focus = FingertipFocus()
        calib = _StubCalibration()
        base = np.zeros((21, 3), dtype=np.float32)
        base[:, 0], base[:, 1] = 0.5, 0.5
        # 第一帧只用来建立各指的悬停基线
        focus.pick(VisionHandFrame(ts=0.0, hands=[VisionHand(base, "Right")]),
                   calib, 640, 480, None)
        hand = base.copy()
        hand[FINGER_TIPS["middle"]] = (0.40, 0.50, 0.0)  # 中指不动
        hand[FINGER_TIPS["ring"]] = (0.62, 0.70, 0.0)  # 只有无名指下沉
        picked = focus.pick(VisionHandFrame(ts=0.1, hands=[VisionHand(hand, "Right")]),
                            calib, 640, 480, None)
        self.assertIsNotNone(picked)
        self.assertEqual(picked[1], "ring")
        self.assertTrue(picked[5], "落在键床内，可用于发声")
        # 无名指回位，小指下沉 → 光圈应跟到小指
        hand2 = hand.copy()
        hand2[FINGER_TIPS["ring"]] = (0.62, 0.50, 0.0)
        hand2[FINGER_TIPS["pinky"]] = (0.78, 0.72, 0.0)
        picked = focus.pick(VisionHandFrame(ts=0.2, hands=[VisionHand(hand2, "Right")]),
                            calib, 640, 480, None)
        self.assertEqual(picked[1], "pinky")

    def test_tip_just_outside_keybed_gets_near_key_for_highlight_only(self) -> None:
        """指尖压在键床下沿外一点点：允许吸附键位点亮，但标记为不可发声。"""
        focus = FingertipFocus(("pinky",), layout=_EdgeLayout())
        hand = np.zeros((21, 3), dtype=np.float32)
        hand[:, 0], hand[:, 1] = 0.5, 0.5
        hand[FINGER_TIPS["pinky"]] = (160 / 640, 212 / 480, 0.0)  # 比键床底 200 低 12mm
        picked = focus.pick(VisionHandFrame(ts=0.0, hands=[VisionHand(hand, "Right")]),
                            _DeskCalibration(), 640, 480, None)
        self.assertIsNotNone(picked)
        self.assertEqual(picked[2], 1)
        self.assertFalse(picked[5], "吸附出来的键只能高亮，不能发声")
        # 离键床太远（60mm）就不该再吸附
        hand[FINGER_TIPS["pinky"]] = (160 / 640, 260 / 480, 0.0)
        self.assertIsNone(focus.pick(
            VisionHandFrame(ts=0.1, hands=[VisionHand(hand, "Right")]),
            _DeskCalibration(), 640, 480, None))


class _EdgeLayout:
    """极简键床布局：x∈[100,300), y∈[100,200)，每 40mm 一个键。"""

    left, top, right, bottom = 100.0, 100.0, 300.0, 200.0

    def key_at_stable(self, point, last_key_id=None, hysteresis_mm=0.0):
        x, y = float(point[0]), float(point[1])
        if self.left <= x < self.right and self.top <= y < self.bottom:
            return int((x - self.left) // 40)
        return None


class _DeskCalibration:
    """把像素直接当毫米的假标定（只用于边缘吸附测试）。"""

    def to_desk(self, points):
        return np.asarray(points, dtype=np.float64)

    def key_at(self, point, last_key_id=None, hysteresis_mm=3.0):
        return None


if __name__ == "__main__":
    unittest.main()
