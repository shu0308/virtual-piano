"""双手被标成同一侧时，“按手记忆”的状态必须靠槽位（`Hand.slot`）分开。

背景
----
MediaPipe 在双手/双人场景会把**两只手都标成同一侧**（录屏里出现过 `Left` + `Left`）。
而所有“按手记忆”的状态原先都以 `handedness` 作 key：

- `vision/smooth.py` 的 OneEuro 滤波状态与中值历史；
- `vision/depth.py` 的掌长滞回、帧间跳变基准、掌心符号、深度平滑；
- `session.py` 的 `_last_tip_key[(手, 手指)]` 键位滞回；
- `tap_detector.py` 的指尖跟踪器 `(手, 手指)`。

两只同侧的手因此共用同一份状态：平滑器把两只手的点拉在一起、掌长在 90/130mm 之间
来回跳并被跳变门连续按 `bad_shape` 拒掉。这是既有设计缺陷。

本文件把修法与回退两条路都钉住：
1. **有槽位**：同侧双手各自一套状态，互不干扰（这就是要的行为）；
2. **没有槽位**：退回 `handedness`，行为与改动前逐帧一致（单只手的路径不能变）。

每个场景都用“有槽位 / 没槽位”两组跑同一个序列：只断言“有槽位时正确”是不够的，
必须同时证明“没槽位时确实会坏”，否则这个 bug 复活时测试也不会红。
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.core.audio.midi import NoteTrack
from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import FINGERS, TIP_INDEX, Hand as DetectorHand
from src.core.detector_types import HandFrame as DetectorHandFrame
from src.core.detector_types import Landmark
from src.core.session import PianoSession
from src.core.tap_detector import TapDetector
from src.core.vision.depth import PalmDepthEstimator, palm_size_mm
from src.core.vision.hands import HandTracker
from src.core.vision.schema import Hand as VisionHand
from src.core.vision.schema import HandFrame as VisionHandFrame
from src.core.vision.schema import hand_key
from src.core.vision.smooth import VisionSmoother
from tools.night.tilt_model import Camera, HandPose, paper_calibration, to_hand_local

ROOT = Path(__file__).resolve().parents[1]
DT = 1.0 / 30.0
REST_ANGLES = (10.0, 15.0, 10.0)


# ---------------------------------------------------------------------------
# 造手：图像口径（平滑/session）与米制世界坐标（3D 深度）
# ---------------------------------------------------------------------------

def world_hand(target_mm: float) -> np.ndarray:
    """合成一只掌长恰好 `target_mm` 的手的 21 点米制世界坐标（单位：米）。"""
    base = to_hand_local(HandPose(angles_deg=REST_ANGLES).world())
    return base * (float(target_mm) / (palm_size_mm(base * 1000.0)))


def vision_hand(x: float, *, slot: str | None, side: str = "Left",
                world: np.ndarray | None = None) -> VisionHand:
    """造一只图像坐标固定在 `(x, 0.5)` 的手；`slot=None` 表示没有槽位。"""
    landmarks = np.zeros((21, 3), dtype=np.float32)
    landmarks[:, 0] = float(x)
    landmarks[:, 1] = 0.5
    return VisionHand(landmarks, side, score=0.95, world=world, slot=slot)


def _landmarks(tips: dict[str, tuple[float, float, int]]) -> list[Landmark]:
    marks = [Landmark(0.5, 0.5) for _ in range(21)]
    for finger, (x, y, key) in tips.items():
        mark = marks[TIP_INDEX[finger]]
        mark.x, mark.y, mark.key_id = float(x), float(y), key
        mark.depth_scale_mm = 400.0
    return marks


def detector_hand(tips: dict[str, tuple[float, float, int]], *, slot: str | None,
                  side: str = "left") -> DetectorHand:
    return DetectorHand(_landmarks(tips), side, slot=slot)


# ---------------------------------------------------------------------------
# 1. HandTracker：槽位按帧内序号赋，同侧两只手也能区分
# ---------------------------------------------------------------------------

class _FakeLandmark:
    def __init__(self, x: float, y: float) -> None:
        self.x = x
        self.y = y
        self.z = 0.0


class _FakeCategory:
    def __init__(self, name: str, score: float = 0.97) -> None:
        self.category_name = name
        self.score = score


class _FakeResult:
    def __init__(self, labels: tuple[str, ...]) -> None:
        self.hand_landmarks = [
            [_FakeLandmark(0.10 + 0.01 * index + 0.2 * hand, 0.5) for index in range(21)]
            for hand in range(len(labels))
        ]
        self.handedness = [[_FakeCategory(label)] for label in labels]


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
    def __init__(self, labels: tuple[str, ...]) -> None:
        self.labels = labels

    def detect_for_video(self, mp_image, timestamp_ms):
        return _FakeResult(self.labels)


def _tracker_with(labels: tuple[str, ...]) -> HandTracker:
    tracker = HandTracker(mirror=False, swap_handedness=False)
    tracker._landmarker = _FakeLandmarker(labels)  # 跳过真实模型加载
    tracker._mp = _FakeMp
    return tracker


class FrameSlotTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.full((240, 320, 3), 30, dtype=np.uint8)

    def test_two_hands_get_distinct_slots_even_with_same_label(self) -> None:
        """MediaPipe 把两只手都标成 Left 时，槽位仍必须能分开它们。"""
        hands = _tracker_with(("Left", "Left")).detect(self.frame, ts=0.0)
        self.assertEqual([hand.handedness for hand in hands], ["Left", "Left"])
        self.assertEqual([hand.slot for hand in hands], ["h0", "h1"])
        # 槽位互不相同 —— 下游所有“按手记忆”的状态靠的就是这一点
        self.assertEqual(len({hand_key(hand) for hand in hands}), 2)

    def test_single_hand_keeps_the_same_key_as_before(self) -> None:
        """单只手：槽位只有一个取值，key 从 handedness 换成 h0 但不改变“一只手一套状态”。"""
        hands = _tracker_with(("Right",)).detect(self.frame, ts=0.0)
        self.assertEqual(hands[0].slot, "h0")
        self.assertEqual(hand_key(hands[0]), "h0")
        # 没有槽位（老构造路径）时退回 handedness
        self.assertEqual(hand_key(VisionHand(np.zeros((21, 3), np.float32), "Right")), "Right")


# ---------------------------------------------------------------------------
# 2. 3D 深度：掌长门限与滞回按槽位分
# ---------------------------------------------------------------------------

class PalmDepthSlotTest(unittest.TestCase):
    def test_same_side_hands_with_different_palm_are_both_accepted(self) -> None:
        """一只是 90mm、一只是 150mm 掌长，两只 Left 手都必须一直被接受。

        没有槽位时它们共用同一份跳变基准：|150−90|/90 = 67% > 45% 的 `max_palm_jump`，
        150mm 那只每隔一帧就被 `bad_shape` 拒掉（现场表现为“3D 深度时有时无”）。
        """
        estimator = PalmDepthEstimator(smoothing=0.55)
        accepted = []
        for index in range(20):
            palm = 90.0 if index % 2 == 0 else 150.0
            slot = "h0" if index % 2 == 0 else "h1"
            accepted.append(bool(estimator.depths(world_hand(palm), "Left",
                                                  index * DT, slot=slot)))
        self.assertTrue(all(accepted), msg=f"同侧双手被互相干扰：{accepted}")
        stats = estimator.stats
        self.assertEqual(stats["bad_shape"], 0)
        self.assertEqual(stats["used"], stats["calls"])
        self.assertEqual(set(estimator.sign), {"h0", "h1"})

    def test_without_slot_the_old_interference_is_reproduced(self) -> None:
        """对照：不带槽位时退回 handedness，两只同侧手共用一个基准 → 跳变门连拒。"""
        estimator = PalmDepthEstimator(smoothing=0.55)
        accepted = [bool(estimator.depths(world_hand(90.0 if index % 2 == 0 else 150.0),
                                          "Left", index * DT))
                    for index in range(20)]
        self.assertLess(accepted.count(True), len(accepted),
                        msg=f"没有槽位时本应互相干扰，却全被接受：{accepted}")
        self.assertGreater(estimator.stats["bad_shape"], 0)
        # 回退路径的 key 就是 handedness，与改动前一致
        self.assertEqual(set(estimator.sign), {"Left"})

    def test_90_and_130_palm_do_not_leak_depth(self) -> None:
        """90mm 与 130mm 这一对（任务里给的场景）：都接受，且深度读数互不串味。

        130/90 的跳变是 44%，**刚好**没到 45% 的门，所以两只手都会被接受；此时共用状态
        的症状不是拒帧，而是深度平滑把两只手的读数拉向彼此（下压深度是判定阈值，串味会
        直接改变灵敏度）。有槽位时每只手的读数必须等于它单独跑出来的值。
        """
        alone_90 = PalmDepthEstimator(smoothing=0.55).depths(
            world_hand(90.0), "Left", 0.0)["index"]
        alone_130 = PalmDepthEstimator(smoothing=0.55).depths(
            world_hand(130.0), "Left", 0.0)["index"]

        estimator = PalmDepthEstimator(smoothing=0.55)
        readings = []
        for index in range(4):
            left = estimator.depths(world_hand(90.0), "Left", index * DT, slot="h0")
            right = estimator.depths(world_hand(130.0), "Left", index * DT + 1e-3, slot="h1")
            self.assertNotEqual(left, {}, msg="90mm 手被拒")
            self.assertNotEqual(right, {}, msg="130mm 手被拒")
            readings.append((left["index"], right["index"]))
        for left_value, right_value in readings:
            self.assertAlmostEqual(left_value, alone_90, delta=0.01)
            self.assertAlmostEqual(right_value, alone_130, delta=0.01)

        # 对照：没有槽位时两只手的读数会互相拖拽（第一帧就被拉走 7mm 以上）
        shared = PalmDepthEstimator(smoothing=0.55)
        shared.depths(world_hand(90.0), "Left", 0.0)
        leaked = shared.depths(world_hand(130.0), "Left", 1e-3)["index"]
        self.assertGreater(abs(leaked - alone_130), 5.0,
                           msg=f"没有槽位时本应串味：{leaked} vs {alone_130}")


# ---------------------------------------------------------------------------
# 3. 平滑：两只手的滤波状态按槽位分
# ---------------------------------------------------------------------------

def _smoother_run(slot_a: str | None, slot_b: str | None, frames: int = 20):
    """A 手固定不动（x=0.30），B 手在 0.70/0.60 之间跳；返回最后一帧的输出。"""
    smoother = VisionSmoother()
    out = None
    for index in range(frames):
        jumping = 0.70 if index % 2 == 0 else 0.60
        out = smoother.process([vision_hand(0.30, slot=slot_a),
                                vision_hand(jumping, slot=slot_b)], index * DT)
    return out, smoother


class SmootherSlotTest(unittest.TestCase):
    def test_two_hands_are_not_pulled_together(self) -> None:
        """一手不动、一手跳：有槽位时静止那只的输出一点都不能动，两只手也不能重合。"""
        out, smoother = _smoother_run("h0", "h1")
        still = out.hands[0].landmarks[:, 0]
        moving = out.hands[1].landmarks[:, 0]
        self.assertLess(float(np.max(np.abs(still - 0.30))), 1e-6,
                        msg=f"静止手的 x 被另一只手带偏了：{still[:4]}")
        # 两只手始终分得开（重合＝“平滑器把两只手的点拉在一起”）
        self.assertGreater(float(np.min(np.abs(still - moving))), 0.2)
        self.assertEqual(set(smoother.smoother._filters), {"h0", "h1"})

    def test_without_slot_the_points_collapse(self) -> None:
        """对照：没有槽位时两只手共用一套滤波状态，点会被拉到一起。

        塌陷的方向要按实际情况写：帧内两只手共用 `_prev` 和同一批 OneEuro 实例，
        而后一只手的 `dt` 恰为 0（同帧同一 ts），于是**运动的那只手**直接沿用静止手
        这一帧的输出——B 被拖到 A 的 0.30，A 自己不动。

        这条以前断言的是"静止的 A 被带偏"，那其实是中值历史按手存放（把上一帧
        18/19 号点混进本帧 0/1 号点）的副产物，是另一个 bug；中值历史改成按
        (手, 关键点) 分开后就没了。塌陷本身仍然存在，只是要看被拖走的那一侧。
        """
        out, smoother = _smoother_run(None, None)
        still = out.hands[0].landmarks[:, 0]
        moving = out.hands[1].landmarks[:, 0]
        # 运动的那只手被拽到静止手的位置：0.60/0.70 → 0.30
        self.assertLess(float(np.max(np.abs(moving - 0.30))), 1e-6,
                        msg=f"没有槽位时运动手本应被拖到 0.30：{moving[:4]}")
        self.assertGreater(float(np.max(np.abs(moving - 0.65))), 0.3)
        self.assertLess(float(np.min(np.abs(still - moving))), 0.05)
        # 回退路径：状态 key 就是 handedness
        self.assertEqual(set(smoother.smoother._filters), {"Left"})

    def test_state_key_falls_back_to_handedness(self) -> None:
        """没有槽位的手（老构造路径）仍按 handedness 取 key，行为与改动前一致。"""
        smoother = VisionSmoother()
        smoother.process([vision_hand(0.30, slot=None)], 0.0)
        smoother.process([vision_hand(0.30, slot=None)], DT)
        self.assertEqual(set(smoother.smoother._filters), {"Left"})
        self.assertEqual(set(smoother.smoother._prev), {"Left"})
        # 换一只同侧手但不同槽位 → 必须是另一套状态
        smoother.process([vision_hand(0.30, slot="h1")], 2 * DT)
        self.assertEqual(set(smoother.smoother._filters), {"Left", "h1"})

    def test_single_hand_with_stable_label_is_identical_to_before(self) -> None:
        """单只手、手别不变时，槽位方案与旧方案（按手别分）逐帧输出必须完全相同。

        录屏实测（`_output/taps_20261209-000321.mp4`，20s）：在手别稳定的连续段上，
        两套平滑输出的最大坐标差是 0.000e+00。这条守着“改动不改变单只手的行为”。
        """
        new_smoother, old_smoother = VisionSmoother(), VisionSmoother()
        x = 0.30
        for index in range(30):
            x += 0.002
            fresh = new_smoother.process([vision_hand(x, slot="h0")], index * DT)
            legacy = old_smoother.process([vision_hand(x, slot=None)], index * DT)
            np.testing.assert_array_equal(fresh.hands[0].landmarks,
                                          legacy.hands[0].landmarks)

    def test_label_flip_no_longer_discards_the_filter_state(self) -> None:
        """同一只手被 MediaPipe 翻手别时，状态不再被清空。

        录屏实测：只有一只手的 265 帧里，Left/Right 标签翻了 22 次。旧方案按手别取
        key，每次翻转都等于“换了一只手”，滤波状态重建 → 骨架要重新收敛；槽位不变时
        状态继续沿用。
        """
        smoother = VisionSmoother()
        smoother.process([vision_hand(0.30, slot="h0")], 0.0)
        smoother.process([vision_hand(0.30, slot="h0")], DT)
        smoother.process([vision_hand(0.30, slot="h0", side="Right")], 2 * DT)
        self.assertEqual(set(smoother.smoother._filters), {"h0"},
                         msg="手别翻转不该多出一套滤波器")
        self.assertEqual(set(smoother.smoother._prev), {"h0"})


# ---------------------------------------------------------------------------
# 4. 敲击检测：两只同侧手的同名手指不互相抑制
# ---------------------------------------------------------------------------

def _two_hand_taps(slot_a: str | None, slot_b: str | None, *, fingers=("index",),
                   hover: int = 5) -> list:
    """两只同侧 Left 手同时敲不同的键（A 落 key=3、B 落 key=5），返回事件列表。"""
    config = replace(DETECTOR_CONFIG, active_fingers=fingers, palm_press_fingers=3)
    detector = TapDetector(config, calibrated=True)
    tips_a = {finger: (0.05 * index, 0.50, 3)
              for index, finger in enumerate(fingers)}
    tips_b = {finger: (0.50 + 0.05 * index, 0.50, 5)
              for index, finger in enumerate(fingers)}
    events: list = []
    t = 0.0
    for _ in range(hover):
        events.extend(detector.process(DetectorHandFrame(
            timestamp=t, hands=[detector_hand(tips_a, slot=slot_a),
                                detector_hand(tips_b, slot=slot_b)])))
        t += DT
    for y in (0.521, 0.541, 0.521, 0.500):  # 两只手同时下压再回弹
        pressed = {finger: (x, y, key) for finger, (x, _y, key) in tips_a.items()}
        pressed_b = {finger: (x, y, key) for finger, (x, _y, key) in tips_b.items()}
        events.extend(detector.process(DetectorHandFrame(
            timestamp=t, hands=[detector_hand(pressed, slot=slot_a),
                                detector_hand(pressed_b, slot=slot_b)])))
        t += DT
    return events, detector


class TapDetectorSlotTest(unittest.TestCase):
    def test_same_side_hands_do_not_suppress_each_other(self) -> None:
        """两只 Left 手各用食指敲不同的键：必须是两个事件。"""
        events, detector = _two_hand_taps("h0", "h1")
        self.assertEqual(len(events), 2, msg=f"同侧双手互相抑制了：{[(e.key, e.slot) for e in events]}")
        self.assertEqual({event.key for event in events}, {3, 5})
        self.assertEqual({event.slot for event in events}, {"h0", "h1"})
        # 手别语义没变：事件里的 hand 仍是解剖学手别
        self.assertEqual({event.hand for event in events}, {"left"})
        self.assertEqual(set(detector._trackers), {("h0", "index"), ("h1", "index")})

    def test_without_slot_same_finger_is_suppressed(self) -> None:
        """对照：没有槽位时两只手共用一个 (手, 手指) 跟踪器，只剩一个事件。"""
        events, detector = _two_hand_taps(None, None)
        self.assertEqual(len(events), 1, msg=f"没有槽位时本应互相抑制：{[(e.key, e.slot) for e in events]}")
        self.assertIsNone(events[0].slot)
        # 回退路径的跟踪器 key 就是手别
        self.assertEqual(set(detector._trackers), {("left", "index")})

    def test_palm_press_suppression_is_per_hand(self) -> None:
        """掌心下压抑制按“同一只手”分组：两只手各自压下去应各留一个音，不是一个。"""
        events, _ = _two_hand_taps("h0", "h1", fingers=FINGERS)
        self.assertEqual(len(events), 2, msg=f"两只手的和弦被并成一组：{[(e.key, e.slot) for e in events]}")
        self.assertEqual({event.slot for event in events}, {"h0", "h1"})

        legacy, _ = _two_hand_taps(None, None, fingers=FINGERS)
        self.assertEqual(len(legacy), 1,
                         msg=f"没有槽位时会被并成一组（对照组）：{[(e.key, e.slot) for e in legacy]}")

    def test_missing_slot_falls_back_to_side_for_tracking(self) -> None:
        """手工构造的 Hand（没有 slot 字段值）也必须能正常跟踪，key 就是 side。"""
        detector = TapDetector(replace(DETECTOR_CONFIG, active_fingers=("index",)),
                               calibrated=True)
        hand = DetectorHand(_landmarks({"index": (0.5, 0.5, 7)}), "right")
        for index in range(3):
            detector.process(DetectorHandFrame(timestamp=index * DT, hands=[hand]))
        self.assertEqual(set(detector._trackers), {("right", "index")})
        tracker = detector._trackers[("right", "index")]
        self.assertEqual(tracker.hand, "right")
        self.assertIsNone(tracker.slot)


# ---------------------------------------------------------------------------
# 5. 整条会话：键位滞回与 3D 深度状态都按槽位分
# ---------------------------------------------------------------------------

class _FakeClock:
    started = True

    def now(self) -> float:
        return 0.0


class _FakeSynth:
    def __init__(self) -> None:
        self.clock = _FakeClock()
        self.played: list[tuple[int, float]] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.played.append((key_id, velocity))


def _session() -> PianoSession:
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    camera = Camera.from_pitch(45.0)
    return PianoSession(config, _FakeSynth(), NoteTrack(),
                        paper_calibration(camera, config["keyboard_paper"]))


class SessionSlotTest(unittest.TestCase):
    def test_two_same_side_hands_both_use_3d_depth(self) -> None:
        """90mm + 150mm 两只 Left 手：有槽位时两套状态，8/8 都用上 3D 深度。"""
        camera = Camera.from_pitch(45.0)
        session = _session()
        for index in range(4):
            hands = [vision_hand(0.3, slot="h0", world=world_hand(90.0)),
                     vision_hand(0.6, slot="h1", world=world_hand(150.0))]
            session.process(VisionHandFrame(ts=0.05 + index * DT, hands=hands),
                            camera.width, camera.height)
        stats = session.depth_stats
        self.assertEqual(stats["calls"], 8)
        self.assertEqual(stats["used"], 8, msg=f"同侧双手掉了一半：{stats}")
        self.assertEqual(stats["bad_shape"], 0)
        self.assertEqual({key[0] for key in session.last_depths}, {"h0", "h1"})

    def test_without_slot_session_reproduces_the_dropout(self) -> None:
        """对照：不带槽位时两只手共用一个跳变基准，一半的手退回图像口径。"""
        camera = Camera.from_pitch(45.0)
        session = _session()
        for index in range(4):
            hands = [vision_hand(0.3, slot=None, world=world_hand(90.0)),
                     vision_hand(0.6, slot=None, world=world_hand(150.0))]
            session.process(VisionHandFrame(ts=0.05 + index * DT, hands=hands),
                            camera.width, camera.height)
        stats = session.depth_stats
        self.assertLess(stats["used"], stats["calls"], msg=f"没有槽位时本应掉帧：{stats}")
        self.assertGreater(stats["bad_shape"], 0)
        self.assertEqual({key[0] for key in session.last_depths}, {"left"})


if __name__ == "__main__":
    unittest.main()
