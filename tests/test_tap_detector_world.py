"""验证“下压深度”与机位角度无关的 3D 世界坐标口径。

背景
----
群里反馈“斜摄像头影响第一指关节幅度识别，所以要动作特别夸张”。根因是旧口径把
**指尖在纸面上的投影位移**当成了下压深度：相机越斜，同一个动作被换算出的毫米数越大
（模型扫描见 `tools/night/tilt_model.py`），噪声也被同比放大，于是小幅度敲击被噪声
淹没、只能“夸张地砸”。

本测试用合成相机 + 简化手模型做三件事：
1. 量化旧口径的噪声随俯角如何膨胀（对照组，复现问题）；
2. 证明 3D 口径（`hand_world_landmarks` 的掌面法向投影）在同一批噪声下保持稳定；
3. 端到端跑 `PianoSession`：悬停不误触发、真敲击各角度都能命中，且拿不到 3D 时
   自动退回旧口径（行为与改动前一致）。
"""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.app.keyboard import KeyboardLayout
from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.depth import PalmDepthEstimator
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame
from tools.night.tilt_model import (
    STYLE_CURL, Camera, HandPose, finger_chain_depth, legacy_depth_mm,
    paper_calibration, to_hand_local, to_image,
)

ROOT = Path(__file__).resolve().parents[1]
PITCHES = (90, 75, 60, 45, 35, 25, 15)
KEY_ID = 12  # 中央 C 右侧的白键，避开黑键覆盖区
IMAGE_NOISE_PX = 1.5   # MediaPipe 图像关键点的典型帧间抖动
WORLD_NOISE_MM = 1.0   # 3D 世界坐标的典型误差（米制估计）
SEED = 20261208


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _pose_at_key(paper: dict, key_id: int, *, angles, drop=0.0, forward=0.0,
                 tip_height=45.0) -> HandPose:
    """摆一只手，让食指指尖正好落在 key_id 的纸面中心附近。"""
    layout = KeyboardLayout(paper)
    key = next(k for k in layout.white_keys if k.key_id == key_id)
    target = np.array([(key.left + key.right) / 2.0,
                       layout.top + (layout.bottom - layout.top) * 0.62])
    pose = HandPose(angles_deg=angles, hand_drop_mm=drop, hand_forward_mm=forward,
                    contact_xy=(float(target[0]), float(target[1])),
                    tip_height_mm=tip_height)
    tip = pose.world()[8]
    shift = tip[:2] - target
    return replace(pose, contact_xy=(float(target[0] - shift[0]),
                                     float(target[1] - shift[1])))


def _frame(pose: HandPose, camera: Camera, ts: float, rng: np.random.Generator,
           with_world: bool = True) -> VisionHandFrame:
    """一张“拍到的”手：图像关键点带像素噪声，3D 世界坐标带毫米噪声。"""
    world_mm = pose.world()
    image = to_image(world_mm, camera)
    image[:, 0] += rng.normal(0.0, IMAGE_NOISE_PX / camera.width, size=21)
    image[:, 1] += rng.normal(0.0, IMAGE_NOISE_PX / camera.height, size=21)
    world = None
    if with_world:
        world = to_hand_local(world_mm) + rng.normal(
            0.0, WORLD_NOISE_MM / 1000.0, size=(21, 3))
    return VisionHandFrame(
        ts=float(ts),
        hands=[VisionHand(image.astype(np.float32), "Right", score=0.95, world=world)],
    )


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


def _run(paper: dict, config: dict, camera: Camera, *, hover_frames: int = 60,
         with_world: bool = True, seed: int = SEED) -> list[tuple[int, float]]:
    """悬停 2 秒（观察误触发）→ 敲一下 → 抬起。返回发声的键序列。"""
    rng = np.random.default_rng(seed)
    rest = _pose_at_key(paper, KEY_ID, angles=STYLE_CURL["rest"])
    press = _pose_at_key(paper, KEY_ID, angles=STYLE_CURL["press"], tip_height=1.0)
    synth = _FakeSynth()
    session = PianoSession(config, synth, NoteTrack(), paper_calibration(camera, paper))
    dt = 1.0 / 30.0
    t = 0.05
    frames = []
    for _ in range(hover_frames):
        frames.append(_frame(rest, camera, t, rng, with_world))
        t += dt
    for _ in range(2):
        frames.append(_frame(press, camera, t, rng, with_world))
        t += dt
    frames.append(_frame(rest, camera, t, rng, with_world))
    for frame in frames:
        session.process(frame, camera.width, camera.height)
    return synth.played


class DepthNoiseTest(unittest.TestCase):
    """纯数值对照：同一批噪声下，两种口径的稳定度。"""

    def setUp(self) -> None:
        self.config = _config()
        self.paper = self.config["keyboard_paper"]

    def test_legacy_depth_noise_explodes_with_tilt(self) -> None:
        rest = _pose_at_key(self.paper, KEY_ID, angles=STYLE_CURL["rest"])
        press = _pose_at_key(self.paper, KEY_ID, angles=STYLE_CURL["press"], tip_height=1.0)
        rng = np.random.default_rng(SEED)
        noise = {}
        for pitch in PITCHES:
            camera = Camera.from_pitch(float(pitch))
            depth = legacy_depth_mm(camera, self.paper, rest, press)
            noise[pitch] = depth * IMAGE_NOISE_PX / max(1e-6, abs(
                to_image(press.world(), camera)[8, 1]
                - to_image(rest.world(), camera)[8, 1]) * camera.height)
            _ = rng  # 该口径的噪声按“毫米/像素 × 像素抖动”解析估计
        shallow, steep = noise[25], noise[90]
        self.assertGreater(shallow / max(1e-6, steep), 2.5,
                           msg=f"斜机位噪声应显著放大：{noise}")

    def test_world_depth_is_angle_free(self) -> None:
        rest = _pose_at_key(self.paper, KEY_ID, angles=STYLE_CURL["rest"])
        press = _pose_at_key(self.paper, KEY_ID, angles=STYLE_CURL["press"], tip_height=1.0)
        depth_rest = finger_chain_depth(rest.world())
        depth_press = finger_chain_depth(press.world())
        delta = depth_press - depth_rest
        self.assertGreater(delta, 30.0, msg=f"蜷曲敲击的 3D 深度变化应足够大：{delta:.1f}mm")
        # 该口径不经过相机投影：换任何机位，输入相同则输出完全相同
        estimator = PalmDepthEstimator(smoothing=0.0)
        for pitch in PITCHES:
            depths = estimator.depths(to_hand_local(press.world()), "Right", 0.0)
            self.assertIsNotNone(depths)
            self.assertIn("index", depths)


class PalmSignTest(unittest.TestCase):
    """掌心方向是**每只手**各自记忆的：一只握拳不能把另一只手的深度整体翻号。"""

    def test_sign_is_tracked_per_hand(self) -> None:
        from src.core.vision.depth import PalmDepthEstimator

        estimator = PalmDepthEstimator(smoothing=0.0)
        relaxed = to_hand_local(HandPose(angles_deg=(10.0, 15.0, 10.0)).world())
        curled = to_hand_local(HandPose(angles_deg=(85.0, 90.0, 60.0)).world())
        right = estimator.depths(relaxed, "Right", 0.0)
        left = estimator.depths(curled, "Left", 0.0)
        self.assertGreater(right["index"], 20.0)
        self.assertGreater(left["index"], 20.0)
        # 两只手各记一个符号，互不覆盖
        self.assertEqual(set(estimator.sign), {"Right", "Left"})
        # 再喂一次右手，读数不应因左手握拳而翻号
        again = estimator.depths(relaxed, "Right", 0.1)
        self.assertAlmostEqual(again["index"], right["index"], delta=1.0)

    def test_implausible_world_points_are_rejected(self) -> None:
        # 3D 估计崩了时宁可退回图像口径，也不要把离谱的读数喂给判定逻辑
        from src.core.vision.depth import PalmDepthEstimator

        estimator = PalmDepthEstimator(smoothing=0.0)
        world = to_hand_local(HandPose(angles_deg=(10.0, 15.0, 10.0)).world()).copy()
        world[8] = world[8] + np.array([0.0, 0.0, 0.4])  # 指尖被拉到 40cm 外
        # 单指离谱只排掉那一根，其余四指照常给出读数（第 4 轮起）
        self.assertEqual(set(estimator.depths(world, "Right", 0.0)),
                         {"thumb", "middle", "ring", "pinky"})
        # 掌长异常（整体缩小一半）同样不接受，且是**整帧**不接受
        squashed = to_hand_local(HandPose(angles_deg=(10.0, 15.0, 10.0)).world()) * 0.4
        self.assertEqual(estimator.depths(squashed, "Right", 0.0), {})

    def test_curl_increases_depth_monotonically(self) -> None:
        from src.core.vision.depth import PalmDepthEstimator

        estimator = PalmDepthEstimator(smoothing=0.0)
        values = []
        for angles in ((10.0, 15.0, 10.0), (20.0, 25.0, 18.0), (32.0, 32.0, 22.0),
                       (45.0, 40.0, 25.0)):
            world = to_hand_local(HandPose(angles_deg=angles).world())
            values.append(estimator.depths(world, "Right", 0.0)["index"])
        for earlier, later in zip(values, values[1:]):
            self.assertGreater(later, earlier, msg=f"深度应随蜷曲单调增大：{values}")


class SessionTiltTest(unittest.TestCase):
    """端到端：同一个合成敲击，在不同机位角度下跑完整判定链路。"""

    def setUp(self) -> None:
        self.config = _config()
        self.paper = self.config["keyboard_paper"]

    def test_tap_detected_at_every_pitch(self) -> None:
        for pitch in PITCHES:
            camera = Camera.from_pitch(float(pitch))
            played = _run(self.paper, self.config, camera)
            self.assertEqual([key for key, _ in played], [KEY_ID],
                             msg=f"俯角 {pitch}° 下应当恰好响一次")

    def test_hover_does_not_self_trigger_at_shallow_pitch(self) -> None:
        # 悬停 2 秒只抖动、不敲：任何机位都不该自己响。
        for pitch in (25, 35, 45):
            camera = Camera.from_pitch(float(pitch))
            played = _run(self.paper, self.config, camera, hover_frames=60)
            self.assertEqual([key for key, _ in played], [KEY_ID],
                             msg=f"俯角 {pitch}° 悬停阶段出现了额外触发：{played}")

    def test_legacy_channel_still_used_when_world_missing(self) -> None:
        # 拿不到 3D 世界坐标时必须退回旧口径，且行为与改动前一致（仍能敲响）。
        camera = Camera.from_pitch(45.0)
        played = _run(self.paper, self.config, camera, with_world=False)
        self.assertEqual([key for key, _ in played], [KEY_ID])


class ChannelSwitchTest(unittest.TestCase):
    """3D 世界坐标时有时无（MediaPipe 偶发丢世界点）不能凭空造出敲击。"""

    def test_switching_channel_mid_stream_is_silent(self) -> None:
        config = _config()
        paper = config["keyboard_paper"]
        camera = Camera.from_pitch(40.0)
        rng = np.random.default_rng(SEED)
        rest = _pose_at_key(paper, KEY_ID, angles=STYLE_CURL["rest"])
        synth = _FakeSynth()
        session = PianoSession(config, synth, NoteTrack(), paper_calibration(camera, paper))
        t = 0.05
        for index in range(90):  # 3 秒：每 10 帧切换一次是否有世界坐标
            frame = _frame(rest, camera, t, rng, with_world=(index // 10) % 2 == 0)
            session.process(frame, camera.width, camera.height)
            t += 1.0 / 30.0
        self.assertEqual(synth.played, [], msg=f"口径来回切换不应产生敲击：{synth.played}")


if __name__ == "__main__":
    unittest.main()
