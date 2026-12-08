"""抗折腾：长时间随机输入（含丢手、手别翻转、世界坐标时有时无）不崩、不乱响。

这条用例不是"验证精度"，而是守住稳定性：真实相机每秒钟都会有掉点、误检、手别翻转，
状态机如果对某一种组合没处理，就会表现为"跑一会儿就卡住/一直响"。

用合成轨迹（不依赖摄像头），60fps × 50 秒 = 3000 帧，Python 侧几百毫秒就能跑完。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.smooth import VisionSmoother
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame
from tools.night.tilt_model import (
    STYLE_CURL, Camera, HandPose, paper_calibration, to_hand_local, to_image,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261209
FPS = 60.0


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _hand_at_key(paper: dict, key_id: int, angles) -> HandPose:
    from src.app.keyboard import KeyboardLayout

    layout = KeyboardLayout(paper)
    key = next((k for k in layout.white_keys if k.key_id == key_id), None)
    key = key or layout.white_keys[0]
    target = np.array([(key.left + key.right) / 2.0,
                       layout.top + (layout.bottom - layout.top) * 0.62])
    pose = HandPose(angles_deg=angles, contact_xy=(float(target[0]), float(target[1])),
                    tip_height_mm=12.0)
    tip = pose.world()[8]
    shift = tip[:2] - target
    return HandPose(angles_deg=angles,
                    contact_xy=(float(target[0] - shift[0]), float(target[1] - shift[1])),
                    tip_height_mm=12.0)


def _frame(pose, camera, ts, rng, *, with_world: bool, side: str, noise_px: float = 2.0):
    world_mm = pose.world()
    image = to_image(world_mm, camera)
    image[:, 0] += rng.normal(0.0, noise_px / camera.width, size=21)
    image[:, 1] += rng.normal(0.0, noise_px / camera.height, size=21)
    world = None
    if with_world:
        world = to_hand_local(world_mm) + rng.normal(0.0, 0.002, size=(21, 3))
    return VisionHandFrame(ts=float(ts), hands=[
        VisionHand(image.astype(np.float32), side, score=0.9, world=world)])


class SoakTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _config()
        self.config["debug_taps"] = False   # 浸泡测试不需要逐帧日志
        self.paper = self.config["keyboard_paper"]

    def test_thirty_second_random_session_is_stable(self) -> None:
        rng = np.random.default_rng(SEED)
        camera = Camera.from_pitch(40.0, target=(210.0, 148.0, 0.0))
        calibration = paper_calibration(camera, self.paper)
        synth = _CollectingSynth()
        session = PianoSession(self.config, synth, NoteTrack(), calibration)
        vcfg = self.config.get("vision", {})
        smoother = VisionSmoother(
            min_cutoff=float(vcfg.get("x_min_cutoff", 2.5)), beta=float(vcfg.get("x_beta", 8.0)),
            d_cutoff=float(vcfg.get("d_cutoff", 1.0)),
            y_min_cutoff=float(vcfg.get("y_min_cutoff", 10.0)),
            y_beta=float(vcfg.get("y_beta", 20.0)),
            median_window=int(vcfg.get("median_window", 3)),
            max_step=float(vcfg.get("max_step", 0.18)),
            reset_after_s=float(vcfg.get("reset_after_s", 0.5)),
            hold_s=float(vcfg.get("hold_s", 0.5)))

        rest = _hand_at_key(self.paper, 12, STYLE_CURL["rest"])
        press = _hand_at_key(self.paper, 12, tuple(np.asarray(STYLE_CURL["rest"])
                                                   + 0.6 * (np.asarray(STYLE_CURL["press"])
                                                            - np.asarray(STYLE_CURL["rest"]))
                                                   ))
        frames = 3000
        for index in range(frames):
            ts = index / FPS
            phase = index % 90
            pose = press if 70 <= phase < 76 else rest
            with_world = rng.random() > 0.15          # 15% 的帧拿不到世界坐标
            side = "Right" if rng.random() > 0.05 else "Left"   # 5% 的手别翻转
            try:
                frame = _frame(pose, camera, ts, rng, with_world=with_world, side=side)
            except ValueError:  # 噪声把点推出合法范围时跳过该帧（等价于丢手）
                continue
            smoothed = smoother.process(list(frame.hands), ts)
            session.process(smoothed, camera.width, camera.height)
            if index % 500 == 0:  # 周期性整帧丢手，模拟遮挡
                session.process(VisionHandFrame(ts=ts, hands=[]), camera.width, camera.height)

        # 50 秒里大约 33 次真敲击（每 90 帧一敲）；放宽到 300，主要防"一直在响"
        self.assertLess(len(synth.keys), 300,
                        msg=f"事件数异常偏多，可能陷入重复触发：{len(synth.keys)}")
        self.assertTrue(all(0 <= key < 25 for key in synth.keys),
                        msg="出现了越界键号")
        self.assertGreater(len(synth.keys), 0, msg="50 秒一次都没响，链路可能断了")


class _CollectingSynth:
    def __init__(self) -> None:
        self.clock = _Clock()
        self.keys: list[int] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.keys.append(int(key_id))

    def stop_all(self) -> None:
        pass


class _Clock:
    started = True

    def now(self) -> float:
        return 0.0


if __name__ == "__main__":
    unittest.main()
