"""“同侧两角标只信任一半键床”的测试。

背景：`tools/night/partial_calib_study.py` 实测同侧两角标的误差沿“离角标行”的方向放大
（45° 下靠角标那排 1.26mm、另一排 4.84mm）。所以标定质量是 `risky` 时，把远离角标的那一半
触键区域**关掉**，比让用户“弹着弹着莫名错键”更诚实。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.half_keyboard import band_from_meta, trusted_band_mm
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame
from tools.night.tilt_model import (
    STYLE_CURL, Camera, HandPose, paper_calibration, to_hand_local, to_image,
)

ROOT = Path(__file__).resolve().parents[1]
KEY_ID = 12


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


class _Clock:
    started = True

    def now(self) -> float:
        return 0.0


class _Synth:
    def __init__(self) -> None:
        self.clock = _Clock()
        self.keys: list[int] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.keys.append(int(key_id))

    def stop_all(self) -> None:
        pass


class BandMathTest(unittest.TestCase):
    def setUp(self) -> None:
        self.paper = _config()["keyboard_paper"]

    def test_top_markers_trust_far_half(self) -> None:
        band = trusted_band_mm(self.paper, (0, 1))
        _left, top, _right, bottom = self.paper["keybed_mm"]
        self.assertIsNotNone(band)
        self.assertAlmostEqual(band[0], top, places=3)
        self.assertAlmostEqual(band[1], (top + bottom) / 2.0, places=3)

    def test_bottom_markers_trust_near_half(self) -> None:
        band = trusted_band_mm(self.paper, (2, 3))
        _left, top, _right, bottom = self.paper["keybed_mm"]
        self.assertAlmostEqual(band[0], (top + bottom) / 2.0, places=3)
        self.assertAlmostEqual(band[1], bottom, places=3)

    def test_four_markers_do_not_restrict(self) -> None:
        self.assertIsNone(trusted_band_mm(self.paper, (0, 1, 2, 3)))

    def test_meta_roundtrip(self) -> None:
        meta = {"partial": {"trusted_band_mm": [148.5, 73.5]}}
        self.assertEqual(band_from_meta(meta), (73.5, 148.5))
        self.assertIsNone(band_from_meta({"partial": {"trusted_band_mm": None}}))
        self.assertIsNone(band_from_meta(None))


class SessionBandTest(unittest.TestCase):
    """受限标定下：带内的敲击照常响，带外的敲击被忽略（而不是弹错键）。"""

    def setUp(self) -> None:
        self.config = _config()
        self.config["debug_taps"] = False
        self.paper = self.config["keyboard_paper"]
        self.camera = Camera.from_pitch(45.0, target=(210.0, 148.0, 0.0))

    def _run(self, contact_y_ratio: float, *, restrict: bool) -> list[int]:
        from src.app.keyboard import KeyboardLayout

        calibration = paper_calibration(self.camera, self.paper)
        if restrict:
            left, top, right, bottom = self.paper["keybed_mm"]
            mid = (top + bottom) / 2.0
            calibration.meta["partial"] = {"trusted_band_mm": [top, mid]}
        layout = KeyboardLayout(self.paper)
        key = next(k for k in layout.white_keys if k.key_id == KEY_ID)
        target = np.array([(key.left + key.right) / 2.0,
                           layout.top + (layout.bottom - layout.top) * contact_y_ratio])
        rest_angles = tuple(STYLE_CURL["rest"])
        press_angles = tuple(np.asarray(STYLE_CURL["rest"])
                             + 0.6 * (np.asarray(STYLE_CURL["press"])
                                      - np.asarray(STYLE_CURL["rest"])))

        def pose(angles):
            p = HandPose(angles_deg=angles, contact_xy=(float(target[0]), float(target[1])),
                         tip_height_mm=12.0)
            tip = p.world()[8]
            shift = tip[:2] - target
            return HandPose(angles_deg=angles,
                            contact_xy=(float(target[0] - shift[0]),
                                        float(target[1] - shift[1])),
                            tip_height_mm=12.0)

        synth = _Synth()
        session = PianoSession(self.config, synth, NoteTrack(), calibration)
        rng = np.random.default_rng(7)
        plan = [pose(rest_angles)] * 8 + [pose(press_angles)] * 3 + [pose(rest_angles)] * 4
        for index, hand_pose in enumerate(plan):
            ts = 0.05 + index / 30.0
            world_mm = hand_pose.world()
            image = to_image(world_mm, self.camera)
            image[:, 0] += rng.normal(0.0, 1.0 / self.camera.width, size=21)
            image[:, 1] += rng.normal(0.0, 1.0 / self.camera.height, size=21)
            session.process(VisionHandFrame(ts=ts, hands=[VisionHand(
                image.astype(np.float32), "Right", score=0.95,
                world=to_hand_local(world_mm).astype(np.float32))]),
                self.camera.width, self.camera.height)
        return synth.keys

    def test_tap_inside_band_still_plays(self) -> None:
        # 0.62 落在键床上半段（y≈166 < 148.5? 需按实际比例取）
        played = self._run(0.25, restrict=True)
        self.assertEqual(played, [KEY_ID])

    def test_tap_outside_band_is_ignored(self) -> None:
        played = self._run(0.85, restrict=True)
        self.assertEqual(played, [], msg="带外的敲击应被忽略，而不是落到别的键")

    def test_unrestricted_calibration_accepts_both(self) -> None:
        self.assertEqual(self._run(0.85, restrict=False), [KEY_ID])


if __name__ == "__main__":
    unittest.main()
