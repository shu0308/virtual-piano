"""缺角标时的兜底标定（App 侧接线）测试。

背景：群里想把“四个角标全部入镜”的硬要求放宽。实验（`tools/night/partial_calib_study.py`）
说明缺角标的代价是噪声放大而不是无解，所以 App 在四个角标不足时不再直接判失败，
而是用出现过的角标合起来标一次，并给出**外部**质量估计。

这里验证接线本身：能出结果、能说清缺了哪几颗、同侧两角会被标为 risky。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from scripts.vision_demo import load_layout
from src.app.camera_play import CameraPlay
from tools.night.tilt_model import Camera, paper_calibration

ROOT = Path(__file__).resolve().parents[1]
PITCH = 45.0
NOISE_PX = 1.0
SEED = 20261209


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _markers(paper: dict, camera: Camera, rng: np.random.Generator):
    """把纸上四个角标的 16 个角点投影出来，加亚像素噪声，模拟一帧检测结果。"""
    half = paper["marker_size_mm"] / 2.0
    offsets = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    out = {}
    for key, center in paper["marker_centers_mm"].items():
        center = np.asarray(center, dtype=float)
        corners = np.column_stack([center[0] + offsets[:, 0],
                                   center[1] + offsets[:, 1],
                                   np.zeros(4)])
        out[int(key)] = camera.project(corners) + rng.normal(0.0, NOISE_PX, size=(4, 2))
    return out


class PartialFallbackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _config()
        self.paper = self.config["keyboard_paper"]
        self.layout = load_layout(self.paper)
        self.camera = Camera.from_pitch(PITCH, target=(210.0, 148.0, 0.0))
        self.play = CameraPlay(self.config, ROOT / "models" / "hand_landmarker.task")
        self.full = paper_calibration(self.camera, self.paper)  # 真值（无噪声）

    def _run(self, keep, noise: float = NOISE_PX, frames: int = 4):
        rng = np.random.default_rng(SEED)
        samples = []
        for _ in range(frames):
            markers = _markers(self.paper, self.camera, rng)
            samples.append({k: v for k, v in markers.items() if k in keep})
        return self.play._partial_calibration(samples, self.paper, self.layout,
                                              (1280, 720), None)

    def test_three_markers_calibrate_with_quality(self) -> None:
        candidate, message = self._run((1, 2, 3))
        self.assertIsNotNone(candidate, msg=message)
        self.assertEqual(candidate.meta["partial"]["used_ids"], [1, 2, 3])
        self.assertEqual(candidate.meta["partial"]["missing_ids"], [0])
        self.assertEqual(candidate.meta["partial"]["quality"], "good")
        self.assertIn("3 个角标", message)
        self.assertEqual(candidate.meta["image_size"], [1280, 720])

    def test_three_marker_accuracy_is_within_a_key(self) -> None:
        # 三角标定在 45° 下的键中心误差应在数毫米内（一个白键宽约 23.5mm）
        candidate, _ = self._run((1, 2, 3))
        self.assertIsNotNone(candidate)
        errors = []
        for key in self.layout.keys:
            center = key.polygon.mean(axis=0)
            pixel = self._to_pixel(center)
            back = candidate.to_desk([pixel])[0]
            errors.append(float(np.linalg.norm(back - center)))
        self.assertLess(float(np.mean(errors)), 6.0)
        self.assertLess(float(np.percentile(errors, 95)), 10.0)

    def _to_pixel(self, point_mm):
        inverse = np.linalg.inv(self.full.homography)
        point = np.asarray(point_mm, dtype=float).reshape(1, 2)
        homo = np.hstack([point, np.ones((1, 1))]) @ inverse.T
        return (homo[:, :2] / homo[:, 2:3])[0]

    def test_same_side_two_markers_are_flagged_risky(self) -> None:
        candidate, message = self._run((0, 1))
        self.assertIsNotNone(candidate, msg=message)
        self.assertEqual(candidate.meta["partial"]["quality"], "risky")
        self.assertIn("同侧", message)

    def test_diagonal_two_markers_pass_quality(self) -> None:
        candidate, message = self._run((0, 3))
        self.assertIsNotNone(candidate, msg=message)
        self.assertIn(candidate.meta["partial"]["quality"], ("good", "risky"))

    def test_no_enough_markers_reports_readable_failure(self) -> None:
        candidate, message = self._run((0,))
        self.assertIsNone(candidate)
        self.assertIn("标定失败", message)


if __name__ == "__main__":
    unittest.main()
