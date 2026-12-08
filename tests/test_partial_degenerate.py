"""退化输入：角标缺失/重复/镜像/噪声时，部分标定必须"要么给可信结果，要么明确拒绝"。

部分角标标定是这次新加的兜底路径，最容易在真实场景里吃到脏输入（只看到一个角标、
两个角标重合、纸被翻面、角点检测到一半）。这里把这些情况都过一遍，要求：
- 不抛异常；
- 要么 `quality != "unusable"` 且给出可用的标定，要么明确 unusable 且说明原因；
- 绝不能"自报很好、其实完全错"（这是两角标定最危险的失败模式）。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from scripts.vision_demo import load_layout
from src.core.vision.partial import calibrate_partial
from tools.night.tilt_model import Camera, paper_calibration

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261209


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _corners(paper: dict, camera: Camera, rng, noise_px: float = 1.0):
    half = paper["marker_size_mm"] / 2.0
    offsets = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    out = {}
    for key, center in paper["marker_centers_mm"].items():
        center = np.asarray(center, dtype=float)
        pts = np.column_stack([center[0] + offsets[:, 0], center[1] + offsets[:, 1],
                               np.zeros(4)])
        out[int(key)] = camera.project(pts) + rng.normal(0.0, noise_px, size=(4, 2))
    return out


def _key_error(candidate, truth, layout) -> float:
    errors = []
    inverse = np.linalg.inv(truth.homography)
    for key in layout.keys:
        center = key.polygon.mean(axis=0)
        pixel = (np.hstack([center.reshape(1, 2), np.ones((1, 1))]) @ inverse.T)
        pixel = (pixel[:, :2] / pixel[:, 2:3])[0]
        errors.append(float(np.linalg.norm(candidate.to_desk([pixel])[0] - center)))
    return float(np.mean(errors))


class DegenerateInputTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _config()
        self.paper = self.config["keyboard_paper"]
        self.layout = load_layout(self.paper)
        self.camera = Camera.from_pitch(45.0, target=(210.0, 148.0, 0.0))
        self.truth = paper_calibration(self.camera, self.paper)
        self.rng = np.random.default_rng(SEED)

    def test_fewer_than_two_markers_raises_with_reason(self) -> None:
        # 约定：角标数 < min_markers 属于"数据不足"，直接抛 ValueError，
        # 由 App 的兜底包装转成可读提示（camera_play._partial_calibration）。
        markers = _corners(self.paper, self.camera, self.rng)
        for subset in ({0: markers[0]}, {}):
            with self.assertRaises(ValueError) as ctx:
                calibrate_partial(subset, self.paper, self.layout)
            self.assertIn("至少要", str(ctx.exception))

    def test_unknown_marker_ids_are_ignored(self) -> None:
        # 纸上没登记的 id 应被忽略；全被忽略后等于"没有可用角标"，应给出可读拒绝
        markers = _corners(self.paper, self.camera, self.rng)
        bogus = {99: markers[0], 98: markers[1]}
        with self.assertRaises(ValueError) as ctx:
            calibrate_partial(bogus, self.paper, self.layout)
        self.assertIn("至少要", str(ctx.exception))

    def test_mirrored_layout_does_not_crash(self) -> None:
        markers = _corners(self.paper, self.camera, self.rng)
        # 纸被翻面：角标左右镜像，内参假设失效
        flipped = {k: np.column_stack([640.0 - v[:, 0], v[:, 1]]) for k, v in markers.items()}
        for subset in ((0, 1, 2, 3), (1, 2, 3), (0, 1)):
            result = calibrate_partial({k: flipped[k] for k in subset},
                                       self.paper, self.layout)
            self.assertIn(result.quality, ("unusable", "risky", "good"))

    def test_collapsed_corners_are_rejected(self) -> None:
        markers = _corners(self.paper, self.camera, self.rng)
        # 角点全部塌缩成一个点（检测器抽风）
        collapsed = {k: np.full((4, 2), fill_value=v.mean(axis=0)) for k, v in markers.items()}
        try:
            result = calibrate_partial(collapsed, self.paper, self.layout)
        except ValueError:
            return  # 也算合理：数据退化到解不出来
        self.assertEqual(result.quality, "unusable")

    def test_quality_never_lies_on_two_same_side_markers(self) -> None:
        """两角标最危险的失败：自报误差极小、实际偏出好几个键。"""
        markers = _corners(self.paper, self.camera, self.rng)
        subset = {k: markers[k] for k in (0, 1)}
        result = calibrate_partial(subset, self.paper, self.layout)
        self.assertNotEqual(result.quality, "good",
                            msg="同侧两角不应被评为 good（没有外部验证手段）")
        self.assertTrue(result.same_side)
        error = _key_error(result.calibration, self.truth, self.layout)
        self.assertGreater(error, 0.5, msg="同侧两角的真实误差不该小到像四角标定")

    def test_four_markers_are_accurate_and_good(self) -> None:
        markers = _corners(self.paper, self.camera, self.rng)
        result = calibrate_partial(markers, self.paper, self.layout)
        self.assertEqual(result.quality, "good")
        self.assertLess(_key_error(result.calibration, self.truth, self.layout), 1.0)


if __name__ == "__main__":
    unittest.main()
