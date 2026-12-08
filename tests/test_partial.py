"""部分角标标定（2 角 / 3 角 / 4 角）的数值测试。

背景与判据见 `src/core/vision/partial.py` 与 `tools/night/partial_calib_study.py`：
- 2 个角标 = 8 个角点 = 16 个方程，早已超过单应性的 8 个自由度，所以**几何上不缺信息**；
  无噪声时两角/三角/四角的键床误差都是 1e-13 量级。
- 差距全部来自噪声放大，所以这里一律在角点上加 1.0px 噪声（单帧亚像素检测的偏悲观值），
  再用**琴键四角的真实定位误差**（真值相机投像素 → 估计 H 投回毫米）做判据，
  绝不用 DLT 自报的重投影误差——那东西在 8 点定解下恒为 0。

所有测试用固定随机种子 + 多帧平均，数字可复算。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 让 python tests/test_partial.py 不设 PYTHONPATH 也能跑
    sys.path.insert(0, str(ROOT))

from src.app.keyboard import KeyboardLayout
from src.core.vision.aruco import apply_homography, calibration_from_marker_corners
from src.core.vision.partial import (
    calibrate_partial,
    key_rects_mm,
    leave_one_out_error,
    marker_corners_by_id,
)
from tools.night.tilt_model import Camera

TRIALS = 12
NOISE_PX = 1.0
SEED = 20261208


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _paper() -> dict:
    return _config()["keyboard_paper"]


def _camera(pitch: float, paper: dict) -> Camera:
    width, height = (float(v) for v in paper["page_mm"])
    return Camera.from_pitch(float(pitch), target=(width / 2.0, height / 2.0, 0.0))


def _project(camera: Camera, paper: dict) -> dict[int, np.ndarray]:
    return {i: camera.project(np.column_stack([corners, np.zeros(4)]))
            for i, corners in marker_corners_by_id(paper).items()}


def _noisy(px: dict[int, np.ndarray], rng: np.random.Generator) -> dict[int, np.ndarray]:
    return {i: p + rng.normal(0.0, NOISE_PX, (4, 2)) for i, p in px.items()}


def _keybed_errors(H: np.ndarray, camera: Camera, paper: dict,
                   layout: KeyboardLayout) -> dict[str, float]:
    """琴键四角的真实误差：真值相机 → 像素 → 估计 H → 毫米，与真值比。"""
    polys = np.vstack([poly for _, poly in key_rects_mm(paper, layout)])
    pixels = camera.project(np.column_stack([polys, np.zeros(len(polys))]))
    residual = np.linalg.norm(apply_homography(H, pixels) - polys, axis=1)
    corner_y = polys[:, 1]
    mid_y = 0.5 * (float(corner_y.min()) + float(corner_y.max()))
    return {
        "mean": float(residual.mean()),
        "p95": float(np.percentile(residual, 95)),
        "top_edge": float(residual[corner_y <= mid_y].mean()),
        "bottom_edge": float(residual[corner_y > mid_y].mean()),
    }


def _mean_errors(pitch: float, ids: tuple[int, ...], paper: dict,
                 layout: KeyboardLayout) -> dict[str, float]:
    """同一枚种子下跑 TRIALS 帧，返回各指标的平均值。

    种子只跟俯角有关：不同角标子集看的是**同一批噪声帧**，比较才是配对的。
    """
    camera = _camera(pitch, paper)
    px = _project(camera, paper)
    rng = np.random.default_rng([int(pitch), SEED])
    collected: dict[str, list[float]] = {}
    for _ in range(TRIALS):
        markers = _noisy(px, rng)
        partial = calibrate_partial({i: markers[i] for i in ids}, paper, layout)
        metrics = _keybed_errors(partial.homography, camera, paper, layout)
        for key, value in metrics.items():
            collected.setdefault(key, []).append(value)
    return {key: float(np.mean(values)) for key, values in collected.items()}


class PartialCalibrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.paper = _paper()
        self.layout = KeyboardLayout(self.paper)

    def test_four_markers_matches_reference_calibration(self) -> None:
        # 四角齐全时，calibrate_partial 必须与原有全角标链路给出同一颗 H，
        # 且键床真实误差足够小（<0.5mm，键宽 23.5mm 的 2%）。
        camera = _camera(60.0, self.paper)
        px = _project(camera, self.paper)
        rng = np.random.default_rng([60, 4, 6, SEED])
        errors, ref_errors = [], []
        for _ in range(TRIALS):
            markers = _noisy(px, rng)
            partial = calibrate_partial(markers, self.paper, self.layout)
            reference = calibration_from_marker_corners(
                markers,
                paper_size_mm=tuple(self.paper["page_mm"]),
                marker_size_mm=float(self.paper["marker_size_mm"]),
                marker_ids=(0, 1, 2, 3),
                marker_centers_mm={int(k): list(v) for k, v in
                                   self.paper["marker_centers_mm"].items()},
            )
            np.testing.assert_allclose(
                partial.homography / partial.homography[2, 2],
                reference.homography / reference.homography[2, 2], atol=1e-9)
            errors.append(_keybed_errors(partial.homography, camera, self.paper, self.layout)["mean"])
            ref_errors.append(_keybed_errors(reference.homography, camera, self.paper, self.layout)["mean"])
            self.assertEqual(partial.used_ids, (0, 1, 2, 3))
            self.assertEqual(partial.missing_ids, ())
            self.assertEqual(partial.quality, "good")

        self.assertLess(float(np.mean(errors)), 0.5, f"四角键床误差应 <0.5mm：{np.mean(errors):.3f}")
        self.assertLess(float(np.mean(ref_errors)), 0.5)
        self.assertAlmostEqual(float(np.mean(errors)), float(np.mean(ref_errors)), delta=1e-6)

    def test_three_markers_still_precise_at_60deg(self) -> None:
        # 三角（缺 3 号下左角标）在 60° 仍应可用：键床真实误差 < 4mm。
        metrics = _mean_errors(60.0, (0, 1, 2), self.paper, self.layout)
        self.assertLess(metrics["mean"], 4.0, f"三角键床误差应 <4mm：{metrics}")
        self.assertGreater(metrics["mean"], 0.05, "误差不该是 0——0 说明又掉进自报残差的陷阱")
        self.assertLess(metrics["p95"], 6.0, f"三角 p95 应 <6mm：{metrics['p95']:.2f}")

    def test_same_side_pair_is_risky_and_worse_than_triangle(self) -> None:
        # 群里提议的用法：只用上排一对角标（0+1）。45° 下必须被判 risky，
        # 且键床误差显著大于同角度的三角子集。
        same = _mean_errors(45.0, (0, 1), self.paper, self.layout)
        tri = _mean_errors(45.0, (0, 1, 2), self.paper, self.layout)

        px = _project(_camera(45.0, self.paper), self.paper)
        partial = calibrate_partial({i: px[i] for i in (0, 1)}, self.paper, self.layout)
        self.assertEqual(partial.quality, "risky")
        self.assertTrue(partial.same_side)
        self.assertEqual(partial.missing_ids, (2, 3))

        self.assertGreater(same["mean"], 2.0, f"同侧两角误差应明显偏大：{same['mean']:.2f}mm")
        self.assertGreater(same["mean"], 1.5 * tri["mean"],
                           f"同侧 {same['mean']:.2f}mm 应显著大于三角 {tri['mean']:.2f}mm")
        # 误差随"离开角标所在行"放大：0+1 在上排，键床上排误差应远小于下排
        self.assertGreater(same["bottom_edge"] / same["top_edge"], 2.0,
                           f"键床上排 {same['top_edge']:.2f}mm / 下排 "
                           f"{same['bottom_edge']:.2f}mm 的梯度不对")

    def test_missing_marker_is_reported_not_raised(self) -> None:
        # 画面上缺一颗角标：used_ids/missing_ids 要如实反映，不抛异常。
        camera = _camera(60.0, self.paper)
        px = _project(camera, self.paper)
        for missing in (0, 1, 2, 3):
            visible = {i: px[i] for i in px if i != missing}
            partial = calibrate_partial(visible, self.paper, self.layout)
            self.assertEqual(partial.used_ids, tuple(i for i in (0, 1, 2, 3) if i != missing))
            self.assertEqual(partial.missing_ids, (missing,))
            self.assertEqual(partial.n_points, 12)
            self.assertIn(partial.quality, ("good", "risky"))
            self.assertGreater(partial.keybed_error_mm, 0.0)

    def test_leave_one_out_flags_bad_calibration_and_needs_three_markers(self) -> None:
        camera = _camera(60.0, self.paper)
        px = _project(camera, self.paper)
        rng = np.random.default_rng([60, 4, 6, SEED])
        good, two = [], []
        for _ in range(5):
            markers = _noisy(px, rng)
            good.append(leave_one_out_error(markers, self.paper))
            two.append(leave_one_out_error({0: markers[0], 2: markers[2]}, self.paper))
        # 正常标定：留一残差是有限值（外推口径，比琴键真误差大一个量级）
        self.assertLess(float(np.mean(good)), 30.0, f"正常标定留一残差过大：{np.mean(good):.1f}mm")
        self.assertGreater(float(np.mean(good)), 0.5)
        # 只有两颗角标时无法做留一验证（留一颗只剩单角标，等于又一次恰好定解）
        self.assertTrue(all(np.isnan(v) for v in two))

        # 角标顺序错乱（把 0 号角点当成 3 号）必须被留一验证抓到
        swapped = {0: px[3], 1: px[1], 2: px[2], 3: px[0]}
        self.assertGreater(leave_one_out_error(swapped, self.paper),
                           3.0 * float(np.mean(good)),
                           "角标错序应让留一残差显著变大")


if __name__ == "__main__":
    unittest.main()
