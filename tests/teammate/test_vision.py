"""A 模块单测：只覆盖纯 numpy 部分（几何 / 键位 / 标定 / 平滑 / 掉点 / 数据校验）。

摄像头与 MediaPipe 的部分需要真实设备，这里不测；那些交给 scripts/bench_vision.py。

运行：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "core"))

from vision.aruco import (  # noqa: E402
    Calibration,
    KeyLayout,
    apply_homography,
    calibration_from_marker_corners,
    dlt_homography,
    marker_corners_mm,
    order_quad,
    polygon_contains,
    polygon_signed_distance,
    reprojection_error,
)
from vision.capture import FrameSlot  # noqa: E402
from vision.schema import Hand, HandFrame, empty_frame  # noqa: E402
from vision.smooth import DropoutHandler, OneEuroFilter, VisionSmoother  # noqa: E402

PAPER = (420.0, 297.0)
INSET = 20.0
MARKER = 40.0
H_TRUE = np.array(
    [[0.70, 0.02, 12.0], [-0.01, 0.69, 8.0], [1e-5, -2e-5, 1.0]], dtype=np.float64
)


def fake_hand(x=0.5, y=0.4, handedness="Right", visibility=1.0) -> Hand:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[:, 0] = x
    lm[:, 1] = y
    lm[8] = (x, y - 0.05, 0.0)
    vis = np.full(21, visibility, dtype=np.float32)
    return Hand(landmarks=lm, handedness=handedness, visibility=vis)


def synthetic_markers(offset_px=0.0) -> dict[int, np.ndarray]:
    """按真实纸面几何反推出"照片里"的 4 个 marker 角点（已知 H 的逆）。"""
    desk = marker_corners_mm(PAPER, INSET, MARKER)  # (16,2)
    H_inv = np.linalg.inv(H_TRUE)
    px = apply_homography(H_inv, desk)
    out = {}
    for i in range(4):
        quad = px[i * 4 : (i + 1) * 4].copy()
        if offset_px:
            quad[2] += np.array([offset_px, offset_px])
        out[i] = quad
    return out


class TestHomography(unittest.TestCase):
    def setUp(self):
        self.src = np.array(
            [[100.0, 90.0], [560.0, 85.0], [570.0, 470.0], [95.0, 465.0]], dtype=np.float64
        )
        self.dst = apply_homography(H_TRUE, self.src)

    def test_dlt_recovers_homography(self):
        H = dlt_homography(self.src, self.dst)
        rmse, _ = reprojection_error(H, self.src, self.dst)
        self.assertLess(rmse, 1e-9, f"4 点恰好定解，误差应≈0，实际 {rmse}")
        np.testing.assert_allclose(H / H[2, 2], H_TRUE / H_TRUE[2, 2], atol=1e-6)

    def test_apply_roundtrip(self):
        H_inv = np.linalg.inv(H_TRUE)
        back = apply_homography(H_inv, apply_homography(H_TRUE, self.src))
        np.testing.assert_allclose(back, self.src, atol=1e-9)

    def test_needs_four_points(self):
        with self.assertRaises(ValueError):
            dlt_homography(self.src[:3], self.dst[:3])

    def test_order_quad_returns_tl_tr_br_bl(self):
        shuffled = self.src[[2, 0, 3, 1]]
        np.testing.assert_allclose(order_quad(shuffled), self.src, atol=1e-9)


class TestKeys(unittest.TestCase):
    def setUp(self):
        self.layout = KeyLayout.grid(12, origin_mm=(0.0, 0.0), key_w_mm=35.0, key_h_mm=120.0)

    def test_hit_center_of_each_key(self):
        for i in range(12):
            self.assertEqual(self.layout.hit_test(np.array([i * 35.0 + 17.5, 60.0])), i)

    def test_miss_outside(self):
        self.assertIsNone(self.layout.hit_test(np.array([-10.0, 60.0])))
        self.assertIsNone(self.layout.hit_test(np.array([5.0, 200.0])))

    def test_hysteresis_keeps_previous_key_at_boundary(self):
        boundary = np.array([35.5, 60.0])
        self.assertEqual(self.layout.hit_test(boundary), 1)
        self.assertEqual(self.layout.hit_test(boundary, last_key_id=0, hysteresis_mm=2.0), 0)
        far = np.array([40.0, 60.0])
        self.assertEqual(self.layout.hit_test(far, last_key_id=0, hysteresis_mm=2.0), 1)

    def test_signed_distance_sign(self):
        poly = self.layout.polygon(0)
        self.assertGreater(polygon_signed_distance(poly, np.array([1.0, 1.0])), 0)
        self.assertLess(polygon_signed_distance(poly, np.array([-1.0, -1.0])), 0)
        self.assertTrue(polygon_contains(poly, np.array([17.5, 60.0])))

    def test_from_config_grid_and_explicit(self):
        grid_cfg = {"keys": {"n": 12, "key_w_mm": 35.0, "key_h_mm": 120.0}}
        self.assertEqual(len(KeyLayout.from_config(grid_cfg)), 12)
        explicit = {
            "keys": [
                {"key_id": 7, "polygon_mm": [[0, 0], [10, 0], [10, 10], [0, 10]]},
                {"key_id": 9, "polygon_mm": [[10, 0], [20, 0], [20, 10], [10, 10]]},
            ]
        }
        layout = KeyLayout.from_config(explicit)
        self.assertEqual(layout.key_ids, [7, 9])
        self.assertEqual(layout.hit_test(np.array([5.0, 5.0])), 7)


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.layout = KeyLayout.grid(12, key_w_mm=35.0, key_h_mm=120.0)
        self.markers = synthetic_markers()

    def test_recovers_homography_and_is_healthy(self):
        calib = calibration_from_marker_corners(
            self.markers, paper_size_mm=PAPER, marker_inset_mm=INSET,
            marker_size_mm=MARKER, layout=self.layout,
        )
        self.assertLess(calib.reproj_err_px, 1e-6)
        self.assertTrue(calib.is_healthy)
        np.testing.assert_allclose(
            calib.homography / calib.homography[2, 2], H_TRUE / H_TRUE[2, 2], atol=1e-6
        )

    def test_key_at_matches_desk_hit_test(self):
        calib = calibration_from_marker_corners(
            self.markers, paper_size_mm=PAPER, marker_inset_mm=INSET,
            marker_size_mm=MARKER, layout=self.layout,
        )
        H_inv = np.linalg.inv(H_TRUE)
        for i in (0, 5, 11):
            mm = np.array([i * 35.0 + 17.5, 60.0])
            px = apply_homography(H_inv, [mm])[0]
            self.assertEqual(calib.key_at(px), i)

    def test_error_grows_with_a_bad_marker(self):
        """16 点有冗余，所以单点偏移必须体现在重投影误差上。"""
        good = calibration_from_marker_corners(
            self.markers, paper_size_mm=PAPER, marker_inset_mm=INSET,
            marker_size_mm=MARKER, layout=self.layout,
        )
        bad_markers = synthetic_markers(offset_px=6.0)
        bad = calibration_from_marker_corners(
            bad_markers, paper_size_mm=PAPER, marker_inset_mm=INSET,
            marker_size_mm=MARKER, layout=self.layout,
        )
        self.assertGreater(bad.reproj_err_px, good.reproj_err_px + 0.3)
        self.assertTrue(bad.is_healthy is False or bad.reproj_err_px > 0.3)

    def test_save_load_roundtrip(self):
        calib = calibration_from_marker_corners(
            self.markers, paper_size_mm=PAPER, marker_inset_mm=INSET,
            marker_size_mm=MARKER, layout=self.layout,
        )
        tmp = Path(__file__).resolve().parent / "_tmp_save_load"
        tmp.mkdir(exist_ok=True)
        try:
            path = tmp / "calibration.json"
            calib.save(path)
            loaded = Calibration.load(path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        np.testing.assert_allclose(loaded.homography, calib.homography, atol=1e-9)
        self.assertEqual(loaded.layout.key_ids, list(range(12)))
        mm = np.array([17.5, 60.0])
        px = apply_homography(np.linalg.inv(H_TRUE), [mm])[0]
        self.assertEqual(loaded.key_at(px), 0)

    def test_missing_marker_raises(self):
        broken = dict(self.markers)
        broken.pop(2)
        with self.assertRaises(ValueError):
            calibration_from_marker_corners(
                broken, paper_size_mm=PAPER, marker_inset_mm=INSET, marker_size_mm=MARKER
            )


class TestSmoothing(unittest.TestCase):
    def test_one_euro_is_identity_on_constant_signal(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.01)
        x = np.array([0.3, 0.7])
        for i in range(10):
            out = f(x, t=i / 30.0)
        np.testing.assert_allclose(out, x, atol=1e-6)

    def test_one_euro_reduces_noise(self):
        rng = np.random.default_rng(0)
        clean = np.zeros(3)
        noisy = [clean + rng.normal(0, 0.01, 3) for _ in range(60)]
        f = OneEuroFilter(min_cutoff=2.0, beta=0.01)
        out = [f(x, t=i / 30.0) for i, x in enumerate(noisy)]
        tail = np.array(out[20:])
        self.assertLess(tail.std(axis=0).mean(), np.std(noisy, axis=0).mean())

    def test_smoother_processes_hands(self):
        vs = VisionSmoother(min_cutoff=1.5, beta=0.01)
        frame = vs.process([fake_hand()], ts=0.0)
        self.assertFalse(frame.interpolated)
        self.assertEqual(len(frame.hands), 1)
        self.assertEqual(frame.hands[0].landmarks.shape, (21, 3))


class TestDropout(unittest.TestCase):
    def test_holds_within_window_then_resets(self):
        d = DropoutHandler(hold_s=0.5)
        hands, interp = d.update([fake_hand()], ts=1.0)
        self.assertFalse(interp)

        held, interp = d.update([], ts=1.2)
        self.assertTrue(interp)
        self.assertEqual(len(held), 1)
        self.assertLess(held[0].visibility[0], 1.0)  # 置信度随时间衰减

        held2, interp2 = d.update([], ts=1.45)
        self.assertTrue(interp2)

        empty, interp3 = d.update([], ts=1.55)  # 超过 0.5 s → 重置
        self.assertFalse(interp3)
        self.assertEqual(empty, [])

    def test_no_hold_before_any_detection(self):
        d = DropoutHandler(hold_s=0.5)
        self.assertEqual(d.update([], ts=0.0), ([], False))

    def test_smoother_marks_interpolated_frames(self):
        vs = VisionSmoother(hold_s=0.5)
        vs.process([fake_hand()], ts=0.0)
        frame = vs.process([], ts=0.2)
        self.assertTrue(frame.interpolated)
        self.assertTrue(bool(frame))
        later = vs.process([], ts=0.9)
        self.assertFalse(later.interpolated)
        self.assertFalse(bool(later))


class TestFrameSlot(unittest.TestCase):
    def test_latest_frame_wins_and_drops_are_counted(self):
        slot = FrameSlot()
        self.assertIsNone(slot.get())
        for i in range(3):
            slot.put(np.full((2, 2), i, dtype=np.uint8), ts=float(i))
        frame, ts = slot.get()
        self.assertEqual(int(frame[0, 0]), 2)  # 拿到的是最新那帧
        self.assertEqual(ts, 2.0)
        self.assertEqual(slot.dropped, 2)  # 前两帧被覆盖
        self.assertIsNone(slot.get())  # 取走后没有新帧


class TestSchema(unittest.TestCase):
    def test_hand_validates_shape(self):
        with self.assertRaises(ValueError):
            Hand(landmarks=np.zeros((20, 3), dtype=np.float32))

    def test_tips(self):
        frame = HandFrame(ts=0.0, hands=[fake_hand()])
        self.assertAlmostEqual(float(frame.tip("index")[1]), 0.35, places=5)
        self.assertEqual(set(frame.tips()), {"thumb", "index", "middle", "ring", "pinky"})

    def test_empty_frame_is_falsy(self):
        frame = empty_frame(1.0)
        self.assertFalse(bool(frame))
        self.assertEqual(frame.hands, [])
        self.assertIsNone(frame.tip())


if __name__ == "__main__":
    unittest.main()
