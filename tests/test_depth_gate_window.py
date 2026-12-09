"""3D 深度门控的四个“看似能用、实则误导”的行为：滑窗、分母、滞回、单指连坐。

为什么要有这组测试
------------------
第 3 轮把掌长上界放宽到 160mm 之后，状态带上的“3D xx%”仍然可能在说谎：

1. 计数是**整局累计**的——开局几帧误判（手还没举稳、3D 估计刚起来）会长期压低
   这个百分比，现场看不出“现在已经好了”；
2. 分母是 `calls`——把“这一帧本来就没有世界坐标”也算进分母，使用率显得比实际乐观；
3. 掌长门控**逐帧硬判**——真手停在 160mm 附近时，“用 3D / 退回图像”逐帧翻脸，
   而下压阈值在两种口径下不是同一把尺，灵敏度跟着抖；
4. `MAX_FINGER_DEPTH_MM` 是“一根手指离谱就丢整帧”——握拳时拇指常被估崩，
   其余四指的正常读数被连坐丢掉。

四条行为各自独立，这里按条分组钉住。
"""

from __future__ import annotations

import unittest

import numpy as np

from src.core.vision.depth import (
    MAX_FINGER_DEPTH_MM, MAX_PALM_MM, MIN_PALM_MM, PALM_HYSTERESIS_GROW,
    PALM_HYSTERESIS_SHRINK, REJECT_REASONS, STATS_WINDOW, PalmDepthEstimator,
    palm_size_mm,
)
from tools.night.tilt_model import HandPose, to_hand_local

REST_ANGLES = (10.0, 15.0, 10.0)
ALL_FINGERS = {"thumb", "index", "middle", "ring", "pinky"}


def hand_local(angles=REST_ANGLES) -> np.ndarray:
    """合成一只手的 21 点米制世界坐标（等价于 MediaPipe 的 hand_world_landmarks）。"""
    return to_hand_local(HandPose(angles_deg=angles).world())


def palm_mm(world_m: np.ndarray) -> float:
    return palm_size_mm(np.asarray(world_m, dtype=np.float64) * 1000.0)


def scaled_hand(target_mm: float, angles=REST_ANGLES) -> np.ndarray:
    """把合成手整体缩放到掌长恰好等于 `target_mm`（模拟 MediaPipe 米制估计的整体缩放）。"""
    base = hand_local(angles)
    return base * (float(target_mm) / palm_mm(base))


def feed(estimator: PalmDepthEstimator, worlds, side: str = "Right", dt: float = 0.01,
         start: float = 0.0):
    """按帧间隔 `dt` 依次喂一串世界坐标，返回每帧的返回值列表。"""
    out = []
    for index, world in enumerate(worlds):
        out.append(estimator.depths(world, side, start + index * dt))
    return out


class SlidingWindowStatsTest(unittest.TestCase):
    """统计只覆盖最近 `stats_window` 次调用，开局误判必须能滑出去。"""

    def test_window_size_is_exposed(self) -> None:
        self.assertEqual(PalmDepthEstimator().stats["window"], STATS_WINDOW)
        self.assertEqual(STATS_WINDOW, 240)
        self.assertEqual(PalmDepthEstimator(stats_window=24).stats["window"], 24)

    def test_early_misjudgement_slides_out_of_window(self) -> None:
        """造 N+20 次调用：前 20 次掌长崩了（整帧拒），后 N 次正常——窗口里应只看得到后面。"""
        window = 12
        estimator = PalmDepthEstimator(smoothing=0.0, stats_window=window)
        bad = scaled_hand(200.0)   # 跳出滞回宽区间，必定被拒
        good = scaled_hand(125.0)
        feed(estimator, [bad] * 20 + [good] * window)
        stats = estimator.stats
        self.assertEqual(stats["calls"], window, msg=f"窗口没有按 N 截断：{stats}")
        self.assertEqual(stats["palm_large"], 0, msg=f"早期误判没滑出窗口：{stats}")
        self.assertEqual(stats["used"], window)
        self.assertEqual(stats["world_present"], window)

    def test_counts_cover_only_the_last_n_calls(self) -> None:
        """前 5 次无世界坐标、接着 5 次掌长崩、最后 5 次放行；窗口 10 只该看到后两段。"""
        estimator = PalmDepthEstimator(smoothing=0.0, stats_window=10)
        feed(estimator, [None] * 5 + [scaled_hand(200.0)] * 5 + [scaled_hand(125.0)] * 5)
        stats = estimator.stats
        self.assertEqual(stats["calls"], 10)
        self.assertEqual(stats["no_world"], 0, msg=f"最早的 5 次该被滑掉：{stats}")
        self.assertEqual(stats["palm_large"], 5)
        self.assertEqual(stats["used"], 5)

    def test_reset_stats_clears_the_window(self) -> None:
        estimator = PalmDepthEstimator(smoothing=0.0, stats_window=8)
        feed(estimator, [scaled_hand(125.0)] * 3 + [None] * 2)
        self.assertEqual(estimator.stats["calls"], 5)
        estimator.reset_stats()
        stats = estimator.stats
        self.assertEqual(stats["calls"], 0)
        self.assertEqual(stats["used"], 0)
        self.assertEqual(stats["world_present"], 0)
        self.assertEqual(sum(stats[name] for name in REJECT_REASONS), 0)
        self.assertEqual(stats["window"], 8, msg="窗口大小是配置，不该被 reset 改掉")
        self.assertIsNone(estimator.world_use_rate)


class DenominatorTest(unittest.TestCase):
    """`world_use_rate` 的分母是 `world_present`，不是 `calls`。"""

    def test_world_use_rate_divides_by_world_present(self) -> None:
        estimator = PalmDepthEstimator(smoothing=0.0, stats_window=64)
        # 3 帧根本没世界坐标 + 4 帧放行 + 3 帧有世界坐标但被掌长门控拒掉
        feed(estimator, [None] * 3
             + [scaled_hand(125.0)] * 4
             + [scaled_hand(200.0)] * 3)
        stats = estimator.stats
        self.assertEqual(stats["calls"], 10)
        self.assertEqual(stats["no_world"], 3)
        self.assertEqual(stats["world_present"], 7, msg=f"world_present 口径不对：{stats}")
        self.assertEqual(stats["used"], 4)
        self.assertAlmostEqual(estimator.world_use_rate, 4 / 7, places=6)
        # 旧口径（used / calls）会把使用率算成 40%，比实际乐观——这正是本轮要修的地方
        self.assertAlmostEqual(stats["used"] / stats["calls"], 0.4, places=6)

    def test_world_use_rate_is_none_without_world_coordinates(self) -> None:
        """一次世界坐标都没拿到时返回 None（不能除零，也别把“没数据”显示成 0%）。"""
        estimator = PalmDepthEstimator(smoothing=0.0, stats_window=16)
        feed(estimator, [None] * 5)
        stats = estimator.stats
        self.assertEqual(stats["world_present"], 0)
        self.assertEqual(stats["calls"], 5)
        self.assertIsNone(estimator.world_use_rate)

    def test_malformed_world_does_not_count_as_present(self) -> None:
        """点数不对/含 nan 的帧不算“拿到世界坐标”，否则分母又会被撑大。"""
        estimator = PalmDepthEstimator(smoothing=0.0, stats_window=16)
        estimator.depths(np.zeros((20, 3)), "Right", 0.0)
        self.assertEqual(estimator.stats["bad_shape"], 1)
        self.assertEqual(estimator.stats["world_present"], 0)
        self.assertIsNone(estimator.world_use_rate)


class PalmHysteresisTest(unittest.TestCase):
    """掌长门控要滞回：进主区间才算接受，出去要出宽区间才算拒绝。"""

    def test_band_constants_match_the_spec(self) -> None:
        # 第 5 轮把下界从 0.85 收到 0.90：45*0.90=40.5mm，仍然宽于 3D 崩坏手（0.4×≈36mm）
        self.assertAlmostEqual(MIN_PALM_MM * PALM_HYSTERESIS_SHRINK, 45.0 * 0.90)
        self.assertAlmostEqual(MAX_PALM_MM * PALM_HYSTERESIS_GROW, 160.0 * 1.15)
        # 主区间上界 160mm，宽区间上界 184mm：175mm 在带内、200mm 在带外
        self.assertGreater(MAX_PALM_MM * PALM_HYSTERESIS_GROW, 175.0)
        self.assertLess(MAX_PALM_MM * PALM_HYSTERESIS_GROW, 200.0)

    def test_accept_then_tolerate_within_guard_band(self) -> None:
        """155mm 首次接受后，175mm 仍在宽区间里，必须继续用 3D，不能逐帧翻脸。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(155.0), "Right", 0.0), {})
        depths = estimator.depths(scaled_hand(175.0), "Right", 0.02)
        self.assertNotEqual(depths, {}, msg=f"滞回带内的 175mm 被拒：{estimator.stats}")
        self.assertEqual(set(depths), ALL_FINGERS)
        self.assertEqual(estimator.stats["used"], 2)
        self.assertEqual(estimator.stats["palm_large"], 0)

    def test_reject_beyond_guard_band(self) -> None:
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(155.0), "Right", 0.0), {})
        self.assertEqual(estimator.depths(scaled_hand(200.0), "Right", 0.02), {})
        self.assertEqual(estimator.stats["palm_large"], 1)
        self.assertFalse(estimator._palm_ok.get("Right"), msg="跳出宽区间后应回到未接受")

    def test_after_leaving_band_must_reenter_primary_range(self) -> None:
        """拒掉一次之后，170mm 落在 [160, 184] 的 Guard 带里也必须重新进主区间才行。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(155.0), "Right", 0.0), {})
        self.assertEqual(estimator.depths(scaled_hand(200.0), "Right", 0.02), {})
        self.assertEqual(estimator.depths(scaled_hand(170.0), "Right", 0.04), {},
                         msg="离开宽区间后 170mm 不该被滞回放行")
        self.assertEqual(estimator.stats["palm_large"], 2)
        # 回到主区间 155mm 才重新接受
        self.assertNotEqual(estimator.depths(scaled_hand(155.0), "Right", 0.06), {})
        self.assertTrue(estimator._palm_ok.get("Right"))
        self.assertEqual(estimator.stats["used"], 2)

    def test_gap_resets_hysteresis(self) -> None:
        """换手/断流（超过 gap_reset_s 没有这只手）后，滞回状态必须重来。"""
        estimator = PalmDepthEstimator(smoothing=0.0, gap_reset_s=0.35)
        self.assertNotEqual(estimator.depths(scaled_hand(155.0), "Right", 0.0), {})
        self.assertTrue(estimator._palm_ok.get("Right"))
        # 断流 1 秒后同一只手带着 175mm 回来：没进过主区间，应该被拒
        self.assertEqual(estimator.depths(scaled_hand(175.0), "Right", 1.35), {})
        self.assertEqual(estimator.stats["palm_large"], 1)
        # 重新进主区间就又能用
        self.assertNotEqual(estimator.depths(scaled_hand(155.0), "Right", 1.40), {})

    def test_hysteresis_is_per_hand(self) -> None:
        """左手被接受，不能让右手 175mm 也直接过关（换手）。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(155.0), "Left", 0.0), {})
        self.assertEqual(estimator.depths(scaled_hand(175.0), "Right", 0.01), {})
        self.assertEqual(estimator.stats["palm_large"], 1)


class SingleFingerOutlierTest(unittest.TestCase):
    """某根手指深度离谱时只排掉那一根，别的照常返回。"""

    def test_outlier_excludes_only_that_finger(self) -> None:
        estimator = PalmDepthEstimator(smoothing=0.0)
        world = hand_local().copy()
        world[8] = world[8] + np.array([0.0, 0.0, 0.4])  # 食指指尖被拉到 40cm 外
        depths = estimator.depths(world, "Right", 0.0)
        self.assertEqual(set(depths), ALL_FINGERS - {"index"},
                         msg=f"其余四指被连坐排掉了：{estimator.stats}")
        for value in depths.values():
            self.assertLess(abs(value), MAX_FINGER_DEPTH_MM)
        stats = estimator.stats
        self.assertEqual(stats["depth_outlier"], 1)
        self.assertEqual(stats["used"], 1, msg="排掉单指后仍有读数，这一帧算用上了 3D")
        self.assertAlmostEqual(estimator.world_use_rate, 1.0)

    def test_all_fingers_outlier_returns_empty(self) -> None:
        from src.core.vision.depth import TIPS

        estimator = PalmDepthEstimator(smoothing=0.0)
        world = hand_local().copy()
        for tip in TIPS.values():
            world[tip] = world[tip] + np.array([0.0, 0.0, 0.4])
        self.assertEqual(estimator.depths(world, "Right", 0.0), {})
        stats = estimator.stats
        self.assertEqual(stats["depth_outlier"], 1)
        self.assertEqual(stats["used"], 0)
        self.assertEqual(stats["world_present"], 1)

    def test_outlier_does_not_flip_the_palm_sign(self) -> None:
        """一根崩掉的手指不能把整只手的掌心方向翻号，否则其余手指读数全变号。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        clean = estimator.depths(hand_local(), "Right", 0.0)
        estimator.reset()
        estimator.reset_stats()
        world = hand_local().copy()
        world[8] = world[8] + np.array([0.0, 0.0, 0.4])
        partial = estimator.depths(world, "Right", 0.0)
        for finger, value in partial.items():
            self.assertAlmostEqual(value, clean[finger], delta=1e-6,
                                   msg=f"{finger} 的读数被异常手指带偏了")


if __name__ == "__main__":
    unittest.main()
