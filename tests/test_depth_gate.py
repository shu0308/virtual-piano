"""3D 深度门控：掌长区间与拒绝原因计数。

为什么要有这组测试
------------------
`PalmDepthEstimator.depths()` 被门控拒掉时**只返回空字典**，检测器随即静默退回
图像口径——现场看不出是“本来就没有世界坐标”还是“有世界坐标但被判越界”。
两件事都要能被守住：

1. 上界：真机像素回放实测掌长 p95 = 116.4mm（851 帧），原上界 130mm 会切掉正常手，
   所以上界放到 160mm；这里用 `tools/night/tilt_model.py` 的合成手按比例缩放来钉住
   区间两端（125mm 必须放行、170mm 必须拒绝）；
2. 可观测：每次拒绝都归到一个 `REJECT_REASONS` 里，`stats` 能读、`reset_stats()` 能清。
"""

from __future__ import annotations

import unittest

import numpy as np

from src.core.vision.depth import (
    MAX_PALM_MM, MIN_PALM_MM, REJECT_REASONS, PalmDepthEstimator, palm_size_mm,
)
from tools.night.tilt_model import HandPose, to_hand_local

# 静止姿态（与 tools/night/tilt_model.py 的 STYLE_CURL["rest"] 同量级）
REST_ANGLES = (10.0, 15.0, 10.0)


def hand_local(angles=REST_ANGLES) -> np.ndarray:
    """合成一只手的 21 点米制世界坐标（等价于 MediaPipe 的 hand_world_landmarks）。"""
    return to_hand_local(HandPose(angles_deg=angles).world())


def palm_mm(world_m: np.ndarray) -> float:
    """米制世界坐标 → 掌长毫米。"""
    return palm_size_mm(np.asarray(world_m, dtype=np.float64) * 1000.0)


def scaled_hand(target_mm: float, angles=REST_ANGLES) -> np.ndarray:
    """把合成手整体缩放到掌长恰好等于 `target_mm`。

    真实 MediaPipe 的米制估计会随手离相机远近整体缩放，这个缩放正是门控要挡的东西，
    所以测试直接用“比例”造出目标掌长，而不是去改手模型本身。
    """
    base = hand_local(angles)
    return base * (float(target_mm) / palm_mm(base))


class PalmRangeGateTest(unittest.TestCase):
    def test_125mm_palm_is_accepted(self) -> None:
        """125mm 属于正常成人手（腕→食指 MCP），必须放行。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        world = scaled_hand(125.0)
        self.assertAlmostEqual(palm_mm(world), 125.0, delta=0.5, msg="造手没造准")
        depths = estimator.depths(world, "Right", 0.0)
        self.assertNotEqual(depths, {}, msg=f"125mm 掌长被误拒：{estimator.stats}")
        self.assertEqual(set(depths), {"thumb", "index", "middle", "ring", "pinky"})
        self.assertEqual(estimator.stats["used"], 1)
        self.assertEqual(estimator.stats["calls"], 1)

    def test_upper_bound_covers_real_hand_scale_drift(self) -> None:
        """上界 160mm 的依据：真机 p95=116.4mm，再留尺度抖动余量。

        150mm 在旧上界（130mm）下会被判越界、静默退回图像口径；现在必须放行。
        """
        self.assertGreater(MAX_PALM_MM, 130.0)
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(150.0), "Right", 0.0), {},
                            msg=f"150mm 掌长被误拒：{estimator.stats}")

    def test_170mm_palm_is_rejected_and_counted(self) -> None:
        self.assertGreater(170.0, MAX_PALM_MM)
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertEqual(estimator.depths(scaled_hand(170.0), "Right", 0.0), {})
        stats = estimator.stats
        self.assertEqual(stats["palm_large"], 1)
        self.assertEqual(stats["calls"], 1)
        self.assertEqual(stats["used"], 0)

    def test_shrunken_hand_is_still_rejected(self) -> None:
        """原有行为：整体缩小 0.4 倍（3D 估计崩了）仍然不接受。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertLess(palm_mm(hand_local()) * 0.4, MIN_PALM_MM)
        self.assertEqual(estimator.depths(hand_local() * 0.4, "Right", 0.0), {})
        self.assertEqual(estimator.stats["palm_small"], 1)


class RejectReasonStatsTest(unittest.TestCase):
    def test_bad_shape_is_counted(self) -> None:
        """点数不对 / 含 nan 的帧算 `bad_shape`，不是 `no_world`。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertEqual(estimator.depths(np.zeros((20, 3)), "Right", 0.0), {})
        broken = hand_local().copy()
        broken[7] = np.nan
        self.assertEqual(estimator.depths(broken, "Right", 0.0), {})
        stats = estimator.stats
        self.assertEqual(stats["bad_shape"], 2)
        self.assertEqual(stats["no_world"], 0)
        self.assertEqual(stats["calls"], 2)

    def test_every_reason_has_a_key(self) -> None:
        estimator = PalmDepthEstimator(smoothing=0.0)
        stats = estimator.stats
        for name in ("calls", "used", *REJECT_REASONS):
            self.assertIn(name, stats)
            self.assertEqual(stats[name], 0)
        # 没有世界坐标：算 no_world，不能算成形状问题
        self.assertEqual(estimator.depths(None, "Right", 0.0), {})
        self.assertEqual(estimator.stats["no_world"], 1)
        # 手指深度离谱（指尖被拉到 40cm 外）：算 depth_outlier。
        # 第 4 轮起单指异常**不连坐**：只排掉那一根，其余四指照常返回。
        world = hand_local().copy()
        world[8] = world[8] + np.array([0.0, 0.0, 0.4])
        kept = estimator.depths(world, "Right", 0.0)
        self.assertEqual(set(kept), {"thumb", "middle", "ring", "pinky"})
        self.assertEqual(estimator.stats["depth_outlier"], 1)

    def test_reset_stats_clears_counters_only(self) -> None:
        estimator = PalmDepthEstimator(smoothing=0.0)
        good = scaled_hand(125.0)
        self.assertNotEqual(estimator.depths(good, "Right", 0.0), {})
        # 第 4 轮起掌长门控带滞回：刚接受过的这只手在 [MIN*0.85, MAX*1.15] 内继续接受，
        # 所以这里要用**跳出宽区间**的 200mm 才代表一次真实的拒绝。
        self.assertEqual(estimator.depths(scaled_hand(200.0), "Right", 0.01), {})
        self.assertEqual(estimator.stats["calls"], 2)
        estimator.reset_stats()
        stats = estimator.stats
        self.assertEqual(stats["calls"], 0)
        self.assertEqual(stats["used"], 0)
        self.assertEqual(sum(stats[name] for name in REJECT_REASONS), 0)
        # 掌心符号与平滑状态不受影响：同一只手再喂一次仍给出同样的读数
        again = estimator.depths(good, "Right", 1.0)
        self.assertNotEqual(again, {})
        self.assertEqual(estimator.sign.get("Right"), -1.0)


class SessionDepthStatsTest(unittest.TestCase):
    """`PianoSession.depth_stats` 必须原样转手估计器的计数（界面靠它算使用率）。"""

    def test_session_exposes_estimator_stats(self) -> None:
        import json
        from pathlib import Path

        from src.core.audio.midi import NoteTrack
        from src.core.session import PianoSession
        from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame
        from tools.night.tilt_model import Camera, paper_calibration

        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "config" / "dev.json").read_text(encoding="utf-8"))
        paper = config["keyboard_paper"]
        camera = Camera.from_pitch(45.0)

        class _Clock:
            started = True

            def now(self) -> float:
                return 0.0

        synth = type("_S", (), {})()
        synth.clock = _Clock()
        synth.play = lambda *a, **k: None
        session = PianoSession(config, synth, NoteTrack(), paper_calibration(camera, paper))
        self.assertEqual(session.depth_stats["calls"], 0)
        world = hand_local()
        image = np.zeros((21, 3), dtype=np.float32)
        for index in range(4):
            hand = VisionHand(image, "Right", score=0.95, world=None if index == 3 else world)
            frame = VisionHandFrame(ts=0.05 + index * 0.033, hands=[hand])
            session.process(frame, camera.width, camera.height)
        stats = session.depth_stats
        self.assertEqual(stats["calls"], 4)
        self.assertEqual(stats["used"], 3)
        self.assertEqual(stats["no_world"], 1)
        # last_depth_channel 的语义没变：最近一次拿到深度就是 world
        self.assertEqual(session.last_depth_channel, "image")


if __name__ == "__main__":
    unittest.main()
