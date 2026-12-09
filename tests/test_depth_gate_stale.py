"""深度门控的“崩坏防护”与“读数过期可见”：第 5 轮收掉的两个隐患。

为什么要有这组测试
-----------------
第 4 轮做完滑窗统计 + 掌长滞回 + 单指不连坐之后，留下了两个**看着没问题、其实会骗人**
的缺口：

1. 滞回下界 0.85（38.25mm）距离“3D 整体崩坏”的合成手（0.4×≈36mm）只有 2mm 余量：
   一旦这只手被接受过，崩掉的 3D 仍会继续放行。本轮把下界收到 0.90（40.5mm），
   并加一道**帧间掌长跳变**门（超限帧按 bad_shape 拒掉，滞回状态一并清掉）；
2. 手离开画面、或手别置信度 < 0.35 时 `depths()` 根本不被调用，滑窗停在旧数据上，
   状态带的 `3D xx%` 会长期显示几秒前的读数。本轮给 `world_use_rate` 加时效：
   距最近一次 world_present 超过 `stale_after_s` 就返回 None，界面显示“3D —”。

跳变门的门槛是**按实测分布**定的（第 6 轮修正）
---------------------------------------------
第 5 轮先拍了个 0.30。真机录放实测（`tools/night/live_check.py` 新增的 `palm_jump`）
给出同一段录屏的相邻帧变化率 p50=2.5% / p90=23.3% / p95=26.9% / p99=35.2%——
0.30 切在 p95 与 p99 之间，等于把 2.9% 的**正常手抖**当成崩坏
（`depth_rate` 100% → 97.1%）。故门槛按 p99 重定为 **0.45**（比 p99 高约 30%）：
正常手势（含 25%~30% 的大挥动）全部放行，一跳 >45% 基本只可能是 3D 炸了或换了只手。
下面 `PalmJumpGateTest` 用三档跳变把这条口径钉死：25% 放行 / 45% 上下是分界 / 60% 必拒。

`world_use_rate` 的“现在”一律用调用方传入的 `ts`（不是 `time.time()`），所以这里的
时间全部是假时间，测试不需要 sleep。
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

import numpy as np

from src.app.camera_play import CameraSnapshot
from src.app.game_window import STAGE_HEIGHT, STAGE_WIDTH, STATUS_STRIP, GameView
from src.app.render import HOVER, PianoRenderer
from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.depth import (
    MAX_PALM_JUMP, MIN_PALM_MM, PALM_HYSTERESIS_SHRINK, STALE_AFTER_S,
    PalmDepthEstimator, palm_size_mm,
)
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame
from tools.night.tilt_model import Camera, HandPose, paper_calibration, to_hand_local

REST_ANGLES = (10.0, 15.0, 10.0)
_MIN_GUARD_MM = MIN_PALM_MM * PALM_HYSTERESIS_SHRINK  # 40.5mm：已接受后的下界


def hand_local(angles=REST_ANGLES) -> np.ndarray:
    """合成一只手的 21 点米制世界坐标（等价于 MediaPipe 的 hand_world_landmarks）。"""
    return to_hand_local(HandPose(angles_deg=angles).world())


def palm_mm(world_m: np.ndarray) -> float:
    return palm_size_mm(np.asarray(world_m, dtype=np.float64) * 1000.0)


def scaled_hand(target_mm: float, angles=REST_ANGLES) -> np.ndarray:
    """把合成手整体缩放到掌长恰好等于 `target_mm`（模拟 MediaPipe 米制估计的整体缩放）。"""
    base = hand_local(angles)
    return base * (float(target_mm) / palm_mm(base))


class PalmJumpGateTest(unittest.TestCase):
    """已接受的手掌长一帧之内跳 45% 以上 = 3D 估计崩了，这一帧不能放行。"""

    def test_band_lower_bound_is_tightened(self) -> None:
        # 下界 40.5mm：0.85 时代的 38.25mm 距离 0.4× 崩坏手只有 2mm 余量
        self.assertAlmostEqual(_MIN_GUARD_MM, 40.5)
        self.assertAlmostEqual(MAX_PALM_JUMP, 0.45, msg="门槛按实测 p99 重定过，又被改回去了？")
        self.assertAlmostEqual(PalmDepthEstimator().max_palm_jump, 0.45)
        # 崩坏方向（0.4× 的 90mm 手 = 36mm）现在落在下界之外
        self.assertLess(36.0, _MIN_GUARD_MM)

    def test_config_key_does_not_drift_from_the_default(self) -> None:
        """`config/dev.json` 会覆盖代码默认值：两边不一致时，测试锁住的那一套就不是线上跑的那一套。"""
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "config" / "dev.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            float(config["vision"]["world_depth_max_jump"]), MAX_PALM_JUMP,
            msg="配置里的 world_depth_max_jump 与 depth.py 的默认值不一致")

    def test_twentyfive_percent_gesture_is_not_rejected(self) -> None:
        """①25% 跳变（典型手势）不能拒——这正是第 5 轮 0.30 门槛误杀的那一段。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(90.0), "Right", 0.0), {})
        # 90 → 112.5 恰好 25%：真实手做大挥动 / 前后挪动时这个量级很常见
        self.assertNotEqual(estimator.depths(scaled_hand(112.5), "Right", 0.033), {},
                            msg=f"25% 的跳变被跳变门误杀：{estimator.stats}")
        self.assertEqual(estimator.stats["bad_shape"], 0)
        self.assertEqual(estimator.stats["used"], 2)
        self.assertEqual(estimator.stats["world_present"], 2)

    def test_sixty_percent_collapse_is_still_rejected(self) -> None:
        """②60% 跳变（3D 真崩坏）仍要拒，而且拒掉的帧不能污染跳变基准。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(90.0), "Right", 0.0), {})
        # 90 → 36 是 0.4× 整体崩坏（60% 跳变）：即便 36mm 同时越了下界，先由跳变门拦下
        self.assertEqual(estimator.depths(scaled_hand(36.0), "Right", 0.02), {})
        self.assertEqual(estimator.stats["bad_shape"], 1)
        self.assertNotIn("Right", estimator._last_palm, msg="崩坏帧不能留在跳变基准里")
        # 崩坏**持续**第二帧：基准已清，按首次区间判 → 仍是 palm_small，不会“习惯成自然”
        self.assertEqual(estimator.depths(scaled_hand(36.0), "Right", 0.04), {})
        self.assertEqual(estimator.stats["palm_small"], 1)
        self.assertEqual(estimator.stats["bad_shape"], 1, msg="第二帧不该再算成跳变")
        # 手回来（正常尺度）就恢复
        self.assertNotEqual(estimator.depths(scaled_hand(90.0), "Right", 0.06), {})
        self.assertEqual(estimator.stats["used"], 2)

    def test_fortyfour_percent_is_now_accepted(self) -> None:
        """90→50mm（跳 44.4%）在 0.45 口径下必须放行：0.30 时代拒掉的正是这类正常手。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(90.0), "Right", 0.0), {})
        self.assertNotEqual(estimator.depths(scaled_hand(50.0), "Right", 0.02), {},
                            msg="44.4% < 45%，这一帧不该被拒（0.30 时代被误杀的典型）")
        self.assertEqual(estimator.stats["bad_shape"], 0)

    def test_collapse_after_accept_is_rejected_and_hysteresis_cleared(self) -> None:
        """已接受后掌长 90 → 36（跳 60%）：这一帧按 bad_shape 拒掉，下帧回到首次区间。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        self.assertNotEqual(estimator.depths(scaled_hand(90.0), "Right", 0.0), {})
        self.assertTrue(estimator._palm_ok.get("Right"))
        self.assertEqual(estimator.depths(scaled_hand(36.0), "Right", 0.02), {})
        stats = estimator.stats
        self.assertEqual(stats["bad_shape"], 1)
        self.assertEqual(stats["world_present"], 2,
                         msg="跳变帧是有世界坐标的（只是不可信），得算进使用率分母")
        self.assertFalse(estimator._palm_ok.get("Right"),
                         msg="跳变之后必须回到“未接受”，不能保留滞回")
        self.assertNotIn("Right", estimator._last_palm,
                         msg="跳变基准也要清掉，下一帧重新走首次区间")
        # 42mm：在滞回宽区间 [40.5, 184] 之内、但在首次区间 [45, 160] 之外。
        # 只有“已经回到首次区间判定”才会被 palm_small 拒——这正是要证明的。
        self.assertEqual(estimator.depths(scaled_hand(42.0), "Right", 0.04), {})
        self.assertEqual(estimator.stats["palm_small"], 1)
        self.assertEqual(estimator.stats["bad_shape"], 1, msg="42mm 不该再被判成跳变")
        # 重新落进首次区间就又能用 3D
        self.assertNotEqual(estimator.depths(scaled_hand(50.0), "Right", 0.06), {})
        self.assertEqual(estimator.stats["used"], 2)

    def test_five_percent_jitter_is_not_killed(self) -> None:
        """真人做手势时掌长有 5~10% 抖动，45% 的门槛不能误杀正常手势。"""
        estimator = PalmDepthEstimator(smoothing=0.0)
        palms = [90.0, 94.5, 89.1, 115.0, 108.0, 94.5, 90.0]
        for index, target in enumerate(palms):
            depths = estimator.depths(scaled_hand(target), "Right", index * 0.033)
            self.assertNotEqual(depths, {},
                               msg=f"第 {index} 帧掌长 {target}mm 被跳变门误杀：{estimator.stats}")
        self.assertEqual(estimator.stats["used"], len(palms))
        self.assertEqual(estimator.stats["bad_shape"], 0)
        # 29.1% 的跳变（89.1→115）也必须放行：门槛在 45%，不是 30%
        self.assertEqual(estimator.stats["palm_small"] + estimator.stats["palm_large"], 0)

    def test_threshold_is_a_constructor_parameter(self) -> None:
        strict = PalmDepthEstimator(smoothing=0.0, max_palm_jump=0.10)
        strict.depths(scaled_hand(90.0), "Right", 0.0)
        self.assertEqual(strict.depths(scaled_hand(100.0), "Right", 0.02), {},
                         msg="11% 的跳变在 10% 门槛下该被拒")
        self.assertEqual(strict.stats["bad_shape"], 1)
        loose = PalmDepthEstimator(smoothing=0.0, max_palm_jump=0.50)
        loose.depths(scaled_hand(90.0), "Right", 0.0)
        self.assertNotEqual(loose.depths(scaled_hand(50.0), "Right", 0.02), {},
                            msg="44% 的跳变在 50% 门槛下该放行")

    def test_gap_resets_the_jump_baseline(self) -> None:
        """断流超过 gap_reset_s 后没有“相邻两帧”可比，换只手回来不该被判成跳变。"""
        estimator = PalmDepthEstimator(smoothing=0.0, gap_reset_s=0.35)
        self.assertNotEqual(estimator.depths(scaled_hand(150.0), "Right", 0.0), {})
        self.assertNotEqual(estimator.depths(scaled_hand(100.0), "Right", 1.0), {})
        self.assertEqual(estimator.stats["bad_shape"], 0)


class StaleReadingTest(unittest.TestCase):
    """`world_use_rate` 必须会过期：手走了就该显示“—”，不能挂着旧读数。"""

    def _warm(self, **kwargs) -> PalmDepthEstimator:
        estimator = PalmDepthEstimator(smoothing=0.0, **kwargs)
        self.assertNotEqual(estimator.depths(scaled_hand(90.0), "Right", 0.0), {})
        self.assertAlmostEqual(estimator.world_use_rate, 1.0)
        return estimator

    def test_reading_expires_after_stale_after_s(self) -> None:
        """③持续 2 秒没有 world_present（手离开画面）后返回 None。"""
        estimator = self._warm()
        self.assertAlmostEqual(STALE_AFTER_S, 1.5)
        # 手不在画面里：`depths()` 不再被调用，只有每帧一次的 `advance()` 在推进“现在”
        for tick in range(1, 21):  # 2 秒
            estimator.advance(tick * 0.1)
            if tick * 0.1 <= STALE_AFTER_S:
                self.assertIsNotNone(estimator.world_use_rate,
                                     msg=f"{tick * 0.1:.1f}s 还没过期，不该提前显示“—”")
        self.assertIsNone(estimator.world_use_rate, msg="2 秒没有世界坐标还显示百分比")
        # 计数本身没被篡改：只是“不做数”了
        self.assertEqual(estimator.stats["used"], 1)

    def test_rate_recovers_when_world_comes_back(self) -> None:
        """④重新有 world_present 后 rate 恢复成数值。"""
        estimator = self._warm()
        for tick in range(1, 21):
            estimator.advance(tick * 0.1)
        self.assertIsNone(estimator.world_use_rate)
        self.assertNotEqual(estimator.depths(scaled_hand(90.0), "Right", 2.05), {})
        self.assertAlmostEqual(estimator.world_use_rate, 1.0)

    def test_window_freeze_drops_old_frames(self) -> None:
        """⑤整条链路冻结 2 秒后回来：旧帧不能再被当成新帧计入统计。"""
        window = 8
        estimator = PalmDepthEstimator(smoothing=0.0, stats_window=window)
        for index in range(window):
            estimator.depths(scaled_hand(90.0), "Right", index * 0.02)
        self.assertEqual(estimator.stats["calls"], window)
        self.assertAlmostEqual(estimator.world_use_rate, 1.0)
        # 冻结 2 秒：这期间连 advance() 都没人调（摄像头线程卡住/切页），滑窗停在旧数据上
        estimator.advance(2.2)
        self.assertIsNone(estimator.world_use_rate, msg="冻结这么久还显示旧读数")
        self.assertNotEqual(estimator.depths(scaled_hand(90.0), "Right", 2.24), {})
        stats = estimator.stats
        self.assertEqual(stats["calls"], 1, msg=f"旧帧被当成新帧算进窗口了：{stats}")
        self.assertEqual(stats["used"], 1)
        self.assertAlmostEqual(estimator.world_use_rate, 1.0)

    def test_stale_boundary_is_explicit(self) -> None:
        """⑥边界取严格大于：恰好 `stale_after_s` 仍算新鲜，多一毫秒就过期。"""
        estimator = self._warm()
        estimator.advance(STALE_AFTER_S)
        self.assertAlmostEqual(estimator.world_use_rate, 1.0,
                              msg="恰好 1.5s 时该仍显示（时钟抖动落在边界上不该闪“—”）")
        estimator.advance(STALE_AFTER_S + 0.001)
        self.assertIsNone(estimator.world_use_rate)

    def test_reset_stats_clears_the_clock(self) -> None:
        """计数清零后不该残留“最近的 world_present”，否则下一次调用就立刻凑出一个 rate。"""
        estimator = self._warm()
        estimator.reset_stats()
        estimator.advance(0.5)
        self.assertIsNone(estimator.world_use_rate)


class StatusStripStaleDisplayTest(unittest.TestCase):
    """⑦状态带：rate 为 None 时显示“3D —”（灰色），有值时才显示百分比。"""

    @classmethod
    def setUpClass(cls) -> None:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        cls.config = json.loads((root / "config" / "dev.json").read_text(encoding="utf-8"))

    def _view(self) -> GameView:
        view = GameView(PianoRenderer(self.config), None, "free")
        view.page = "free"
        return view

    @staticmethod
    def _snapshot(rate: float | None) -> CameraSnapshot:
        return CameraSnapshot(
            "已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8), calibrated=True,
            hover=12, depth_mm=18.4, depth_channel="world", fps=29.7,
            world_use_rate=rate)

    def test_none_rate_renders_a_dash(self) -> None:
        detail = self._view().status_detail(self._snapshot(None))
        self.assertIn(("3D —", None), detail, msg=f"没有“3D —”：{detail}")
        self.assertFalse([text for text, _ in detail
                          if text.startswith("3D ") and "%" in text],
                         msg=f"过期读数仍显示成百分比：{detail}")

    def test_percentage_and_colour_rules_unchanged(self) -> None:
        good = self._view().status_detail(self._snapshot(1.0))
        self.assertIn(("3D 100%", None), good, msg=f"满使用率的显示变了：{good}")
        poor = self._view().status_detail(self._snapshot(0.5))
        self.assertIn(("3D 50%", HOVER), poor, msg=f"低于 60% 的提醒色丢了：{poor}")

    def test_uncalibrated_snapshot_keeps_the_reason_not_the_rate(self) -> None:
        view = self._view()
        view.camera = None
        snapshot = CameraSnapshot("等待角标；请把纸放平", preview=None, calibrated=False,
                                  world_use_rate=None)
        detail = view.status_detail(snapshot)
        self.assertEqual(len(detail), 1, msg=f"未标定时变成了一堆读数：{detail}")
        self.assertNotIn("3D —", [text for text, _ in detail])

    def test_strip_pixels_differ_between_dash_and_percentage(self) -> None:
        """渲染层旁证：同一块状态带，rate=None 与 rate=1.0 画出来必须不一样。"""
        view = self._view()
        boxes = []
        for rate in (None, 1.0):
            view.camera = SimpleNamespace(snapshot=self._snapshot(rate))
            left, top, right, bottom = view.keybed_rect()  # panel_y 随合并视图变化
            stage = np.zeros((STAGE_HEIGHT, STAGE_WIDTH, 3), dtype=np.uint8)
            view.draw_status_strip(stage)
            box = stage[bottom + 8:bottom + 8 + STATUS_STRIP - 8, left:right]
            self.assertGreater(float(box.std()), 1.0, msg="状态带没画出内容")
            boxes.append(box.astype(int))
        diff = float(np.abs(boxes[0] - boxes[1]).mean())
        self.assertGreater(diff, 0.5,
                           msg="“3D —”与“3D 100%”的像素完全一样，过期读数没被区分出来")


class SessionStalenessChainTest(unittest.TestCase):
    """`session.world_use_rate` 与 snapshot → 状态带这条传递链。"""

    def _session(self) -> tuple[PianoSession, Camera]:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "config" / "dev.json").read_text(encoding="utf-8"))
        camera = Camera.from_pitch(45.0)

        class _Clock:
            started = True

            def now(self) -> float:
                return 0.0

        synth = type("_S", (), {})()
        synth.clock = _Clock()
        synth.play = lambda *a, **k: None
        session = PianoSession(config, synth, NoteTrack(),
                               paper_calibration(camera, config["keyboard_paper"]))
        return session, camera

    def test_session_tick_makes_the_rate_expire(self) -> None:
        session, camera = self._session()
        world = hand_local()
        image = np.zeros((21, 3), dtype=np.float32)
        for index in range(3):
            hand = VisionHand(image, "Right", score=0.95, world=world)
            session.process(VisionHandFrame(ts=0.05 + index * 0.033, hands=[hand]),
                            camera.width, camera.height)
        self.assertAlmostEqual(session.world_use_rate, 1.0)
        # 手离开画面：每帧仍然 process（只是没有手），时间往前走 2 秒
        for index in range(40):
            session.process(VisionHandFrame(ts=0.2 + index * 0.05, hands=[]),
                            camera.width, camera.height)
        self.assertIsNone(session.world_use_rate,
                          msg="session 没有把“现在”推进给估计器，读数永不过期")
        # 手回来就恢复
        hand = VisionHand(image, "Right", score=0.95, world=world)
        session.process(VisionHandFrame(ts=2.3, hands=[hand]), camera.width, camera.height)
        self.assertAlmostEqual(session.world_use_rate, 1.0)

    def test_snapshot_carries_the_rate_to_the_band(self) -> None:
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "config" / "dev.json").read_text(encoding="utf-8"))
        view = GameView(PianoRenderer(config), None, "free")
        view.page = "free"
        snapshot = CameraSnapshot("已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8),
                                  calibrated=True, hover=None, world_use_rate=None)
        self.assertIn("3D —", [text for text, _ in view.status_detail(snapshot)])
        snapshot = CameraSnapshot("已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8),
                                  calibrated=True, hover=None, world_use_rate=0.87)
        self.assertIn("3D 87%", [text for text, _ in view.status_detail(snapshot)])


if __name__ == "__main__":
    unittest.main()
