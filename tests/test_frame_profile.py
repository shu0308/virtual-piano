"""每帧开销剖析与两项"零行为变更"优化的测试。

这一轮只做两件不改判定的优化，测试的目标不是"跑得快不快"（那种断言必然 flaky），
而是把优化**赖以成立的行为**钉死：

1. `frame_profile` 的聚合口径——占比必须归一、热点排名不能把合并项算进去、
   跨次中位数不能被某一次的 None 拖成 0、对账函数不能对差异宽容；
2. `StageMarks` 这条剖析旁路——默认路径**一次时钟都不读**（否则剖析本身就改了被测路径）；
3. 键位几何缓存——第二次调用复用同一份投影、标定变了就重算、缓存热与冷画出的像素逐位相同、
   缓存命中时根本不调 `apply_homography`；
4. One-Euro 标量快路径——与 ndarray 路径逐位相同，且平滑器确实只走这条快路径；
5. 两个指纹对账函数在空/缺字段上不炸（`_ljust` 只吃字符串，`None`/`int` 要先转）。
"""

from __future__ import annotations

import json
import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import vision_demo  # noqa: E402
from scripts.vision_demo import draw_overlay, key_geometry, load_layout  # noqa: E402
from src.core.vision import Calibration  # noqa: E402
from src.core.vision.depth import palm_size_mm  # noqa: E402
from src.core.vision.hands import HandTracker, StageMarks  # noqa: E402
from src.core.vision.schema import Hand  # noqa: E402
from src.core.vision.smooth import OneEuroFilter, VisionSmoother  # noqa: E402
from tools.night.frame_profile import (  # noqa: E402
    FINGERPRINT_FIELDS, _BaselineStrategy, _DownscaleStrategy, _EveryOtherStrategy,
    _Quality, compare_fingerprints, median_of_runs, rank_hotspots, render_fingerprints,
    render_table, render_tradeoff, stage_shares, stage_table, tradeoff_arms,
    tradeoff_summary,
)


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _calibration(config: dict, homography=None) -> Calibration:
    """640×480 的合成相机：纸面铺满 x∈[40,600]、y∈[30,450]。"""
    paper = config["keyboard_paper"]
    paper_w, paper_h = paper["page_mm"]
    if homography is None:
        sx = paper_w / (600 - 40)
        sy = paper_h / (450 - 30)
        homography = np.array([[sx, 0.0, -40.0 * sx],
                               [0.0, sy, -30.0 * sy],
                               [0.0, 0.0, 1.0]], dtype=np.float64)
    return Calibration(
        homography=homography,
        paper_size_mm=(float(paper_w), float(paper_h)),
        reproj_err_px=0.2,
        layout=load_layout(paper),
        meta={"paper": paper, "image_size": [640, 480], "mirrored": False},
    )


def _hand(seed: int = 0, slot: str = "h0", side: str = "Right") -> Hand:
    rng = np.random.default_rng(seed)
    return Hand(landmarks=rng.random((21, 3)).astype(np.float32), handedness=side,
                visibility=np.full(21, 0.9, dtype=np.float32), score=0.9, slot=slot)


def _bits(value: float) -> bytes:
    return struct.pack("<d", float(value))


class StageMarksTest(unittest.TestCase):
    """剖析旁路：挂在检测里，但默认必须完全不存在。"""

    def test_no_sink_never_reads_the_clock(self) -> None:
        """默认路径一次时钟都不读——否则剖析工具自己就在给被测路径加开销。"""
        reads = []

        def clock() -> float:
            reads.append(1)
            return 0.5

        marks = StageMarks(None, clock=clock)
        for _ in range(4):
            marks.stamp()
        marks.flush()
        self.assertEqual(reads, [])
        self.assertEqual(marks._marks, [])

    def test_three_segments_are_written_in_milliseconds(self) -> None:
        values = iter([1.000, 1.005, 1.020, 1.021])  # pre 5ms / infer 15ms / post 1ms
        sink: dict = {}
        marks = StageMarks(sink, clock=lambda: next(values))
        for _ in range(4):
            marks.stamp()
        marks.flush()
        self.assertEqual(sorted(sink), ["infer", "post", "pre"])
        self.assertAlmostEqual(sink["pre"], 5.0, places=6)
        self.assertAlmostEqual(sink["infer"], 15.0, places=6)
        self.assertAlmostEqual(sink["post"], 1.0, places=6)

    def test_incomplete_marks_are_dropped_without_raising(self) -> None:
        """少打点/多打点都不能抛：计时是旁观者，任何情况下不该让一帧检测失败。"""
        sink: dict = {}
        marks = StageMarks(sink, clock=lambda: 0.0)
        marks.stamp()
        marks.stamp()
        marks.flush()
        self.assertEqual(sink, {})
        self.assertEqual(marks._marks, [])

    def test_flush_clears_so_each_frame_is_independent(self) -> None:
        values = iter([0.000, 0.001, 0.003, 0.004, 1.000, 1.002, 1.010, 1.011])
        sink: dict = {}
        marks = StageMarks(sink, clock=lambda: next(values))
        for _ in range(4):
            marks.stamp()
        marks.flush()
        first = dict(sink)
        for _ in range(4):
            marks.stamp()
        marks.flush()
        self.assertAlmostEqual(first["pre"], 1.0, places=6)
        self.assertAlmostEqual(sink["pre"], 2.0, places=6)
        self.assertAlmostEqual(sink["infer"], 8.0, places=6)

    def test_detect_takes_marks_as_keyword_only(self) -> None:
        import inspect

        parameters = inspect.signature(HandTracker.detect).parameters
        self.assertIn("marks", parameters)
        self.assertEqual(parameters["marks"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIsNone(parameters["marks"].default)


class StageAggregationTest(unittest.TestCase):
    """报告的几张表都是从这几个纯函数出来的，口径错了整份报告就错。"""

    def test_stage_shares_sum_to_one(self) -> None:
        totals = {"read": 1.0, "infer": 8.0, "overlay": 1.0}
        shares = stage_shares(totals)
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)
        self.assertAlmostEqual(shares["infer"], 0.8, places=9)

    def test_missing_stage_counts_as_zero_but_is_still_listed(self) -> None:
        shares = stage_shares({"read": 2.0, "infer": 2.0})
        self.assertEqual(shares["smooth"], 0.0)
        self.assertIn("preview", shares)

    def test_empty_totals_give_empty_shares(self) -> None:
        """一帧都没跑时不能凭空造出 0% 的表——那会被读成"这些阶段免费"。"""
        self.assertEqual(stage_shares({}), {})

    def test_rank_hotspots_is_descending(self) -> None:
        shares = {"infer": 0.5, "smooth": 0.2, "overlay": 0.1, "read": 0.05}
        ranked = rank_hotspots(shares, 3)
        self.assertEqual([item["stage"] for item in ranked], ["infer", "smooth", "overlay"])
        self.assertGreater(ranked[0]["share"], ranked[1]["share"])

    def test_rank_hotspots_skips_rollups_and_unknown_names(self) -> None:
        """合并项（detect/draw）与表外的名字都不参与排名，否则热点头名永远是"检测"。"""
        shares = {"infer": 0.5, "detect": 0.9, "draw": 0.4, "churn": 0.99}
        ranked = rank_hotspots(shares, 5)
        self.assertEqual([item["stage"] for item in ranked], ["infer"])

    def test_rank_hotspots_tie_follows_stage_order(self) -> None:
        shares = {"overlay": 0.1, "smooth": 0.1, "infer": 0.1}
        ranked = rank_hotspots(shares, 3)
        self.assertEqual([item["stage"] for item in ranked], ["infer", "smooth", "overlay"])

    def test_median_of_runs_ignores_none(self) -> None:
        self.assertEqual(median_of_runs([1.0, None, 3.0]), 2.0)
        self.assertEqual(median_of_runs([None, None]), None)
        self.assertEqual(median_of_runs([5.0]), 5.0)

    def test_median_of_runs_even_count_averages_the_middle(self) -> None:
        self.assertEqual(median_of_runs([4.0, 1.0, 3.0, 2.0]), 2.5)

    def test_stage_table_reports_none_for_absent_stage(self) -> None:
        runs = [
            {"ms": {"infer": [1.0, 2.0, 3.0]}, "shares": {"infer": 1.0}},
            {"ms": {"infer": [2.0, 4.0, 6.0]}, "shares": {"infer": 1.0}},
        ]
        table = stage_table(runs)
        self.assertEqual(table["infer"]["p50"], 3.0)   # median(2, 4)
        self.assertEqual(table["infer"]["n"], 3)
        self.assertIsNone(table["smooth"]["p50"])      # 没测到 ≠ 0 毫秒

    def test_render_table_survives_empty_report(self) -> None:
        text = render_table({"tool": "frame_profile", "rounds": {}})
        self.assertIn("每帧开销剖析", text)
        self.assertIn("—", text)  # 没数据写破折号，不写 0


class FingerprintCompareTest(unittest.TestCase):
    """两次评测的对账：不许"差不多就行"。"""

    def _report(self, **overrides) -> dict:
        report = {
            "decode": {"frames": 915},
            "frame_layer": {
                "hand_rate": 0.706, "world_rate": 1.0, "depth_rate": 0.9981,
                "palm_mm": {"p5": 71.1, "p50": 89.0, "p95": 115.4},
                "palm_jump": {"p99": 23.8},
                "counts": {"hands": 1027, "hands_with_world": 1027,
                           "hands_with_depth": 1025},
            },
            "slot_stability": {"churn": 23, "handedness_flips": 53,
                               "keyed_by_handedness": {"churn": 41}},
            "session": {
                "events": {"total": 20, "drop": {"aborted": 13, "rejected": 336}},
                "geometry": {"hands": 1033, "hands_on_keybed": 572},
                "notes_played": 20,
            },
        }
        for path, value in overrides.items():
            node = report
            keys = path.split(".")
            for key in keys[:-1]:
                node = node[key]
            node[keys[-1]] = value
        return report

    def test_identical_reports_pass(self) -> None:
        result = compare_fingerprints(self._report(), self._report())
        self.assertTrue(result["equal"])
        self.assertEqual(result["differing"], 0)
        self.assertEqual(result["checked"], len(FINGERPRINT_FIELDS))

    def test_one_event_difference_fails_and_names_the_field(self) -> None:
        after = self._report(**{"session.events.total": 21})
        result = compare_fingerprints(self._report(), after)
        self.assertFalse(result["equal"])
        self.assertEqual([row["field"] for row in result["diff"]],
                         ["session.events.total"])
        self.assertEqual(result["diff"][0]["before"], 20)
        self.assertEqual(result["diff"][0]["after"], 21)

    def test_every_fingerprint_field_is_nested_and_present(self) -> None:
        """字段路径写错会让"逐位相同"变成"两边都是 <缺失>"的假通过。"""
        result = compare_fingerprints(self._report(), self._report())
        for row in result["fields"]:
            self.assertNotEqual(row["before"], "<缺失>", msg=row["field"])
            self.assertNotEqual(row["after"], "<缺失>", msg=row["field"])

    def test_missing_field_still_compares(self) -> None:
        after = self._report()
        del after["slot_stability"]["churn"]
        result = compare_fingerprints(self._report(), after)
        self.assertFalse(result["equal"])
        self.assertEqual(result["diff"][0]["after"], "<缺失>")

    def test_render_handles_non_string_values(self) -> None:
        """`_ljust` 只吃字符串：int/None 混进来必须被转成文本，不能抛 TypeError。"""
        result = compare_fingerprints(self._report(), self._report())
        result["fields"].append({"field": "x", "before": None, "after": 3, "equal": False})
        text = render_fingerprints(result)
        self.assertIn("None", text)
        self.assertIn("不同", text)


class KeyGeometryCacheTest(unittest.TestCase):
    """`draw_overlay` 里那层缓存：复用同一份投影，且一个像素都不许变。"""

    def setUp(self) -> None:
        self.config = _config()
        self.paper = self.config["keyboard_paper"]
        self.calibration = _calibration(self.config)
        self.layout = load_layout(self.paper)
        self.frame = np.full((480, 640, 3), 25, dtype=np.uint8)
        vision_demo._KEY_GEOMETRY.clear()

    def tearDown(self) -> None:
        vision_demo._KEY_GEOMETRY.clear()

    def _draw(self, last_key=None, frame=None):
        return draw_overlay(cv2, (frame if frame is not None else self.frame).copy(),
                            None, self.calibration, self.layout, last_key, 30.0, {},
                            hud=False, keybed_outline=True)

    def test_second_call_reuses_the_same_object(self) -> None:
        first = key_geometry(self.layout, self.calibration, (480, 640))
        second = key_geometry(self.layout, self.calibration, (480, 640))
        self.assertIs(first, second)
        self.assertEqual(len(first.keys), len(self.layout.keys))

    def test_same_numbers_in_another_object_still_hits_the_cache(self) -> None:
        """缓存的键是"数值"而不是"对象"：单应性数值没变就没必要重算。"""
        first = key_geometry(self.layout, self.calibration, (480, 640))
        twin = _calibration(self.config, homography=np.array(self.calibration.homography))
        self.assertIsNot(twin.homography, self.calibration.homography)
        self.assertIs(key_geometry(self.layout, twin, (480, 640)), first)

    def test_changed_homography_recomputes_to_new_pixels(self) -> None:
        first = key_geometry(self.layout, self.calibration, (480, 640))
        # 同一个布局、平移过的单应性：必须重算，且投影出来的像素坐标要跟着变。
        shifted = np.array(self.calibration.homography, dtype=np.float64)
        shifted[0, 2] += 5.0
        other = _calibration(self.config, homography=shifted)
        second = key_geometry(self.layout, other, (480, 640))
        self.assertIsNot(first, second)
        self.assertNotEqual(first.outline.tobytes(), second.outline.tobytes())

    def test_changed_frame_shape_recomputes(self) -> None:
        first = key_geometry(self.layout, self.calibration, (480, 640))
        second = key_geometry(self.layout, self.calibration, (720, 1280))
        self.assertIsNot(first, second)

    def test_warm_and_cold_cache_draw_identical_pixels(self) -> None:
        warm = self._draw(last_key=7)
        vision_demo._KEY_GEOMETRY.clear()      # 强制走"每帧重算"的慢路径
        cold = self._draw(last_key=7)
        self.assertEqual(warm.tobytes(), cold.tobytes())

    def test_cached_frame_does_not_call_apply_homography(self) -> None:
        calls = []
        original = vision_demo.apply_homography

        def counting(matrix, points):
            calls.append(1)
            return original(matrix, points)

        with mock.patch.object(vision_demo, "apply_homography", counting):
            self._draw(last_key=None)
            cold_calls = len(calls)
            self._draw(last_key=None)
            warm_calls = len(calls) - cold_calls
        # 冷路径：25 个键 + 1 个键床外框；热路径：一次都不该再算。
        self.assertEqual(cold_calls, len(self.layout.keys) + 1)
        self.assertEqual(warm_calls, 0)

    def test_active_key_still_gets_drawn_after_cache_hit(self) -> None:
        """缓存只省投影，不许把"命中键要单独加粗/变色"这件事一起省掉。"""
        plain = self._draw(last_key=None)
        highlighted = self._draw(last_key=0)
        self.assertNotEqual(plain.tobytes(), highlighted.tobytes())
        # 第三次换成另一个命中键：几何必须复用，画面必须再变。
        other = self._draw(last_key=1)
        self.assertNotEqual(highlighted.tobytes(), other.tobytes())

    def test_uncalibrated_path_draws_nothing_extra(self) -> None:
        """没标定时不画键位（那是 banner 分支），缓存对它不该有影响。"""
        frame = self.frame.copy()
        out = draw_overlay(cv2, frame, None, None, None, None, 30.0, {}, hud=False,
                           keybed_outline=True)
        self.assertEqual(out.tobytes(), frame.tobytes())


class OneEuroFastPathTest(unittest.TestCase):
    """标量快路径：算术与 ndarray 路径逐位相同，且平滑器只走这条路径。"""

    def test_call_scalar_matches_array_path_bitwise(self) -> None:
        rng = np.random.default_rng(7)
        scalar = OneEuroFilter(min_cutoff=2.5, beta=8.0, d_cutoff=1.0)
        array = OneEuroFilter(min_cutoff=2.5, beta=8.0, d_cutoff=1.0)
        timestamp = 0.0
        for _ in range(200):
            step = float(rng.choice([0.0333, 0.0333, 1.5, -0.01, 0.0]))
            timestamp += step
            value = float(rng.random())
            fast = scalar.call_scalar(value, timestamp)
            slow = float(array(np.array([value]), timestamp)[0])
            self.assertEqual(_bits(fast), _bits(slow), msg=f"t={timestamp} x={value}")

    def test_call_scalar_first_call_returns_input(self) -> None:
        for beta in (0.0, 8.0):
            filt = OneEuroFilter(min_cutoff=2.5, beta=beta, d_cutoff=1.0)
            self.assertEqual(_bits(filt.call_scalar(0.3141592653589793, 12.0)),
                             _bits(0.3141592653589793))

    def test_call_scalar_holds_still_on_zero_dt(self) -> None:
        """同毫秒重复调用（dt≈0）要原样保持上一帧，不能除以 0 造出 inf。"""
        filt = OneEuroFilter(min_cutoff=2.5, beta=8.0, d_cutoff=1.0)
        filt.call_scalar(0.2, 1.0)
        held = filt.call_scalar(0.9, 1.0)
        self.assertEqual(_bits(held), _bits(filt.call_scalar(0.5, 1.0)))

    def test_smoother_only_uses_the_scalar_path(self) -> None:
        smoother = VisionSmoother()
        hands = [_hand(1, slot="h0"), _hand(2, slot="h1", side="Left")]
        scalar_calls = []
        array_calls = []
        original_scalar = OneEuroFilter.call_scalar
        original_call = OneEuroFilter.__call__

        def counting_scalar(self, x, t):
            scalar_calls.append(1)
            return original_scalar(self, x, t)

        def counting_call(self, x, t):
            array_calls.append(1)
            return original_call(self, x, t)

        with mock.patch.object(OneEuroFilter, "call_scalar", counting_scalar), \
                mock.patch.object(OneEuroFilter, "__call__", counting_call):
            smoother.process(hands, 0.0)
        # 2 只手 × 21 个关键点 × (x, y) 两轴
        self.assertEqual(len(scalar_calls), 2 * 21 * 2)
        self.assertEqual(array_calls, [])

    def test_fast_path_output_equals_old_array_path(self) -> None:
        """把快路径换回 ndarray 路径跑同一串帧，输出必须逐位相同。

        这就是"优化前后没变行为"在平滑器这一层上的证明：`call_scalar` 换成
        `self(np.array([x]))[0]` 之后，就是优化前那一行代码。
        """
        rng = np.random.default_rng(11)
        frames = []
        for index in range(6):
            hands = [
                _hand(index, slot="h0"),
                _hand(index + 100, slot="h1", side="Left"),
            ]
            frames.append((hands, index * (1.0 / 30.0)))

        fast = VisionSmoother()
        fast_out = [fast.process(hands, ts) for hands, ts in frames]

        slow = VisionSmoother()
        original = OneEuroFilter.call_scalar
        with mock.patch.object(
                OneEuroFilter, "call_scalar",
                lambda self, x, t: self(np.array([x]), t)[0]):
            slow_out = [slow.process(hands, ts) for hands, ts in frames]
        self.assertEqual(original, OneEuroFilter.call_scalar)

        for fast_frame, slow_frame in zip(fast_out, slow_out):
            self.assertEqual(fast_frame.interpolated, slow_frame.interpolated)
            self.assertEqual(len(fast_frame.hands), len(slow_frame.hands))
            for fast_hand, slow_hand in zip(fast_frame.hands, slow_frame.hands):
                self.assertEqual(fast_hand.landmarks.tobytes(), slow_hand.landmarks.tobytes())
                self.assertEqual(fast_hand.handedness, slow_hand.handedness)
                self.assertEqual(fast_hand.slot, slow_hand.slot)


class TradeoffExperimentTest(unittest.TestCase):
    """`--tradeoff` 那组实验的"策略 / 质量累加 / 折表"三块纯逻辑。

    这一组全都用假 tracker（只记录收到什么尺寸的图、被调了几次），不加载 MediaPipe：
    实验要证明的是"每条臂到底改了什么"，而不是再跑一遍模型。
    """

    class _FakeTracker:
        def __init__(self):
            self.shapes = []

        def detect(self, frame, ts=0.0, *, marks=None):
            self.shapes.append(tuple(frame.shape[:2]))
            return [_hand(1, "h0")]

    def test_arms_include_baseline_scales_and_skip(self) -> None:
        arms = tradeoff_arms((0.75, 0.5))
        self.assertEqual([key for key, _label, _factory in arms],
                         ["baseline", "scale_075", "scale_050", "skip_2"])
        self.assertEqual(arms[1][2]().scale, 0.75)
        self.assertIn("降分辨率", arms[2][1])

    def test_baseline_strategy_feeds_the_frame_untouched(self) -> None:
        tracker = self._FakeTracker()
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        hands, throttle = _BaselineStrategy().hands(tracker, cv2, frame, 0.0, StageMarks())
        self.assertEqual(tracker.shapes, [(48, 64)])
        self.assertEqual(throttle, 0.0)
        self.assertEqual(len(hands), 1)

    def test_downscale_strategy_shrinks_the_input(self) -> None:
        tracker = self._FakeTracker()
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        _hands, throttle = _DownscaleStrategy(0.5).hands(tracker, cv2, frame, 0.0,
                                                        StageMarks())
        # 关键点仍是归一化坐标，所以这里要证明的是"喂进去的图确实变小了"。
        self.assertEqual(tracker.shapes, [(24, 32)])
        self.assertGreaterEqual(throttle, 0.0)

    def test_every_other_strategy_skips_odd_frames(self) -> None:
        tracker = self._FakeTracker()
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        strategy = _EveryOtherStrategy(2)
        results = [strategy.hands(tracker, cv2, frame, index / 30.0, StageMarks())[0]
                   for index in range(6)]
        self.assertEqual(len(tracker.shapes), 3)          # 只在 0/2/4 帧推理
        self.assertEqual([bool(hands) for hands in results],
                         [True, False, True, False, True, False])

    def test_quality_counts_rates_palms_events_and_slots(self) -> None:
        quality = _Quality()
        hand_with_world = _hand(3, "h0")
        hand_with_world.world = np.full((21, 3), 0.05, dtype=np.float32)
        blank = _hand(4, "h1")
        quality.observe([], [])                        # 这一帧没有手
        quality.observe([hand_with_world], [(None, None)])   # 有手、有世界坐标、1 个事件
        quality.observe([blank], [])                     # 有手、没有世界坐标
        summary = quality.summary(3 / 30)
        self.assertEqual(summary["frames"], 3)
        self.assertEqual(summary["frames_with_hand"], 2)
        self.assertAlmostEqual(summary["hand_rate"], 2 / 3, places=4)
        self.assertEqual(summary["hands"], 2)
        self.assertEqual(summary["hands_with_world"], 1)
        self.assertAlmostEqual(summary["world_rate"], 0.5, places=4)
        self.assertEqual(summary["events"], 1)
        self.assertEqual(summary["palm_mm_p50"],
                         palm_size_mm(hand_with_world.world * 1000.0))
        self.assertEqual(summary["handedness_flips"], 0)

    def test_quality_on_empty_input_reports_none_not_zero(self) -> None:
        summary = _Quality().summary(1.0)
        self.assertIsNone(summary["hand_rate"])
        self.assertIsNone(summary["world_rate"])
        self.assertIsNone(summary["palm_mm_p50"])
        self.assertEqual(summary["events"], 0)

    def _record(self, p50, p99, hand_rate, events, label="臂"):
        return {"label": label,
                "frame": {"p50": p50, "p95": p50, "p99": p99, "mean": p50},
                "quality": {"hand_rate": hand_rate, "world_rate": 1.0, "palm_mm_p50": 89.0,
                            "events": events, "churn": 23, "handedness_flips": 53,
                            "frames": 10, "frames_with_hand": 7, "hands": 11},
                "stages": {"infer": {"p50": 1.0, "p95": 1.0, "p99": 1.0, "mean": 1.0}}}

    def test_tradeoff_summary_takes_median_and_signs_the_deltas(self) -> None:
        records = {
            "baseline": [self._record(20.0, 30.0, 0.70, 20, "baseline"),
                         self._record(24.0, 34.0, 0.72, 22, "baseline")],
            "skip_2": [self._record(9.0, 12.0, 0.35, 0, "隔帧"),
                       self._record(11.0, 14.0, 0.33, 0, "隔帧")],
        }
        rows = tradeoff_summary(records)
        base = rows[0]
        self.assertEqual(base["key"], "baseline")
        self.assertEqual(base["frame"]["p50"], 22.0)       # median(20, 24)
        self.assertEqual(base["quality"]["hand_rate"], 0.71)
        self.assertEqual(base["delta"], {})                 # 基线自己和自己比不出版
        skip = rows[1]
        self.assertEqual(skip["frame"]["p50"], 10.0)        # median(9, 11)
        self.assertLess(skip["delta"]["frame_p50"], 0)      # 更快
        self.assertEqual(skip["delta"]["events"], -21)      # median(20,22)=21 → 更少
        self.assertLess(skip["delta"]["hand_rate"], 0)

    def test_tradeoff_summary_without_baseline_has_no_deltas(self) -> None:
        rows = tradeoff_summary({"skip_2": [self._record(9.0, 12.0, 0.35, 0)]})
        self.assertEqual(rows[0]["delta"], {})

    def test_render_tradeoff_prints_the_three_columns_and_survives_empty(self) -> None:
        empty = render_tradeoff({"video": {}, "arms": [], "rounds_count": 0})
        self.assertIn("时延–质量权衡实验", empty)
        report = {
            "video": {"name": "x.mp4", "width": 460, "height": 252, "frames": 915},
            "rounds_count": 2,
            "arms": tradeoff_summary({
                "baseline": [self._record(32.0, 70.0, 0.706, 20, "baseline")],
                "skip_2": [self._record(9.0, 27.0, 0.352, 0, "隔帧推理")],
            }),
        }
        text = render_tradeoff(report)
        self.assertIn("手部检出率", text)
        self.assertIn("事件数", text)
        self.assertIn("帧 p50", text)
        self.assertIn("隔帧推理", text)
        self.assertIn("相对 baseline 的差", text)

    def test_stage_shares_can_include_a_strategy_stage(self) -> None:
        """`throttle`（策略自身开销，例如每帧一次 resize）必须进分母。"""
        stages = ("infer", "throttle")
        shares = stage_shares({"infer": 3.0, "throttle": 1.0}, stages)
        self.assertAlmostEqual(sum(shares.values()), 1.0, places=9)
        self.assertAlmostEqual(shares["throttle"], 0.25, places=9)


if __name__ == "__main__":
    unittest.main()
