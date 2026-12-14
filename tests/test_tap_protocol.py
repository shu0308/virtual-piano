"""`tools/night/tap_protocol.py` 的定义测试。

这一轮的口号是"FP 能被证明，TPR 不能"，所以两件事必须先钉死：**分段边界**（算错 1 帧
就会把悬停里的误触算成敲击命中）与**指标定义**（除零、空段、未观测满的段）。

测试**不碰摄像头、不碰真视频、不 sleep**：

1. 分段与计划——4 段 / 50 秒 / 半开区间；`--plan` 字面量与内部计划能互转；
   坏写法必须报错而不是悄悄忽略；
2. 分段边界——**正好落在边界那一帧**归后一段（这是本轮唯一"差 1 就错"的地方），
   用 k/30 的真实帧时间验；
3. 倒计时——时钟注入，不 sleep；开始前/结束后都有明确状态；
4. 事件归段——边界事件、跨段事件（`span_s`）、未归段事件、空事件流；
5. 除零与空段——0 秒段的"事件率"是 None（没测到），不是 0（测到 0）；
6. FP / 命中——hover 段的事件数就是 FP；命中只报"最多能命中几成"且 cap 在 100%；
   没观测满的段不进累计；
7. 分位数——空集全 None；已知三点手算对得上；
8. JSON 结构稳定（`json.dumps` 能转、能转回来）；
9. `--video` 路径——**用假事件流**（`evaluate_video(replay=...)` 与
   `mock.patch` 掉 `_replay_from_video`），一条真视频都不需要。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.night.tap_protocol as tap_protocol  # noqa: E402
from tools.night.tap_protocol import (  # noqa: E402
    DEFAULT_PLAN, GUARD_S, Protocol, Segment, _calibrate_from_samples, _rate, attribute_events,
    banner_color, banner_text, build_report, build_segments, countdown_text, draw_banner,
    evaluate_events, evaluate_video, fp_estimate, hit_estimate, main, parse_plan, plan_spec,
    protocol_relative, quantiles, render_table, summarize_segment, total_duration,
)

FPS = 30.0
# 默认协议的四个边界（秒）：0 / 5 / 25 / 30 / 50。
BOUNDARIES = (0.0, 5.0, 25.0, 30.0, 50.0)


def _fake_events() -> list:
    """一份人造事件流：覆盖边界、跨段、未归段三种情况。"""
    return [
        {"t": 2.0, "peak_mm": 7.0, "velocity_mm_s": 90.0},     # 悬停 1 —— FP
        {"t": 5.0, "peak_mm": 12.0, "velocity_mm_s": 200.0},   # 正好在边界 → 敲击 1
        {"t": 6.0, "peak_mm": 14.0, "velocity_mm_s": 300.0},   # 敲击 1
        {"t": 24.9, "peak_mm": 9.0, "velocity_mm_s": 100.0, "span_s": 0.3},  # 跨段
        {"t": 25.1, "peak_mm": 8.0, "velocity_mm_s": 80.0},    # 悬停 2 —— FP
        {"t": 60.0, "peak_mm": 11.0, "velocity_mm_s": 210.0},  # 协议之外
    ]


# ---------------------------------------------------------------------------
# 1. 分段与计划
# ---------------------------------------------------------------------------

class PlanTest(unittest.TestCase):
    """默认协议的形状，以及 `--plan` 字面量与内部计划的双向一致。"""

    def test_default_plan_shape(self) -> None:
        segments = build_segments(DEFAULT_PLAN)
        self.assertEqual(len(segments), 4)
        self.assertEqual([segment.kind for segment in segments],
                         ["hover", "tap", "hover", "tap"])
        self.assertEqual([segment.expected_taps for segment in segments], [0, 10, 0, 10])
        self.assertEqual(total_duration(segments), 50.0)
        # 段与段首尾相接、不留缝：后一段的 start 必须等于前一段的 end
        for previous, following in zip(segments, segments[1:]):
            self.assertEqual(previous.end_s, following.start_s)
        self.assertEqual([segment.start_s for segment in segments], [0.0, 5.0, 25.0, 30.0])

    def test_plan_spec_roundtrip(self) -> None:
        spec = plan_spec(DEFAULT_PLAN)
        self.assertEqual(spec, "hover:5,tap:20x10,hover:5,tap:20x10")
        self.assertEqual(parse_plan(spec), DEFAULT_PLAN)
        self.assertEqual(plan_spec(parse_plan(spec)), spec)

    def test_bad_plan_specs_raise(self) -> None:
        """坏写法必须报错：写错了以后默默跑完 50 秒才最伤人。"""
        for text in ("", "hover", "swipe:5", "tap:5", "tap:5x0", "hover:5x3",
                     "hover:-1", "tap:0x5", "hover:abc"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_plan(text)


# ---------------------------------------------------------------------------
# 2. 分段边界（正好落在边界那一帧）
# ---------------------------------------------------------------------------

class BoundaryTest(unittest.TestCase):
    """半开区间 `[start, end)`：边界那一帧归**后**一段。"""

    def test_boundary_belongs_to_next_segment(self) -> None:
        segments = build_segments(DEFAULT_PLAN)
        self.assertEqual(segments[0].contains(0.0), True)
        self.assertEqual(segments[0].contains(4.999), True)
        # 边界值本身：前一段严格排除、后一段包含
        self.assertEqual(segments[0].contains(5.0), False)
        self.assertEqual(segments[1].contains(5.0), True)
        self.assertEqual(segments[1].contains(25.0), False)
        self.assertEqual(segments[2].contains(25.0), True)

    def test_boundary_frame_at_30fps(self) -> None:
        """真实帧时间 k/30：第 150 帧（=5.000s）必须算敲击段的**第一帧**。"""
        protocol = Protocol()
        protocol.start(0.0)
        self.assertEqual(protocol.segment_at(149 / FPS).index, 0)   # 4.9667s
        self.assertEqual(protocol.segment_at(150 / FPS).index, 1)   # 5.0000s 正好在边界
        self.assertEqual(protocol.segment_at(749 / FPS).index, 1)   # 24.9667s
        self.assertEqual(protocol.segment_at(750 / FPS).index, 2)   # 25.0000s
        # 协议跑完（最后一帧之后）就不属于任何一段
        self.assertIsNone(protocol.segment_at(1500 / FPS))

    def test_protocol_elapsed_uses_start_point(self) -> None:
        protocol = Protocol()
        self.assertEqual(protocol.elapsed(99.0), 0.0, msg="没 start 之前没有'过了几秒'")
        protocol.start(100.0)
        self.assertAlmostEqual(protocol.elapsed(102.5), 2.5)
        self.assertEqual(protocol.segment_at(102.5).index, 0)


# ---------------------------------------------------------------------------
# 3. 倒计时
# ---------------------------------------------------------------------------

class CountdownTest(unittest.TestCase):
    """时钟注入，不 sleep。"""

    def test_countdown_with_injected_clock(self) -> None:
        now = [500.0]
        protocol = Protocol(clock=lambda: now[0])
        self.assertIn("等待标定", countdown_text(protocol.progress()))
        protocol.start()
        self.assertEqual(protocol.elapsed(), 0.0)
        progress = protocol.progress()
        self.assertEqual((progress["index"], progress["segments_total"]), (0, 4))
        self.assertAlmostEqual(progress["remaining_s"], 5.0)
        self.assertAlmostEqual(progress["total_remaining_s"], 50.0)
        text = countdown_text(progress)
        self.assertIn("1/4", text)
        self.assertIn("悬停", text)

        now[0] = 507.0
        progress = protocol.progress()
        self.assertEqual(progress["index"], 1, msg="7 秒后应该在第二段（敲击）")
        self.assertAlmostEqual(progress["remaining_s"], 18.0)
        self.assertIn("敲击", countdown_text(progress))

    def test_progress_after_done(self) -> None:
        protocol = Protocol()
        protocol.start(0.0)
        self.assertFalse(protocol.done(49.9))
        self.assertTrue(protocol.done(50.0))
        progress = protocol.progress(51.0)
        self.assertTrue(progress["done"])
        self.assertEqual(progress["remaining_s"], 0.0)
        self.assertIn("结束", countdown_text(progress))


# ---------------------------------------------------------------------------
# 3b. 窗口顶部横幅（真机采集时唯一可读的提示）
# ---------------------------------------------------------------------------

class BannerTest(unittest.TestCase):
    """为什么有这一项：窗口上原本那行提示是 cv2.putText 画的，它只认 ASCII——
    中文全变成问号，真人采集时等于没有提示（用户反馈"看不到提示规则"）。
    横幅改用 PIL 的中文字体；这里钉住文案随段切换、颜色区分敲/悬停、以及
    真的在画面上留下了亮像素（且只动顶部那一条）。"""

    def test_banner_text_tracks_phase(self) -> None:
        protocol = Protocol()
        self.assertIn("等待标定", banner_text(protocol.progress()))
        protocol.start(0.0)
        hover = protocol.progress(1.0)
        self.assertIn("悬停", banner_text(hover, 0))
        self.assertIn("4.0", banner_text(hover, 0))
        tap = protocol.progress(6.0)
        text = banner_text(tap, 10)
        self.assertIn("敲 10 下", text)
        self.assertIn("19.0", text)
        self.assertIn("完成", banner_text(protocol.progress(50.0)))

    def test_banner_colors_differ(self) -> None:
        protocol = Protocol()
        protocol.start(0.0)
        self.assertNotEqual(banner_color(protocol.progress(6.0)),
                            banner_color(protocol.progress(1.0)))

    def test_draw_banner_marks_pixels(self) -> None:
        import numpy as np  # noqa: PLC0415

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        draw_banner(frame, "敲 10 下 · 还剩 12.0 秒")
        bar_h = max(52, int(round(720 * 0.11)))
        self.assertGreater(int(frame[:bar_h].max()), 100,
                           msg="横幅应在顶部画出亮色文字")
        self.assertEqual(int(frame[bar_h + 5:].max()), 0,
                         msg="横幅只动顶部那一条，不动其余画面")


# ---------------------------------------------------------------------------
# 3c. 多帧标定 + 缺角标兜底（与 App「标定琴键」同一条路）
# ---------------------------------------------------------------------------

def _synthetic_samples(ids=(0, 1, 2, 3), scale=2.2, offset=(30.0, 20.0)):
    """把纸面 mm 角点按一个已知单应缩到像素：模拟"这一帧检得到这些 id"。"""
    import numpy as np  # noqa: PLC0415

    centers = {0: (27, 27), 1: (393, 27), 2: (393, 270), 3: (27, 270)}
    half = 13.5
    offs = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    sample = {}
    for i in ids:
        mm = np.array(centers[i], dtype=float)[None, :] + offs
        sample[i] = (mm * scale + np.array(offset)).astype(np.float32)
    return sample


class SampleCalibrationTest(unittest.TestCase):
    """为什么有这一项：真机上"单帧四角齐全且残差<3mm"太苛刻——远角时有时无、
    纸一翘残差就过线；App 靠多帧中值和 2~3 颗角标兜底才"自然可用"。
    tap_protocol 以前是 `_calibrate_frame` 单帧硬判，同一张纸 App 能过它过不了。"""

    @classmethod
    def setUpClass(cls):
        cfg = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
        cls.paper = cfg["keyboard_paper"]

    def test_four_markers_take_the_full_route(self):
        sample = _synthetic_samples()
        cal, note = _calibrate_from_samples([sample, sample, sample], self.paper, None,
                                            (1280, 720))
        self.assertIsNotNone(cal)
        self.assertEqual(cal.meta["calibration_route"], "full")
        self.assertEqual(cal.meta["calibration_frames"], 3)
        self.assertLess(cal.reproj_err_mm, 0.5)
        self.assertIn("四角", note)

    def test_missing_one_marker_falls_back_to_partial(self):
        sample = _synthetic_samples(ids=(0, 1, 2))
        cal, note = _calibrate_from_samples([sample, sample, sample], self.paper, None,
                                            (1280, 720))
        self.assertIsNotNone(cal, msg="缺一颗时应走 3 角标兜底，而不是干等")
        self.assertEqual(cal.meta["calibration_route"], "partial")
        self.assertEqual(cal.meta["partial"]["missing_ids"], [3])
        self.assertIn("3 颗角标", note)

    def test_too_few_samples_returns_reason(self):
        cal, note = _calibrate_from_samples([], self.paper, None, (1280, 720))
        self.assertIsNone(cal)
        self.assertTrue(note)


# ---------------------------------------------------------------------------
# 4. 事件归段
# ---------------------------------------------------------------------------

class AttributionTest(unittest.TestCase):
    """归段的四种情况：边界、跨段、未归段、空流。"""

    def test_boundary_event_goes_to_next_segment(self) -> None:
        result = attribute_events([{"t": 5.0}], build_segments(DEFAULT_PLAN),
                                  observed_until_s=50.0)
        counts = [len(row["events"]) for row in result["segments"]]
        self.assertEqual(counts, [0, 1, 0, 0], msg="边界那条必须落在敲击段")

    def test_straddling_event_is_flagged(self) -> None:
        """一次按压横跨段边界时单独计数——"它算哪一段"是约定，不能装作不存在。"""
        result = attribute_events(
            [{"t": 24.9, "span_s": 0.4},     # 24.9 → 25.3，越过 25.0
             {"t": 23.0, "span_s": 0.4}],    # 完全在段内
            build_segments(DEFAULT_PLAN), observed_until_s=50.0)
        self.assertEqual(result["segments"][1]["straddling"], 1)
        self.assertEqual(len(result["segments"][1]["events"]), 2)
        flagged = [event for event in result["segments"][1]["events"] if event["straddling"]]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["t"], 24.9)
        # 跨段事件同时落在边界保护带里（24.9 离 25.0 只有 0.1s < 0.25s）
        self.assertTrue(flagged[0]["near_boundary"])

    def test_unassigned_events_are_reported_not_dropped(self) -> None:
        result = attribute_events([{"t": -1.0}, {"t": 60.0}],
                                  build_segments(DEFAULT_PLAN), observed_until_s=50.0)
        self.assertEqual(len(result["unassigned"]), 2)
        self.assertEqual(result["events_total"], 0)

    def test_empty_event_stream(self) -> None:
        result = attribute_events([], build_segments(DEFAULT_PLAN), observed_until_s=50.0)
        self.assertEqual(result["events_total"], 0)
        self.assertEqual([len(row["events"]) for row in result["segments"]], [0, 0, 0, 0])
        # 观测满了 ⇒ 每段的观测长度等于段长；事件率是 0（真的量到了 0）
        self.assertEqual([row["observed_s"] for row in result["segments"]],
                         [5.0, 20.0, 5.0, 20.0])
        rows = [summarize_segment(row) for row in result["segments"]]
        self.assertEqual([row["events_per_s"] for row in rows], [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(rows[0]["peak_mm"]["n"], 0)

    def test_partial_segment_is_flagged_and_excluded(self) -> None:
        """素材只有 30.5 秒时，第 4 段只观测了 0.5 秒 —— 不能算进累计。"""
        result = attribute_events([{"t": 30.2}], build_segments(DEFAULT_PLAN),
                                  observed_until_s=30.5)
        rows = [summarize_segment(row) for row in result["segments"]]
        self.assertEqual([row["fully_observed"] for row in rows], [True, True, True, False])
        self.assertAlmostEqual(rows[3]["observed_s"], 0.5)
        tap = hit_estimate(rows)
        # 第 4 段的事件与预期都不进累计
        self.assertEqual(tap["expected_total"], 10)
        self.assertEqual(tap["events_total"], 0)
        self.assertEqual(len(tap["partial"]), 1)
        self.assertEqual(tap["partial"][0]["events"], 1)


# ---------------------------------------------------------------------------
# 4b. 时间基：事件时刻相对"会话起点"，而会话起点就是协议起点
# ---------------------------------------------------------------------------

class TimeBaseTest(unittest.TestCase):
    """离线重放的 epoch 恒为 0，所以这条约定在离线**看不出对错**——必须单独钉。"""

    def test_events_are_already_protocol_relative(self) -> None:
        events = [{"t": 0.0, "peak_mm": 9.0}, {"t": 12.5}]
        copied = protocol_relative(events)
        self.assertEqual([event["t"] for event in copied], [0.0, 12.5],
                         msg="不许再做换算：再减一次协议起点会把真机事件推成负数")
        self.assertIsNot(copied[0], events[0], msg="返回副本，不改调用方那份")

    def test_double_shift_symptom_lands_outside_the_plan(self) -> None:
        """把"多减了一次 30 秒"的症状钉住：事件会全部落到协议区间之外并被警告。"""
        wrong = [{"t": 0.0 - 30.0}, {"t": 12.5 - 30.0}]
        report = evaluate_events(wrong, DEFAULT_PLAN, None, observed_until_s=50.0)
        self.assertEqual(len(report["unassigned"]), 2)
        self.assertTrue(any("协议区间之外" in text for text in report["warnings"]))


# ---------------------------------------------------------------------------
# 5. 除零与空段
# ---------------------------------------------------------------------------
class DivisionTest(unittest.TestCase):
    """`None` 与 `0` 是两件事：没测到 ≠ 测到 0。"""

    def test_rate_with_zero_duration_is_none(self) -> None:
        self.assertIsNone(_rate(3, 0.0))
        self.assertIsNone(_rate(0, 0.0))
        self.assertIsNone(_rate(3, -1.0))
        self.assertEqual(_rate(3, 2.0), 1.5)
        self.assertEqual(_rate(0, 2.0), 0.0)

    def test_fp_estimate_with_no_hover_segments(self) -> None:
        """只有敲击段的协议：FP 段落为空，不能除零、也不能报 0 次/秒。"""
        result = fp_estimate([{"index": 0, "kind": "tap", "duration_s": 20.0,
                               "observed_s": 20.0, "fully_observed": True,
                               "events": [], "straddling": 0, "near_boundary": 0}])
        self.assertEqual(result["segments"], [])
        self.assertEqual(result["events_total"], 0)
        self.assertIsNone(result["events_per_s"])
        self.assertIsNone(result["events_per_min"])

    def test_hit_estimate_with_zero_expected(self) -> None:
        """预期次数为 0 时命中率是 None（无定义），不是 0% 也不是 100%。"""
        result = hit_estimate([{"index": 1, "kind": "tap", "duration_s": 20.0,
                                "observed_s": 20.0, "fully_observed": True,
                                "expected_taps": 0, "events": [{"t": 6.0}],
                                "straddling": 0, "near_boundary": 0}])
        self.assertIsNone(result["hit_at_most"])
        self.assertEqual(result["expected_total"], 0)
        self.assertEqual(result["events_total"], 1)

    def test_zero_length_segment_rate_in_report(self) -> None:
        """整段被截断（观测 0 秒）时事件率是 None，不会被写成 0 次/秒。"""
        rows = [summarize_segment({"index": 0, "kind": "hover", "start_s": 0.0,
                                   "end_s": 5.0, "duration_s": 5.0, "observed_s": 0.0,
                                   "fully_observed": False, "expected_taps": 0,
                                   "events": [], "straddling": 0, "near_boundary": 0})]
        self.assertIsNone(rows[0]["events_per_s"])


# ---------------------------------------------------------------------------
# 6. FP 与命中
# ---------------------------------------------------------------------------

class FpAndHitTest(unittest.TestCase):
    def test_fp_counts_hover_events(self) -> None:
        report = evaluate_events(_fake_events(), DEFAULT_PLAN, {"label": "fake"},
                                 observed_until_s=50.0)
        hover = report["hover"]
        self.assertEqual(hover["events_total"], 2, msg="第 1 段 2.0s + 第 3 段 25.1s")
        self.assertEqual([entry["events"] for entry in hover["segments"]], [1, 1])
        self.assertAlmostEqual(hover["duration_s"], 10.0)
        self.assertAlmostEqual(hover["events_per_s"], 0.2)
        self.assertAlmostEqual(hover["events_per_min"], 12.0)

    def test_hit_caps_at_one_and_reports_surplus(self) -> None:
        """事件比预期多时，"最多能命中"钉在 100%，多出来的进 surplus。"""
        row = {"index": 1, "kind": "tap", "duration_s": 20.0, "observed_s": 20.0,
               "fully_observed": True, "expected_taps": 10,
               "events": [{"t": 6.0 + i} for i in range(19)],
               "straddling": 0, "near_boundary": 0}
        result = hit_estimate([row])
        self.assertEqual(result["events_total"], 19)
        self.assertEqual(result["hit_at_most"], 1.0, msg="19/10 不能报成 190%")
        self.assertEqual(result["surplus"], 9)
        self.assertEqual(result["shortfall"], 0)

    def test_hit_shortfall_when_events_missing(self) -> None:
        row = {"index": 1, "kind": "tap", "duration_s": 20.0, "observed_s": 20.0,
               "fully_observed": True, "expected_taps": 10, "events": [{"t": 6.0}],
               "straddling": 0, "near_boundary": 0}
        result = hit_estimate([row])
        self.assertEqual(result["hit_at_most"], 0.1)
        self.assertEqual(result["shortfall"], 9)
        self.assertEqual(result["surplus"], 0)

    def test_not_tpr_disclaimer_present(self) -> None:
        report = evaluate_events([], DEFAULT_PLAN, None, observed_until_s=50.0)
        self.assertIn("不是 TPR", report["tap"]["not_tpr"])
        self.assertIsNone(report["alignment"]["per_tap_truth"])
        self.assertIn("无逐次真值", report["alignment"]["note"])


# ---------------------------------------------------------------------------
# 7. 分位数
# ---------------------------------------------------------------------------

class QuantileTest(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        result = quantiles([])
        self.assertEqual(result["n"], 0)
        for key in ("p10", "p50", "p90", "min", "max"):
            self.assertIsNone(result[key])

    def test_three_points_linear(self) -> None:
        # 线性插值：p10 = 10 + (12−10)×0.2 = 10.4；p90 = 12 + (14−12)×0.8 = 13.6
        result = quantiles([14.0, 10.0, 12.0])
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["p10"], 10.4)
        self.assertAlmostEqual(result["p50"], 12.0)
        self.assertAlmostEqual(result["p90"], 13.6)
        self.assertEqual((result["min"], result["max"]), (10.0, 14.0))

    def test_none_values_are_ignored(self) -> None:
        result = quantiles([None, 8.0, None])
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["p50"], 8.0)


# ---------------------------------------------------------------------------
# 8. JSON 结构与终端表格
# ---------------------------------------------------------------------------

class ReportTest(unittest.TestCase):
    def test_structure_is_stable_and_serialisable(self) -> None:
        report = evaluate_events(_fake_events(), DEFAULT_PLAN,
                                 {"kind": "video", "video": "fake.mp4", "label": "fake.mp4"},
                                 observed_until_s=50.0, conformance="unknown")
        for key in ("tool", "round", "source", "plan", "plan_conformance", "segments",
                    "hover", "tap", "boundary", "unassigned", "alignment", "claims",
                    "warnings", "deterministic"):
            self.assertIn(key, report)
        self.assertEqual(report["tool"], "tap_protocol")
        self.assertEqual(len(report["segments"]), 4)
        self.assertEqual(len(report["claims"]["can_prove"]), 3)
        self.assertEqual(len(report["claims"]["cannot_prove"]), 4)
        # 未按协议拍的素材必须自带警告（"数字没有物理含义"）
        self.assertTrue(any("不是按本协议拍的" in text for text in report["warnings"]))
        # 必须能落盘再读回来
        again = json.loads(json.dumps(report, ensure_ascii=False))
        self.assertEqual(again, report)

    def test_segment_rows_carry_depth_and_speed_quantiles(self) -> None:
        report = evaluate_events(_fake_events(), DEFAULT_PLAN, None,
                                 observed_until_s=50.0)
        first = report["segments"][1]     # 敲击 1：12mm / 14mm / 9mm
        self.assertEqual(first["peak_mm"]["n"], 3)
        self.assertAlmostEqual(first["peak_mm"]["p50"], 12.0)
        self.assertEqual(first["velocity_mm_s"]["n"], 3)
        self.assertAlmostEqual(first["velocity_mm_s"]["p50"], 200.0)
        self.assertEqual(len(first["event_list"]), 3)

    def test_render_table_on_empty_report(self) -> None:
        """空报告也不能炸：缺的数字是 `—`，不是 0。"""
        text = render_table(build_report([], DEFAULT_PLAN, {}, observed_until_s=50.0))
        self.assertIn("FP 估计", text)
        self.assertIn("命中估计", text)
        self.assertIn("不是 TPR", text)
        self.assertIn("—", render_table({}))


# ---------------------------------------------------------------------------
# 9. --video 路径（假事件流，一条真视频都不用）
# ---------------------------------------------------------------------------

class VideoPathTest(unittest.TestCase):
    """外壳的契约就是"视频 → (事件流, 观测到哪一秒, 元数据)"，其余全是纯计算。"""

    def test_evaluate_video_with_injected_events(self) -> None:
        calls: list = []

        def fake_replay(video, config, model, **kwargs):
            calls.append((Path(video).name, kwargs.get("max_frames")))
            return {"events": _fake_events(), "observed_until_s": 30.5,
                    "meta": {"kind": "video", "video": Path(video).name,
                             "label": Path(video).name, "fps": 30.0},
                    "calibration": {"status": "ok"}}

        report = evaluate_video(Path("nope.mp4"), {"debug_taps": True}, None,
                                plan=DEFAULT_PLAN, replay=fake_replay)
        self.assertEqual(calls, [("nope.mp4", 0)])
        self.assertEqual(report["calibration"]["status"], "ok")
        self.assertEqual(report["plan_conformance"], "unknown")
        # 观测到 30.5s ⇒ 第 4 段（30~50）只观测了 0.5 秒
        self.assertFalse(report["segments"][3]["fully_observed"])
        self.assertAlmostEqual(report["segments"][3]["observed_s"], 0.5)
        self.assertAlmostEqual(report["alignment"]["observed_until_s"], 30.5)
        # 第 4 段不计入累计命中 ⇒ 预期只剩第 2 段的 10 下
        self.assertEqual(report["tap"]["expected_total"], 10)

    def test_main_video_json_only_writes_json(self) -> None:
        """整条 CLI：`--video` + `--json-only` 只落盘、不打表。"""
        bundle = {"events": _fake_events(), "observed_until_s": 50.0,
                  "meta": {"kind": "video", "video": "fake.mp4", "label": "fake.mp4"},
                  "calibration": {"status": "ok"}}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sub" / "tap_protocol.json"
            with mock.patch.object(tap_protocol, "_replay_from_video",
                                   return_value=bundle) as patched:
                code = main(["--video", "fake.mp4", "--json-only", "--no-window",
                             "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertEqual(patched.call_count, 1)
            self.assertTrue(out.is_file(), msg="`--out` 的父目录应该被建出来")
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["tool"], "tap_protocol")
            self.assertEqual(len(payload["segments"]), 4)

    def test_main_rejects_bad_plan_before_touching_video(self) -> None:
        """坏分段必须在开任何东西之前就退出（返回 2），不能跑完再说。"""
        with mock.patch.object(tap_protocol, "_replay_from_video") as patched:
            code = main(["--video", "fake.mp4", "--plan", "swipe:5", "--json-only"])
        self.assertEqual(code, 2)
        self.assertEqual(patched.call_count, 0)

    def test_pure_layer_does_not_bind_cv2(self) -> None:
        """纯层不许在模块级 import cv2：外壳要跑真摄像头，纯层要能在无摄像头环境单测。"""
        self.assertNotIn("cv2", vars(tap_protocol))
        self.assertNotIn("mediapipe", vars(tap_protocol))

    def test_camera_shell_is_never_entered_by_tests(self) -> None:
        """`--video` 路径永远不碰 `_run_camera`（本轮红线：测试里不点摄像头）。"""
        bundle = {"events": [], "observed_until_s": 50.0,
                  "meta": {"kind": "video", "label": "fake.mp4"},
                  "calibration": None}
        with mock.patch.object(tap_protocol, "_run_camera") as camera:
            with mock.patch.object(tap_protocol, "_replay_from_video", return_value=bundle):
                with tempfile.TemporaryDirectory() as tmp:
                    code = main(["--video", "fake.mp4", "--json-only",
                                 "--out", str(Path(tmp) / "x.json")])
        self.assertEqual(code, 0)
        self.assertEqual(camera.call_count, 0)


if __name__ == "__main__":
    unittest.main()
