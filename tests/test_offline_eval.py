"""`tools/night/offline_eval.py` 的指标定义测试。

这一轮新增的指标要进报告，定义必须先钉死，所以这里**不用真实录屏**（测试环境不保证
那段 mp4 一定在），全部用人造序列喂聚合函数：

1. 槽位稳定性（`SlotStability`）——第 7 轮那个 bug 的回归监控，计数定义必须先固定；
2. 分位数 / 超预算占比 / 事件间隔——报告里每个数字都经过这几把尺子；
3. 假时钟与视频 pts 的对应关系——整条管线的"时间基"就是它，错了所有事件时刻都错；
4. 检测器探针（`instrument`）只观察、不改判定——这是"没动判定逻辑"这条红线的证据；
5. 终端表格在空报告上也不能炸（`—` 而不是 `0`）。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.night.offline_eval import (  # noqa: E402
    BUDGET_MS, EventLog, FrameClock, SlotStability, _slot_report, gaps_ms, instrument,
    ms_stats, over_budget, percentile, probe_video, render_table,
)


class SlotStabilityTest(unittest.TestCase):
    """槽位抖动的定义：同一键连续帧 = 一段；键消失后再出现 = 1 次重建。"""

    def test_same_slot_ten_frames_is_zero_churn(self) -> None:
        slots = SlotStability()
        for _ in range(10):
            slots.observe({"h0": "Right"})
        summary = slots.summary(1.0)
        self.assertEqual(summary["churn"], 0)
        self.assertEqual(summary["churn_per_s"], 0.0)
        self.assertEqual(summary["handedness_flips"], 0)
        self.assertEqual(summary["frames"], 10)
        # 一段连续 = 1 段；重建次数是"段数 − 键数"，所以第一段不算重建
        self.assertEqual(summary["per_key"]["h0"]["runs"], 1)
        self.assertEqual(summary["per_key"]["h0"]["frames"], 10)

    def test_gap_of_two_frames_then_back_is_one_churn(self) -> None:
        slots = SlotStability()
        slots.observe({"h0": "Right"})          # 出现
        slots.observe({})                       # 中断 1
        slots.observe({})                       # 中断 2
        slots.observe({"h0": "Right"})          # 又出现 ⇒ 1 次重建
        self.assertEqual(slots.churn, 1)
        self.assertEqual(slots.presence["h0"], 2)

    def test_two_hands_alternating_is_not_churn(self) -> None:
        """两只手轮流出画面（每帧只有一只）不该被算成"同一只手被重建"。"""
        slots = SlotStability()
        for index in range(6):
            slots.observe({"h0": "Right"} if index % 2 == 0 else {"h1": "Left"})
        self.assertEqual(slots.churn, 4)   # h0/h1 各自被重建 2 次
        self.assertEqual(sorted(slots.presence), ["h0", "h1"])
        # 两只手都在同一帧时才是稳定共存
        steady = SlotStability()
        for _ in range(5):
            steady.observe({"h0": "Right", "h1": "Left"})
        self.assertEqual(steady.churn, 0)
        self.assertEqual(len(steady.summary(1.0)["per_key"]), 2)

    def test_three_handedness_flips_count_as_three(self) -> None:
        slots = SlotStability()
        for side in ("Left", "Right", "Left", "Right"):
            slots.observe({"h0": side})
        summary = slots.summary(2.0)
        self.assertEqual(summary["handedness_flips"], 3)
        self.assertAlmostEqual(summary["handedness_flips_per_s"], 1.5)
        self.assertEqual(summary["per_key"]["h0"]["sides"], {"Left": 2, "Right": 2})

    def test_flip_across_a_gap_is_not_counted_twice(self) -> None:
        """中断后的手别变化归 churn；再算一次翻转会让一次掉手记成两笔。"""
        slots = SlotStability()
        slots.observe({"h0": "Left"})
        slots.observe({})
        slots.observe({"h0": "Right"})
        self.assertEqual(slots.flip_total, 0)
        self.assertEqual(slots.churn, 1)

    def test_zero_duration_does_not_divide_by_zero(self) -> None:
        slots = SlotStability()
        slots.observe({"h0": "Right"})
        summary = slots.summary(0.0)
        self.assertEqual(summary["churn_per_s"], 0.0)
        self.assertEqual(summary["handedness_flips_per_s"], 0.0)

    def test_same_input_twice_gives_the_same_numbers(self) -> None:
        def build():
            slots = SlotStability()
            for index in range(20):
                slots.observe({} if index in (7, 8, 15) else {"h0": "Right"})
            return slots.summary(20 / 30.0)

        self.assertEqual(build(), build())
        json.dumps(build())


class SlotReportTest(unittest.TestCase):
    """`_slot_report`：槽位口径与"裸手别口径"的对照。"""

    def test_handedness_keying_is_reported_alongside(self) -> None:
        slots = SlotStability()
        legacy = SlotStability()
        # 一只手（h0）连着 4 帧，标签 Left→Right→Left→Right
        for side in ("Left", "Right", "Left", "Right"):
            slots.observe({"h0": side})
            legacy.observe({side: side})
        report = _slot_report(slots, legacy, 1.0)
        self.assertEqual(report["churn"], 0, msg="槽位口径下同一只手一直没断，重建 0 次")
        self.assertEqual(report["handedness_flips"], 3)
        # 裸手别当键：Left/Right 各出现两次、各自断两次
        self.assertEqual(report["keyed_by_handedness"]["churn"], 2)
        self.assertEqual(report["keyed_by_handedness"]["keys"], ["Left", "Right"])
        self.assertEqual(report["churn_saved_by_slot"], 2)
        json.dumps(report)


class PercentileAndBudgetTest(unittest.TestCase):
    def test_percentile_small_sample(self) -> None:
        self.assertIsNone(percentile([], 50), msg="没有数据必须是 None，不能是 0")
        self.assertEqual(percentile([7.5], 95), 7.5)
        # 两个样本：p50 落在正中，p95 靠近大的那个
        self.assertAlmostEqual(percentile([10.0, 20.0], 50), 15.0)
        self.assertAlmostEqual(percentile([10.0, 20.0], 95), 19.5)
        self.assertAlmostEqual(percentile([30.0, 10.0, 20.0], 50), 20.0)

    def test_ms_stats_empty_and_single(self) -> None:
        empty = ms_stats([])
        for key in ("p50", "p95", "p99", "mean", "max"):
            self.assertIsNone(empty[key], msg=f"空输入时 {key} 必须是 None")
        self.assertEqual(empty["n"], 0)
        single = ms_stats([12.5])
        self.assertEqual(single["p50"], 12.5)
        self.assertEqual(single["p95"], 12.5)
        self.assertEqual(single["p99"], 12.5)
        self.assertEqual(single["max"], 12.5)
        self.assertEqual(single["n"], 1)

    def test_ms_stats_is_ordered(self) -> None:
        stats = ms_stats([1.0, 5.0, 9.0, 40.0, 2.0])
        self.assertEqual(stats["n"], 5)
        self.assertLessEqual(stats["p50"], stats["p95"])
        self.assertLessEqual(stats["p95"], stats["p99"])
        self.assertLessEqual(stats["p99"], stats["max"])

    def test_over_budget_boundary_is_strict(self) -> None:
        # 正好用满 33.3ms 仍在预算内（30fps 一帧 = 33.33ms），不算超预算
        self.assertEqual(over_budget([33.3], 33.3), (0, 0.0))
        self.assertEqual(over_budget([33.3001], 33.3), (1, 1.0))
        self.assertAlmostEqual(BUDGET_MS, 1000.0 / 30.0)
        self.assertEqual(over_budget([BUDGET_MS], BUDGET_MS), (0, 0.0))
        self.assertEqual(over_budget([], BUDGET_MS), (0, 0.0))
        count, ratio = over_budget([10.0, 20.0, 40.0, 50.0], 30.0)
        self.assertEqual((count, ratio), (2, 0.5))

    def test_gaps_drop_duplicates_and_sort(self) -> None:
        self.assertEqual(gaps_ms([1.0, 0.5, 1.5]), [500.0, 500.0])
        self.assertEqual(gaps_ms([2.0, 2.0]), [])   # 同一时刻不算"间隔 0"
        self.assertEqual(gaps_ms([]), [])


class FrameClockTest(unittest.TestCase):
    """假时钟：视频 pts → `AudioClock` 的采样数。"""

    def test_advances_monotonically_with_equal_spacing(self) -> None:
        clock = FrameClock()
        times = [clock.advance_to(index / 30.0) for index in range(6)]
        self.assertAlmostEqual(times[0], 0.0, places=6)
        self.assertEqual(times, sorted(times), msg="时钟不许回退")
        for earlier, later in zip(times, times[1:]):
            self.assertAlmostEqual(later - earlier, 1.0 / 30.0, places=5)
        # 对外接口就是会话需要的那两个：started 真、now() 与上次推进一致
        self.assertTrue(clock.started)
        self.assertAlmostEqual(clock.now(), times[-1], places=6)

    def test_backwards_pts_is_clamped(self) -> None:
        clock = FrameClock()
        clock.advance_to(0.5)
        self.assertAlmostEqual(clock.advance_to(0.2), 0.5, places=6)
        self.assertAlmostEqual(clock.advance_to(0.6), 0.6, places=5)

    def test_non_finite_pts_is_ignored(self) -> None:
        clock = FrameClock()
        clock.advance_to(0.5)
        self.assertAlmostEqual(clock.advance_to(float("nan")), 0.5, places=6)


class EventLogTest(unittest.TestCase):
    class _Event:
        def __init__(self, ts: float, key_id: int, finger: int = 1) -> None:
            self.ts = ts
            self.key_id = key_id
            self.finger = finger
            self.velocity = 0.5
            self.confidence = 0.8

    def test_summary_intervals_and_rates(self) -> None:
        log = EventLog()
        for ts in (1.0, 1.4, 1.7):
            log.add(self._Event(ts, 5))
        summary = log.summary(3.0)
        self.assertEqual(summary["total"], 3)
        self.assertAlmostEqual(summary["per_10s"], 10.0)
        self.assertEqual(summary["first_s"], 1.0)
        self.assertEqual(summary["last_s"], 1.7)
        self.assertEqual(summary["interval_ms"]["n"], 2)
        self.assertAlmostEqual(summary["interval_ms"]["p50"], 350.0)
        self.assertAlmostEqual(summary["interval_ms"]["max"], 400.0)
        self.assertEqual(summary["by_finger"], {"index": 3})
        json.dumps(summary)

    def test_empty_log_has_null_intervals_not_zero(self) -> None:
        summary = EventLog().summary(5.0)
        self.assertEqual(summary["total"], 0)
        self.assertEqual(summary["per_10s"], 0.0)
        self.assertIsNone(summary["first_s"])
        for key in ("p50", "p90", "max"):
            self.assertIsNone(summary["interval_ms"][key])
        self.assertEqual(summary["interval_ms"]["n"], 0)

    def test_drop_counters(self) -> None:
        log = EventLog()
        log.note_merge(4, 1)      # 3 个被合并
        log.note_merge(2, 2)      # 没有合并，不该计帧
        log.aborted += 2
        log.rejected += 5
        log.note_event("right", "h0")
        summary = log.summary(1.0)["drop"]
        self.assertEqual(summary["palm_press_merged"], 3)
        self.assertEqual(summary["frames_with_merge"], 1)
        self.assertEqual(summary["aborted"], 2)
        self.assertEqual(summary["rejected"], 5)
        self.assertEqual(summary["events_from_detector"], 1)


class InstrumentTest(unittest.TestCase):
    """`instrument()` 只观察：原方法的入参与返回值必须原样透传。"""

    class _Tracker:
        hand = "right"
        slot = "h0"

    class _Detector:
        def __init__(self) -> None:
            self.settle = None

        def _suppress_palm_press(self, events):
            return events[:1] if len(events) > 2 else list(events)

        def _abort(self, tracker, now):
            return "aborted"

        def _finish_press(self, tracker, t_end, now):
            return self.settle

    def test_wrappers_pass_through_and_count(self) -> None:
        detector = self._Detector()
        log = EventLog()
        instrument(detector, log)

        events = ["a", "b", "c"]
        self.assertEqual(detector._suppress_palm_press(events), ["a"])
        self.assertEqual(detector._suppress_palm_press(["a"]), ["a"])
        self.assertEqual(detector._suppress_palm_press(events), ["a"], msg="包装后仍要可重复调用")
        self.assertEqual(log.palm_press_merged, 4)
        self.assertEqual(log.frames_with_merge, 2)

        self.assertEqual(detector._abort(self._Tracker(), 1.0), "aborted")
        self.assertEqual(log.aborted, 1)

        self.assertIsNone(detector._finish_press(self._Tracker(), 1.0, 1.0))
        self.assertEqual(log.rejected, 1)
        detector.settle = "event"
        self.assertEqual(detector._finish_press(self._Tracker(), 1.0, 1.0), "event")
        self.assertEqual(log.produced, 1)
        self.assertEqual(log.by_hand, {"right": 1})
        self.assertEqual(log.by_slot, {"h0": 1})


class RenderTableTest(unittest.TestCase):
    MINIMAL = {
        "video": {"name": "x.mp4", "width": 460, "height": 252, "fps": 30.0,
                  "declared_frames": 900, "duration_s": 30.0},
        "decode": {"frames": 900, "read_none": 1, "decode_errors": 0, "missing_frames": 0,
                   "dropped": 0, "bad_frames": 0, "seconds_processed": 30.0},
        "frame_layer": {"hand_rate": 0.5, "hands_per_frame": 1.0, "world_rate": 1.0,
                        "depth_rate": 1.0,
                        "palm_mm": {"p5": 70.0, "p50": 90.0, "p95": 110.0, "n": 10},
                        "palm_jump": {"p95": 10.0, "p99": 20.0, "n": 9},
                        "max_palm_jump": 0.45,
                        "counts": {"frames_with_hand": 450, "hands": 450,
                                   "hands_with_world": 450, "hands_with_depth": 450}},
        "slot_stability": {"churn": 2, "churn_per_s": 0.1, "keys": ["h0"],
                           "handedness_flips": 3, "handedness_flips_per_s": 0.1},
        "session": {"calibration": {"status": "ok", "path": "full", "used_ids": [0, 1, 2, 3],
                                    "missing_ids": [], "quality": "good"},
                    "events": {"total": 4, "per_10s": 1.3, "interval_ms": {"p50": 300.0, "n": 3},
                               "drop": {"palm_press_merged": 0, "aborted": 1, "rejected": 2}},
                    "geometry": {"hands": 450, "hands_on_keybed": 200,
                                 "in_trusted_band_rate": None, "tips": 2250,
                                 "on_keybed_rate": 0.4444}},
        "timing": {"budget_ms": BUDGET_MS, "frame": {"p50": 18.0, "p95": 26.0, "p99": 28.0},
                   "stages": {"detect": {"p50": 15.0}, "smooth": {"p50": 1.0},
                              "depth": {"p50": 0.2}, "session": {"p50": 0.3}},
                   "over_budget": {"frames": 1, "ratio": 0.0011}},
    }

    def test_rows_cover_the_four_metric_groups(self) -> None:
        table = render_table(self.MINIMAL, Path("_output/offline_eval.json"))
        for label in ("录屏", "解码质量", "手部检出率", "世界坐标可用率", "掌长 p5/p50/p95",
                      "槽位抖动", "手别翻转", "标定", "敲击事件", "指尖在键床上",
                      "被丢弃的按压", "端到端帧耗时", "分阶段 p50"):
            self.assertIn(label, table, msg=f"摘要表缺 {label}")
        self.assertIn("offline_eval.json", table)
        self.assertIn("460×252", table)

    def test_empty_report_shows_dashes_not_zeros(self) -> None:
        table = render_table({})
        self.assertIn("—", table)
        self.assertIn("没有受限带", render_table(self.MINIMAL))


class ProbeVideoTest(unittest.TestCase):
    def test_missing_file_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            probe_video(ROOT / "_output" / "这个文件不存在.mp4")


if __name__ == "__main__":
    unittest.main()
