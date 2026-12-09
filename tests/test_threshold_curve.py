"""`tools/night/threshold_curve.py` 的定义测试。

这一轮要回答"入阈阈值该不该抬"，报告里每个数字都可能被拿去做决定，所以定义必须先钉死。
测试**不碰真实录屏**（测试环境不保证那段 mp4 一定在），全部用人造数据：

1. **exit 跟随规则**——基线那一格必须正好落回发货默认的 2.5mm，否则"19 条"那个锚点对不上；
2. **网格生成**——7 档 × 3 档 = 21 格，每格的 exit 都跟着 enter 走；
3. **分位数 / 间隔 / 深浅分档**——报告里每张表都经过这几把尺子，空输入必须是 None 而不是 0；
4. **事件筛选**——用合成深度序列造一个"浅事件（峰值 7mm）"和一个"深事件（峰值 14mm）"，
   喂真 `TapDetector`：抬到 10mm 时**浅的那条必须消失、深的那条必须留下**。
   这是本轮结论的机制证据，而合成序列让"唯一的自变量就是峰值深度"；
5. **事件配对**——"抬阈值摸掉了哪几条"靠它算，排序/容差/同键同指优先都要钉住；
6. **JSON 结构与终端表格**——空报告也不能炸（显示"—"）。
"""

from __future__ import annotations

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import DETECTOR_CONFIG  # noqa: E402
from src.core.detector_types import Hand as DetectHand  # noqa: E402
from src.core.detector_types import HandFrame as DetectFrame  # noqa: E402
from src.core.detector_types import Landmark  # noqa: E402
from src.core.tap_detector import TapDetector  # noqa: E402
from tools.night.threshold_curve import (  # noqa: E402
    DEEP_MM, ENTER_GRID, EXIT_FLOOR_MM, MATCH_TOL_S, SHALLOW_MM, VELOCITY_GRID,
    build_report, depth_bins, depth_quantiles, exit_for_enter, grid_cells, interval_stats,
    match_events, render_table, summarize_cell, tap_logger,
)

DT = 1.0 / 30.0
INDEX_TIP = 8


# ---------------------------------------------------------------------------
# 合成深度序列（不经摄像头、不经标定，唯一自变量就是指尖下压深度）
# ---------------------------------------------------------------------------

def _frames(depths) -> list:
    """把"每帧的指尖下压深度（毫米）"变成检测器吃的 HandFrame 序列。

    深度直接写在食指指尖的 `press_mm` 上（`world` 口径，单位毫米，与机位无关），
    其余 20 个点保持恒定——它们的深度恒为 0，所以不可能产生事件。
    """
    frames = []
    for index, depth in enumerate(depths):
        landmarks = [Landmark(0.5, 0.5, 0.0) for _ in range(21)]
        landmarks[INDEX_TIP] = Landmark(0.5, 0.5, 0.0, press_mm=float(depth))
        frames.append(DetectFrame(timestamp=round(index * DT, 6),
                                 hands=[DetectHand(landmarks, "right")]))
    return frames


def _profile(amps, *, lead=15, gap=12, ramp=3, hold=3) -> list:
    """一串"抬起来 → 冲下去 → 保持 → 回弹 → 静置"的深度曲线。"""
    depths = [0.0] * lead
    for amp in amps:
        depths += [amp * (i + 1) / ramp for i in range(ramp)]
        depths += [float(amp)] * hold
        depths += [amp * (1.0 - (i + 1) / ramp) for i in range(ramp)]
        depths += [0.0] * gap
    return depths


def _detect(depths, *, enter: float, exit_mm: float | None = None,
            velocity: float = 60.0) -> list:
    """跑一遍真检测器，返回事件字典（形状与 `tap_logger` 一致，带 peak_mm）。"""
    config = replace(DETECTOR_CONFIG, press_depth_enter=float(enter),
                     press_depth_exit=float(exit_for_enter(enter) if exit_mm is None
                                           else exit_mm),
                     min_down_velocity=float(velocity))
    detector = TapDetector(config)
    log: list = []
    tap_logger(detector, log)
    detector.process_many(_frames(depths))
    return log


class ExitFollowTest(unittest.TestCase):
    """exit 必须跟着 enter 走，且在默认值上落回发货的 2.5mm。"""

    def test_default_enter_reproduces_shipped_exit(self) -> None:
        self.assertEqual(exit_for_enter(6.0), 2.5, msg="enter=6 的格子必须是发货配置")

    def test_floor_and_monotonicity(self) -> None:
        self.assertEqual(exit_for_enter(1.0), EXIT_FLOOR_MM)
        exits = [exit_for_enter(enter) for enter in ENTER_GRID]
        self.assertEqual(exits, sorted(exits), msg="exit 必须随 enter 单调不减")
        for enter, exit_mm in zip(ENTER_GRID, exits):
            self.assertLess(exit_mm, enter, msg="exit 必须严格低于 enter，否则迟滞带没意义")
            self.assertGreaterEqual(exit_mm, EXIT_FLOOR_MM)

    def test_ratio_stays_close_to_default(self) -> None:
        # 默认 2.5/6.0 = 0.417；规则取 0.42，逐档都不该偏离到 2 倍
        for enter in ENTER_GRID:
            ratio = exit_for_enter(enter) / enter
            self.assertLess(abs(ratio - 2.5 / 6.0), 0.1, msg=f"enter={enter} 比例 {ratio:.3f}")


class GridTest(unittest.TestCase):
    def test_default_grid_shape(self) -> None:
        cells = grid_cells()
        self.assertEqual(len(cells), len(ENTER_GRID) * len(VELOCITY_GRID))
        self.assertEqual(len(cells), 21)
        # enter 为外层、速度内层：同 enter 的三格连在一起，报告的行才读得顺
        self.assertEqual([cell["press_depth_enter"] for cell in cells[:3]], [6.0] * 3)
        self.assertEqual([cell["min_down_velocity"] for cell in cells[:3]], list(VELOCITY_GRID))

    def test_every_cell_exit_follows_enter(self) -> None:
        for cell in grid_cells():
            self.assertEqual(cell["press_depth_exit"], exit_for_enter(cell["press_depth_enter"]))

    def test_custom_axes(self) -> None:
        cells = grid_cells(enters=(6.0, 10.0), velocities=(60.0,))
        self.assertEqual(len(cells), 2)
        self.assertEqual([cell["press_depth_enter"] for cell in cells], [6.0, 10.0])
        self.assertEqual([cell["press_depth_exit"] for cell in cells], [2.5, 4.2])


class QuantileTest(unittest.TestCase):
    def test_empty_is_none_not_zero(self) -> None:
        stats = depth_quantiles([])
        for key in ("p10", "p50", "p90", "min", "max"):
            self.assertIsNone(stats[key], msg=f"空输入时 {key} 必须是 None")
        self.assertEqual(stats["n"], 0)

    def test_single_sample(self) -> None:
        stats = depth_quantiles([7.5])
        for key in ("p10", "p50", "p90", "min", "max"):
            self.assertEqual(stats[key], 7.5)
        self.assertEqual(stats["n"], 1)

    def test_ordering_and_extremes(self) -> None:
        stats = depth_quantiles([6.05, 9.29, 13.62, 28.27, 39.03])
        self.assertEqual(stats["min"], 6.05)
        self.assertEqual(stats["max"], 39.03)
        self.assertLessEqual(stats["p10"], stats["p50"])
        self.assertLessEqual(stats["p50"], stats["p90"])
        self.assertEqual(stats["p50"], 13.62)
        self.assertEqual(stats["n"], 5)


class BinsTest(unittest.TestCase):
    def test_boundaries_are_half_open(self) -> None:
        # 浅 = 严格小于 8；深 = 严格大于 12；8.0 与 12.0 都算中
        bins = depth_bins([SHALLOW_MM - 0.01, SHALLOW_MM, DEEP_MM, DEEP_MM + 0.01])
        self.assertEqual(bins["shallow_lt8"], 1)
        self.assertEqual(bins["mid_8_12"], 2)
        self.assertEqual(bins["deep_gt12"], 1)
        self.assertEqual(bins["n"], 4)

    def test_empty_and_rule_text(self) -> None:
        bins = depth_bins([])
        self.assertEqual((bins["n"], bins["shallow_lt8"], bins["mid_8_12"], bins["deep_gt12"]),
                         (0, 0, 0, 0))
        self.assertIn("8", bins["rule"])
        self.assertIn("12", bins["rule"])

    def test_counts_always_add_up(self) -> None:
        bins = depth_bins([1.0, 6.0, 7.99, 8.0, 11.9, 12.0, 12.01, 40.0])
        self.assertEqual(bins["shallow_lt8"] + bins["mid_8_12"] + bins["deep_gt12"], bins["n"])


class IntervalTest(unittest.TestCase):
    def test_empty_and_single(self) -> None:
        for times in ([], [1.0]):
            stats = interval_stats(times)
            self.assertIsNone(stats["median"])
            self.assertIsNone(stats["p90"])
            self.assertEqual(stats["n"], 0)

    def test_median_of_known_gaps(self) -> None:
        stats = interval_stats([1.0, 1.4, 1.7])
        self.assertEqual(stats["n"], 2)
        self.assertAlmostEqual(stats["median"], 350.0)
        self.assertAlmostEqual(stats["p90"], 390.0)

    def test_simultaneous_events_are_not_zero_gaps(self) -> None:
        # 同一时刻的两条记录是同一次动作被拆开，不是"间隔 0ms"
        self.assertEqual(interval_stats([2.0, 2.0])["n"], 0)


class SummarizeTest(unittest.TestCase):
    CELL = {"press_depth_enter": 6.0, "press_depth_exit": 2.5, "min_down_velocity": 60.0}

    def test_numbers_of_a_mixed_cell(self) -> None:
        events = [
            {"t": 1.0, "key_id": 3, "finger": "index", "peak_mm": 6.5},
            {"t": 1.5, "key_id": 4, "finger": "index", "peak_mm": 9.5},
            {"t": 2.1, "key_id": 5, "finger": "middle", "peak_mm": 20.0},
        ]
        cell = summarize_cell(events, self.CELL)
        self.assertEqual(cell["events"], 3)
        self.assertEqual(cell["press_depth_enter"], 6.0)
        self.assertEqual(cell["press_depth_exit"], 2.5)
        self.assertEqual(cell["min_down_velocity"], 60.0)
        self.assertEqual(cell["bins"]["shallow_lt8"], 1)
        self.assertEqual(cell["bins"]["mid_8_12"], 1)
        self.assertEqual(cell["bins"]["deep_gt12"], 1)
        self.assertEqual(cell["peak_mm"]["min"], 6.5)
        self.assertEqual(cell["peak_mm"]["max"], 20.0)
        self.assertAlmostEqual(cell["interval_ms"]["median"], 550.0)
        json.dumps(cell)

    def test_empty_cell(self) -> None:
        cell = summarize_cell([], self.CELL)
        self.assertEqual(cell["events"], 0)
        self.assertIsNone(cell["peak_mm"]["p50"])
        self.assertIsNone(cell["interval_ms"]["median"])
        self.assertEqual(cell["bins"]["n"], 0)


class ShallowEventFilteringTest(unittest.TestCase):
    """抬阈值该去掉的是什么、不该去掉的是什么——用真检测器 + 合成深度序列。"""

    # 断言用 delta 而不是 places：检测器会把基线在按压途中重算一次深度（`_handle_idle`
    # 里 `rest_y` 的慢速跟随在 1~2 帧上吃掉 0.05~0.3mm），所以"合成 7mm"读出来是 6.95mm。
    # 这里要钉的是"浅的那条过不了 10mm 的门、深的那条过得去"，不是亚毫米级的绝对值。
    DELTA = 0.6

    def setUp(self) -> None:
        # 一次"浅"（峰值 7mm，刚过 6mm 门槛）与一次"深"（峰值 16mm，真按）相隔 12 帧
        self.depths = _profile([7.0, 16.0])

    def test_baseline_fires_both(self) -> None:
        events = _detect(self.depths, enter=6.0)
        self.assertEqual(len(events), 2, msg=[row["peak_mm"] for row in events])
        peaks = sorted(row["peak_mm"] for row in events)
        self.assertAlmostEqual(peaks[0], 7.0, delta=self.DELTA)
        self.assertAlmostEqual(peaks[1], 16.0, delta=self.DELTA)

    def test_raised_threshold_drops_only_the_shallow_one(self) -> None:
        events = _detect(self.depths, enter=10.0)
        self.assertEqual(len(events), 1, msg="峰值 7mm 的动作不该再越 10mm 的门")
        self.assertAlmostEqual(events[0]["peak_mm"], 16.0, delta=self.DELTA)

    def test_shallow_event_is_labelled_shallow(self) -> None:
        cell = summarize_cell(_detect(self.depths, enter=6.0),
                              {"press_depth_enter": 6.0, "press_depth_exit": 2.5,
                               "min_down_velocity": 60.0})
        self.assertEqual(cell["bins"]["shallow_lt8"], 1)
        self.assertEqual(cell["bins"]["deep_gt12"], 1)
        self.assertEqual(cell["events"], 2)

    def test_tap_logger_does_not_change_verdicts(self) -> None:
        """探针只观察：带探针与不带探针的事件数必须一样（红线的证据）。"""
        plain = TapDetector(replace(DETECTOR_CONFIG, press_depth_enter=6.0,
                                    press_depth_exit=2.5, min_down_velocity=60.0))
        plain_events = plain.process_many(_frames(self.depths))
        logged = _detect(self.depths, enter=6.0)
        self.assertEqual(len(plain_events), len(logged))
        self.assertEqual([round(round(e.t_down, 6), 3) for e in plain_events],
                         [round(row["t"], 3) for row in logged])


class MatchTest(unittest.TestCase):
    BASE = [
        {"t": 1.00, "key_id": 3, "finger": "index", "peak_mm": 6.5},
        {"t": 2.00, "key_id": 4, "finger": "middle", "peak_mm": 14.0},
        {"t": 3.00, "key_id": 5, "finger": "thumb", "peak_mm": 20.0},
    ]

    def test_identical_lists_match_completely(self) -> None:
        report = match_events(self.BASE, self.BASE)
        self.assertEqual(report["matched"], 3)
        self.assertEqual(report["lost"], [])
        self.assertEqual(report["new"], [])
        self.assertEqual(report["matched_key_changed"], 0)

    def test_missing_event_is_reported_as_lost_with_its_depth(self) -> None:
        report = match_events(self.BASE, self.BASE[1:])
        self.assertEqual(report["matched"], 2)
        self.assertEqual(len(report["lost"]), 1)
        self.assertEqual(report["lost"][0]["t"], 1.0)
        self.assertEqual(report["lost"][0]["peak_mm"], 6.5)
        self.assertEqual(report["new"], [])

    def test_extra_event_is_reported_as_new(self) -> None:
        extra = self.BASE + [{"t": 4.00, "key_id": 9, "finger": "index", "peak_mm": 12.0}]
        report = match_events(self.BASE, extra)
        self.assertEqual(report["matched"], 3)
        self.assertEqual(len(report["new"]), 1)
        self.assertEqual(report["new"][0]["key_id"], 9)

    def test_out_of_range_is_not_matched(self) -> None:
        shifted = [dict(row, t=row["t"] + MATCH_TOL_S + 0.05) for row in self.BASE]
        report = match_events(self.BASE, shifted)
        self.assertEqual(report["matched"], 0)
        self.assertEqual(len(report["lost"]), 3)
        self.assertEqual(len(report["new"]), 3)

    def test_input_order_does_not_change_the_pairing(self) -> None:
        """按产生顺序（不是时刻顺序）喂进来时，仍要配到最近的那条。"""
        # 第 1 条与第 2 条只差 0.05s，但键/手指都不同
        base = [{"t": 1.00, "key_id": 3, "finger": "index", "peak_mm": 6.5},
                {"t": 1.05, "key_id": 4, "finger": "middle", "peak_mm": 14.0}]
        alt = [{"t": 1.06, "key_id": 4, "finger": "middle", "peak_mm": 14.0},
               {"t": 0.99, "key_id": 3, "finger": "index", "peak_mm": 6.6}]
        report = match_events(base, alt)
        self.assertEqual(report["matched"], 2)
        self.assertEqual(report["lost"], [])
        self.assertEqual(report["matched_finger_changed"], 0)

    def test_finger_change_is_counted(self) -> None:
        alt = [{"t": 1.02, "key_id": 3, "finger": "middle", "peak_mm": 8.0},
               self.BASE[1], self.BASE[2]]
        report = match_events(self.BASE, alt)
        self.assertEqual(report["matched"], 3)
        self.assertEqual(report["matched_finger_changed"], 1)


class ReportStructureTest(unittest.TestCase):
    CELL = {"press_depth_enter": 6.0, "press_depth_exit": 2.5, "min_down_velocity": 60.0}

    def _report(self) -> dict:
        events = [{"t": 1.0, "key_id": 3, "finger": "index", "peak_mm": 6.5},
                  {"t": 2.0, "key_id": 4, "finger": "index", "peak_mm": 20.0}]
        cells = [summarize_cell(events, self.CELL)]
        baseline = {"press_depth_enter": 6.0, "press_depth_exit": 2.5,
                    "min_down_velocity": 60.0, "events": 2}
        analysis = {"baseline_events": [], "bins": depth_bins([6.5, 20.0]),
                    "cost_trace": [], "focus_loss": {}}
        video = {"name": "x.mp4", "width": 460, "height": 252, "frames": 915,
                 "duration_s": 30.5}
        return build_report(video, {"status": "ok", "path": "full"}, cells, baseline, analysis)

    def test_keys_are_stable(self) -> None:
        report = self._report()
        for key in ("tool", "round", "deterministic", "video", "calibration", "grid",
                    "baseline", "cells", "analysis"):
            self.assertIn(key, report)
        self.assertEqual(report["tool"], "threshold_curve")
        self.assertEqual(report["grid"]["cells"], 1)
        self.assertEqual(report["grid"]["press_depth_enter"], list(ENTER_GRID))
        self.assertEqual(report["grid"]["min_down_velocity"], list(VELOCITY_GRID))
        self.assertIn("0.42", report["grid"]["press_depth_exit_rule"])
        json.dumps(report, ensure_ascii=False)

    def test_extra_fields_are_merged(self) -> None:
        report = build_report({}, {}, [], {}, {}, extra={"wall_seconds": 1.5})
        self.assertEqual(report["wall_seconds"], 1.5)
        json.dumps(report)


class RenderTableTest(unittest.TestCase):
    def test_empty_report_does_not_raise(self) -> None:
        table = render_table({})
        self.assertIn("—", table)
        self.assertIn("没有任何格子跑成", table)

    def test_cells_produce_three_grids_and_a_baseline_block(self) -> None:
        events = [{"t": 1.0, "key_id": 3, "finger": "index", "peak_mm": 6.5},
                  {"t": 1.6, "key_id": 4, "finger": "index", "peak_mm": 20.0}]
        cells = [summarize_cell(events, cell) for cell in grid_cells(
            enters=ENTER_GRID, velocities=(60.0,))]
        report = {
            "video": {"name": "x.mp4", "width": 460, "height": 252, "frames": 915,
                      "duration_s": 30.5},
            "calibration": {"status": "ok", "path": "full", "reproj_mm": 2.37,
                            "elevation_deg": 51.87},
            "baseline": {"press_depth_enter": 6.0, "press_depth_exit": 2.5,
                         "min_down_velocity": 60.0, "events": 2},
            "cells": cells,
            "analysis": {"baseline_events": [{**_named_row(events[0])}],
                         "bins": depth_bins([6.5, 20.0]), "cost_trace": [], "focus_loss": {}},
        }
        table = render_table(report)
        self.assertIn("460×252", table)
        self.assertIn("① 事件数", table)
        self.assertIn("② 峰值深度 p50", table)
        self.assertIn("③ 事件间隔中位数", table)
        self.assertIn("④ 基线逐条", table)
        self.assertIn("G#5", table)
        self.assertIn("换设备要重跑", table)


def _named_row(row: dict) -> dict:
    return {**row, "key_name": "G#5", "velocity_mm_s": 120.0}


if __name__ == "__main__":
    unittest.main()
