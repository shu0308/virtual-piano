"""`tools/night/live_check.py` 的统计口径与隐私约束测试。

两个目的：

1. **口径**：这些数字要进报告，定义必须先钉死。这里用人造序列把
   hand_rate / world_rate / depth_rate / 分位数 / 各段均值各算一遍。
2. **隐私**：脚本跑在真机摄像头上，必须证明它**不把任何帧写进磁盘**。
   这条不是靠注释保证的——直接读源码文本，出现落盘/开窗口调用就红。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.night.live_check import (  # noqa: E402
    DEFAULT_SECONDS, MAX_SECONDS, MIN_SECONDS, LiveStats, clamp_seconds,
    percentile, render_table,
)

SOURCE = ROOT / "tools" / "night" / "live_check.py"

INFO = {
    "source": "camera",
    "camera_index": 0,
    "video": None,
    "no_camera": False,
    "backend": "默认后端",
    "requested_size": [1280, 720],
}


class PercentileTest(unittest.TestCase):
    def test_matches_numpy_linear(self) -> None:
        data = [0.0, 10.0, 20.0, 30.0, 40.0]
        self.assertAlmostEqual(percentile(data, 0), 0.0)
        self.assertAlmostEqual(percentile(data, 50), 20.0)
        self.assertAlmostEqual(percentile(data, 100), 40.0)
        self.assertAlmostEqual(percentile(data, 25), 10.0)
        # (n-1)*0.05 = 0.2 → 0 + 0.2*(10-0)
        self.assertAlmostEqual(percentile(data, 5), 2.0)

    def test_no_data_is_none_not_zero(self) -> None:
        # “没有数据”必须与“掌长 0mm”区分开，否则报告会写成手掌 0 毫米
        self.assertIsNone(percentile([], 50))
        self.assertEqual(percentile([7.5], 95), 7.5)

    def test_unsorted_input(self) -> None:
        self.assertAlmostEqual(percentile([30.0, 10.0, 20.0], 50), 20.0)


class ClampSecondsTest(unittest.TestCase):
    def test_cap_is_privacy_budget(self) -> None:
        self.assertEqual(MAX_SECONDS, 20.0, msg="单次真机测量上限就是 20 秒")
        self.assertEqual(clamp_seconds(60), MAX_SECONDS)
        self.assertEqual(clamp_seconds(20), MAX_SECONDS)
        self.assertEqual(clamp_seconds(12), 12.0)
        self.assertEqual(clamp_seconds(0.1), MIN_SECONDS)

    def test_bad_value_falls_back_to_default(self) -> None:
        self.assertEqual(clamp_seconds("nan"), DEFAULT_SECONDS)
        self.assertEqual(clamp_seconds(None), DEFAULT_SECONDS)


class LiveStatsTest(unittest.TestCase):
    def test_empty_run_does_not_divide_by_zero(self) -> None:
        """手不在画面里、一帧都没跑到时也必须能出报告。"""
        report = LiveStats().summary(INFO, elapsed=0.0, frame_size=None,
                                     open_ms=12.0, requested=12.0)
        self.assertEqual(report["frames"], 0)
        self.assertEqual(report["fps"], 0.0)
        self.assertEqual(report["hand_rate"], 0.0)
        self.assertEqual(report["hands_per_frame"], 0.0)
        self.assertEqual(report["world_rate"], 0.0)
        self.assertEqual(report["depth_rate"], 0.0)
        self.assertIsNone(report["ms_detect"])
        self.assertIsNone(report["ms_smooth"])
        self.assertIsNone(report["ms_depth"])
        self.assertEqual(report["palm_mm"]["n"], 0)
        self.assertIsNone(report["palm_mm"]["p50"])
        json.dumps(report)  # null 合法，报告必须能序列化
        self.assertIn("—", render_table(report))

    def test_rates_and_means(self) -> None:
        stats = LiveStats()
        # 4 帧：第 2 帧没检出任何手
        stats.observe(hands=1, with_world=1, with_depth=1, palms_mm=[80.0],
                      ms_detect=10.0, ms_smooth=1.0, ms_depth=0.2)
        stats.observe(hands=0, with_world=0, with_depth=0,
                      ms_detect=12.0, ms_smooth=1.5)
        stats.observe(hands=2, with_world=1, with_depth=0, palms_mm=[60.0, 120.0],
                      ms_detect=14.0, ms_smooth=2.0, ms_depth=0.4)
        stats.observe(hands=1, with_world=0, with_depth=0,
                      ms_detect=16.0, ms_smooth=2.5, ms_depth=0.0)

        report = stats.summary(INFO, elapsed=4.0, frame_size=(960, 540),
                              open_ms=100.0, requested=12.0)
        self.assertEqual(report["frames"], 4)
        self.assertAlmostEqual(report["fps"], 1.0)
        self.assertAlmostEqual(report["hand_rate"], 0.75)      # 3/4 帧有手
        self.assertAlmostEqual(report["hands_per_frame"], 1.0)  # 4 只 / 4 帧
        self.assertAlmostEqual(report["world_rate"], 0.5)       # 2/4 只有世界坐标
        self.assertAlmostEqual(report["depth_rate"], 0.25)      # 1/4 只算得出深度
        self.assertEqual(report["palm_mm"]["n"], 3)
        self.assertAlmostEqual(report["palm_mm"]["p50"], 80.0)
        self.assertAlmostEqual(report["ms_detect"], 13.0)
        self.assertAlmostEqual(report["ms_smooth"], 1.75)
        # 深度耗时只统计有手的三帧（0.2/0.4/0.0），不吃没手帧的 0
        self.assertAlmostEqual(report["ms_depth"], 0.2)
        self.assertEqual(report["counts"]["frames_with_hand"], 3)
        self.assertEqual(report["counts"]["hands"], 4)

    def test_non_finite_palm_is_dropped(self) -> None:
        stats = LiveStats()
        stats.observe(hands=2, with_world=2, with_depth=1,
                      palms_mm=[float("nan"), float("inf"), 75.0],
                      ms_detect=1.0, ms_smooth=1.0, ms_depth=0.1)
        report = stats.summary(INFO, elapsed=1.0, frame_size=None,
                              open_ms=0.0, requested=12.0)
        self.assertEqual(report["palm_mm"]["n"], 1)
        self.assertAlmostEqual(report["palm_mm"]["p50"], 75.0)


class PalmJumpTest(unittest.TestCase):
    """`palm_jump` 的口径：同一只手 + 相邻两帧 + 间隔 ≤ gap，才配成一对。"""

    def test_pairs_same_side_within_gap_only(self) -> None:
        stats = LiveStats(jump_gap_s=0.35)
        # (side, 掌长mm, ts)
        frames = [
            ("Right", 90.0, 0.0),    # 第一帧没有“上一帧”可比
            ("Right", 99.0, 0.033),  # 90 → 99：10%
            ("Left", 200.0, 0.05),   # 另一只手，单独从零开始
            ("Right", 118.8, 0.066),  # 99 → 118.8：20%
            ("Left", 250.0, 0.10),   # 200 → 250：25%
            ("Right", 999.0, 0.50),  # 距上一帧 0.434s > gap，不配对
        ]
        for side, palm, ts in frames:
            stats.observe(hands=1, with_world=1, with_depth=1, palms_by_side=[(side, palm)], ts=ts)
        self.assertEqual(len(stats.palm_jumps), 3, msg=f"配对口径不对：{stats.palm_jumps}")
        self.assertAlmostEqual(stats.palm_jumps[0], 0.10)
        self.assertAlmostEqual(stats.palm_jumps[1], 0.20)
        self.assertAlmostEqual(stats.palm_jumps[2], 0.25)

    def test_non_finite_palm_never_becomes_a_jump(self) -> None:
        # 3D 崩掉时掌长会是 nan/inf：既不能记成跳变，也不能把坏尺度留成下一帧的基准
        stats = LiveStats()
        stats.observe(hands=1, with_world=1, with_depth=1, palms_by_side=[("Right", 90.0)], ts=0.0)
        stats.observe(hands=1, with_world=1, with_depth=1,
                      palms_by_side=[("Right", float("nan"))], ts=0.033)
        stats.observe(hands=1, with_world=1, with_depth=1, palms_by_side=[("Right", 95.0)], ts=0.066)
        self.assertEqual(len(stats.palm_jumps), 1, msg=f"nan 帧被算成跳变了：{stats.palm_jumps}")
        self.assertAlmostEqual(stats.palm_jumps[0], 5.0 / 90.0, places=6)

    def test_summary_reports_percentages_and_survives_empty(self) -> None:
        stats = LiveStats()
        for index, palm in enumerate((90.0, 99.0, 79.2)):
            stats.observe(hands=1, with_world=1, with_depth=1,
                          palms_by_side=[("Right", palm)], ts=index * 0.033)
        jump = stats.summary(INFO, elapsed=1.0, frame_size=None,
                             open_ms=0.0, requested=12.0)["palm_jump"]
        self.assertEqual(jump["n"], 2)
        # 10% 与 20%（分数 0.10 / 0.20）的中位数 = 15%，单位必须是百分比而不是分数
        self.assertAlmostEqual(jump["p50"], 15.0)
        self.assertAlmostEqual(jump["max"], 20.0)
        json.dumps(jump)

        empty = LiveStats().summary(INFO, elapsed=1.0, frame_size=None,
                                    open_ms=0.0, requested=12.0)["palm_jump"]
        self.assertEqual(empty["n"], 0)
        for key in ("p50", "p90", "p95", "p99", "max"):
            self.assertIsNone(empty[key], msg=f"没有数据时 {key} 必须是 null，不能是 0")



class RenderTableTest(unittest.TestCase):
    def test_table_keeps_the_agreed_rows(self) -> None:
        stats = LiveStats()
        stats.observe(hands=1, with_world=1, with_depth=1, palms_mm=[82.0],
                      ms_detect=12.0, ms_smooth=0.9, ms_depth=0.1)
        report = stats.summary(INFO, elapsed=1.0, frame_size=(960, 540),
                              open_ms=850.0, requested=12.0)
        table = render_table(report, Path("_output/live_check.json"))
        for label in ("数据来源", "后端 / 画面", "打开耗时", "运行时长", "手部检出率",
                      "世界坐标可用率", "深度可用率", "掌长 p5/p50/p95", "掌长跳变 p95/p99",
                      "单帧耗时均值"):
            self.assertIn(label, table, msg=f"摘要表缺 {label} 这一行")
        self.assertIn("960×540", table)
        self.assertIn("1280×720", table, msg="降级时要说清请求的分辨率")
        self.assertIn("live_check.json", table)

    def test_no_camera_source_is_visible(self) -> None:
        report = LiveStats().summary(
            dict(INFO, source="video", video="taps_1.mp4", no_camera=True),
            elapsed=1.0, frame_size=(1280, 720), open_ms=30.0, requested=12.0)
        self.assertIn("no camera", render_table(report))


class PrivacyTest(unittest.TestCase):
    """隐私硬约束：这个脚本不得把任何帧写到磁盘、也不得开窗口。"""

    FORBIDDEN = ("imwrite", "VideoWriter", "imencode", "tofile", "imshow", "waitKey")

    def test_source_never_writes_frames(self) -> None:
        text = SOURCE.read_text(encoding="utf-8")
        for token in self.FORBIDDEN:
            self.assertNotIn(
                token, text,
                msg=f"live_check.py 里出现了 {token}：帧可能被写盘或显示了")


if __name__ == "__main__":
    unittest.main()
