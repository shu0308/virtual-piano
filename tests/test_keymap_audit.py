"""全键位映射审计工具（`tools/night/keymap_audit.py`）的计数与取样逻辑测试。

为什么单测这些
--------------
审计脚本的价值全在"数字算得对"：误判率的分母是谁、`key_at` 返回 None 算不算错、
"沿键宽随机取点"会不会自己跑到邻键上去。这些一旦错了，报告里的百分比就是假的，
而且**看起来完全正常**。所以这里一律用 20mm 宽的小假布局（不读 `config/dev.json`），
把计数、取样区间、噪声种子的行为钉死。

真机/真 config 上的数字由 `python -m tools.night.keymap_audit` 产出（`_output/keymap_audit.json`），
本文件只验"算了什么、怎么算的"。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 让 python tests/test_keymap_audit.py 不设 PYTHONPATH 也能跑
    sys.path.insert(0, str(ROOT))

from src.core.vision.aruco import Key, KeyLayout
from src.app.keyboard import KeyboardLayout
from tools.night.keymap_audit import (
    KeyProbe,
    audit_keys,
    compare_paths,
    free_band_mm,
    load_layout,
    main_confusion,
    map_points,
    neighbour_ids,
    noisy_markers,
    probes_from_layout,
    safe_point,
    sample_interval_mm,
    tally,
    weakest,
    weakest_dual,
    width_offsets,
)

BLACK = {9}  # 假布局里唯一的黑键

# 60×60mm 的假键床：3 个 20mm 白键列 + 1 个压在两列交界上的黑键 1（宽 10、高 30）。
# 用它同时喂 `KeyboardLayout`（会话真路径）与 `load_layout`（严格边界），两个口径就在
# 同一份几何上并列——与生产里 `load_layout(paper)` 由 `KeyboardLayout(paper)` 派生的关系一致。
FAKE_PAPER = {
    "keybed_mm": [0.0, 0.0, 60.0, 60.0],
    "white_key_ids": [0, 2, 4],
    "black_key_ids_by_gap": [1, None, None],
    "black_key_width_ratio": 0.5,
    "black_key_height_ratio": 0.5,
}


def _rect(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def _layout() -> KeyLayout:
    """3 个 20mm 宽的白键列 (0/2/4) + 1 个压在两列交界上的黑键 9。

    黑键排在白键前面，与真实布局的先后顺序一致——`KeyLayout.hit_test` 靠这个顺序
    实现"黑键优先"，而"白键中段被黑键吃掉"正是审计要量出来的东西。
    """
    whites = [
        Key(0, _rect(0.0, 0.0, 20.0, 60.0)),
        Key(2, _rect(20.0, 0.0, 40.0, 60.0)),
        Key(4, _rect(40.0, 0.0, 60.0, 60.0)),
    ]
    black = Key(9, _rect(17.0, 0.0, 23.0, 30.0))
    return KeyLayout([black, *whites])


class TallyTest(unittest.TestCase):
    """计数：分母、白/黑分组、None 的处理。"""

    def test_all_correct_gives_zero_rate(self) -> None:
        result = tally([0, 2, 4], [0, 2, 4], black_ids=BLACK)
        self.assertEqual(result["wrong"], 0)
        self.assertEqual(result["rate"], 0.0)
        self.assertEqual(result["correct"], 3)

    def test_all_wrong_gives_one(self) -> None:
        result = tally([2, 4, 0], [0, 2, 4], black_ids=BLACK)
        self.assertEqual(result["wrong"], 3)
        self.assertEqual(result["rate"], 1.0)

    def test_empty_input_does_not_divide_by_zero(self) -> None:
        result = tally([], [], black_ids=BLACK)
        self.assertEqual(result["samples"], 0)
        self.assertEqual(result["rate"], 0.0)
        self.assertEqual(result["white"]["rate"], 0.0)
        self.assertEqual(result["black"]["rate"], 0.0)
        self.assertEqual(result["per_key"], {})

    def test_white_and_black_are_counted_separately(self) -> None:
        # 白键 3 次里错 1 次；黑键 1 次里错 1 次
        result = tally([0, 2, 9, 4], [0, 2, 4, 9], black_ids=BLACK)
        self.assertEqual(result["white"]["samples"], 3)
        self.assertEqual(result["white"]["wrong"], 1)
        self.assertAlmostEqual(result["white"]["rate"], 1.0 / 3.0)
        self.assertEqual(result["black"]["samples"], 1)
        self.assertEqual(result["black"]["wrong"], 1)
        self.assertEqual(result["black"]["rate"], 1.0)
        self.assertEqual(result["wrong"], 2)
        self.assertEqual(result["samples"], 4)

    def test_none_counts_as_wrong_not_as_skipped(self) -> None:
        # key_at 返回 None（落点不在任何键上）对用户就是"没响"，必须计入误判
        result = tally([None, 2], [0, 2], black_ids=BLACK)
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["per_key"][0]["got"], {"None": 1})
        # 去向记成字面量 "None"：报告里要能写出"错成：没落到任何键"
        self.assertEqual(main_confusion(result["per_key"][0]), "None")

    def test_per_key_records_where_it_went(self) -> None:
        result = tally([9, 9, 4], [0, 0, 4], black_ids=BLACK)
        entry = result["per_key"][0]
        self.assertEqual(entry["wrong"], 2)
        self.assertEqual(entry["got"], {"9": 2})
        self.assertEqual(main_confusion(entry), "9")
        self.assertEqual(result["per_key"][4]["wrong"], 0)

    def test_length_mismatch_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            tally([0, 2], [0])

    def test_weakest_sorts_by_rate_then_key(self) -> None:
        mapped = [9, 0, 4, 2, 4, 4, 2, 0]
        truth = [0, 0, 2, 2, 2, 4, 4, 9]
        # 键 9 错 1/1、键 2 错 2/3、键 0 与键 4 都错 1/2 → 并列时键号小的在前
        rows = weakest(tally(mapped, truth, black_ids=BLACK), 4)
        self.assertEqual([r["key_id"] for r in rows], [9, 2, 0, 4])
        self.assertEqual([r["wrong"] for r in rows], [1, 2, 1, 1])
        self.assertAlmostEqual(rows[0]["rate"], 1.0)
        self.assertAlmostEqual(rows[1]["rate"], 2.0 / 3.0)
        self.assertAlmostEqual(rows[2]["rate"], 0.5)


class ProbeTest(unittest.TestCase):
    """探针表：半宽量自多边形，黑白来自显式集合。"""

    def test_marks_black_and_measures_width(self) -> None:
        probes = probes_from_layout(_layout(), BLACK)
        by_id = {p.key_id: p for p in probes}
        self.assertEqual(set(by_id), {0, 2, 4, 9})
        self.assertTrue(by_id[9].black)
        self.assertFalse(by_id[0].black)
        self.assertAlmostEqual(by_id[9].half_width_mm, 3.0)   # 17..23
        self.assertAlmostEqual(by_id[2].half_width_mm, 10.0)  # 20..40
        self.assertEqual(by_id[2].center_mm, (30.0, 30.0))


class WidthOffsetTest(unittest.TestCase):
    """沿键宽取点的偏移量。"""

    def test_offsets_stay_inside_the_key(self) -> None:
        offsets = width_offsets(half_width_mm=10.0, clearance_mm=0.5, count=500,
                                rng=np.random.default_rng(4))
        self.assertEqual(len(offsets), 500)
        self.assertLessEqual(float(np.max(np.abs(offsets))), 10.0 - 0.5 + 1e-12)

    def test_tiny_key_never_steps_into_a_neighbour(self) -> None:
        # 半宽比 clearance 还小：只能取中心，绝不能因为负数区间甩到键外面
        offsets = width_offsets(half_width_mm=0.2, clearance_mm=0.5, count=100,
                                rng=np.random.default_rng(4))
        self.assertEqual(len(offsets), 100)
        self.assertTrue(np.all(offsets == 0.0))
        self.assertLessEqual(float(np.max(np.abs(offsets))), 0.2)

    def test_zero_count_is_empty(self) -> None:
        offsets = width_offsets(half_width_mm=10.0, clearance_mm=0.5, count=0,
                                rng=np.random.default_rng(4))
        self.assertEqual(len(offsets), 0)

    def test_same_seed_reproduces_the_same_offsets(self) -> None:
        first = width_offsets(10.0, 0.5, 20, np.random.default_rng([7, 1]))
        second = width_offsets(10.0, 0.5, 20, np.random.default_rng([7, 1]))
        third = width_offsets(10.0, 0.5, 20, np.random.default_rng([7, 2]))
        np.testing.assert_allclose(first, second)
        self.assertFalse(np.allclose(first, third))

    def test_offsets_honour_relative_limits(self) -> None:
        # 安全带比 ±(半宽-0.5) 还窄时，落点必须被限制在带内（黑键压住白键的那一段）
        offsets = width_offsets(half_width_mm=10.0, clearance_mm=0.5, count=400,
                                rng=np.random.default_rng(5), limits_mm=(-6.0, 6.0))
        self.assertLessEqual(float(np.max(offsets)), 6.0 + 1e-12)
        self.assertGreaterEqual(float(np.min(offsets)), -6.0 - 1e-12)
        self.assertGreater(float(np.max(offsets)), 5.0)  # 确实铺满了带子，不是全挤在中间

    def test_offsets_collapse_when_limits_are_empty(self) -> None:
        offsets = width_offsets(half_width_mm=10.0, clearance_mm=0.5, count=10,
                                rng=np.random.default_rng(5), limits_mm=(3.0, -3.0))
        self.assertTrue(np.all(offsets == 0.0))
        self.assertLessEqual(float(np.max(np.abs(offsets))), 10.0)

    def test_sample_interval_respects_band_and_half_width(self) -> None:
        # 带状区间比 ±(半宽-0.5) 窄时，取更窄的那个（不能越过安全带）
        lo, hi = sample_interval_mm(30.0, 10.0, (23.5, 36.5), clearance_mm=0.5)
        self.assertAlmostEqual(lo, 23.5)
        self.assertAlmostEqual(hi, 36.5)
        # 安全带更宽时，仍被 ±(半宽-0.5) 限住
        lo, hi = sample_interval_mm(30.0, 10.0, (0.0, 60.0), clearance_mm=0.5)
        self.assertAlmostEqual(lo, 20.5)
        self.assertAlmostEqual(hi, 39.5)

    def test_sample_interval_collapses_when_the_band_is_empty(self) -> None:
        lo, hi = sample_interval_mm(30.0, 0.1, (23.5, 36.5), clearance_mm=0.5)
        self.assertEqual(lo, hi)
        self.assertAlmostEqual(lo, 30.0)  # 退回安全带中心


class NoiseTest(unittest.TestCase):
    """角点噪声注入。"""

    def _markers(self) -> dict[int, np.ndarray]:
        base = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
        return {0: base.copy(), 1: base + 50.0}

    def test_zero_sigma_is_identity(self) -> None:
        markers = self._markers()
        noisy = noisy_markers(markers, 0.0, np.random.default_rng(3))
        for key in markers:
            np.testing.assert_allclose(noisy[key], markers[key])

    def test_same_seed_reproduces_the_same_noise(self) -> None:
        markers = self._markers()
        first = noisy_markers(markers, 1.0, np.random.default_rng([5, 9]))
        second = noisy_markers(markers, 1.0, np.random.default_rng([5, 9]))
        for key in markers:
            np.testing.assert_allclose(first[key], second[key])

    def test_sigma_scales_the_scatter(self) -> None:
        markers = self._markers()
        small = noisy_markers(markers, 0.5, np.random.default_rng(11))[0] - markers[0]
        large = noisy_markers(markers, 2.0, np.random.default_rng(11))[0] - markers[0]
        self.assertLess(float(np.abs(small).mean()), float(np.abs(large).mean()))
        self.assertGreater(float(np.abs(large).mean()), 0.0)


class AuditKeysTest(unittest.TestCase):
    """整条"mm → 像素 → 键号"的计数接线。"""

    @staticmethod
    def _hit_by_column(pt) -> int | None:
        """把像素 x 按 20mm 一列换算成键号：0/2/4。"""
        column = int(np.floor(float(pt[0]) / 20.0))
        return None if column < 0 or column > 2 else (0, 2, 4)[column]

    def test_perfect_mapping_reports_zero(self) -> None:
        points = [(10.0, 30.0), (30.0, 30.0), (50.0, 30.0)]
        result = audit_keys(self._hit_by_column, lambda p: np.asarray(p),
                            points, [0, 2, 4], black_ids=BLACK)
        self.assertEqual(result["wrong"], 0)
        self.assertEqual(result["rate"], 0.0)

    def test_shifted_mapping_is_all_wrong_and_names_the_neighbour(self) -> None:
        # 模拟"标定整体偏一列"：中心点全部落到右边那个键
        result = audit_keys(self._hit_by_column, lambda p: np.asarray(p) + 20.0,
                            [(10.0, 30.0)], [0], black_ids=BLACK)
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["per_key"][0]["got"], {"2": 1})

    def test_out_of_keys_counts_as_wrong(self) -> None:
        result = audit_keys(self._hit_by_column, lambda p: np.asarray(p),
                            [(80.0, 30.0)], [4], black_ids=BLACK)
        self.assertEqual(result["wrong"], 1)
        self.assertEqual(result["per_key"][4]["got"], {"None": 1})


class FreeBandTest(unittest.TestCase):
    """安全落点带：黑键压住白键的那一段必须被扣掉。"""

    def test_white_band_below_the_black_key_is_the_full_width(self) -> None:
        band = free_band_mm(_layout(), 2, 45.0, clearance_mm=0.5)
        self.assertIsNotNone(band)
        self.assertAlmostEqual(band[0], 20.5, places=3)
        self.assertAlmostEqual(band[1], 39.5, places=3)

    def test_white_band_shrinks_where_the_black_key_overlaps(self) -> None:
        band = free_band_mm(_layout(), 2, 15.0, clearance_mm=0.5)
        self.assertIsNotNone(band)
        self.assertAlmostEqual(band[0], 23.5, places=3)   # 黑键右沿 23 + 0.5
        self.assertAlmostEqual(band[1], 39.5, places=3)
        full = free_band_mm(_layout(), 2, 45.0, clearance_mm=0.5)
        self.assertLess(band[1] - band[0], full[1] - full[0])

    def test_black_band_is_its_own_width(self) -> None:
        band = free_band_mm(_layout(), 9, 15.0, clearance_mm=0.5)
        self.assertAlmostEqual(band[0], 17.5, places=3)
        self.assertAlmostEqual(band[1], 22.5, places=3)

    def test_boundary_between_two_white_keys_is_not_safe(self) -> None:
        # x=20 同时压在两个白键的边上：hit_test 谁都不给，标注"安全"就是把误判藏起来
        self.assertFalse(safe_point(_layout(), (20.0, 45.0), 0, 0.5))
        self.assertTrue(safe_point(_layout(), (25.0, 45.0), 2, 0.5))

    def test_clearance_is_honoured(self) -> None:
        band = free_band_mm(_layout(), 2, 45.0, clearance_mm=2.0)
        self.assertAlmostEqual(band[0], 22.0, places=3)
        self.assertAlmostEqual(band[1], 38.0, places=3)


class ReproducibilityTest(unittest.TestCase):
    """固定种子 → 固定结论（审计报告必须能被别人复算）。"""

    @staticmethod
    def _run(seed: int) -> dict:
        layout = _layout()
        probes = probes_from_layout(layout, BLACK)
        band = {p.key_id: free_band_mm(layout, p.key_id, p.center_mm[1], 0.5) for p in probes}
        markers = {0: _rect(0.0, -40.0, 10.0, -30.0), 1: _rect(60.0, -40.0, 70.0, -30.0)}
        rng = np.random.default_rng([seed, 21])
        mapped, truth = [], []
        for _ in range(40):
            drift = float(noisy_markers(markers, 1.0, rng)[0][0][0])   # 借噪声当"整体偏移"
            for probe in probes:
                lo, hi = band[probe.key_id]
                x = rng.uniform(lo, hi) + drift
                column = int(np.floor(x / 20.0))
                got = (0, 2, 4)[column] if 0 <= column <= 2 else None
                mapped.append(got)
                truth.append(probe.key_id)
        return tally(mapped, truth, black_ids=BLACK)

    def test_same_seed_gives_the_same_tally(self) -> None:
        first = self._run(20261213)
        second = self._run(20261213)
        self.assertEqual(first["samples"], second["samples"])
        self.assertEqual(first["wrong"], second["wrong"])
        self.assertEqual(first["per_key"], second["per_key"])

    def test_the_harness_actually_sees_some_errors(self) -> None:
        # 宁可失败也别让"全是 0"的假通过：用大偏移证明计数链路真的会响
        result = self._run(20261213)
        self.assertEqual(result["samples"], 40 * 4)
        self.assertGreater(result["wrong"], 0)


class StatefulPathTest(unittest.TestCase):
    """有状态口径（`KeyboardLayout.key_at_stable`）的计数与优先级。

    会话里真正生效的是这条（`session._map_key`），它比严格边界多了三道优先级：
    黑键优先命中、上一个键外扩 `hysteresis_mm` 的滞回、键床外沿保持。这里逐个钉住。
    """

    def setUp(self) -> None:
        self.strict = load_layout(FAKE_PAPER)          # KeyLayout：严格边界
        self.held = KeyboardLayout(FAKE_PAPER)          # KeyboardLayout：会话真路径

    def _map(self, points, truth, prev=None):
        return map_points(lambda pts: np.asarray(pts, dtype=np.float64),
                          self.strict, self.held, np.asarray(points, dtype=np.float64),
                          truth, prev_ids=prev, hysteresis_mm=3.0)

    def test_both_paths_agree_inside_every_key(self) -> None:
        points = [(10.0, 45.0), (30.0, 45.0), (50.0, 45.0), (20.0, 15.0)]
        truth = [0, 2, 4, 1]
        mapped = self._map(points, truth, prev=[1, 1, 1, 0])
        self.assertEqual(mapped["stateless"], truth)
        self.assertEqual(mapped["stateful"], truth)
        self.assertEqual(mapped["neighbour"], truth)   # 相邻键的滞回不该抢走真值键的中心

    def test_drift_into_a_black_key_is_not_saved(self) -> None:
        # 真值白键 2，落点漂进黑键 1 的区域：黑键严格命中优先，滞回救不回来
        mapped = self._map([(24.0, 15.0)], [2])
        self.assertEqual(mapped["stateless"], [1])
        self.assertEqual(mapped["stateful"], [1])
        self.assertEqual(compare_paths(mapped["stateless"], mapped["stateful"], [2]),
                         {"saved": 0, "broken": 0, "both_wrong": 1})

    def test_drift_out_of_a_black_key_is_saved_by_hysteresis(self) -> None:
        # 真值黑键 1，落点漂出黑键 1mm（到 x=26）：严格边界判成白键 2，持有则该留回 1
        mapped = self._map([(26.0, 15.0)], [1])
        self.assertEqual(mapped["stateless"], [2])
        self.assertEqual(mapped["stateful"], [1])
        self.assertEqual(compare_paths(mapped["stateless"], mapped["stateful"], [1]),
                         {"saved": 1, "broken": 0, "both_wrong": 0})

    def test_white_to_white_drift_is_saved_by_hysteresis(self) -> None:
        # 真值白键 0，落点跨到白键 2 里 1mm（x=21，y 在黑键下沿以下）：两条口径分道扬镳
        mapped = self._map([(21.0, 45.0)], [0])
        self.assertEqual(mapped["stateless"], [2])
        self.assertEqual(mapped["stateful"], [0])

    def test_neighbour_entry_can_stick_to_the_old_key(self) -> None:
        # 同一个落点（真值白键 2、离黑键 1 的右沿 0.5mm）：
        # 上一个键=真值 → 判对；上一个键=相邻的黑键 → 被 3mm 滞回黏回黑键
        mapped = self._map([(25.5, 15.0)], [2], prev=[1])
        self.assertEqual(mapped["stateless"], [2])
        self.assertEqual(mapped["stateful"], [2])
        self.assertEqual(mapped["neighbour"], [1])

    def test_neighbour_variant_is_optional(self) -> None:
        mapped = self._map([(25.5, 15.0)], [2])
        self.assertNotIn("neighbour", mapped)

    def test_compare_paths_rejects_length_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            compare_paths([0, 2], [0], [0, 2])

    def test_compare_paths_broken_branch(self) -> None:
        # 无状态判对、有状态判错：这就是"黏在旧键上"的代价，必须能被数出来
        self.assertEqual(compare_paths([2], [1], [2]),
                         {"saved": 0, "broken": 1, "both_wrong": 0})

    def test_neighbour_ids_picks_the_left_key(self) -> None:
        probes = [
            KeyProbe(0, (10.0, 30.0), 10.0, False),
            KeyProbe(1, (20.0, 15.0), 5.0, True),
            KeyProbe(2, (30.0, 30.0), 10.0, False),
        ]
        neighbours = neighbour_ids(probes)
        self.assertEqual(neighbours[0], 1)   # 最左的键没有左邻，取右边那个
        self.assertEqual(neighbours[1], 0)
        self.assertEqual(neighbours[2], 1)

    def test_weakest_dual_sorts_by_the_stateful_rate(self) -> None:
        strict = tally([1, 2, 4], [2, 2, 4], black_ids={1})     # 键 2 错 2 次，键 4 错 0 次
        held = tally([2, 2, 1], [2, 2, 4], black_ids={1})       # 键 4 错 1 次，键 2 错 0 次
        rows = weakest_dual(strict, held, 2)
        self.assertEqual(rows[0]["key_id"], 4)
        self.assertEqual(rows[0]["rate_stateful"], 1.0)
        self.assertEqual(rows[0]["rate_stateless"], 0.0)
        self.assertEqual(rows[1]["key_id"], 2)
        self.assertAlmostEqual(rows[1]["rate_stateless"], 0.5)


class KeyProbeTest(unittest.TestCase):
    def test_half_width_and_flags_survive_round_trip(self) -> None:
        probe = KeyProbe(9, (20.0, 15.0), 3.0, True)
        self.assertEqual(probe.key_id, 9)
        self.assertTrue(probe.black)
        self.assertAlmostEqual(probe.half_width_mm, 3.0)


if __name__ == "__main__":
    unittest.main()
