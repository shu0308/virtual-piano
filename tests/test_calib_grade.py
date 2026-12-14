"""标定质量分级：把"已标定"翻成四档可操作的提示（第 15 轮）。

为什么单独一个文件：这一层是**纯函数 + 两处渲染**，不碰标定算法、不碰判定链路。
`is_healthy` 只看残差 < 3mm（`aruco.reprojection_error` 的单位其实是毫米），而
`_output/r15_residual_grade.json` 里同侧两角 σ=0.5px 的残差 p95 只有 0.41mm、
边缘取点却错 19.3%——"残差小 ≠ 不会错键"。分级把"角标数量/分布"和"残差 p95"
叠起来看：几何决定上限，残差只在四角那一档里做微调。

按层钉住：①四档边界（纯函数）→ ②文案 → ③未知/缺数据回退 →
④不改既有语义（is_healthy / 半键盘 / meta 不被改写 / 不阻塞）→
⑤状态带与诊断页的渲染（含 684px 宽度预算）。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import numpy as np

from scripts.vision_demo import calibrate_paper_samples, load_layout
from src.app.camera_play import CameraPlay, CameraSnapshot
from src.app.diagnostics_page import DiagnosticsPage, build_layout
from src.app.game_window import (
    GRADE_COLORS, STAGE_HEIGHT, STAGE_WIDTH, STATUS_STRIP, GameView, grade_band_text,
)
from src.app.render import HOVER, SURFACE, TAP, PianoRenderer, text_width
from src.core.vision.half_keyboard import band_from_meta
from src.core.vision.partial import calibrate_partial
from src.core.vision.quality_grade import (
    BAND_TEXTS, GOOD, GOOD_P95_MM, LABELS, POOR, RISKY, UNKNOWN, USABLE,
    grade_calibration, grade_from_calibration, grade_from_meta, percentile,
    read_meta, residual_p95_mm,
)
from tools.night.keymap_audit import scene

ROOT = Path(__file__).resolve().parents[1]
# 状态带可用宽度：总宽 684，正文从 left+130 起、右侧留 12px（见 status_detail 的注释）。
STRIP_BUDGET = 684 - 130 - 12


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _paper() -> dict:
    return _config()["keyboard_paper"]


def _snapshot(**kwargs) -> CameraSnapshot:
    base = dict(message="已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8),
                calibrated=True, hover=12, depth_mm=18.4, depth_channel="world",
                fps=29.7, reproj_mm=0.36, world_use_rate=0.3, hand_age_s=0.2)
    base.update(kwargs)
    return CameraSnapshot(**base)


# ---------------------------------------------------------------------------
# ① 四档边界：先几何、后残差
# ---------------------------------------------------------------------------

class GradeBoundaryTest(unittest.TestCase):
    def test_four_corners_with_small_residual_is_good(self) -> None:
        for p95 in (0.0, 0.29, 0.79, GOOD_P95_MM):
            grade = grade_calibration(4, p95)
            self.assertEqual(grade.grade, GOOD, msg=f"p95={p95} 该是良好")
            self.assertEqual(grade.label, "良好")
            self.assertEqual(grade.n_markers, 4)

    def test_four_corners_with_large_residual_is_usable(self) -> None:
        """跨过 1.0mm 就降一档：实测那一档的边缘误判从 0.04% 跳到 1.0%（见 §33）。"""
        for p95 in (GOOD_P95_MM + 0.01, 1.71, 2.40, 4.74):
            self.assertEqual(grade_calibration(4, p95).grade, USABLE, msg=f"p95={p95}")

    def test_boundary_is_inclusive_on_the_good_side(self) -> None:
        self.assertEqual(grade_calibration(4, GOOD_P95_MM).grade, GOOD)
        self.assertEqual(grade_calibration(4, GOOD_P95_MM + 1e-9).grade, USABLE)

    def test_three_corners_is_risky_even_with_a_tiny_residual(self) -> None:
        """几何决定上限：三角标 σ=0.5px 时残差 p95 只有 0.72mm，边缘却错 8.1%。"""
        for p95 in (0.05, 0.72, 1.64, 9.0):
            grade = grade_calibration(3, p95)
            self.assertEqual(grade.grade, RISKY, msg=f"三颗角标 p95={p95} 不能判成良好")
            self.assertEqual(grade.n_markers, 3)

    def test_two_diagonal_corners_is_risky(self) -> None:
        grade = grade_calibration(2, 0.55, same_side=False)
        self.assertEqual(grade.grade, RISKY)

    def test_two_same_side_corners_is_poor(self) -> None:
        grade = grade_calibration(2, 0.41, same_side=True)
        self.assertEqual(grade.grade, POOR)
        self.assertEqual(grade.label, "仅半边")

    def test_residual_never_upgrades_a_geometric_handicap(self) -> None:
        """把残差从"极好"扫到"极差"，两角/三角的档位一次都不能变。"""
        for kwargs in ({"same_side": True}, {"same_side": False}):
            for p95 in (0.01, 0.5, 1.0, 5.0, 50.0):
                first = grade_calibration(2, p95, **kwargs)
                self.assertEqual(first.grade, grade_calibration(2, 0.3, **kwargs).grade)
        for p95 in (0.01, 1.0, 20.0):
            self.assertEqual(grade_calibration(3, p95).grade, RISKY)

    def test_less_than_two_corners_is_unknown(self) -> None:
        for count in (0, 1, None, -3):
            grade = grade_calibration(count, 0.1)
            self.assertEqual(grade.grade, UNKNOWN, msg=f"角标数 {count}")
            self.assertEqual(grade.label, "未知")


# ---------------------------------------------------------------------------
# ② 文案：每档一句"下一步做什么"
# ---------------------------------------------------------------------------

class AdviceTextTest(unittest.TestCase):
    def test_each_tier_names_its_own_next_step(self) -> None:
        cases = (
            (grade_calibration(4, 0.3), GOOD, "直接弹"),
            (grade_calibration(4, 2.4), USABLE, "重标"),
            (grade_calibration(3, 0.3), RISKY, "补一个角标"),
            (grade_calibration(2, 0.3, same_side=True), POOR, "只能弹靠角标那半边"),
            (grade_calibration(0), UNKNOWN, "标定琴键"),
        )
        for grade, tier, needle in cases:
            self.assertEqual(grade.grade, tier)
            self.assertIn(needle, grade.advice, msg=f"{tier} 的下一步没说清：{grade.advice}")

    def test_usable_advice_mentions_the_camera_move(self) -> None:
        """残差偏大时两句都要给：先重标，仍偏大就换机位（用户没法只靠重标救回机位太斜）。"""
        advice = grade_calibration(4, 2.4).advice
        self.assertIn("重标", advice)
        self.assertIn("换机位", advice)

    def test_every_tier_has_a_distinct_sentence(self) -> None:
        texts = [grade_calibration(4, 0.3).advice, grade_calibration(4, 3.0).advice,
                 grade_calibration(3, 0.3).advice, grade_calibration(2, 0.3, same_side=True).advice,
                 grade_calibration(0).advice]
        self.assertEqual(len(set(texts)), len(texts), msg="有两档共用了一句话")

    def test_band_texts_are_short_and_unknown_draws_nothing(self) -> None:
        self.assertEqual(BAND_TEXTS[GOOD], "标定良好")
        self.assertEqual(BAND_TEXTS[USABLE], "标定可用·建议重标")
        self.assertEqual(BAND_TEXTS[RISKY], "标定有风险·补角标")
        self.assertEqual(BAND_TEXTS[POOR], "仅半边·补角标")
        self.assertEqual(BAND_TEXTS[UNKNOWN], "", msg="未知档不该在状态带上占位")
        for tier, text in BAND_TEXTS.items():
            self.assertLessEqual(text_width(text, .48), 115, msg=f"{tier} 的短串过长")

    def test_diagnostics_line_carries_p95_and_corner_count(self) -> None:
        text = grade_calibration(4, 0.786).diagnostics_text
        self.assertEqual(text, "标定质量：良好（p95 0.79mm，4 个角标）")
        self.assertIn("p95 —", grade_calibration(3, None).diagnostics_text,
                      msg="读不到 p95 时该留白，不能编一个 0")
        self.assertEqual(set(LABELS.values()), {"良好", "可用", "有风险", "仅半边", "未知"})


# ---------------------------------------------------------------------------
# ③ 未知 / 缺数据回退
# ---------------------------------------------------------------------------

class MetaFallbackTest(unittest.TestCase):
    def test_no_meta_is_unknown(self) -> None:
        for meta in (None, {}, {"paper": {}}):
            self.assertEqual(grade_from_meta(meta).grade, UNKNOWN, msg=f"meta={meta}")
        self.assertEqual(grade_from_calibration(None).grade, UNKNOWN)

    def test_four_corners_without_residual_list_is_usable_not_good(self) -> None:
        """老标定文件只有 RMSE、没有逐点残差：不能凭空说"良好"。"""
        meta = {"marker_ids": [0, 1, 2, 3], "n_points": 16}
        grade = grade_from_meta(meta)
        self.assertEqual(grade.grade, USABLE)
        self.assertIsNone(grade.p95_mm)
        self.assertIn("旧标定", grade.advice)
        self.assertIn("p95 —", grade.detail_text)

    def test_partial_true_bool_is_not_treated_as_a_dict(self) -> None:
        """`partial.calibrate_partial` 写的 `meta["partial"]` 是 True，不是 dict。"""
        meta = {"marker_ids": [0, 1], "partial": True,
                "residual_px": [0.01, 0.02, 0.0, 0.0, 0.01, 0.0, 0.0, 0.01]}
        count, same_side, p95 = read_meta(meta)
        self.assertEqual(count, 2)
        self.assertFalse(same_side)
        self.assertIsNotNone(p95)
        self.assertEqual(grade_from_meta(meta).grade, RISKY)

    def test_trusted_band_is_what_makes_two_corners_poor(self) -> None:
        meta = {"marker_ids": [0, 1], "residual_px": [0.4] * 8,
                "partial": {"used_ids": [0, 1], "missing_ids": [2, 3],
                            "quality": "risky", "trusted_band_mm": [73.5, 148.5]}}
        self.assertEqual(grade_from_meta(meta).grade, POOR)
        # 同两份角标、同残差，但没有可信带（数据缺）→ 只能算有风险
        broken = dict(meta, partial={"used_ids": [0, 1], "trusted_band_mm": None})
        self.assertEqual(grade_from_meta(broken).grade, RISKY)

    def test_residual_p95_skips_non_finite_and_matches_numpy(self) -> None:
        values = [0.1, float("nan"), 0.4, float("inf"), 0.9, 0.2, 0.5]
        expected = float(np.percentile([0.1, 0.4, 0.9, 0.2, 0.5], 95))
        self.assertAlmostEqual(percentile(values, 95.0), expected, places=9)
        self.assertAlmostEqual(residual_p95_mm(values), expected, places=9)
        self.assertIsNone(residual_p95_mm([]))
        self.assertIsNone(residual_p95_mm([float("nan")]))
        self.assertEqual(percentile([], 95.0), None)

    def test_nan_p95_does_not_make_a_calibration_look_good(self) -> None:
        self.assertEqual(grade_calibration(4, float("nan")).grade, USABLE)
        self.assertEqual(grade_calibration(4, float("inf")).grade, USABLE)


# ---------------------------------------------------------------------------
# ④ 不改既有语义：is_healthy / 半键盘 / meta
# ---------------------------------------------------------------------------

class ExistingSemanticsTest(unittest.TestCase):
    def test_full_calibration_grading_is_read_only(self) -> None:
        """四角标定：分级不改 reproj、不改 meta、不改 is_healthy。"""
        paper = _paper()
        camera, markers = scene(45.0, paper)
        calibration = calibrate_paper_samples([markers, markers], paper,
                                             load_layout(paper), (camera.width, camera.height))
        before_meta = json.dumps(calibration.meta, sort_keys=True, ensure_ascii=False)
        before_healthy = calibration.is_healthy
        before_err = float(calibration.reproj_err_mm)
        grade = grade_from_calibration(calibration)
        self.assertEqual(grade.grade, GOOD, msg=f"p95={grade.p95_mm}")
        self.assertEqual(grade.n_markers, 4)
        self.assertEqual(calibration.is_healthy, before_healthy)
        self.assertEqual(float(calibration.reproj_err_mm), before_err)
        self.assertEqual(json.dumps(calibration.meta, sort_keys=True, ensure_ascii=False),
                         before_meta, msg="分级写回了 meta")

    def test_noisy_four_corners_passes_the_old_check_but_is_only_usable(self) -> None:
        """`is_healthy`（RMSE<3mm）放行的标定，分级仍可能只是"可用"——这是本轮的论点。"""
        paper = _paper()
        camera, markers = scene(45.0, paper)
        rng = np.random.default_rng(20261215)
        noisy = {int(i): np.asarray(pts, float) + rng.normal(0.0, 1.5, (4, 2))
                 for i, pts in markers.items()}
        calibration = calibrate_paper_samples([noisy], paper, load_layout(paper),
                                             (camera.width, camera.height))
        self.assertTrue(calibration.is_healthy, msg="σ=1.5px 在 45° 下应仍过 3mm 门槛")
        self.assertEqual(grade_from_calibration(calibration).grade, USABLE)

    def test_same_side_calibration_keeps_its_band_and_becomes_poor(self) -> None:
        """走 App 真正那条部分标定分支：可信带照旧，分级只是把它说出来。"""
        paper = _paper()
        camera, markers = scene(45.0, paper)
        samples = [{k: markers[k] for k in (0, 1)}]
        play = object.__new__(CameraPlay)     # 只借方法，不建 CameraPlay（不开线程）
        calibration, message = CameraPlay._partial_calibration(
            play, samples, paper, load_layout(paper), (camera.width, camera.height), "")
        self.assertIsNotNone(calibration, msg=message)
        band = band_from_meta(calibration.meta)
        self.assertIsNotNone(band, msg="半键盘的可信带不能因为分级而消失")
        grade = grade_from_calibration(calibration)
        self.assertEqual(grade.grade, POOR)
        self.assertEqual(grade.n_markers, 2)
        self.assertEqual(band_from_meta(calibration.meta), band, msg="分级改动了 meta")

    def test_grading_does_not_block_a_playable_calibration(self) -> None:
        """"仅半边"也要能弹：`is_healthy` 与 `calibrated` 都不由分级决定。"""
        paper = _paper()
        camera, markers = scene(45.0, paper)
        partial = calibrate_partial({k: markers[k] for k in (0, 1)}, paper,
                                    load_layout(paper))
        self.assertTrue(partial.calibration.is_healthy)
        self.assertTrue(partial.is_trustworthy)
        self.assertEqual(grade_from_calibration(partial.calibration).grade, RISKY)


# ---------------------------------------------------------------------------
# ⑤ 渲染：状态带一行 + 诊断页一行
# ---------------------------------------------------------------------------

def _ink_columns(box: np.ndarray) -> tuple[int, int] | None:
    diff = np.abs(box.astype(np.int16) - np.asarray(SURFACE, dtype=np.int16))
    columns = np.nonzero((diff.max(axis=2) > 16).any(axis=0))[0]
    if columns.size == 0:
        return None
    return int(columns.min()), int(columns.max())


class _StubCamera:
    def __init__(self, snapshot) -> None:
        self.snapshot = snapshot

    stop_event = SimpleNamespace(is_set=lambda: False)
    commands = SimpleQueue()
    taps = SimpleQueue()
    thread = SimpleNamespace(is_alive=lambda: True)


class StatusStripGradeTest(unittest.TestCase):
    def _view(self) -> GameView:
        view = GameView(PianoRenderer(_config()), None, "free")
        view.page = "free"
        return view

    def test_grade_replaces_the_residual_number(self) -> None:
        detail = self._view().status_detail(
            _snapshot(calib_grade=GOOD, calib_p95_mm=0.29, calib_markers=4))
        texts = [text for text, _ in detail]
        self.assertIn("标定良好", texts)
        self.assertFalse(any("标定残差" in text for text in texts),
                         msg="同一件事不该在状态带上出现两遍")
        self.assertEqual(dict(detail)["标定良好"], GRADE_COLORS[GOOD])
        self.assertEqual(GRADE_COLORS[GOOD], TAP)

    def test_all_tiers_reach_the_strip_with_their_own_text(self) -> None:
        view = self._view()
        seen = {}
        for tier, p95, markers in ((GOOD, 0.3, 4), (USABLE, 2.4, 4),
                                   (RISKY, 0.7, 3), (POOR, 0.4, 2)):
            texts = [text for text, _ in view.status_detail(
                _snapshot(calib_grade=tier, calib_p95_mm=p95, calib_markers=markers))]
            self.assertIn(BAND_TEXTS[tier], texts, msg=f"{tier} 没画出来")
            seen[tier] = BAND_TEXTS[tier]
        self.assertEqual(len(set(seen.values())), 4)

    def test_old_snapshot_without_a_grade_keeps_the_old_reading(self) -> None:
        """接线前的快照（没有分级字段）渲染逐字不变：仍是“标定残差 0.36mm”。"""
        detail = self._view().status_detail(_snapshot())
        self.assertIn("标定残差 0.36mm", [text for text, _ in detail])
        self.assertEqual(grade_band_text(_snapshot()), "")
        self.assertEqual(grade_band_text(None), "")

    def test_poor_does_not_repeat_the_half_keyboard_label(self) -> None:
        view = self._view()
        poor = [text for text, _ in view.status_detail(
            _snapshot(calib_grade=POOR, calib_markers=2, restricted_band=(73.5, 148.5)))]
        self.assertIn(BAND_TEXTS[POOR], poor)
        self.assertNotIn("半键盘", poor, msg="“仅半边”已经说过了")
        risky = [text for text, _ in view.status_detail(
            _snapshot(calib_grade=RISKY, calib_markers=3, restricted_band=(73.5, 148.5)))]
        self.assertIn("半键盘", risky, msg="三角/对角档没有别的词说明受限")

    def test_status_strip_stays_inside_684px_with_every_tier(self) -> None:
        """最满的一屏：落键 + 下压 + 帧率 + 分级 + 3D + 半键盘 + 否决。"""
        view = self._view()
        for tier, p95, markers, band in ((GOOD, 0.3, 4, None), (USABLE, 4.7, 4, None),
                                         (RISKY, 0.7, 3, (73.5, 148.5)),
                                         (POOR, 0.4, 2, (73.5, 148.5))):
            snapshot = _snapshot(calib_grade=tier, calib_p95_mm=p95,
                                 calib_markers=markers, restricted_band=band, vetoed=9)
            items = view.status_detail(snapshot)
            width = sum(text_width(text, .48) for text, _ in items)
            width += text_width("   ", .48) * (len(items) - 1)
            self.assertLessEqual(width, STRIP_BUDGET, msg=f"{tier} 的文字超出状态带：{width:.0f}px")
            # 再落到像素上验一次：黑底上画完，墨迹不能越过右边界（裁掉 2px 边框，
            # 与 test_coach_hint 的同一段量法）
            stage = np.zeros((STAGE_HEIGHT, STAGE_WIDTH, 3), dtype=np.uint8)
            view.camera = _StubCamera(snapshot)
            left, top, right, bottom = view.keybed_rect()
            view.draw_status_strip(stage)
            strip = stage[bottom + 8 + 2:bottom + 8 + STATUS_STRIP - 8 - 1,
                          left + 2:right - 2]
            ink = _ink_columns(strip)
            self.assertIsNotNone(ink)
            self.assertLess(ink[1], right - left - 4, msg=f"{tier} 画出了状态带右边界：{ink}")


class DiagnosticsGradeRowTest(unittest.TestCase):
    def _lines(self, **kwargs):
        page = DiagnosticsPage(ROOT, config=_config())
        return page.layout(camera_text="1280×720（实时画面）", width=STAGE_WIDTH,
                           height=STAGE_HEIGHT, **kwargs)

    def test_row_appears_with_the_grade_and_its_numbers(self) -> None:
        value = "良好（p95 0.29mm，4 个角标）"
        lines = self._lines(quality_text=value)
        texts = [line.text for line in lines]
        self.assertIn("标定质量（角标数 + 残差 p95）", texts)
        self.assertIn(value, texts)
        for line in lines:
            self.assertLessEqual(line.right(), STAGE_WIDTH - 72 + 1e-6,
                                 msg=f"诊断页越界：{line.text}")
            self.assertLessEqual(line.baseline, STAGE_HEIGHT - 40)

    def test_row_is_absent_without_a_calibration(self) -> None:
        texts = [line.text for line in self._lines()]
        self.assertFalse(any("标定质量" in text for text in texts),
                         msg="没标定时不该白占一行")

    def test_row_colours_follow_the_tier(self) -> None:
        good = [line for line in self._lines(quality_text="良好（p95 0.29mm，4 个角标）")
                if line.text.startswith("良好")]
        usable = [line for line in self._lines(quality_text="可用（p95 2.40mm，4 个角标）")
                  if line.text.startswith("可用")]
        self.assertEqual(good[0].color, TAP)
        self.assertEqual(usable[0].color, HOVER)

    def test_page_says_the_same_thing_the_snapshot_says(self) -> None:
        """`GameView.quality_text()` 从快照拼出这一行，与分级的文案同源。"""
        view = GameView(PianoRenderer(_config()), None, "free")
        view.camera = _StubCamera(_snapshot(calib_grade=USABLE, calib_p95_mm=2.404,
                                            calib_markers=4))
        self.assertEqual(view.quality_text(), "可用（p95 2.40mm，4 个角标）")
        view.camera = _StubCamera(_snapshot())
        self.assertEqual(view.quality_text(), "", msg="没有分级时不画这一行")


if __name__ == "__main__":
    unittest.main()
