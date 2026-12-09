"""逐指自适应零点（`src/core/vision/depth_baseline.py`）的行为钉子。

为什么要有这组测试
------------------
真机反馈“手指没碰到就响；有时真碰到了却不响”。这轮怀疑是一层**静默的零点偏差**：
`tap_detector` 的 6mm/2.5mm 阈值是相对静止姿态的，而 `depth.py` 给的是绝对深度；
检测器自己的 `rest_y` 只在 `depth < 3mm` 时跟随，读数落在 3~6mm 时基线冻结，
于是偏高的悬停读数会把状态机卡死（`prev_depth >= 6` 之后所有下压都被否决）。

`DepthBaseline` 就是补这一层，它必须同时做到四件事，缺一件就不如不做：

1. **能学**：悬停常驻 +7mm 时把零点抬到 7，让真敲击重新落回 0~12mm；
2. **不吞按压**：长按/连击期间不许学习，否则零点被自己推上去，之后真按压全被吞；
3. **不跟着抖**：悬停抖动不许让零点乱跳（死区 + 限速 + 一阶跟随）；
4. **关掉等于没有**：`vision.world_depth_baseline=false` 时 `PalmDepthEstimator`
   的输出必须与改动前**逐位相同**（`==`，不是 `isclose`）。

另外一个反复踩过的点：只看电平判“按压中”，慢漂会被当成按压而**永远学不上去**
（第 23 轮第一版就死在这里：7mm 慢漂里零点停在 4mm 门口）。所以“按压”必须
**又快又深**，S1b 这一组就是给这条闸钉的钉子。
"""

from __future__ import annotations

import json
import math
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import TIP_INDEX, Hand, HandFrame, Landmark
from src.core.tap_detector import TapDetector
from src.core.vision.depth import PalmDepthEstimator
from src.core.vision.depth_baseline import (
    ALPHA, DEADBAND_MM, DepthBaseline, HOLD_ENTER_MM, HOLD_EXIT_MM, MAX_HOLD_S,
    MAX_STEP_MM, MIN_SAMPLES, PRESS_SPEED_MM_S, QUANTILE, WINDOW_S, from_config,
    quantile, slew,
)

ROOT = Path(__file__).resolve().parents[1]
DT = 1.0 / 30.0
KEY = ("h0", "index")


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _tap_series(hover: float, *, lead: int = 30, count: int = 10, amp: float = 12.0,
                down: int = 4, hold: int = 3, up: int = 4, gap: int = 14,
                start: float = 0.05) -> list[tuple[float, float]]:
    """生成 (ts, depth)：悬停 → `count` 次“下压-保持-回弹”。"""
    values = [hover] * lead
    for _ in range(count):
        values += [hover + amp * (i + 1) / down for i in range(down)]
        values += [hover + amp] * hold
        values += [hover + amp * (1 - (i + 1) / up) for i in range(up)]
        values += [hover] * gap
    return [(start + index * DT, value) for index, value in enumerate(values)]


# ---------------------------------------------------------------------------
# 纯函数：分位数与限速
# ---------------------------------------------------------------------------


class TestQuantile(unittest.TestCase):
    def test_matches_numpy_linear_quantile(self):
        data = [3.0, 1.0, 4.0, 1.5, 9.0]
        for q in (0.0, 0.2, 0.5, 0.8, 1.0):
            self.assertAlmostEqual(quantile(data, q), float(np.quantile(data, q)), places=9,
                                   msg=f"q={q} 必须与 numpy 默认（线性）口径一致")

    def test_ignores_nan_and_inf(self):
        self.assertAlmostEqual(quantile([1.0, math.nan, 3.0, math.inf, -math.inf], 0.0), 1.0)
        self.assertAlmostEqual(quantile([1.0, math.nan, 3.0, math.inf], 1.0), 3.0)

    def test_empty_returns_none(self):
        self.assertIsNone(quantile([], 0.2), msg="空输入要能判空，不能抛异常或返回 0")
        self.assertIsNone(quantile([math.nan], 0.2))

    def test_single_value(self):
        self.assertEqual(quantile([7.5], 0.2), 7.5)


class TestSlew(unittest.TestCase):
    def test_deadband_blocks_small_moves(self):
        # 差 0.5mm < 死区 0.6mm：一步都不许动（悬停抖动就靠这条压住）。
        self.assertEqual(slew(7.0, 7.5, alpha=ALPHA, max_step=MAX_STEP_MM,
                              deadband=DEADBAND_MM), 7.0)

    def test_step_is_capped(self):
        # 候选值一次跳 12mm：一阶跟随本来要走 1.2mm，被 max_step 截到 0.5mm。
        moved = slew(0.0, 12.0, alpha=ALPHA, max_step=MAX_STEP_MM, deadband=DEADBAND_MM)
        self.assertAlmostEqual(moved, MAX_STEP_MM, places=9)

    def test_alpha_scales_step_when_below_cap(self):
        moved = slew(0.0, 4.0, alpha=ALPHA, max_step=MAX_STEP_MM, deadband=DEADBAND_MM)
        self.assertAlmostEqual(moved, 4.0 * ALPHA, places=9,
                              msg="没撞到限速时应按 alpha 走，否则跟随会太钝")

    def test_moves_in_both_directions(self):
        self.assertLess(slew(7.0, 0.0, alpha=ALPHA, max_step=MAX_STEP_MM,
                             deadband=DEADBAND_MM), 7.0)
        self.assertGreater(slew(0.0, 7.0, alpha=ALPHA, max_step=MAX_STEP_MM,
                                deadband=DEADBAND_MM), 0.0)


# ---------------------------------------------------------------------------
# 状态机：建零点、学偏移、不吞按压
# ---------------------------------------------------------------------------


class TestLearning(unittest.TestCase):
    def test_bootstrap_uses_first_samples(self):
        layer = DepthBaseline()
        for ts, depth in _tap_series(7.0, count=0)[:MIN_SAMPLES]:
            layer.apply(KEY, "index", depth, ts)
        self.assertAlmostEqual(float(layer.zero(KEY, "index")), 7.0, places=6,
                               msg="前 8 帧取最小值当零点，一进来就悬停在 7mm 也能立刻归零")
        self.assertIsNone(layer.zero(("h1",), "index"),
                          msg="不同手/手指的零点必须各自独立")

    def test_bootstrap_frames_pass_the_raw_depth_through(self):
        # 建立零点前的 MIN_SAMPLES 帧（0.27s @30fps）先原样透传：这一层不能凭空“发明”
        # 一个零点，检测器自己的 warmup 会吸收这段常驻偏差（S1 场景实测 10/10）。
        layer = DepthBaseline()
        first = _tap_series(7.0, count=0)[:MIN_SAMPLES]
        out = [layer.apply(KEY, "index", depth, ts) for ts, depth in first]
        self.assertEqual(out[:-1], [7.0] * (len(first) - 1),
                         msg="零点建立之前必须透传原始深度，而不是假装它是 0")
        self.assertLess(out[-1], 0.05, msg="第 MIN_SAMPLES 帧起开始扣零点")

    def test_static_offset_is_absorbed(self):
        layer = DepthBaseline()
        series = _tap_series(7.0, count=0, lead=40)
        out = [layer.apply(KEY, "index", depth, ts) for ts, depth in series]
        # 跳过建立零点的那几帧，之后必须稳定读在 0 附近。
        self.assertLess(max(out[MIN_SAMPLES:]), 0.05,
                        msg="常驻 +7mm 的悬停必须被扣成 ~0")

    def test_slow_drift_is_learned(self):
        # 0 → 7mm 用 45 帧（4.7mm/s）：慢漂不许被当成按压，零点必须跟上去。
        layer = DepthBaseline()
        ts, depth, values = 0.05, 0.0, []
        for _ in range(45):
            depth = min(7.0, depth + 7.0 / 45.0)
            values.append(layer.apply(KEY, "index", depth, ts))
            ts += DT
        for _ in range(120):                      # 静置 4 秒让窗口收敛
            values.append(layer.apply(KEY, "index", depth, ts))
            ts += DT
        self.assertFalse(layer.pressing(KEY, "index"), msg="4.7mm/s 的慢漂不许判成按压")
        self.assertAlmostEqual(float(layer.zero(KEY, "index")), 7.0, delta=0.6,
                               msg="慢漂必须被零点吸收，否则真敲击全部落空")
        # 死区 0.6mm 内零点不再挪动，所以收敛后悬停读数会留下 ≤0.6mm 的残差。
        self.assertLess(values[-1], 0.7, msg="收敛后悬停读数必须回到 0 附近（≤ 死区）")

    def test_fast_press_freezes_learning(self):
        layer = DepthBaseline()
        ts = 0.05
        for _ in range(20):                       # 先悬停在 0
            layer.apply(KEY, "index", 0.0, ts)
            ts += DT
        before = layer.zero(KEY, "index")
        for value in (4.0, 8.0, 12.0, 12.0, 12.0, 12.0):
            layer.apply(KEY, "index", value, ts)
            ts += DT
        self.assertTrue(layer.pressing(KEY, "index"), msg="快且深 = 按压，必须冻结")
        self.assertEqual(layer.zero(KEY, "index"), before,
                         msg="按压期间零点一步都不许动（否则真按压会被自己吞掉）")

    def test_release_ends_press_state(self):
        layer = DepthBaseline()
        ts = 0.05
        for value in (0.0, 0.0, 0.0, 0.0, 0.0):
            layer.apply(KEY, "index", value, ts)
            ts += DT
        for value in (6.0, 12.0):
            layer.apply(KEY, "index", value, ts)
            ts += DT
        self.assertTrue(layer.pressing(KEY, "index"))
        # 回落过 hold_exit（2.0mm）才算松开。
        layer.apply(KEY, "index", HOLD_EXIT_MM - 0.1, ts)
        self.assertFalse(layer.pressing(KEY, "index"),
                         f"回落到 {HOLD_EXIT_MM}mm 以下必须退出按压，滞回下沿不能被抬到 enter")

    def test_long_hold_rebuilds_zero_after_timeout(self):
        # 一次 2 秒长按（S4）：不许重建，事件数不该变。
        layer = DepthBaseline()
        ts, frames = 0.05, int(2.0 / DT)
        for _ in range(20):
            layer.apply(KEY, "index", 0.0, ts)
            ts += DT
        zero_before = layer.zero(KEY, "index")
        for _ in range(frames):
            layer.apply(KEY, "index", 12.0, ts)
            ts += DT
        self.assertTrue(layer.pressing(KEY, "index"))
        self.assertEqual(layer.zero(KEY, "index"), zero_before,
                         msg="2 秒长按 < max_hold_s(3s)，不该触发重建")
        # 再撑过超时：认定这是“换姿态”，丢窗口重建零点。
        for _ in range(int((MAX_HOLD_S + 0.5) / DT)):
            layer.apply(KEY, "index", 12.0, ts)
            ts += DT
        self.assertFalse(layer.pressing(KEY, "index"), "超过 max_hold_s 必须退出按压")
        self.assertAlmostEqual(float(layer.zero(KEY, "index")), 12.0, delta=0.05,
                               msg="超时后按当前电平重建零点，否则这根手指永久哑掉")


class TestGuards(unittest.TestCase):
    def test_hover_jitter_does_not_move_zero(self):
        rng = np.random.default_rng(20261208)
        layer = DepthBaseline()
        ts, values = 0.05, []
        for _ in range(15):
            layer.apply(KEY, "index", 7.0, ts)
            ts += DT
        settled = layer.zero(KEY, "index")
        for _ in range(150):
            values.append(layer.apply(KEY, "index", 7.0 + rng.uniform(-1.0, 1.0), ts))
            ts += DT
        self.assertLess(abs(layer.zero(KEY, "index") - settled), 0.3,
                        msg="±1mm 的悬停抖动不许让零点跳（死区 + 限速）")

    def test_nan_input_is_passed_as_zero(self):
        layer = DepthBaseline()
        self.assertEqual(layer.apply(KEY, "index", math.nan, 0.05), 0.0)
        self.assertIsNone(layer.zero(KEY, "index"), msg="NaN 不许污染零点状态")
        self.assertEqual(layer.apply(KEY, "index", math.inf, 0.09), 0.0)

    def test_output_is_clamped_at_zero(self):
        layer = DepthBaseline()
        ts = 0.05
        for _ in range(20):
            layer.apply(KEY, "index", 7.0, ts)
            ts += DT
        self.assertEqual(layer.apply(KEY, "index", -30.0, ts), 0.0,
                         msg="低于零点的读数夹到 0，不许出现负深度")

    def test_reset_drops_everything(self):
        layer = DepthBaseline()
        for ts, depth in _tap_series(7.0, count=0, lead=30):
            layer.apply(KEY, "index", depth, ts)
        self.assertIsNotNone(layer.zero(KEY, "index"))
        layer.reset()
        self.assertIsNone(layer.zero(KEY, "index"))
        self.assertEqual(layer.zeros(), {})

    def test_reset_flag_starts_over(self):
        layer = DepthBaseline()
        for ts, depth in _tap_series(7.0, count=0, lead=40):
            layer.apply(KEY, "index", depth, ts)
        # 检测器断流/换口径：接下来的值是另一个姿态（3mm），必须重新建立零点。
        # 重建的第一帧走“透传”分支（零点还没建立），所以这里读到的仍是原始 3mm。
        self.assertEqual(layer.apply(KEY, "index", 3.0, 2.0, reset=True), 3.0)
        self.assertIsNone(layer.zero(KEY, "index"), "reset=True 后零点要回到‘未建立’")

    def test_disabled_is_transparent(self):
        layer = DepthBaseline(enabled=False)
        values = [layer.apply(KEY, "index", v, 0.05 + i * DT)
                  for i, v in enumerate((7.0, 19.0, 7.0, -3.0))]
        self.assertEqual(values, [7.0, 19.0, 7.0, -3.0],
                         msg="enabled=False 时必须原样返回（含负值，不做夹紧）")
        self.assertTrue(math.isnan(layer.apply(KEY, "index", math.nan, 9.0)),
                        "关掉时连 NaN 也原样透传：这一层的语义是‘不存在’")
        self.assertEqual(layer.zeros(), {})

    def test_hold_exit_must_not_exceed_enter(self):
        with self.assertRaises(ValueError):
            DepthBaseline(hold_enter_mm=2.0, hold_exit_mm=4.0)


# ---------------------------------------------------------------------------
# 与 depth.py 的接入：关掉时逐位相同、打开时真的扣零点
# ---------------------------------------------------------------------------


def _synthetic_hand(depth_mm: float = 0.0, offset_px: float = 0.0) -> np.ndarray:
    """造一只掌面法向 = +z 的解析手（米制），指尖 z 就是深度。"""
    out = np.zeros((21, 3), dtype=np.float64)
    out[0] = (0.0, -70.0, 0.0)
    for mcp_index, tip_index, x, y, length in (
            (2, 4, 40.0, -45.0, 32.0), (5, 8, 25.0, -10.0, 34.0),
            (9, 12, 0.0, -8.0, 36.0), (13, 16, -20.0, -10.0, 33.0),
            (17, 20, -38.0, -14.0, 26.0)):
        out[mcp_index] = (x, y, 0.0)
        out[tip_index] = (x, y - length, depth_mm)
        for step, fraction in enumerate((0.35, 0.7), start=1):
            out[mcp_index + step] = out[mcp_index] + \
                (out[tip_index] - out[mcp_index]) * fraction
    return out / 1000.0


class TestEstimatorWiring(unittest.TestCase):
    def _depths(self, estimator: PalmDepthEstimator, frames: int = 1) -> list[dict]:
        out = []
        for index in range(frames):
            out.append(estimator.depths(_synthetic_hand(7.0), "Right", 0.05 + index * DT,
                                        slot="h0"))
        return out

    def test_off_is_bit_identical_to_no_layer(self):
        plain = PalmDepthEstimator()
        explicit_off = PalmDepthEstimator(baseline=DepthBaseline(enabled=False))
        first = self._depths(plain, 30)
        second = self._depths(explicit_off, 30)
        self.assertEqual(len(first), len(second))
        for index, (a, b) in enumerate(zip(first, second)):
            self.assertEqual(a, b, msg=f"第 {index} 帧：关掉零点时必须逐位相同（==）")

    def test_from_config_default_is_off(self):
        self.assertIsNone(from_config({}), "缺省即关闭")
        self.assertIsNone(from_config(_config()["vision"]),
                          "config/dev.json 的默认值必须是 false")
        layer = from_config({"world_depth_baseline": True})
        self.assertIsInstance(layer, DepthBaseline)
        self.assertAlmostEqual(layer.window_s, WINDOW_S)
        self.assertAlmostEqual(layer.quantile, QUANTILE)

    def test_config_overrides_are_read(self):
        layer = from_config({"world_depth_baseline": True,
                             "world_depth_baseline_window_s": 1.5,
                             "world_depth_baseline_quantile": 0.3,
                             "world_depth_baseline_press_speed": 45.0})
        self.assertAlmostEqual(layer.window_s, 1.5)
        self.assertAlmostEqual(layer.quantile, 0.3)
        self.assertAlmostEqual(layer.press_speed_mm_s, 45.0)

    def test_on_subtracts_the_zero(self):
        estimator = PalmDepthEstimator(baseline=DepthBaseline())
        frames = self._depths(estimator, 40)
        last = frames[-1]
        self.assertIn("index", last)
        self.assertLess(abs(last["index"]), 0.05,
                        msg="开了零点之后，+7mm 的常驻悬停应读成 ~0")
        self.assertAlmostEqual(estimator.baseline.zero(("h0", "index"), "index"), 7.0,
                               delta=0.05)

    def test_reset_clears_the_layer(self):
        estimator = PalmDepthEstimator(baseline=DepthBaseline())
        self._depths(estimator, 30)
        self.assertIsNotNone(estimator.baseline.zero(("h0", "index"), "index"))
        estimator.reset()
        self.assertIsNone(estimator.baseline.zero(("h0", "index"), "index"),
                          "estimator.reset() 必须连零点一起清（换会话/重标定）")

    def test_thresholds_are_untouched(self):
        """红线：这层不许改判定阈值，只许改“喂进去的深度”。"""
        config = _config()
        self.assertEqual(config["detector"]["press_depth_enter"], 6.0)
        self.assertEqual(config["detector"]["press_depth_exit"], 2.5)
        self.assertEqual(config["detector"]["min_down_velocity"], 60.0)
        self.assertEqual(PRESS_SPEED_MM_S, 30.0,
                         msg="零点层判按压的速度门槛应保持检测器门槛的一半")
        self.assertLess(HOLD_ENTER_MM, 6.0,
                        msg="本地按压闸必须低于检测器入阈，才能赶在它触发前冻结")


# ---------------------------------------------------------------------------
# 与状态机联动：同一串合成深度序列，只差一个零点层
# ---------------------------------------------------------------------------


def _detector_frame(ts: float, depth: float, key: int | None = 12) -> HandFrame:
    """一帧“只有食指在动”的检测器输入：深度走 `press_mm`（world 口径）。"""
    marks = [Landmark(0.5, 0.5, key_id=None) for _ in range(21)]
    tip = marks[TIP_INDEX["index"]]
    tip.x, tip.y, tip.key_id = 0.5, 0.5, key
    tip.press_mm = float(depth)
    return HandFrame(timestamp=float(ts), hands=[Hand(marks, "right", slot="h0")])


def _detector_run(depths, *, baseline: DepthBaseline | None) -> list:
    """把深度序列喂给真检测器（可选先过一次零点层），返回事件列表。"""
    detector = TapDetector(config=replace(DETECTOR_CONFIG, active_fingers=("index",)))
    events, ts = [], 0.05
    for depth in depths:
        value = depth if baseline is None else baseline.apply(
            ("h0", "index"), "index", depth, ts)
        events.extend(detector.process(_detector_frame(ts, value)))
        ts += DT
    return events


CURL_HOVER_MM = 7.0            # 悬停常驻深度（手指一直弯着）
SLOW_CURL_FRAMES = 45          # 缓慢蜷起用多少帧（7mm / 1.5s ≈ 4.7mm/s）


def _slow_curl_taps(settle: int = 120) -> list[float]:
    """悬停 0 → 慢漂到 7mm → 静置 → 10 次 +12mm 敲击（S1b 场景的最小版）。"""
    depths = [0.0] * 6
    depths += [CURL_HOVER_MM * (i + 1) / SLOW_CURL_FRAMES for i in range(SLOW_CURL_FRAMES)]
    depths += [CURL_HOVER_MM] * settle
    for _ in range(10):
        depths += [CURL_HOVER_MM + 12.0 * (i + 1) / 4 for i in range(4)]
        depths += [CURL_HOVER_MM + 12.0] * 3
        depths += [CURL_HOVER_MM + 12.0 * (1 - (i + 1) / 4) for i in range(4)]
        depths += [CURL_HOVER_MM] * 14
    return depths


class TestTapDetectorScenes(unittest.TestCase):
    """S1b / S4：把“零点偏差会不会把真敲击全部吞掉”钉在状态机上。"""

    def test_s1b_slow_curl_is_silent_without_baseline(self):
        # 关：慢漂把读数推到 6mm 以上（rest_y 在 3~6mm 之间冻结），之后每一拍都因为
        # `prev_depth >= press_depth_enter` 被否决 —— 用户感知“碰到了却不响”。
        events = _detector_run(_slow_curl_taps(), baseline=None)
        self.assertEqual(len(events), 0,
                         msg=f"关着零点时慢漂会把 10 拍全部吞掉（实际 {len(events)} 次）")

    def test_s1b_slow_curl_recovers_with_baseline(self):
        layer = DepthBaseline()
        events = _detector_run(_slow_curl_taps(), baseline=layer)
        self.assertEqual(len(events), 10,
                         msg=f"开着零点时慢漂被扣掉，10 拍都该响（实际 {len(events)} 次）")
        self.assertAlmostEqual(float(layer.zero(("h0", "index"), "index")), CURL_HOVER_MM,
                               delta=0.6, msg="零点应停在悬停深度上")

    def test_s3_normal_taps_unaffected(self):
        def taps(hover):
            depths = [hover] * 30
            for _ in range(10):
                depths += [hover + 12.0 * (i + 1) / 4 for i in range(4)]
                depths += [hover + 12.0] * 3
                depths += [hover + 12.0 * (1 - (i + 1) / 4) for i in range(4)]
                depths += [hover] * 14
            return depths

        off = _detector_run(taps(0.0), baseline=None)
        on = _detector_run(taps(0.0), baseline=DepthBaseline())
        self.assertEqual(len(off), 10)
        self.assertEqual(len(on), 10, msg="正常手感（悬停已在 0）不该被零点层损伤")

    def test_s4_long_press_is_one_event(self):
        # 一次压到 12mm 保持 2 秒：两边都只该有 1 次（长按不是敲击）。
        depths = [0.0] * 20 + [3.0, 6.0, 9.0, 12.0] + [12.0] * 60 + [9.0, 6.0, 3.0, 0.0]
        depths += [0.0] * 30
        off = _detector_run(depths, baseline=None)
        on = _detector_run(depths, baseline=DepthBaseline())
        self.assertEqual(len(off), 1, msg=f"长按 2 秒只该出 1 次（关：{len(off)}）")
        self.assertEqual(len(on), 1, msg=f"长按 2 秒只该出 1 次（开：{len(on)}）")
        self.assertEqual([event.key for event in on], [12])


if __name__ == "__main__":
    unittest.main()
