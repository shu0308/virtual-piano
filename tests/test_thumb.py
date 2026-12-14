"""拇指专项（第 31 轮）：逐指深度增益、键床边缘容忍、CNN 逐指排除。

三件改动各自都要回答两个问题：**默认值等价于改动前**、**只在说的那一处生效**。
所以每个测试类都先钉"不动时逐位不变"，再钉"动了时影响面正好是这一根手指 / 这一处边界"。

不碰摄像头、不开麦克风、不读录屏：全部输入都是合成关键点。
（录屏上的数字在 `_output/thumb_study.json`，由 `tools/night/thumb_study.py`产出；
这里只钉代码语义，不钉那段视频。）
"""

from __future__ import annotations

import json
import struct
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.keyboard import MAX_KEY_EDGE_MM, KeyboardLayout  # noqa: E402
from src.core.config import DETECTOR_CONFIG  # noqa: E402
from src.core.detector_types import Hand as DetectHand  # noqa: E402
from src.core.detector_types import HandFrame as DetectFrame  # noqa: E402
from src.core.detector_types import Landmark  # noqa: E402
from src.core.session import _clamp_edge  # noqa: E402
from src.core.tap_detector import MAX_FINGER_GAIN, MIN_FINGER_GAIN, TapDetector  # noqa: E402
from src.core.vision import contact_model  # noqa: E402
from src.core.vision.contact_model import (  # noqa: E402
    DEFAULT_EXCLUDE_FINGERS, PaperContactGate, _as_exclusions,
)

DT = 1.0 / 30.0
THUMB_TIP, INDEX_TIP = 4, 8
# 与 `config/dev.json` 的 `keyboard_paper` 同一组数（键宽 23.5mm、键 0 落 33.75~57.25）。
PAPER = {
    "keybed_mm": [33.75, 73.5, 386.25, 223.5],
    "white_key_ids": [0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 17, 19, 21, 23, 24],
    "black_key_ids_by_gap": [1, 3, None, 6, 8, 10, None, 13, 15, None, 18, 20, 22, None],
    "black_key_width_ratio": 0.5829787234042553,
    "black_key_height_ratio": 0.6333333333333333,
}
KEYBED_LEFT = PAPER["keybed_mm"][0]
KEY_0_CENTER_X = KEYBED_LEFT + 23.5 / 2.0     # 45.5
ROW_Y = 166.5                                  # 键床里、白键区内


# ---------------------------------------------------------------------------
# 合成输入：把“每根手指每帧的下压深度（毫米）”变成检测器吃的帧序列
# ---------------------------------------------------------------------------

def _frames(series: dict) -> list:
    """`series` = {指尖下标: [每帧深度]}；没给的手指深度恒 0（不可能越阈）。"""
    length = max(len(values) for values in series.values())
    frames = []
    for index in range(length):
        landmarks = [Landmark(0.5, 0.5, 0.0) for _ in range(21)]
        for tip, values in series.items():
            depth = float(values[index]) if index < len(values) else 0.0
            landmarks[tip] = Landmark(0.5, 0.5, 0.0, press_mm=depth)
        frames.append(DetectFrame(timestamp=round(index * DT, 6),
                                  hands=[DetectHand(landmarks, "right")]))
    return frames


def _profile(amp: float, *, lead: int = 15, ramp: int = 3, hold: int = 3, gap: int = 12) -> list:
    """一次“静置 → 冲下去 → 保持 → 回弹 → 静置”的深度曲线。"""
    depths = [0.0] * lead
    depths += [amp * (i + 1) / ramp for i in range(ramp)]
    depths += [amp] * hold
    depths += [amp * (1.0 - (i + 1) / ramp) for i in range(ramp)]
    depths += [0.0] * gap
    return depths


def _detector(**overrides) -> TapDetector:
    return TapDetector(replace(DETECTOR_CONFIG, **overrides))


def _bits(value: float) -> bytes:
    """深度的逐位表示：`==` 相等不代表逐位相同（-0.0 / NaN），这里要的是后者。"""
    return struct.pack("<d", float(value))


def _depth_series(detector, frames, finger: str) -> list:
    """跑一遍，顺手抄下每帧这根手指“判定用的深度”（检测器内部的 `prev_depth`）。"""
    out: list = []
    for frame in frames:
        detector.process(frame)
        for tracker in detector._trackers.values():
            if tracker.finger == finger:
                out.append(tracker.prev_depth)
    return out


# ---------------------------------------------------------------------------
# ① 逐指深度增益
# ---------------------------------------------------------------------------

class FingerGainTest(unittest.TestCase):
    def test_default_is_empty_and_behaves_like_one(self) -> None:
        """缺省 = 空字典；写成显式 1.0 也归一到“没有这一项”。"""
        self.assertEqual(replace(DETECTOR_CONFIG).finger_gain, {})
        detector = _detector(finger_gain={"thumb": 1.0, "index": 1.0})
        self.assertEqual(detector._finger_gain, {},
                         msg="1.0 必须与“没配置”是同一件事，否则“默认不变”就说不清了")
        self.assertEqual(detector._gain_for("thumb"), 1.0)

    def test_gain_one_keeps_depths_bit_identical(self) -> None:
        """1.0 时判定深度**逐位**相同（乘 1.0 在 IEEE754 下是精确运算）。"""
        series = _profile(9.0)
        baseline = _depth_series(_detector(), _frames({THUMB_TIP: series}), "thumb")
        gained = _depth_series(_detector(finger_gain={"thumb": 1.0}),
                              _frames({THUMB_TIP: series}), "thumb")
        self.assertEqual([_bits(v) for v in baseline], [_bits(v) for v in gained])
        self.assertTrue(baseline, msg="这条曲线本来就应该有深度读数，空了等于测试没测到")

    def test_gain_scales_only_the_configured_finger(self) -> None:
        """拇指 ×2，食指不动：同一串深度里只有拇指的事件被“催”出来。"""
        series = _profile(4.0)          # 4mm < 6mm 阈值，1.0 时谁都敲不响
        both = {THUMB_TIP: series, INDEX_TIP: list(series)}
        plain = _detector().process_many(_frames(both))
        self.assertEqual(plain, [], msg="4mm 越不过 6mm，本来就不该有事件")

        gained = _detector(finger_gain={"thumb": 2.0}).process_many(_frames(both))
        self.assertEqual([event.finger for event in gained], ["thumb"],
                         msg="增益只许影响被配置的那一根手指")
        # 峰值略低于 8.0：进入按压前基线会按 `baseline_alpha` 缓慢跟一点，
        # 所以这里只要求“贴着 8mm”，不要求逐位等于。
        self.assertGreater(gained[0].peak_depth, 7.8)
        self.assertLessEqual(gained[0].peak_depth, 8.0)

    def test_gain_multiplies_the_judging_depth_exactly(self) -> None:
        """基线不动时，增益就是精确的乘法（不是“约等于”）。

        序列刻意整段留在 ≥3mm（`press_depth_enter/2`）的区间里：低于它，检测器会让静止
        基线缓慢跟一下，而“跟不跟”本身也受增益影响——那是基线逻辑，不是乘法。
        """
        series = [0.0, 3.5, 4.2, 3.5, 4.2]
        plain = _depth_series(_detector(), _frames({THUMB_TIP: series}), "thumb")
        doubled = _depth_series(_detector(finger_gain={"thumb": 2.0}),
                                _frames({THUMB_TIP: series}), "thumb")
        self.assertEqual(len(plain), len(doubled))
        for base, scaled in zip(plain, doubled):
            self.assertEqual(_bits(scaled), _bits(base * 2.0))

    def test_thresholds_themselves_are_untouched(self) -> None:
        """红线：增益不许顺手改阈值。"""
        config = replace(DETECTOR_CONFIG, finger_gain={"thumb": 2.3})
        self.assertEqual((config.press_depth_enter, config.press_depth_exit,
                          config.min_down_velocity), (6.0, 2.5, 60.0))

    def test_bad_entries_are_dropped_not_raised(self) -> None:
        """配置是手改的：未知手指 / 非数字 / NaN / 越界一律丢掉，退回 1.0。"""
        detector = _detector(finger_gain={
            "THUMB": 2.0,          # 大小写不对 → 未知手指
            "index": "abc",        # 非数字
            "middle": float("nan"),  # 非有限
            "ring": MIN_FINGER_GAIN / 2.0,   # 太小（等于永不发声）
            "pinky": MAX_FINGER_GAIN * 2.0,  # 太大（抖动会被放大成敲击）
            "thumb": 2.3,
        })
        self.assertEqual(detector._finger_gain, {"thumb": 2.3})

    def test_wrong_container_type_falls_back(self) -> None:
        for broken in ("thumb", 3, ["thumb"], None):
            detector = _detector(finger_gain=broken)
            self.assertEqual(detector._finger_gain, {},
                             msg=f"{broken!r} 应该被当成“没有配置”")
            self.assertEqual(detector._gain_for("thumb"), 1.0)


# ---------------------------------------------------------------------------
# ② 键床边缘容忍
# ---------------------------------------------------------------------------

class EdgeToleranceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.layout = KeyboardLayout(PAPER)

    def key_at(self, x, y, **kwargs):
        return self.layout.key_at_stable((x, y), last_key_id=None, hysteresis_mm=0.0, **kwargs)

    def test_default_is_off_and_identical_to_before(self) -> None:
        """默认参数就是 0：不传 edge_mm 与显式传 0 必须逐点相同。"""
        import inspect

        default = inspect.signature(KeyboardLayout.key_at_stable).parameters["edge_mm"].default
        self.assertEqual(default, 0.0, msg="缺省必须是 0 = 完全等价于改动前")
        for point in ((KEY_0_CENTER_X, ROW_Y), (KEYBED_LEFT - 1.75, ROW_Y),
                      (KEY_0_CENTER_X, PAPER["keybed_mm"][1] - 2.0), (400.0, 300.0)):
            self.assertEqual(self.key_at(*point), self.key_at(*point, edge_mm=0.0))

    def test_point_inside_is_unaffected(self) -> None:
        self.assertEqual(self.key_at(KEY_0_CENTER_X, ROW_Y), 0)
        self.assertEqual(self.key_at(KEY_0_CENTER_X, ROW_Y, edge_mm=MAX_KEY_EDGE_MM), 0)

    def test_just_outside_is_rescued_within_the_limit(self) -> None:
        x = KEYBED_LEFT - 1.75            # 键床左侧外 1.75mm（合成场景用的就是这一档）
        self.assertIsNone(self.key_at(x, ROW_Y), msg="默认（关）时必须还是“不在键上”")
        self.assertIsNone(self.key_at(x, ROW_Y, edge_mm=1.0), msg="1mm 容忍救不了 1.75mm")
        self.assertEqual(self.key_at(x, ROW_Y, edge_mm=2.0), 0, msg="2mm 容忍要归到最近的键 0")

    def test_too_far_outside_is_still_none(self) -> None:
        """有界：差 4mm 就是“不在琴键上”，再大的容忍（3mm 上限）也不许放行。"""
        x = KEYBED_LEFT - 4.0
        self.assertIsNone(self.key_at(x, ROW_Y, edge_mm=MAX_KEY_EDGE_MM))

    def test_vertical_edges_are_covered_too(self) -> None:
        """键床上沿外 2mm 也归到最近的键（拇指够左/够上时是同一个机制）。"""
        y = PAPER["keybed_mm"][1] - 2.0
        self.assertIsNone(self.key_at(KEY_0_CENTER_X, y))
        self.assertEqual(self.key_at(KEY_0_CENTER_X, y, edge_mm=2.5), 0)

    def test_right_edge_is_clamped_inward(self) -> None:
        """右侧出界也要救得回来：键床右/下边界是开区间，夹进去时要退一点点。"""
        right = PAPER["keybed_mm"][2]
        self.assertIsNone(self.key_at(right + 1.25, ROW_Y))
        self.assertEqual(self.key_at(right + 1.25, ROW_Y, edge_mm=2.0), 24)

    def test_none_and_nan_do_not_raise(self) -> None:
        self.assertIsNone(self.key_at_stable_none())
        self.assertIsNone(self.key_at(float("nan"), ROW_Y, edge_mm=2.0))
        self.assertIsNone(self.key_at(KEY_0_CENTER_X, float("nan"), edge_mm=2.0))

    def key_at_stable_none(self):
        return self.layout.key_at_stable(None, last_key_id=None, edge_mm=2.0)

    def test_black_key_still_wins_after_clamping(self) -> None:
        """夹回来之后仍是“黑键优先”：上沿外 2mm 落在黑键的 x 范围内 → 黑键。"""
        black_x = KEYBED_LEFT + 23.5          # 第 1 个键缝，键 1 的黑键中心
        y = PAPER["keybed_mm"][1] - 1.5
        self.assertEqual(self.key_at(black_x, y, edge_mm=2.0), 1)

    def test_session_clamps_the_config_value(self) -> None:
        """`vision.key_edge_mm` 是手改的：坏值 → 0，过大 → 夹到 3mm。"""
        self.assertEqual(_clamp_edge(None), 0.0)
        self.assertEqual(_clamp_edge("abc"), 0.0)
        self.assertEqual(_clamp_edge(-2.0), 0.0)
        self.assertEqual(_clamp_edge(float("nan")), 0.0)
        self.assertEqual(_clamp_edge(2.0), 2.0)
        self.assertEqual(_clamp_edge(50.0), MAX_KEY_EDGE_MM)


# ---------------------------------------------------------------------------
# ③ CNN 逐指排除
# ---------------------------------------------------------------------------

def _gate(**kwargs) -> PaperContactGate:
    gate = PaperContactGate(enabled=True, layout=object(), **kwargs)
    gate.model, gate.attempts, gate.status = object(), 1, "已加载 替身"
    return gate


def _event(finger: int):
    from types import SimpleNamespace
    return SimpleNamespace(key_id=0, finger=finger, ts=1.0, velocity=0.5, confidence=0.8)


class ContactExclusionTest(unittest.TestCase):
    def _veto(self, gate, finger):
        """跑一次 `should_veto`：几何与推理都用替身，只保留“排不排除”这一层。"""
        called: list = []

        def fake_probs(model, image, points):
            called.append(list(points))
            return [0.01]          # 永远低概率：没被排除的手指一定会被否决

        with mock.patch.object(contact_model, "locate_finger",
                               return_value=((320.0, 260.0), None)), \
                mock.patch.object(contact_model, "contact_probs", side_effect=fake_probs):
            result = gate.should_veto(_event(finger), image=object(), hand_frame=object(),
                                      calibration=object(), width=640, height=360)
        return result, called

    def test_thumb_is_excluded_by_default(self) -> None:
        self.assertEqual(DEFAULT_EXCLUDE_FINGERS, ("thumb",),
                         msg="队友的模型没训拇指，默认必须跳过它")
        gate = _gate()
        vetoed, called = self._veto(gate, 0)
        self.assertFalse(vetoed, msg="拇指不该被否决")
        self.assertEqual(called, [], msg="排除的手指连推理都不该跑")
        self.assertEqual((gate.excluded, gate.ai_checks, gate.vetoed), (1, 0, 0))

    def test_other_fingers_behave_as_before(self) -> None:
        gate = _gate()
        vetoed, called = self._veto(gate, 1)
        self.assertTrue(vetoed, msg="食指不在排除列表里，低概率该怎么办还怎么办")
        self.assertEqual(len(called), 1)
        self.assertEqual((gate.excluded, gate.ai_checks, gate.vetoed), (0, 1, 1))

    def test_empty_list_puts_the_thumb_back_in(self) -> None:
        """现场想让拇指也参与否决时，配置写 `[]` 即可——空列表 ≠ 缺省。"""
        gate = _gate(exclude_fingers=_as_exclusions([]))
        self.assertEqual(gate.exclude_fingers, ())
        vetoed, called = self._veto(gate, 0)
        self.assertTrue(vetoed)
        self.assertEqual(len(called), 1)

    def test_counters_keep_the_invariant(self) -> None:
        """`checked` = low_res + excluded + no_finger + no_reading + ai_checks。

        `vetoed` 是 `ai_checks` 的子集（拿到概率之后才可能否决），所以它不进这条等式。
        """
        gate = _gate()
        self._veto(gate, 0)    # excluded
        self._veto(gate, 1)    # 推理后否决
        self.assertEqual(
            gate.checked,
            gate.low_res + gate.excluded + gate.no_finger + gate.no_reading + gate.ai_checks)
        self.assertEqual(gate.checked, 2)
        self.assertLessEqual(gate.vetoed, gate.ai_checks)

    def test_reset_clears_the_new_counter(self) -> None:
        gate = _gate()
        self._veto(gate, 0)
        gate.reset()
        self.assertEqual((gate.checked, gate.excluded, gate.vetoed), (0, 0, 0))

    def test_bad_exclusion_config_falls_back_to_thumb(self) -> None:
        """写错时退回**默认值（跳过拇指）**，不能悄悄变成“谁都不跳过”。"""
        for broken in (None, 3, {"a": 1}, ["a"], object()):
            self.assertEqual(_as_exclusions(broken), ("thumb",), msg=f"{broken!r}")
        self.assertEqual(_as_exclusions(["THUMB ", "nope"]), ("thumb",),
                         msg="拼错的手指名被丢掉，大小写与空格不影响")
        self.assertEqual(_as_exclusions([]), (), msg="明确的空列表表示“一个都不跳”")

    def test_config_default_is_wired_through(self) -> None:
        detector = json.loads((ROOT / "config" / "dev.json").read_text(
            encoding="utf-8"))["detector"]
        self.assertEqual(detector["paper_contact_exclude_fingers"],
                         list(DEFAULT_EXCLUDE_FINGERS),
                         msg="默认值只许有一个来源：config/dev.json 才是线上生效的那份")
        self.assertEqual(detector["finger_gain"], {},
                         msg="逐指增益默认必须是空（全 1.0），否则默认行为就变了")


# ---------------------------------------------------------------------------
# ④ 拇指敲 Do 的合成场景（机制证据，不是真机结论）
# ---------------------------------------------------------------------------

class ThumbDoScenarioTest(unittest.TestCase):
    """合成序列走**完整会话管线**：唯一自变量是落点或增益。"""

    @classmethod
    def setUpClass(cls) -> None:
        from tools.night import thumb_study

        cls.mod = thumb_study
        cls.config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
        cls.paper = cls.config["keyboard_paper"]

    def test_short_thumb_tap_on_do_fires_with_the_cmc_anchor(self) -> None:
        """13mm 真实下落现在**不需要增益**就能响：拇指改成以 CMC 为参照。

        这条原来断言的是"只换到 5.4mm、越不过 6mm"（假设 A 的直接演示）。把拇指的
        参照点从 MCP 换成 CMC 之后，同一段动作的测得深度回到与其他手指同量级
        （`_output/thumb_anchor_compare.json`：p50 11.77→22.18mm），所以旧断言被新
        默认值取代。旧行为仍可复现：传 `anchors={}` 给 `raw_depths_mm` 即回到全 MCP。
        """
        plain = self.mod.run_thumb_tap(self.paper, self.config, key_id=0,
                                       travel_mm=self.mod.SYNTH_TRAVEL_MM)
        self.assertGreater(plain["measured_peak_mm"], 6.0,
                           msg="CMC 参照下，13mm 真实下落必须换到 6mm 以上")
        self.assertEqual(plain["keys"], [0], msg="拇指敲 Do 必须响在键 0 上")
        self.assertEqual(plain["events"][0]["finger"], "thumb")

        gained = self.mod.run_thumb_tap(self.paper, self.config, key_id=0,
                                        travel_mm=self.mod.SYNTH_TRAVEL_MM,
                                        gain=self.mod.THUMB_GAIN_CANDIDATE)
        self.assertEqual(gained["keys"], [0], msg="再加增益也必须响在键 0 上")
        self.assertEqual(gained["events"][0]["finger"], "thumb")

    def test_thumb_tap_on_the_second_do_also_works(self) -> None:
        gained = self.mod.run_thumb_tap(self.paper, self.config, key_id=12,
                                        travel_mm=self.mod.SYNTH_TRAVEL_MM,
                                        gain=self.mod.THUMB_GAIN_CANDIDATE)
        self.assertEqual(gained["keys"], [12])

    def test_fingertip_just_outside_the_keybed_loses_the_note(self) -> None:
        """落点在键床左外 1.75mm：深度够（≈9mm）也不响——这是假设 B 的直接演示。"""
        x = KEYBED_LEFT - self.mod.EDGE_OUTSIDE_MM
        plain = self.mod.run_thumb_tap(self.paper, self.config, key_id=0, travel_mm=22.0,
                                       x_mm=x, down=2)
        self.assertGreater(plain["measured_peak_mm"], 6.0, msg="深度必须是够的，否则测的不是几何")
        self.assertEqual(plain["event_count"], 0)

        rescued = self.mod.run_thumb_tap(self.paper, self.config, key_id=0, travel_mm=22.0,
                                        x_mm=x, edge_mm=2.0, down=2)
        self.assertEqual(rescued["keys"], [0], msg="2mm 有界容忍要把它归到最近的键")
        narrow = self.mod.run_thumb_tap(self.paper, self.config, key_id=0, travel_mm=22.0,
                                       x_mm=x, edge_mm=1.0, down=2)
        self.assertEqual(narrow["event_count"], 0, msg="1mm 容忍不够，不许放宽到能救它")

    def test_scenario_matrix_has_no_surprises(self) -> None:
        rows = self.mod.synthetic_matrix(self.paper, self.config)
        self.assertEqual(len(rows), 6)
        # CMC 参照下拇指深度回到正常量级，所以"键中心"的两格（无增益 / 增益 2.3）也会响，
        # 再加上 2mm 容忍的"差 1.75mm"那一格，共 4 格出声。
        self.assertEqual(sum(row["event_count"] for row in rows), 4)
        for row in rows:
            for event in row["events"]:
                self.assertEqual(event["finger"], "thumb")


if __name__ == "__main__":
    unittest.main()
