"""跟着节拍器敲 8 下 → 估出这台机器该填的 `offset_ms`。

判定器用的是 `delta_ms = (event.ts - note.ts) * 1000 - offset_ms`，那个 `offset_ms`
以前靠手填。真实偏差来自三处（采集+推理、判定平滑与预压窗口、声卡输出缓冲），
每台机器都不一样，所以手填只能是瞎猜——结果是"明明敲得很准，评分却系统性偏早/偏晚"。

本文件按层钉住这件事：

① 估计器能把它自己注入的延迟收回来（`src/core/latency.py` 的纯函数）；
② 漏拍、多敲、误触下仍然估得准——并且**比"按序配对 + 均值"真的更稳**；
③ 样本不足 / 抖动太大时不给数字，只给中文原因；
④ 会话与摄像头线程那两处接线（`PianoSession.set_offset_ms`、`CameraPlay.apply_offset`）
   真的把数字送到判定器上；
⑤ 界面上"对齐节拍"这个流程：嘀声响几次、结果被应用、失败时不动旧值。

为什么第 ② 条要单独拿"朴素做法"做对照：按序配对（第 i 下配第 i 拍）和均值中心在
理想数据上看不出问题，一到真人就会出现——漏一拍后面全错、一次误触把均值拉偏。
没有对照组，这类"看起来能用"的实现会一直混到现场。
"""

from __future__ import annotations

import json
from pathlib import Path
from queue import Empty, SimpleQueue
from statistics import mean
from types import SimpleNamespace
import unittest

import numpy as np

from src.app.camera_play import CameraPlay, CameraSnapshot
from src.app.game_window import (
    ALIGN_BUTTON, LATENCY_NOTICE_SECONDS, METRONOME_KEY_ID, PANEL_X, GameView, contains,
)
from src.app.practice import SCORE_TOP
from src.app.render import PianoRenderer, text_width
from src.core.audio.midi import NoteTrack
from src.core.latency import (
    CLICKS, HIGH_SPREAD_MS, INTERVAL_MS, MATCH_WINDOW_MS, MIN_TAPS, OK_SPREAD_MS,
    BeatAlignment, OffsetEstimate, estimate_offset, format_estimate, nearest_residuals,
)
from src.core.session import PianoSession
from src.core.types import Note, TapEvent
from tools.night.tilt_model import Camera, paper_calibration

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261211
GRID_START_MS = 1000.0
FRAME_STEP_S = 0.024      # 与 App 的 root.after(24, tick) 一致
TAP_KEY = 11              # 对齐只关心时刻；取一个不在《小星星》里的键，免得推进练习进度


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _grid(clicks: int = CLICKS) -> list[float]:
    return [GRID_START_MS + index * INTERVAL_MS for index in range(clicks)]


def _taps(clicks, delay_ms: float, sigma_ms: float, rng) -> list[float]:
    return [value + delay_ms + float(rng.normal(0.0, sigma_ms)) for value in clicks]


def _naive_index_offset(taps, clicks) -> float:
    """对照组：第 i 下配第 i 拍，再取均值。

    这正是"看着能跑"的写法——理想数据（每拍都敲、没有误触）它也对；
    一旦漏拍或多敲，下标就整体错位。
    """
    pairs = list(zip(taps, clicks))
    return mean(tap - click for tap, click in pairs)


def _naive_mean_offset(taps, clicks) -> float:
    """对照组：按最近嘀声取残差，但用均值做中心。"""
    return mean(nearest_residuals(taps, clicks))


# ---------------------------------------------------------------------------
# ① 回收精度：注入已知延迟，看能不能估回来
# ---------------------------------------------------------------------------

class RecoveryTest(unittest.TestCase):
    def test_known_delay_is_recovered(self) -> None:
        """注入 0/10/30/60/120ms，每档 40 次试验，平均误差与最坏误差都要小。"""
        clicks = _grid()
        rng = np.random.default_rng(SEED)
        for delay in (0.0, 10.0, 30.0, 60.0, 120.0):
            errors = []
            for _ in range(40):
                estimate = estimate_offset(_taps(clicks, delay, 6.0, rng), clicks)
                self.assertIsNotNone(estimate.offset_ms, msg=f"{delay}ms 档没给数字")
                errors.append(estimate.offset_ms - delay)
            self.assertLess(mean(abs(value) for value in errors), 5.0,
                            msg=f"{delay}ms 档平均误差过大：{mean(abs(v) for v in errors):.1f}ms")
            self.assertLess(max(abs(value) for value in errors), 12.0,
                            msg=f"{delay}ms 档最坏误差过大：{max(abs(v) for v in errors):.1f}ms")

    def test_offset_is_signed_and_passes_straight_to_the_judge(self) -> None:
        """正值 = 系统记晚了。这个符号必须和 `Judge` 的口径一致，否则越校越远。"""
        clicks = _grid()
        late = estimate_offset([value + 45.0 for value in clicks], clicks)
        early = estimate_offset([value - 25.0 for value in clicks], clicks)
        self.assertAlmostEqual(late.offset_ms, 45.0, places=6)
        self.assertAlmostEqual(early.offset_ms, -25.0, places=6)

    def test_residual_uses_the_nearest_click_not_the_index(self) -> None:
        """漏掉中间两拍时，第 4 下必须配到第 4 拍，而不是配到"第 2 个嘀声"。"""
        clicks = _grid(4)
        residuals = nearest_residuals([clicks[0] + 40.0, clicks[3] + 40.0], clicks)
        self.assertEqual(len(residuals), 2)
        for value in residuals:
            self.assertAlmostEqual(value, 40.0, places=6)

    def test_taps_far_from_any_click_are_not_samples_at_all(self) -> None:
        clicks = _grid(3)
        self.assertEqual(nearest_residuals([clicks[0] + MATCH_WINDOW_MS + 1.0], clicks), [])
        # 边界：正好落在窗边上仍算这一拍（用 <= 判定）
        self.assertEqual(nearest_residuals([clicks[0] + MATCH_WINDOW_MS], clicks),
                         [MATCH_WINDOW_MS])


# ---------------------------------------------------------------------------
# ② 漏拍 / 多敲 / 误触：估得准，而且比朴素做法稳
# ---------------------------------------------------------------------------

class RobustnessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(SEED)
        self.clicks = _grid(12)

    def test_missing_taps_still_lead_to_the_true_delay(self) -> None:
        """12 拍只敲 8 下（每三拍漏一拍）：残差仍聚在一处，按序配对则整体错位。"""
        taps = [value + 40.0 for index, value in enumerate(self.clicks) if index % 3 != 2]
        estimate = estimate_offset(taps, self.clicks)
        self.assertIsNotNone(estimate.offset_ms)
        self.assertAlmostEqual(estimate.offset_ms, 40.0, delta=1.0)
        naive = _naive_index_offset(taps, self.clicks)
        self.assertGreater(abs(naive - 40.0), 100.0,
                           msg="对照组本该被漏拍带偏；如果它也对，这个测试就没有意义了")

    def test_extra_taps_do_not_pull_the_estimate(self) -> None:
        """8 拍敲 12 下（多了 4 下抢在半拍上）：多出来的被 MAD 剔掉。"""
        clicks = _grid(8)
        taps = _taps(clicks, 40.0, 6.0, self.rng)
        taps += [value + INTERVAL_MS * 0.5 for value in clicks[:4]]  # 半拍处，离最近嘀声 250ms
        estimate = estimate_offset(taps, clicks)
        self.assertIsNotNone(estimate.offset_ms)
        self.assertAlmostEqual(estimate.offset_ms, 40.0, delta=6.0)
        self.assertGreater(estimate.n_rejected, 0, msg="多敲的 4 下没有被剔除")

    def test_random_false_taps_are_rejected(self) -> None:
        """20% 的敲击落在随机时刻：必须被剔除，估计值不受影响。"""
        clicks = _grid(10)
        taps = _taps(clicks, 40.0, 8.0, self.rng)
        bad = [float(value) for value in
               self.rng.uniform(clicks[0] - 250.0, clicks[-1] + 250.0, size=2)]
        estimate = estimate_offset(taps + bad, clicks)
        self.assertIsNotNone(estimate.offset_ms)
        self.assertAlmostEqual(estimate.offset_ms, 40.0, delta=8.0)
        self.assertGreaterEqual(estimate.n_rejected, 2, msg="误触没有全部剔除")

    def test_median_and_mad_beat_the_mean_under_contamination(self) -> None:
        """同一批带误触的数据：均值估计的误差必须是中位数+MAD 的两倍以上。

        "能看出差距"就是这一条：两者在干净数据上几乎一样，差距全在误触上。
        """
        clicks = _grid(8)
        robust_errors, mean_errors = [], []
        for _ in range(60):
            taps = _taps(clicks, 40.0, 8.0, self.rng)
            taps += [float(value) for value in
                     self.rng.uniform(clicks[0] - 250.0, clicks[-1] + 250.0, size=3)]
            estimate = estimate_offset(taps, clicks)
            if estimate.usable:
                robust_errors.append(abs(estimate.offset_ms - 40.0))
            mean_errors.append(abs(_naive_mean_offset(taps, clicks) - 40.0))
        self.assertGreaterEqual(len(robust_errors), 55, msg="绝大多数试验应给出结果")
        self.assertLess(mean(robust_errors), mean(mean_errors) * 0.5,
                        msg=f"中位数+MAD 平均误差 {mean(robust_errors):.1f}ms，"
                            f"均值 {mean(mean_errors):.1f}ms，差距不够明显")

    def test_rejections_are_counted(self) -> None:
        """n_rejected 要把"窗外的敲击"和"窗内的离群点"都算进去。"""
        clicks = _grid(8)
        taps = [value + 20.0 for value in clicks[:6]]
        taps += [clicks[0] + 400.0, clicks[3] - 420.0]      # 窗外
        taps.append(clicks[2] + 150.0)                       # 窗内，但离群
        estimate = estimate_offset(taps, clicks)
        self.assertEqual(estimate.n_used, 6)
        self.assertEqual(estimate.n_rejected, 3)


# ---------------------------------------------------------------------------
# ③ 不可用时：给中文原因，不给数字
# ---------------------------------------------------------------------------

class UnusableTest(unittest.TestCase):
    def setUp(self) -> None:
        self.clicks = _grid(8)

    def _assert_low_with_reason(self, estimate: OffsetEstimate) -> None:
        self.assertIsNone(estimate.offset_ms, msg="不可用时不该给数字")
        self.assertEqual(estimate.confidence, "low")
        self.assertFalse(estimate.usable)
        self.assertTrue(estimate.reason, msg="不可用时必须给中文原因")
        self.assertTrue(any("\u4e00" <= char <= "\u9fff" for char in estimate.reason),
                        msg=f"原因不是中文：{estimate.reason}")

    def test_three_to_five_taps_are_not_enough(self) -> None:
        """只敲 3/4/5 下：返回 low + 中文原因，而不是编一个数字。"""
        for count in (3, 4, 5):
            taps = [value + 40.0 for value in self.clicks[:count]]
            estimate = estimate_offset(taps, self.clicks)
            self._assert_low_with_reason(estimate)
            self.assertEqual(estimate.n_used, count)
            self.assertIn(f"{count} 下", estimate.reason)
            self.assertIn(str(MIN_TAPS), estimate.reason)

    def test_empty_inputs_are_low_not_an_exception(self) -> None:
        self._assert_low_with_reason(estimate_offset([], []))
        self._assert_low_with_reason(estimate_offset([], self.clicks))
        self._assert_low_with_reason(estimate_offset([1200.0], []))

    def test_all_nan_is_low_not_an_exception(self) -> None:
        """时钟没起来时可能整段是 NaN：跳过坏点，不能抛。"""
        nan = float("nan")
        self._assert_low_with_reason(estimate_offset([nan] * 8, self.clicks))
        self._assert_low_with_reason(estimate_offset(self.clicks, [nan] * 8))
        mixed = [float("inf"), nan, self.clicks[0] + 40.0, self.clicks[1] + 40.0]
        self._assert_low_with_reason(estimate_offset(mixed, self.clicks))

    def test_a_single_tap_does_not_crash(self) -> None:
        estimate = estimate_offset([self.clicks[0] + 40.0], self.clicks)
        self._assert_low_with_reason(estimate)
        self.assertEqual(estimate.n_used, 1)

    def test_all_outliers_are_low(self) -> None:
        """每一下都在半拍处（离最近嘀声 250ms > 窗宽）：没有一下是在跟拍。"""
        taps = [value + INTERVAL_MS * 0.5 for value in self.clicks]
        estimate = estimate_offset(taps, self.clicks)
        self._assert_low_with_reason(estimate)
        self.assertEqual(estimate.n_used, 0)

    def test_huge_jitter_is_low_even_with_enough_taps(self) -> None:
        """样本够但抖得没谱（每下都差 70ms）：宁可说"再敲一轮"，也不给一个瞎猜的数。"""
        taps = [value + (70.0 if index % 2 else -70.0)
                for index, value in enumerate(self.clicks)]
        estimate = estimate_offset(taps, self.clicks)
        self._assert_low_with_reason(estimate)
        self.assertGreater(estimate.spread_ms, OK_SPREAD_MS)
        self.assertIn("抖动", estimate.reason)

    def test_confidence_grades_follow_the_spread(self) -> None:
        """抖动小给 high、中等给 ok，阈值就在 spread 上，而不是样本数上。"""
        rng = np.random.default_rng(SEED)
        steady = estimate_offset(_taps(self.clicks, 40.0, 3.0, rng), self.clicks)
        shaky = estimate_offset(_taps(self.clicks, 40.0, 45.0, rng), self.clicks)
        self.assertEqual(steady.confidence, "high")
        self.assertLessEqual(steady.spread_ms, HIGH_SPREAD_MS)
        self.assertEqual(shaky.confidence, "ok")
        self.assertGreater(shaky.spread_ms, HIGH_SPREAD_MS)
        self.assertLessEqual(shaky.spread_ms, OK_SPREAD_MS)


# ---------------------------------------------------------------------------
# ④ 节拍器本身：排期、收工、收敲击
# ---------------------------------------------------------------------------

class BeatAlignmentTest(unittest.TestCase):
    def test_eight_clicks_half_a_second_apart(self) -> None:
        probe = BeatAlignment(0.0)
        fired = []
        for step in range(0, 6000, 24):     # 6 秒，24ms 一帧
            fired += probe.advance(step)
        self.assertEqual(len(fired), CLICKS)
        self.assertEqual(len(probe.expected_ms), CLICKS)
        # 记下来的是实际发声时刻（帧边界），相邻两下的间隔约一整个嘀声间隔
        gaps = np.diff(probe.expected_ms)
        self.assertTrue(np.all(np.abs(gaps - INTERVAL_MS) <= 24.0), msg=f"间隔不对：{gaps}")

    def test_first_click_waits_for_the_lead_in(self) -> None:
        probe = BeatAlignment(0.0)
        self.assertEqual(probe.advance(0.0), [])
        self.assertEqual(probe.advance(499.0), [])
        self.assertEqual(len(probe.advance(500.0)), 1)

    def test_done_only_after_the_tail(self) -> None:
        """最后一声之后的 500ms 里还要收敲击，不能一响完就出结论。"""
        probe = BeatAlignment(0.0)
        probe.advance(probe.click_at(CLICKS - 1))
        self.assertEqual(len(probe.expected_ms), CLICKS)
        self.assertFalse(probe.done, msg="最后一声刚响就收工了，晚半拍的那一下会被丢掉")
        probe.advance(probe.finish_at_ms)
        self.assertTrue(probe.done)
        self.assertEqual(probe.remaining_s(), 0.0)

    def test_collect_keeps_only_taps_around_the_clicks(self) -> None:
        probe = BeatAlignment(0.0)
        for step in range(0, int(probe.finish_at_ms) + 24, 24):   # 一帧一帧地推进
            probe.advance(step)
        self.assertTrue(probe.done)
        first = probe.expected_ms[0]
        self.assertTrue(probe.collect(first + 30.0))
        self.assertTrue(probe.collect(first - MATCH_WINDOW_MS))       # 抢拍仍算第一拍
        self.assertFalse(probe.collect(first - MATCH_WINDOW_MS - 1.0))
        self.assertFalse(probe.collect(probe.finish_at_ms + 1.0))
        self.assertFalse(probe.collect(float("nan")))
        self.assertEqual(len(probe.taps_ms), 2)

    def test_collect_accepts_anticipation_before_the_first_click_fires(self) -> None:
        """第一声还没响时的抢拍也要收。

        真实流程里"点按钮 → 等 500ms 引子 → 第一声嘀"，性子急的人会在第一声之前
        就敲。早先的实现用 `if not self.expected_ms: return False` 把这一批整段丢掉，
        与它自己注释里写的"往前留一个窗宽"矛盾，而且丢的正好是最想量的抢拍。
        """
        probe = BeatAlignment(0.0)
        self.assertEqual(probe.expected_ms, [])                  # 还没响过任何一声
        first = probe.click_at(0)                                # 排期的第一声（now + 引子）
        self.assertTrue(probe.collect(first - 100.0))
        self.assertFalse(probe.collect(first - MATCH_WINDOW_MS - 5.0))
        self.assertEqual(len(probe.taps_ms), 1)
        # 收进来的抢拍要能真的参与估计：补满其余几拍后，偏移仍被正确回收。
        for step in range(0, int(probe.finish_at_ms) + 24, 24):
            probe.advance(step)
        for click in probe.expected_ms[1:]:
            probe.collect(click + 45.0)
        estimate = probe.estimate()
        self.assertIsNotNone(estimate.offset_ms)
        self.assertLess(abs(estimate.offset_ms - 45.0), 10.0)

    def test_estimate_of_a_silent_probe_is_low(self) -> None:
        probe = BeatAlignment(0.0)
        self.assertEqual(probe.estimate().confidence, "low")


# ---------------------------------------------------------------------------
# ⑤ 接线：结果必须真的走到判定器上
# ---------------------------------------------------------------------------

class _FakeClock:
    started = True

    def now(self) -> float:
        return 0.0


class _FakeSynth:
    def __init__(self) -> None:
        self.clock = _FakeClock()
        self.played: list[int] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.played.append(int(key_id))


def _session(offset_ms: float = 0.0) -> PianoSession:
    config = dict(_config(), offset_ms=offset_ms)
    track = NoteTrack(notes=[Note(1.0, TAP_KEY, .5), Note(2.0, TAP_KEY, .5)],
                      bpm=120.0, duration=3.0)
    return PianoSession(config, _FakeSynth(), track,
                        paper_calibration(Camera.from_pitch(45.0), config["keyboard_paper"]))


class SessionWiringTest(unittest.TestCase):
    def test_set_offset_ms_makes_a_late_tap_on_time(self) -> None:
        """判定器的口径：同样的敲击，offset 从 0 改到 40，delta 就从 40 变 0。"""
        session = _session()
        judged = session.judge.submit(TapEvent(1.040, 1, TAP_KEY, .8, 1.0))
        self.assertAlmostEqual(judged.delta_ms, 40.0, places=3)
        session.set_offset_ms(40.0)
        self.assertEqual(session.judge.offset_ms, 40.0)
        judged = session.judge.submit(TapEvent(2.040, 1, TAP_KEY, .8, 1.0))
        self.assertAlmostEqual(judged.delta_ms, 0.0, places=3)

    def test_session_reads_the_offset_from_config(self) -> None:
        self.assertEqual(_session(38.0).judge.offset_ms, 38.0)

    def test_camera_thread_applies_the_offset_to_the_live_session(self) -> None:
        """摄像头线程那一侧：记下新值，同时立刻作用到当前会话。"""
        camera = CameraPlay(dict(_config(), offset_ms=5.0), ROOT / "models" / "hand_landmarker.task")
        self.assertEqual(camera.offset_ms, 5.0)
        applied: list[float] = []
        fake_session = SimpleNamespace(set_offset_ms=applied.append)
        self.assertEqual(camera.apply_offset(38.0, fake_session), 38.0)
        self.assertEqual(camera.offset_ms, 38.0)
        self.assertEqual(applied, [38.0])
        # 没有会话时只记下来，等下一个会话按它构造（切曲不该丢对齐结果）
        camera.apply_offset(12.0, None)
        self.assertEqual(camera.offset_ms, 12.0)


# ---------------------------------------------------------------------------
# ⑥ 界面流程：点一下 → 响 8 下 → 收敲击 → 应用 / 报原因
# ---------------------------------------------------------------------------

class _StubSound:
    """只记录弹了哪些键，不碰声卡。"""

    def __init__(self) -> None:
        self.stream = None
        self.error = False
        self.played: list[int] = []

    def play(self, key_id: int, *_args, **_kwargs) -> None:
        self.played.append(int(key_id))

    def close(self) -> None:
        self.stream = None


class _StubCamera:
    def __init__(self, *, calibrated: bool = True, hand_age_s: float | None = 0.2) -> None:
        self.snapshot = CameraSnapshot(
            "已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8) if calibrated else None,
            calibrated=calibrated, hover=12, hand_age_s=hand_age_s)
        self.commands: SimpleQueue = SimpleQueue()
        self.taps: SimpleQueue = SimpleQueue()
        self.stop_event = SimpleNamespace(is_set=lambda: False)
        self.thread = SimpleNamespace(is_alive=lambda: True)


def _practice_view(*, offset_ms: float = 0.0, camera: bool = True,
                   calibrated: bool = True, hand_age_s: float | None = 0.2) -> GameView:
    view = GameView(PianoRenderer(_config()), _StubSound(), "home")
    view.open_library("practice")
    view.choose_song(0)
    view.offset_ms = offset_ms
    view.camera = (_StubCamera(calibrated=calibrated, hand_age_s=hand_age_s)
                   if camera else None)
    return view


def _drive(view: GameView, *, taps: int, delay_ms: float, start: float = 1000.0) -> float:
    """按 24ms 一帧推进整轮对齐，返回结束时刻。

    敲击走 `accept_tap(..., camera=True)`（摄像头线程推敲击的同一个入口），时刻取
    "记下来的嘀声时刻 + delay"，所以这里测的是"从嘀声到判定器"的整条链路，
    而不是估计器本身。
    """
    now = start
    fed = 0
    for _ in range(2000):
        now += FRAME_STEP_S
        view.advance_latency(now)
        probe = view.latency
        if probe is None:
            return now
        while fed < taps and fed < len(probe.expected_ms):
            view.accept_tap(TapEvent((probe.expected_ms[fed] + delay_ms) / 1000.0,
                                     1, TAP_KEY, .8, 1.0), camera=True)
            fed += 1
    raise AssertionError("对齐没有在 48 秒内结束")


class AlignFlowTest(unittest.TestCase):
    @staticmethod
    def _commands(view: GameView) -> list[tuple]:
        """把摄像头线程收到过的命令全取出来（`accept_tap` 还会往里塞音符）。"""
        drain = []
        while True:
            try:
                drain.append(view.camera.commands.get_nowait())
            except Empty:
                return drain

    def test_click_plays_eight_beats_and_applies_the_offset(self) -> None:
        """成功流程：嘀 8 声、结果落到 view.offset_ms，并推给摄像头线程的会话。"""
        view = _practice_view(offset_ms=0.0)
        self.assertTrue(view.start_latency_check(1000.0))
        _drive(view, taps=CLICKS, delay_ms=38.0)

        self.assertIsNone(view.latency, msg="对齐结束后还挂着进行中的状态")
        self.assertEqual(view.sound.played.count(METRONOME_KEY_ID), CLICKS)
        self.assertAlmostEqual(view.offset_ms, 38.0, places=3)
        self.assertIn(("offset", 38.0), self._commands(view))
        notice = view.latency_notice()
        self.assertIn("已对齐", notice[0][0])
        self.assertIn("+38ms", notice[0][0])
        self.assertIn("已保存", notice[1][0],
                      msg="对齐结果现在会自动落进用户设置，第二行该说明这一点")

    def test_not_enough_taps_keeps_the_old_offset(self) -> None:
        """失败流程：只给 8 声里的 3 下 → 报中文原因、**不动**已有偏移、不发命令。"""
        view = _practice_view(offset_ms=12.0)
        self.assertTrue(view.start_latency_check(1000.0))
        _drive(view, taps=3, delay_ms=38.0)

        self.assertEqual(view.offset_ms, 12.0, msg="样本不足却把旧偏移改掉了")
        self.assertEqual([item for item in self._commands(view) if item[0] == "offset"], [],
                         msg="样本不足却给摄像头线程发了新偏移")
        notice = view.latency_notice()
        self.assertIn("只对上 3 下", notice[0][0])
        self.assertIn("未改动", notice[1][0])
        self.assertIn("+12ms", notice[1][0])

    def test_alignment_needs_a_calibrated_paper_keyboard(self) -> None:
        """没开纸键 / 没标定时不许开始：那条链路量出来的是 0ms，会把旧值冲掉。"""
        no_camera = _practice_view(camera=False)
        self.assertFalse(no_camera.start_latency_check(1000.0))
        self.assertIn("纸键", no_camera.latency_notice()[0][0])
        self.assertIsNone(no_camera.latency)

        uncalibrated = _practice_view(calibrated=False)
        self.assertFalse(uncalibrated.start_latency_check(1000.0))
        self.assertIn("标定", uncalibrated.latency_notice()[0][0])

    def test_progress_line_counts_the_taps_so_far(self) -> None:
        """进行中要能看到"已收几下巴"，否则用户不知道手有没有被记到。"""
        view = _practice_view()
        view.start_latency_check(1000.0)
        for step in range(1, 42):        # 1 秒 → 响了一声
            view.advance_latency(1000.0 + step * FRAME_STEP_S)
        view.accept_tap(TapEvent(view.latency.expected_ms[0] / 1000.0 + .04, 1, TAP_KEY, .8, 1.0),
                        camera=True)
        view.advance_latency(1000.0 + 42 * FRAME_STEP_S)
        self.assertIn("已收 1 下", view.latency_notice()[1][0])

    def test_mouse_taps_are_not_samples(self) -> None:
        """鼠标/键盘那条链路几乎没有延迟，混进来会把估计冲淡——只收摄像头来的。"""
        view = _practice_view()
        view.start_latency_check(1000.0)
        for step in range(1, 42):
            view.advance_latency(1000.0 + step * FRAME_STEP_S)
        click = view.latency.expected_ms[0]
        view.accept_tap(TapEvent(click / 1000.0 + .04, 1, TAP_KEY, .8, 1.0))   # 键盘路径
        self.assertEqual(view.latency.taps_ms, [])
        view.accept_tap(TapEvent(click / 1000.0 + .04, 1, TAP_KEY, .8, 1.0), camera=True)
        self.assertEqual(len(view.latency.taps_ms), 1)

    def test_leaving_the_page_abandons_the_alignment(self) -> None:
        """中途离开页面就放弃这一轮：否则剩下几声嘀会在回来时一起响出来。"""
        view = _practice_view()
        view.start_latency_check(1000.0)
        view.advance_latency(1000.5)
        self.assertIsNotNone(view.latency)
        view.enter("home")
        self.assertIsNone(view.latency)

    def test_notice_expires_but_the_offset_stays(self) -> None:
        """提示 8 秒后自己消失；已经应用的偏移不受影响。"""
        view = _practice_view()
        view.start_latency_check(1000.0)
        end = _drive(view, taps=CLICKS, delay_ms=38.0)
        self.assertTrue(view.latency_notice())
        view.frame(end + LATENCY_NOTICE_SECONDS + 0.1)
        self.assertEqual(view.latency_notice(), ())
        self.assertAlmostEqual(view.offset_ms, 38.0, places=3)


class AlignLayoutTest(unittest.TestCase):
    def test_notice_lines_fit_the_status_band(self) -> None:
        """两行字必须放得进 684px 宽、46px 高的那条带子，且每行 ≤28 字。"""
        cases = (
            OffsetEstimate(38.0, 8, 0, 12.0, "high"),
            OffsetEstimate(-7.0, 12, 1, 51.0, "ok"),
            OffsetEstimate(None, 3, 5, None, "low",
                           "只对上 3 下（至少 6 下），请再敲一轮，每下都跟着嘀声"),
            OffsetEstimate(None, 8, 0, 120.0, "low",
                           "抖动 120ms 太大（需 <55ms），请放稳手、每下都敲在嘀声上"),
        )
        for estimate in cases:
            lines = format_estimate(estimate, current_ms=0.0)
            self.assertEqual(len(lines), 2)
            for line in lines:
                self.assertLessEqual(text_width(line, .46), 684 - 24,
                                     msg=f"这一行放不进 684px：{line}")
                self.assertLessEqual(sum(1 for char in line if not char.isascii()), 28,
                                     msg=f"超过 28 个汉字：{line}")

    def test_button_sits_in_the_empty_strip_and_is_clickable(self) -> None:
        """对齐按钮和"跳过此音"同一行、不压到别的按钮，并且在 controls() 里。"""
        view = _practice_view()
        self.assertIn(ALIGN_BUTTON, view.controls())
        left, top, right, bottom = ALIGN_BUTTON
        self.assertGreater(top, 82, msg="压到了上一行按钮")
        # 练习页的成绩带从 panel_y + SCORE_TOP 起（“跳过此音”同样压在它上面 2px）
        self.assertLessEqual(bottom, view.panel_y + SCORE_TOP + 2, msg="压进成绩带正文")
        self.assertIn((left + right) // 2, range(148, 956), msg="挤到摄像头按钮/侧边栏下面")
        # 点它真的能起流程（这里只验命中判定，流程本身由 AlignFlowTest 覆盖）
        self.assertTrue(contains(ALIGN_BUTTON, ((left + right) // 2, (top + bottom) // 2)))

    def test_notice_is_drawn_above_the_keyboard_and_replaces_the_coach_hint(self) -> None:
        """无头渲染：结果真的画进了成绩带右侧两行，且那两行原来没有字。"""
        quiet = _practice_view()
        quiet.frame(now=1.0)

        loud = _practice_view()
        loud.start_latency_check(1000.0)
        end = _drive(loud, taps=CLICKS, delay_ms=38.0)
        stage = loud.frame(now=end + 0.05)

        baseline = loud.panel_y + SCORE_TOP
        right = (slice(baseline + 14, baseline + 60),
                 slice(PANEL_X + 300, PANEL_X + 732))
        left = (slice(baseline + 14, baseline + 60), slice(PANEL_X, PANEL_X + 200))
        diff_right = float(np.abs(quiet.frame(now=1.0)[right].astype(int)
                                  - stage[right].astype(int)).mean())
        diff_left = float(np.abs(quiet.frame(now=1.0)[left].astype(int)
                                 - stage[left].astype(int)).mean())
        self.assertGreater(diff_right, 2.0, msg="对齐结果没有画在成绩带右侧")
        self.assertLess(diff_left, 1.0, msg="对齐结果压到了左侧歌名/谱面说明上")

    def test_notice_takes_the_hint_slot_while_it_shows(self) -> None:
        """有对齐提示时不画教练提示：同一块位置两句话会打架，用户分不清哪句是现在。

        两次渲染唯一的区别是"手走了 3 秒"（会触发教练提示）：有对齐提示时两者
        必须一模一样（教练提示被让位），没有对齐提示时必须明显不同（它在画）。
        """
        def stage(hand_age_s: float) -> np.ndarray:
            view = _practice_view(hand_age_s=hand_age_s)
            return view.frame(now=1.0)

        band = (slice(_practice_view().panel_y + SCORE_TOP + 36,
                      _practice_view().panel_y + SCORE_TOP + 62),
                slice(PANEL_X + 300, PANEL_X + 740))
        quiet = float(np.abs(stage(0.2)[band].astype(int) - stage(3.0)[band].astype(int)).mean())
        self.assertGreater(quiet, 2.0, msg="教练提示本来就该画在这里，否则这个对照没意义")

        def with_notice(hand_age_s: float) -> np.ndarray:
            view = _practice_view(hand_age_s=hand_age_s)
            view.start_latency_check(1000.0)
            return view.frame(now=1000.03)

        diff = float(np.abs(with_notice(0.2)[band].astype(int)
                            - with_notice(3.0)[band].astype(int)).mean())
        self.assertLess(diff, 0.5, msg="对齐提示与教练提示叠在同一行上了")


if __name__ == "__main__":
    unittest.main()
