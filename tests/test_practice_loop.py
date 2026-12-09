"""练习页的节拍器与 A-B 循环（第 18 轮）。

前 17 轮把练习页做成了"弹对一个、进下一个"的闭环，但那里既没有时间参考（"1 拍/2 拍"
只是一个标签），也不能只练一小段。这一轮加两样东西，两样都**默认关**：

1. **节拍器**：拍点由界面帧循环推进（不在音频线程里排计划，见 `Metronome` 的
   文档字符串），只走 sound 接口发声，**不喂 Judge、不写 attempts、不碰分数**；
2. **A-B 循环**：A/B 都是"当前待弹音的下标"，弹到 B 之后下一次 advance 回到 A，
   成绩不清零，只把 `loop_count` 加一。

本文件按六层钉住：

| 分组 | 钉的是什么 |
| --- | --- |
| ① 默认关 | 不开节拍器 / 不开循环时，sound 调用 0 次、attempts 全是空 Attempt、index/score/finished 全不变 |
| ② 帧推进 | 拍数与标称网格对得上、每声 ≤1 帧量化、**不累积漂移**；BPM 改了拍数按比例变 |
| ③ 重音 | 每 4 拍一个重音（不同键号），`beats_per_bar` 改了跟着变；调档步进 5、夹在 40~200 |
| ④ 循环 | 弹到 B 回 A、不设 B 无效、A>B 夹紧、score/attempts 不清空、loop_count 递增 |
| ⑤ 旧行为 | 不开循环时的轨迹与第 17 轮**逐位一致**（硬编码的旧行为快照） |
| ⑥ 布局 | 1440×900 / 1280×720 两种窗口下新按钮不越界、不压别的按钮、不挤动键盘 |

无头、不出声：声音一律走 `tools.night.render_pages.StubSound`（只记键号）。
"""

from __future__ import annotations

import json
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
import unittest

import numpy as np

from src.app.camera_play import CameraSnapshot
from src.app.game_window import (
    BEAT_FLASH_FLOOR, CAMERA_BUTTON, HOME_BUTTON, LOOP_A_BUTTON, LOOP_B_BUTTON,
    LOOP_TOGGLE_BUTTON, METRONOME_BEAT_KEY_ID, METRONOME_BUTTON, METRONOME_KEY_ID,
    PANEL_X, PRACTICE_TOOL_BUTTONS, ROUND_BUTTON, SIDEBAR_LEFT, SKIP_BUTTON, STAGE_HEIGHT,
    STAGE_WIDTH, TEMPO_DOWN_BUTTON, TEMPO_UP_BUTTON, GameView, Viewport, contains,
)
from src.app.practice import (
    METRONOME_BEATS_PER_BAR, METRONOME_DEFAULT_BPM, METRONOME_MAX_BPM, METRONOME_MIN_BPM,
    METRONOME_STEP_BPM, SONGS, Attempt, Metronome, PracticeRound, clamp_bpm,
)
from src.app.render import PianoRenderer, text_width
from src.core.types import TapEvent
from tools.night.render_pages import StubSound, render_page

ROOT = Path(__file__).resolve().parents[1]
FRAME_STEP_S = 0.024        # 与 App 的 root.after(24, tick) 同一个帧间隔
SONG_INDEX = 0              # 小星星：14 个音、4/4
SCORE_BOX_LEFT = PANEL_X + 566   # 成绩盒左沿（practice.draw_score_counter 的 x）


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _renderer() -> PianoRenderer:
    return PianoRenderer(_config())


def _practice(*, camera: bool = False) -> GameView:
    """练习页（小星星），可选一只已标定的假相机（决定面板贴顶还是下移）。"""
    view = GameView(_renderer(), StubSound(), "home")
    view.open_library("practice")
    view.choose_song(SONG_INDEX)
    if camera:
        view.camera = SimpleNamespace(
            snapshot=CameraSnapshot("已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8),
                                    calibrated=True, hover=12, hand_age_s=.2),
            stop_event=SimpleNamespace(is_set=lambda: False),
            commands=SimpleQueue(), thread=SimpleNamespace(is_alive=lambda: True))
    return view


def _center(bounds):
    left, top, right, bottom = bounds
    return (left + right) // 2, (top + bottom) // 2


def _click(view: GameView, bounds, now: float):
    """按按钮中心点一下（走真鼠标那条 `click_practice_tools`），返回动作名。"""
    return view.click_practice_tools(_center(bounds), now)


def _advance_metronome(view: GameView, now: float, seconds: float) -> float:
    """按帧推进节拍器（`frame()` 每帧做的那一步），返回最后一帧的时刻。"""
    end = now + seconds
    while now + FRAME_STEP_S <= end + 1e-9:
        now += FRAME_STEP_S
        view.advance_metronome(now)
    return now


def _beats(metronome: Metronome, now: float, seconds: float) -> list[tuple[float, object]]:
    """按帧推进一个裸 Metronome，返回 (实际发声的帧时刻, Beat) 序列。"""
    fired = []
    end = now + seconds
    while now + FRAME_STEP_S <= end + 1e-9:
        now += FRAME_STEP_S
        fired.extend((now, beat) for beat in metronome.advance(now))
    return fired


def _tap(view: GameView, key: int, ts: float = 0.0) -> None:
    """弹第 key 号键（走 `accept_tap`，与摄像头/鼠标同一个入口）。"""
    view.accept_tap(TapEvent(ts, 1, key, .8, 1.0))


def _play_current(view: GameView, times: int = 1) -> None:
    """把当前待弹音弹对 `times` 遍（自动跟着 index 走）。"""
    for _ in range(times):
        _tap(view, view.practice.song.pitches[view.practice.index])


def _classic_trace(song) -> list[tuple]:
    """**旧行为快照**：不开循环时一整局的轨迹 `(index, score, finished, feedback)`。

    脚本固定（弹错一次 → 弹对三个 → 跳过 → 一路跳过到结束 → 结束后再弹一下），
    时间戳按下标递增，所以同样的输入永远给同样的轨迹。第 18 轮只是**追加**了
    A/B/looping 三个字段和一个分支，不开循环时必须与这条轨迹逐位相同。
    """
    practice = PracticeRound(song)
    trace: list[tuple] = []

    def step(action: str, key: int | None = None) -> None:
        if action == "skip":
            practice.skip()
        else:
            practice.tap(TapEvent(float(len(trace)), 1, key, .8, 1.0))
        trace.append((practice.index, practice.score, practice.finished, practice.feedback))

    step("tap", 3)                      # 第 1 音要 C4，故意弹 D4
    for key in (0, 0, 7):
        step("tap", key)
    step("skip")
    while not practice.finished:
        step("skip")
    step("tap", 0)                      # 已经 finished：什么都不该变
    return trace


def _overlap(first, second) -> bool:
    return not (first[2] < second[0] or second[2] < first[0]
                or first[3] < second[1] or second[3] < first[1])


# ---------------------------------------------------------------------------
# ① 默认关：不开就没有任何副作用
# ---------------------------------------------------------------------------

class DefaultOffTest(unittest.TestCase):
    def test_metronome_defaults_to_off_100_bpm_four_beats_per_bar(self) -> None:
        """"默认关闭"是这一轮的硬要求：第一次进练习页不该听到任何嘀声。"""
        view = _practice()
        self.assertFalse(view.metronome.running)
        self.assertEqual(view.metronome.bpm, METRONOME_DEFAULT_BPM)
        self.assertEqual(view.metronome.bpm, 100)
        self.assertEqual(view.metronome.beats_per_bar, METRONOME_BEATS_PER_BAR)
        self.assertEqual(view.metronome.beats_per_bar, 4)
        self.assertEqual(view.metronome.beat, 0)
        self.assertIsNone(view.metronome.fired_at)

    def test_off_metronome_never_calls_the_sound(self) -> None:
        """2.9 秒、120 帧的完整渲染路径走下来，sound 一次都不该被调用。"""
        view = _practice()
        now = 1000.0
        for _ in range(120):
            now += FRAME_STEP_S
            view.frame(now=now)
        self.assertGreater(now - 1000.0, 2.8)
        self.assertEqual(view.sound.played, [], msg="节拍器关着却在发声")

    def test_off_metronome_leaves_the_round_untouched(self) -> None:
        """同一段时间里 attempts 全是新建的空 Attempt，index/score/finished 不动。"""
        view = _practice()
        _advance_metronome(view, 1000.0, 2.9)
        practice = view.practice
        self.assertEqual(practice.index, 0)
        self.assertEqual(practice.score, 0)
        self.assertFalse(practice.finished)
        self.assertEqual(practice.attempts, [Attempt() for _ in SONGS[SONG_INDEX].pitches])
        self.assertEqual(practice.loop_count, 0)
        self.assertFalse(practice.looping)

    def test_sound_stays_silent_while_only_the_loop_is_on(self) -> None:
        """循环也不发声：只开关循环（不弹琴）时 sound 一次都不该多加。"""
        view = _practice()
        now = 1000.0
        _click(view, LOOP_A_BUTTON, now)
        _play_current(view, 2)                   # 这两下是"弹琴"，本来就会响
        _click(view, LOOP_B_BUTTON, now)
        _click(view, LOOP_TOGGLE_BUTTON, now)
        self.assertTrue(view.practice.looping)
        played = len(view.sound.played)
        _advance_metronome(view, now, 2.0)
        self.assertEqual(len(view.sound.played), played, msg="循环自己不该发声")


# ---------------------------------------------------------------------------
# ② 帧推进：拍数、间隔、比例
# ---------------------------------------------------------------------------

class FrameClockTest(unittest.TestCase):
    def test_frame_loop_drives_the_metronome(self) -> None:
        """真渲染路径 `frame()` 就是节拍来源：开 1.5 秒能数出 3 声。"""
        view = _practice()
        now = 1000.0
        self.assertTrue(view.toggle_metronome(now))
        for _ in range(62):                    # 62 × 24ms = 1.488s
            now += FRAME_STEP_S
            view.frame(now=now)
        self.assertEqual(len(view.sound.played), 3, msg="100 拍/分下 1.49 秒该响 3 声（0/0.6/1.2）")
        self.assertEqual(len(view.sound.played), view.metronome.beat)

    def test_beats_sit_on_the_nominal_grid_within_one_frame(self) -> None:
        """每一声最多晚一帧：实际发声时刻 ∈ [标称时刻, 标称时刻 + 一帧]。"""
        metronome = Metronome(bpm=100)
        metronome.start(0.0)
        fired = _beats(metronome, 0.0, 2.9)     # 标称 0 / .6 / 1.2 / 1.8 / 2.4
        self.assertEqual([beat.index for _, beat in fired], [0, 1, 2, 3, 4])
        for index, (at, _beat) in enumerate(fired):
            nominal = index * 0.6
            self.assertGreaterEqual(at, nominal - 1e-9)
            self.assertLessEqual(at, nominal + FRAME_STEP_S + 1e-9,
                                 msg=f"第 {index} 拍晚了超过一帧")

    def test_quantization_does_not_accumulate(self) -> None:
        """迟到的那一帧不会把后面的拍一起推后（网格是标称的，不是"上一声 + 间隔"）。

        刻意用 70 拍/分：间隔 0.857s 不是 24ms 帧的整数倍，一旦"从这一帧重新排下一拍"
        就会越走越晚——这是这个设计要挡住的唯一一种错法，用 100 拍/分（0.6s = 正好
        25 帧）试是试不出来的。
        """
        interval = 60 / 70
        metronome = Metronome(bpm=70)
        metronome.start(0.0)
        fired = _beats(metronome, 0.0, 9.0)     # 11 声，够看出是否越走越晚
        self.assertEqual([beat.index for _, beat in fired], list(range(11)))
        first = fired[0][0]
        for index, (at, _beat) in enumerate(fired):
            self.assertLessEqual(abs((at - first) - index * interval), FRAME_STEP_S + 1e-9,
                                 msg=f"第 {index} 拍已经累计偏了一帧以上")

    def test_tempo_change_scales_the_beat_count(self) -> None:
        """同样 5.88 秒：100 拍/分 10 声，50 拍/分 5 声（间隔成比例）。"""
        fast, slow = Metronome(bpm=100), Metronome(bpm=50)
        fast.start(0.0)
        slow.start(0.0)
        self.assertEqual(len(_beats(fast, 0.0, 5.88)), 10)
        self.assertEqual(len(_beats(slow, 0.0, 5.88)), 5)

    def test_dial_steps_by_five_and_clamps_to_40_200(self) -> None:
        """−/+ 一次 5 拍/分，夹在 40~200；非法配置值退回默认。"""
        view = _practice()
        self.assertEqual(_click(view, TEMPO_UP_BUTTON, 0.0), "tempo-up")
        self.assertEqual(view.metronome.bpm, 100 + METRONOME_STEP_BPM)
        self.assertEqual(_click(view, TEMPO_DOWN_BUTTON, 0.0), "tempo-down")
        self.assertEqual(view.metronome.bpm, 100)
        for _ in range(40):
            _click(view, TEMPO_UP_BUTTON, 0.0)
        self.assertEqual(view.metronome.bpm, METRONOME_MAX_BPM)
        for _ in range(60):
            _click(view, TEMPO_DOWN_BUTTON, 0.0)
        self.assertEqual(view.metronome.bpm, METRONOME_MIN_BPM)
        self.assertEqual(clamp_bpm("abc"), METRONOME_DEFAULT_BPM)
        self.assertEqual(clamp_bpm(9999), METRONOME_MAX_BPM)

    def test_a_stalled_frame_does_not_burst(self) -> None:
        """界面卡了 10 拍：只响 1 声（重新起拍），不是一帧炸出 10 声。"""
        metronome = Metronome(bpm=100)
        metronome.start(0.0)
        self.assertEqual(len(metronome.advance(0.0)), 1)      # 第一拍立刻响
        fired = metronome.advance(0.0 + 10 * 0.6)            # 卡了 6 秒
        self.assertEqual(len(fired), 1)
        self.assertEqual(fired[0].index, 1)
        # 重新起拍后仍然按 0.6 秒一拍走
        self.assertEqual(metronome.advance(6.5), [])
        self.assertEqual(len(metronome.advance(6.62)), 1)

    def test_metronome_goes_quiet_off_the_practice_page(self) -> None:
        """切到自由练习不再响；切回来按新锚点起拍，不会补发这一段。"""
        view = _practice()
        now = 1000.0
        view.toggle_metronome(now)
        now = _advance_metronome(view, now, 1.0)
        played = len(view.sound.played)
        self.assertGreaterEqual(played, 1)
        view.enter("free")
        now = _advance_metronome(view, now, 3.0)
        self.assertEqual(len(view.sound.played), played, msg="不在练习页还在响")
        view.choose_song(SONG_INDEX)                # 回到同一首，练习页
        self.assertEqual(view.page, "practice")
        before = len(view.sound.played)
        now = _advance_metronome(view, now, 0.7)
        self.assertEqual(len(view.sound.played) - before, 1,
                         msg="切回来该按新锚点起拍（0.7 秒一声），而不是补发之前的拍")

    def test_metronome_stops_when_the_round_finishes(self) -> None:
        """这一局结束（成绩表）就不再嘀：节拍器不该挂在结果页上吵。"""
        view = _practice()
        now = 1000.0
        view.toggle_metronome(now)
        view.practice.finish()
        now = _advance_metronome(view, now, 2.0)
        self.assertEqual(view.sound.played, [])
        self.assertTrue(view.practice.finished)


# ---------------------------------------------------------------------------
# ③ 重音：每小节第一拍
# ---------------------------------------------------------------------------

class AccentTest(unittest.TestCase):
    def test_accent_lands_on_every_fourth_beat(self) -> None:
        """4/4：第 0/4/8… 拍是重音（不同的键号），其余是弱拍。"""
        view = _practice()
        view.toggle_metronome(1000.0)
        _advance_metronome(view, 1000.0, 5.4)        # 0 ~ 5.4：9 声
        played = view.sound.played
        self.assertEqual(len(played), 10)
        self.assertEqual(played[0], METRONOME_KEY_ID, msg="第一拍该是重音")
        self.assertEqual([key == METRONOME_KEY_ID for key in played],
                         [index % 4 == 0 for index in range(10)])
        self.assertEqual(set(played), {METRONOME_KEY_ID, METRONOME_BEAT_KEY_ID})
        self.assertNotEqual(METRONOME_KEY_ID, METRONOME_BEAT_KEY_ID)

    def test_accent_follows_the_beats_per_bar_setting(self) -> None:
        """拍号改了重音跟着改（3/4 时是第 0/3/6 拍）。"""
        metronome = Metronome(bpm=120, beats_per_bar=3)
        metronome.start(0.0)
        accents = [beat.accent for _, beat in _beats(metronome, 0.0, 3.9)]
        self.assertEqual(len(accents), 8)            # 120 拍/分 = 0.5 秒一拍
        self.assertEqual(accents, [index % 3 == 0 for index in range(8)])

    def test_beats_per_bar_from_config(self) -> None:
        """配置里给 3 拍/小节就用 3；非法值退回 4/4。"""
        config = _config()
        view = GameView(_renderer(), StubSound(), "home", config=dict(config, ui={"metronome_bpm": 90, "metronome_beats_per_bar": 3}))
        self.assertEqual(view.metronome.beats_per_bar, 3)
        self.assertEqual(view.metronome.bpm, 90)
        broken = GameView(_renderer(), StubSound(), "home",
                          config=dict(config, ui={"metronome_bpm": "慢一点", "metronome_beats_per_bar": 0}))
        self.assertEqual(broken.metronome.bpm, METRONOME_DEFAULT_BPM)
        self.assertEqual(broken.metronome.beats_per_bar, METRONOME_BEATS_PER_BAR)


# ---------------------------------------------------------------------------
# ④ A-B 循环：语义与边界
# ---------------------------------------------------------------------------

class LoopTest(unittest.TestCase):
    def _looped(self, *, first: int, last: int) -> tuple[GameView, float]:
        """弹到第 first 个音设 A，再弹到第 last 个音设 B 并开循环。"""
        view = _practice()
        now = 1000.0
        _play_current(view, first)
        _click(view, LOOP_A_BUTTON, now)
        _play_current(view, last - first)
        _click(view, LOOP_B_BUTTON, now)
        self.assertEqual(_click(view, LOOP_TOGGLE_BUTTON, now), "loop-toggle")
        return view, now

    def test_loop_wraps_from_b_back_to_a_and_counts(self) -> None:
        """设 A=第 4 音、B=第 7 音，弹完 B 之后 index 回到 A，loop_count 加一。"""
        view, _now = self._looped(first=3, last=6)
        practice = view.practice
        self.assertEqual((practice.loop_a, practice.loop_b), (3, 6))
        self.assertTrue(practice.looping)
        self.assertEqual(practice.index, 6)
        _play_current(view)                      # 弹对 B → 回到 A
        self.assertEqual(practice.index, 3)
        self.assertEqual(practice.loop_count, 1)
        self.assertFalse(practice.finished)
        self.assertEqual(view.practice.loop_note(), "循环第 4~7 音 · 第 2 轮")

    def test_loop_needs_b_and_says_why(self) -> None:
        """只设 A 时开循环无效：报一句中文原因，边界一点不变（照旧弹到结束）。"""
        view = _practice()
        now = 1000.0
        _play_current(view, 3)
        _click(view, LOOP_A_BUTTON, now)
        _click(view, LOOP_TOGGLE_BUTTON, now)
        self.assertFalse(view.practice.looping)
        notice = view.latency_notice()
        self.assertEqual(len(notice), 1)
        self.assertIn("设 B", notice[0][0])
        # 循环无效 → 后面的推进与不设循环完全一样：一直弹到结束
        _play_current(view, len(view.practice.song.pitches) - 3)
        self.assertTrue(view.practice.finished)
        self.assertEqual(view.practice.score, len(view.practice.song.pitches))
        self.assertEqual(view.practice.loop_count, 0)

    def test_b_below_a_is_clamped_and_reported(self) -> None:
        """B 小于 A：夹到 A，并在成绩带上说清"夹到第几个音"。"""
        view = _practice()
        now = 1000.0
        _play_current(view, 5)                   # index = 5，设 A
        _click(view, LOOP_A_BUTTON, now)
        view.practice.index = 2                  # 构造一个"人已经退回去了"的输入
        _click(view, LOOP_B_BUTTON, now)
        self.assertEqual(view.practice.loop_b, 5)
        self.assertGreaterEqual(view.practice.loop_b, view.practice.loop_a)
        self.assertIn("夹到第 6 音", view.latency_notice()[0][0])

    def test_a_above_b_pulls_b_up(self) -> None:
        """A 越过 B：把 B 顶到 A（区间退化成这一个音），A ≤ B 恒成立。"""
        view = _practice()
        now = 1000.0
        _play_current(view, 2)
        _click(view, LOOP_B_BUTTON, now)         # B = 2
        view.practice.index = 5
        _click(view, LOOP_A_BUTTON, now)         # A = 5 > B
        practice = view.practice
        self.assertEqual(practice.loop_a, 5)
        self.assertEqual(practice.loop_b, 5)
        self.assertLessEqual(practice.loop_a, practice.loop_b)
        self.assertIn("夹到", view.latency_notice()[0][0])

    def test_loop_never_clears_score_or_attempts(self) -> None:
        """绕三圈：分数只增不减、attempts 不被重建、loop_count 一路递增。"""
        view, _now = self._looped(first=1, last=3)
        practice = view.practice
        score_before = practice.score
        self.assertEqual(score_before, 3)
        # attempts 是同一批对象（重建 = 这一局被偷偷重置了）
        attempts = list(practice.attempts)
        self.assertEqual([id(item) for item in practice.attempts],
                         [id(item) for item in attempts])
        for circle in range(1, 4):
            # 从 B 上弹一下 → 回到 A（loop_count +1），再把 A..B 弹回来
            _play_current(view, 3)
            self.assertEqual(practice.loop_count, circle)
            self.assertEqual(practice.index, 3, msg="一圈之后该停在 B 上")
            self.assertEqual(practice.score, score_before + 3 * circle)
            self.assertEqual([id(item) for item in practice.attempts],
                             [id(item) for item in attempts],
                             msg="attempts 被重建了：循环不该重置这一局")
        # 区间外的音（第 1 音）没被清空过
        self.assertIsNotNone(practice.attempts[0].correct_at)
        self.assertEqual(practice.attempts[0].wrong_count, 0)
        self.assertFalse(practice.finished)

    def test_loop_at_the_last_note_keeps_the_round_alive(self) -> None:
        """B 正好是最后一个音：开循环时反复练它，而不是直接进成绩表。"""
        pitches = SONGS[SONG_INDEX].pitches
        view, _now = self._looped(first=len(pitches) - 2, last=len(pitches) - 1)
        practice = view.practice
        _play_current(view)                      # 弹完最后一音
        self.assertFalse(practice.finished, msg="循环开着却被判成结束了")
        self.assertEqual(practice.index, len(pitches) - 2)

    def test_loop_off_still_finishes_at_the_last_note(self) -> None:
        """不开循环：与第 17 轮一致——弹完最后一个音就 finished，再弹不再计入。"""
        view = _practice()
        pitches = view.practice.song.pitches
        _play_current(view, len(pitches))
        self.assertTrue(view.practice.finished)
        self.assertEqual(view.practice.index, len(pitches))
        score = view.practice.score
        _tap(view, pitches[0])                   # finished 之后再弹：什么都不该变
        self.assertEqual(view.practice.score, score)
        self.assertEqual(view.practice.index, len(pitches))

    def test_restart_clears_the_loop(self) -> None:
        """「再弹一次」是重开一局：A/B/looping/loop_count 一起清掉。"""
        view, _now = self._looped(first=2, last=5)
        view.restart_practice()
        practice = view.practice
        self.assertIsNone(practice.loop_a)
        self.assertIsNone(practice.loop_b)
        self.assertFalse(practice.looping)
        self.assertEqual(practice.loop_count, 0)
        self.assertIsNone(practice.loop_range())
        self.assertEqual(practice.loop_note(), "")

    def test_loop_label_fits_the_score_band(self) -> None:
        """那句循环说明要放进成绩带标题行的左半边（反馈文字从 520px 起）。"""
        view, _now = self._looped(first=3, last=6)
        label = view.practice.loop_note()
        self.assertTrue(label)
        start = 28 + text_width(SONGS[SONG_INDEX].title, .68, 2) + 14
        self.assertLess(start + text_width(label, .52), 520, msg=f"压到反馈文字上了：{label}")
        self.assertLessEqual(sum(1 for char in label if not char.isascii()), 14)


# ---------------------------------------------------------------------------
# ⑤ 旧行为快照：不开循环时与第 17 轮逐位一致
# ---------------------------------------------------------------------------

class LegacySnapshotTest(unittest.TestCase):
    # 第 17 轮末（本轮改动前）实跑得到的轨迹，见 `_classic_trace` 的脚本。
    EXPECTED = (
        (0, 0, False, "音符不对，请重试"),
        (1, 1, False, "正确  +1"),
        (2, 2, False, "正确  +1"),
        (3, 3, False, "正确  +1"),
        (4, 3, False, "已跳过"),
        (5, 3, False, "已跳过"),
        (6, 3, False, "已跳过"),
        (7, 3, False, "已跳过"),
        (8, 3, False, "已跳过"),
        (9, 3, False, "已跳过"),
        (10, 3, False, "已跳过"),
        (11, 3, False, "已跳过"),
        (12, 3, False, "已跳过"),
        (13, 3, False, "已跳过"),
        (14, 3, True, "已跳过"),
        (14, 3, True, "已跳过"),
    )

    def test_classic_trace_is_bit_identical(self) -> None:
        """弹错/弹对/跳过/结束之后不再计入——四件事的轨迹逐位不变。"""
        self.assertEqual(_classic_trace(SONGS[SONG_INDEX]), list(self.EXPECTED))

    def test_loop_fields_default_off_and_present(self) -> None:
        """新字段只是**追加**：一开局 A/B 都是 None、looping 假、loop_count 0。"""
        practice = PracticeRound(SONGS[SONG_INDEX])
        self.assertIsNone(practice.loop_a)
        self.assertIsNone(practice.loop_b)
        self.assertFalse(practice.looping)
        self.assertEqual(practice.loop_count, 0)
        self.assertIsNone(practice.loop_range())
        self.assertEqual(practice.loop_note(), "")

    def test_advance_without_loop_is_the_old_increment(self) -> None:
        """裸 advance：index 一路加一，到末音时 finished。"""
        practice = PracticeRound(SONGS[SONG_INDEX])
        last = len(practice.song.pitches)
        for expected in range(1, last + 1):
            practice.advance()
            self.assertEqual(practice.index, expected)
            self.assertEqual(practice.finished, expected == last)


# ---------------------------------------------------------------------------
# ⑥ 布局与渲染（两种窗口）
# ---------------------------------------------------------------------------

class ToolbarLayoutTest(unittest.TestCase):
    def test_buttons_sit_in_the_strip_and_clear_every_other_control(self) -> None:
        """六个按钮都在控制条里、都在 controls() 里、互不重叠、也不压别人的按钮。"""
        for camera in (False, True):
            view = _practice(camera=camera)
            controls = view.controls()
            others = (HOME_BUTTON, SKIP_BUTTON, ROUND_BUTTON, CAMERA_BUTTON)
            for bounds in PRACTICE_TOOL_BUTTONS:
                self.assertIn(bounds, controls)
                left, top, right, bottom = bounds
                self.assertGreater(top, 82, msg=f"压到了上一行按钮：{bounds}")
                self.assertLessEqual(bottom, view.panel_y + 119 + 2,
                                     msg=f"压进成绩带正文：{bounds}")
                self.assertGreater(left, 300, msg=f"压到了「对齐节拍」：{bounds}")
                self.assertLess(right, SIDEBAR_LEFT, msg=f"挤到侧边栏下面：{bounds}")
                # 没开纸键时面板贴顶，这一行的右半是"得分"盒（x=736 起）
                self.assertLess(right, SCORE_BOX_LEFT, msg=f"压到得分盒：{bounds}")
                for other in others:
                    self.assertFalse(_overlap(bounds, other), msg=f"{bounds} 压到 {other}")
                self.assertTrue(contains(bounds, _center(bounds)))
            for index, first in enumerate(PRACTICE_TOOL_BUTTONS):
                for second in PRACTICE_TOOL_BUTTONS[index + 1:]:
                    self.assertFalse(_overlap(first, second), msg=f"{first} 与 {second} 重叠")

    def test_toolbar_only_exists_on_a_live_round(self) -> None:
        """成绩表那一屏没有这些按钮，点了也不响应。"""
        view = _practice()
        view.practice.finish()
        for bounds in PRACTICE_TOOL_BUTTONS:
            self.assertNotIn(bounds, view.controls())
            self.assertIsNone(view.click_practice_tools(_center(bounds), 1000.0))

    def test_click_returns_action_names(self) -> None:
        """六个按钮各自的动作名（真鼠标点击走的就是这条路）。"""
        view = _practice()
        names = ("metronome", "tempo-down", "tempo-up", "loop-a", "loop-b", "loop-toggle")
        got = [_click(view, bounds, 1000.0) for bounds in PRACTICE_TOOL_BUTTONS]
        self.assertEqual(got, list(names))
        self.assertFalse(view.click_practice_tools((0, 0), 1000.0))

    def test_two_viewports_draw_the_toolbar_and_keep_the_keyboard_still(self) -> None:
        """1440×900 与 1280×720：工具条真的画上去了，键盘一个像素都没被挤动。"""
        for size in ((1440, 900), (1280, 720)):
            viewport = Viewport.fit(*size)
            quiet = _practice()
            loud = _practice()
            now = 1000.0
            _click(loud, LOOP_A_BUTTON, now)
            _play_current(loud, 2)
            _click(loud, LOOP_B_BUTTON, now)
            _click(loud, LOOP_TOGGLE_BUTTON, now)
            loud.toggle_metronome(now)
            now = _advance_metronome(loud, now, 0.7)

            quiet_image, quiet_native = render_page(quiet, viewport, now)
            loud_image, loud_native = render_page(loud, viewport, now)
            for image in (quiet_image, loud_image):
                self.assertEqual(image.shape[:2], (viewport.height, viewport.width))
                self.assertGreater(float(image.std()), 5.0)

            # 工具条在原生舞台上的矩形，按 Viewport 的映射落到窗口像素里
            left, top, right, bottom = METRONOME_BUTTON
            x0 = viewport.x + left * viewport.width // STAGE_WIDTH
            x1 = viewport.x + right * viewport.width // STAGE_WIDTH
            y0 = viewport.y + top * viewport.height // STAGE_HEIGHT
            y1 = viewport.y + bottom * viewport.height // STAGE_HEIGHT
            self.assertGreater(x0, 0)
            self.assertLess(x1, viewport.width, msg=f"{size} 下工具条越出右边界")
            self.assertGreater(y0, 0)
            self.assertLess(y1, viewport.height, msg=f"{size} 下工具条越出下边界")
            strip = (slice(y0, y1), slice(x0, x1))
            diff = float(np.abs(loud_image[strip].astype(int)
                                - quiet_image[strip].astype(int)).mean())
            self.assertGreater(diff, 1.0, msg=f"{size} 下工具条没画出来")

            # 键盘（合并视图下是整块键床，含"待弹音"高亮）必须一模一样：
            # 循环只改了"第几个音"，而这里两局都停在第 3 个音上。
            self.assertEqual(quiet.keybed_rect(), loud.keybed_rect(),
                             msg="新按钮把键盘整体挤动了")
            left_edge, top_edge, right_edge, bottom_edge = loud.keybed_rect()
            keybed = (slice(top_edge, bottom_edge), slice(left_edge, right_edge))
            keybed_diff = float(np.abs(loud_native[keybed].astype(int)
                                       - quiet_native[keybed].astype(int)).mean())
            self.assertLess(keybed_diff, 1.0, msg="加按钮改变了键床上的像素")

    def test_beat_flash_stays_inside_the_metronome_button(self) -> None:
        """拍点的"闪"只发生在节拍器按钮里：亮的帧与静的帧，别处一个像素都不该变。"""
        view = _practice()
        view.toggle_metronome(1000.0)
        now = _advance_metronome(view, 1000.0, 1.5)
        self.assertGreaterEqual(view.metronome.beat, 3)
        # 取最后一拍做参照：刚响（点还亮着）与快要下一拍（已经暗回去）各渲一帧。
        fired = view.metronome.fired_at
        lit_at, quiet_at = fired + .03, fired + .58
        self.assertGreater(view.metronome.pulse(lit_at), .9)
        self.assertLess(view.metronome.pulse(quiet_at), .05)
        lit = view.frame(now=lit_at)
        quiet = view.frame(now=quiet_at)
        left, top, right, bottom = METRONOME_BUTTON
        button = (slice(top, bottom), slice(left, right))
        self.assertGreater(float(np.abs(lit[button].astype(int)
                                        - quiet[button].astype(int)).mean()), 1.0,
                           msg="这一拍在响时按钮没有任何变化")
        # 按钮左右两侧的邻居（速度读数 / − 号）不该跟着闪
        around = (slice(top, bottom), slice(LOOP_A_BUTTON[0], LOOP_A_BUTTON[2]))
        self.assertLess(float(np.abs(lit[around].astype(int)
                                     - quiet[around].astype(int)).mean()), .5)


if __name__ == "__main__":
    unittest.main()
