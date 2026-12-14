"""长曲目的三个视图（第 14 轮）：乐谱格滚动、结算表排序、节拍分析筛选。

第 27 轮把 MIDI 曲目接进曲库后，§24.8 留了一条边界："长曲目在界面上只看得到
一部分——乐谱格一页 18 个音（翻页）、结算表 18 行、教学分析表前 16 处"。本轮把
这三处都改成"跟着当前进度走 + 说清还有多少"（乐谱格那半句其实不准确：翻页从没丢过
**当前**音，丢的是**下一个**音与"不整页跳"；结算表与教学表才是真的按音序截断，
错音可能被截掉）：

| 视图 | 第 27 轮 | 第 14 轮 |
| --- | --- | --- |
| 乐谱格 | 整页翻页（`score_window`：18 音一页） | 滚动窗口（`score_view`）：当前待弹音停在第 4 格，左边留 3 个刚弹过的音 |
| 结算逐音表 | 前 18 行（音序） | 18 行按"值得看"排（错音 → 跳过 → 未完成 → 重试 → 一次对）+ 一行"另有 N 个" |
| 节拍分析 | 前 16 处（音序） | 16 处按"值得看"排（偏快/偏慢优先）+ 一行"共 N 处" |

本文件按五层钉住：

| 分组 | 钉的是什么 |
| --- | --- |
| ① 乐谱格窗口 | 首/中/尾三处的位置、第 19 音仍在视野里、窗口平滑（每次只挪一格）、4 份真 MIDI 逐音不离屏 |
| ② 游标 | `score_cursor_note` 的文案（"第 i/N 音"）、右侧预算（不压反馈文字）、只在长曲上出现 |
| ③ 短曲零影响 | 8 首内置曲 × 首/中/尾：乐谱格与第 27 轮的画法**逐像素相同**（冻结副本）；结算表仍是音序、没有"另有 N"那一行 |
| ④ 结算排序 | 错音→跳过→未完成→重试→一次对的次序；同档按音号；"另有 N 个…其中 M 个弹对"的计数；长曲仍 18 行 |
| ⑤ 节拍分析 | 短曲仍是全部 16 处（音序）；长曲偏快/偏慢优先；"共 N 处"那行的文案 |

无头、不出声：不建窗口、不点摄像头、不走声卡（只用 `PianoRenderer` 与纯函数）。
判定与阈值一个字符都没动（本文件也不碰 `src/core/`）。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.app.practice import (
    RESULT_ROWS, RESULT_ROW_STEP_LONG, SCORE_COLUMNS, SCORE_HEIGHT, SCORE_LEAD, SCORE_PAGE,
    SCORE_TOP, SONGS, Attempt, PracticeRound, Rhythm, Song, analyze_rhythm, practice_frame,
    result_category, result_frame, result_note_line, result_outcome, result_rows,
    score_cursor_note, score_page_note, score_view, score_window,
)
from src.app.render import (
    APP_BACKGROUND, HOVER, MUTED, SURFACE, TAP, WHITE, PianoRenderer, put_text, text_width,
)
from src.app.song_library import load_midi_songs
from src.app.teaching import (
    RHYTHM_LIMIT, RHYTHM_PER_COLUMN, rhythm_frame, rhythm_note, rhythm_rows,
)

ROOT = Path(__file__).resolve().parents[1]
CHARTS = ROOT / "assets" / "charts"
SUB_TITLE = "依次弹奏，按标注拍数留出间隔"
SUB_LINE = (SCORE_TOP + 40, SCORE_TOP + 56)     # 副标题那一行的像素范围（基线 +51）
UNDERLINE_ROW = SCORE_TOP + 62 + 41             # 当前音那条 TAP 色下划线
FEEDBACK_X = 520                                # 反馈文字从这一列起
# 副标题右沿 + 14 = 游标从哪起。写成常量断言一次，让"游标从哪起"只有一处可改。
NOTE_X = 28 + text_width(SUB_TITLE, .52) + 14
GREEN = (150, 218, 137)                         # `practice.py` 里"弹对了"的格子颜色


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


_RENDERER: PianoRenderer | None = None


def _renderer() -> PianoRenderer:
    """一个渲染器反复用：`PianoRenderer` 要建键盘布局与背景，没必要每项都建。"""
    global _RENDERER
    if _RENDERER is None:
        _RENDERER = PianoRenderer(_config())
    return _RENDERER


def _midi_songs() -> tuple:
    songs, note = load_midi_songs(CHARTS)
    if note:
        raise AssertionError(f"MIDI 曲库加载失败：{note}")
    return songs


def _synth_song(count: int, title: str = "测试长曲") -> Song:
    """n 个音的单音曲（键号 0…24 循环，每个 1 拍）：只为把窗口/排序的边界钉住。"""
    return Song(title, tuple(index % 25 for index in range(count)),
                tuple(1.0 for _ in range(count)), beats_per_bar=4)


def _trial(count: int, *, wrong=(), skipped=(), retried=(), unplayed=()) -> PracticeRound:
    """造一局已结束的练习：`wrong` 弹错没弹对、`skipped` 跳过、`retried` 重试后弹对、
    `unplayed` 没弹到，其余一次弹对。时间戳递增，所以节拍分析是"可靠"的那一档。"""
    trial = PracticeRound(_synth_song(count))
    trial.index = count
    trial.finished = True
    for index in range(count):
        attempt = trial.attempts[index]
        if index in wrong:
            attempt.wrong_count = 2
        elif index in skipped:
            attempt.skipped = True
        elif index in retried:
            attempt.wrong_count = 1
            attempt.correct_at = 100.0 + index
        elif index in unplayed:
            continue
        else:
            attempt.correct_at = 100.0 + index
    trial.score = sum(1 for attempt in trial.attempts if attempt.correct_at is not None)
    return trial


def _canvas(renderer, trial) -> np.ndarray:
    """`practice_frame` 整幅画布（坐标全是绝对的，与实现里那套 y 一致）。"""
    return practice_frame(renderer, trial, None, None, 0.0, renderer.shortcuts)


def _band(renderer, trial) -> np.ndarray:
    """整幅画布上那一条成绩带（y=119…275）。"""
    return _canvas(renderer, trial)[SCORE_TOP:SCORE_TOP + SCORE_HEIGHT]


def _box(renderer, trial) -> np.ndarray:
    """与整幅画布同宽的画布，只画成绩带那一段：`_legacy_band` 用它拼冻结副本。

    高度取 `SCORE_TOP + SCORE_HEIGHT`——成绩带上所有字的基线都是**整幅画布的
    绝对 y**（`practice_frame` 是先拼接再画字），照抄才能逐像素对上。
    """
    return np.full((SCORE_TOP + SCORE_HEIGHT, renderer.background.shape[1], 3),
                   APP_BACKGROUND, dtype=np.uint8)


def _legacy_band(renderer, trial) -> np.ndarray:
    """**第 27 轮的 band 画法（冻结副本）**：短曲"零影响"就是拿它逐像素比。

    冻的是"改动前那段代码原样"，不是"现在这段代码的等价写法"——所以这里继续用
    `score_window`（整页窗口）与 `score_page_note`（整页说明），正是当年界面用的
    两个函数。要是本轮把短曲的画法改动了一点（多一个字、挪一个像素），这里就对不上。
    """
    canvas = _box(renderer, trial)
    put_text(canvas, trial.song.title, 28, SCORE_TOP + 28, .68, WHITE, 2)
    put_text(canvas, SUB_TITLE, 28, SCORE_TOP + 51, .52, MUTED)
    page_note = score_page_note(len(trial.song.pitches), trial.index)
    if page_note:
        put_text(canvas, page_note, NOTE_X, SCORE_TOP + 51, .46, MUTED)
    meter = getattr(trial, "beats_per_bar", None)
    if meter:
        label = f"· {meter} 拍/小节"
        x = NOTE_X + text_width(page_note, .46) + 14 if page_note else NOTE_X
        put_text(canvas, label, x, SCORE_TOP + 51, .46, MUTED)
    total = len(trial.song.pitches)
    start, stop = score_window(total, trial.index)
    chords = trial.song.chords
    for index in range(start, stop):
        key, beats = trial.song.pitches[index], trial.song.beats[index]
        row, col = divmod(index - start, SCORE_COLUMNS)
        x, y = 28 + col * 81, SCORE_TOP + 62 + row * 44
        attempt = trial.attempts[index]
        color = TAP if index == trial.index else GREEN if attempt.correct_at is not None else MUTED
        if index == trial.index:
            cv2.rectangle(canvas, (x - 3, y), (x + 69, y + 41), SURFACE, cv2.FILLED)
            cv2.line(canvas, (x - 3, y + 41), (x + 69, y + 41), TAP, 2)
        put_text(canvas, renderer.names[key], x + 5, y + 16, .5, color, 1)
        put_text(canvas, f"{beats:g} 拍", x + 5, y + 34, .42, color)
        if index in chords:
            put_text(canvas, "和弦", x + 40, y + 16, .38, HOVER)
    return canvas[SCORE_TOP:]


def _underline_columns(canvas) -> np.ndarray:
    """成绩带里"当前待弹音"那条 TAP 色下划线的列号（`UNDERLINE_ROW` 起两行）。"""
    strip = canvas[UNDERLINE_ROW:UNDERLINE_ROW + 2, :].astype(int)
    hit = (np.abs(strip - np.array(TAP)) <= 2).all(axis=2).any(axis=0)
    return np.where(hit)[0]


def _ink_columns(canvas, rows, columns) -> np.ndarray:
    """某个矩形里"有字"的列号（与背景差得超过 6 就算有墨）。"""
    top, bottom = rows
    left, right = columns
    block = canvas[top:bottom, left:right].astype(int)
    return np.where((np.abs(block - np.array(APP_BACKGROUND)).max(axis=2) > 6).any(axis=0))[0]


# ---------------------------------------------------------------------------
# ① 乐谱格：滚动窗口
# ---------------------------------------------------------------------------

class ScoreViewTest(unittest.TestCase):
    """长曲的乐谱格窗口：当前音永远在视野里，每次只挪一格。"""

    def test_first_note_sits_at_the_left_edge(self) -> None:
        self.assertEqual(score_view(107, 0), (0, SCORE_PAGE))
        self.assertEqual(score_view(107, SCORE_LEAD), (0, SCORE_PAGE))

    def test_middle_note_keeps_three_played_notes_behind_it(self) -> None:
        start, stop = score_view(107, 50)
        self.assertEqual((start, stop), (47, 65))
        self.assertEqual(stop - start, SCORE_PAGE)
        self.assertEqual(50 - start, SCORE_LEAD, msg="当前音没停在第 4 格")

    def test_last_note_window_is_clamped_to_the_tail(self) -> None:
        start, stop = score_view(107, 106)
        self.assertEqual((start, stop), (89, 107))
        self.assertEqual(stop - start, SCORE_PAGE)
        self.assertEqual(stop, 107)
        # 弹完之后（`index == total`，成绩带还会停一会儿）画面不许空掉。
        self.assertEqual(score_view(107, 107), (89, 107))

    def test_the_19th_note_is_still_in_view_and_nothing_jumps_a_page(self) -> None:
        """这一条就是缺陷本体：第 19 音（index 18）必须看得见，而且不能整页跳。"""
        start, stop = score_view(107, 18)
        self.assertLessEqual(start, 18)
        self.assertGreater(stop, 18, msg="第 19 音跑到窗口外了")
        self.assertEqual(start, 15)
        self.assertNotEqual(start, score_window(107, 18)[0],
                            msg="还按整页对齐，说明滚动窗口没接上")
        # 从第 18 音到第 19 音，窗口只挪一格（整页翻的话会挪 18 格）。
        self.assertEqual(score_view(107, 19)[0] - start, 1)

    def test_every_note_of_every_midi_chart_stays_in_view(self) -> None:
        songs = _midi_songs()
        self.assertEqual(len(songs), 4)
        for song in songs:
            total = len(song.pitches)
            previous = None
            for index in range(total):
                start, stop = score_view(total, index)
                self.assertLessEqual(start, index, msg=f"{song.title} 第 {index + 1} 音在窗口左边外")
                self.assertGreater(stop, index, msg=f"{song.title} 第 {index + 1} 音在窗口右边外")
                self.assertLessEqual(stop - start, SCORE_PAGE)
                self.assertLessEqual(stop, total)
                if previous is not None:
                    self.assertIn(start - previous, (0, 1),
                                  msg=f"{song.title} 第 {index + 1} 音处窗口跳了 {start - previous} 格")
                previous = start

    def test_short_songs_never_scroll(self) -> None:
        for song in SONGS:
            total = len(song.pitches)
            self.assertLessEqual(total, SCORE_PAGE)
            for index in range(total + 1):
                self.assertEqual(score_view(total, index), (0, total))
                self.assertEqual(score_view(total, index), score_window(total, index))

    def test_the_current_note_is_underlined_where_the_window_says(self) -> None:
        """像素层：第 19 音的下划线落在第 4 格（col 3），不是第一格。"""
        renderer = _renderer()
        song = _midi_songs()[3]                     # 欢乐颂（双声部）：107 音
        trial = PracticeRound(song)
        trial.index = 18
        columns = _underline_columns(_canvas(renderer, trial))
        self.assertGreater(columns.size, 0, msg="当前音没画出来")
        left = 28 + (18 - 15) * 81 - 3              # 下划线从格子左边 -3 起，宽 72
        self.assertGreaterEqual(int(columns.min()), left - 2)
        self.assertLessEqual(int(columns.max()), left + 72 + 2)
        trial.index = 0
        first = _underline_columns(_canvas(renderer, trial))
        self.assertGreaterEqual(int(first.min()), 25 - 2)
        self.assertLessEqual(int(first.max()), 25 + 72 + 2)


# ---------------------------------------------------------------------------
# ② 游标："第 i/N 音"
# ---------------------------------------------------------------------------

class CursorLabelTest(unittest.TestCase):
    """那一行字说什么、会不会压到反馈文字、短曲上有没有。"""

    def test_the_label_says_where_you_are(self) -> None:
        self.assertEqual(score_cursor_note(107, 0), "第 1/107 音")
        self.assertEqual(score_cursor_note(107, 18), "第 19/107 音")
        self.assertEqual(score_cursor_note(107, 106), "第 107/107 音")
        self.assertEqual(score_cursor_note(107, 107), "第 107/107 音", msg="弹完停在最后一个音上")

    def test_the_label_fits_before_the_feedback_text(self) -> None:
        for song in (*SONGS, *_midi_songs()):
            round_ = PracticeRound(song)
            label = score_cursor_note(len(song.pitches), round_.index)
            x = NOTE_X
            if label:
                self.assertEqual(label, f"第 1/{len(song.pitches)} 音")
                x += text_width(label, .46) + 14
            meter = f"· {round_.beats_per_bar} 拍/小节"
            self.assertGreaterEqual(x, NOTE_X)
            self.assertLess(x + text_width(meter, .46), FEEDBACK_X,
                            msg=f"{song.title} 的游标+拍号压到反馈文字了")

    def test_short_songs_have_no_label(self) -> None:
        for song in SONGS:
            self.assertEqual(score_cursor_note(len(song.pitches), 0), "")
            self.assertEqual(score_cursor_note(len(song.pitches), 5), "")
            self.assertEqual(score_page_note(len(song.pitches), 5), "")

    def test_the_label_is_drawn_for_long_songs_and_absent_for_short_ones(self) -> None:
        """长曲副标题右边 = 游标 + 拍号；短曲只有拍号（宽度对得上就说明没多画字）。"""
        renderer = _renderer()
        meter = text_width("· 4 拍/小节", .46)
        long_trial = PracticeRound(_midi_songs()[3])
        long_trial.index = 18
        drawn = _ink_columns(_canvas(renderer, long_trial), SUB_LINE, (NOTE_X, FEEDBACK_X))
        self.assertGreater(drawn.size, 0, msg="长曲副标题右边没有游标")
        self.assertGreater(int(drawn.max()) - int(drawn.min()), meter + 20,
                           msg="长曲那里只有拍号（游标没画）")
        short_trial = PracticeRound(SONGS[0])
        short_trial.index = 5
        only_meter = _ink_columns(_canvas(renderer, short_trial), SUB_LINE, (NOTE_X, FEEDBACK_X))
        self.assertGreater(only_meter.size, 0, msg="拍号该还在")
        self.assertLessEqual(int(only_meter.max()) - int(only_meter.min()), meter + 4,
                             msg="短曲不该多出那几个像素")


# ---------------------------------------------------------------------------
# ③ 短曲零影响：冻结副本 + 音序
# ---------------------------------------------------------------------------

class ShortSongSnapshotTest(unittest.TestCase):
    """内置 8 首：乐谱格逐像素等于第 27 轮的画法，结算表仍是音序。"""

    def test_short_song_band_matches_the_round_27_drawing(self) -> None:
        renderer = _renderer()
        for song in SONGS:
            total = len(song.pitches)
            for index in (0, total // 2, total - 1):
                trial = PracticeRound(song)
                trial.index = index
                # 弹过的音标绿：把"格子颜色"也一起冻住（决定颜色的分支不止一处）。
                for done in range(index):
                    trial.attempts[done].correct_at = 10.0 + done
                self.assertTrue(
                    np.array_equal(_band(renderer, trial), _legacy_band(renderer, trial)),
                    msg=f"{song.title} 第 {index + 1} 音处乐谱格与第 27 轮不一样了")

    def test_short_song_table_keeps_note_order(self) -> None:
        for song in SONGS:
            trial = PracticeRound(song)
            trial.finish()
            rows = result_rows(trial, RESULT_ROWS)
            self.assertEqual(rows, list(range(len(song.pitches))),
                             msg=f"{song.title} 的逐音表被排序了（短曲该按音序）")
            self.assertEqual(result_note_line(trial, rows), "")

    def test_short_song_table_order_does_not_move_when_a_note_is_wrong(self) -> None:
        """14 音的小星星：把第 6 音弹错，序号/目标音/拍数那三列一个像素都不许动。"""
        renderer = _renderer()
        total = len(SONGS[0].pitches)
        wrong_here = _trial(total, wrong=(5,), unplayed=tuple(range(6, total)))
        wrong_there = _trial(total, wrong=(6,), unplayed=tuple(range(7, total)))
        here, there = result_frame(renderer, wrong_here), result_frame(renderer, wrong_there)
        columns = (48, 350)                       # 序号 / 目标音 / 拍数（弹奏结果在 358 起）
        rows = (243, 243 + total * 31)
        self.assertTrue(np.array_equal(here[rows[0]:rows[1], columns[0]:columns[1]],
                                       there[rows[0]:rows[1], columns[0]:columns[1]]),
                        msg="短曲的逐音表被排序了：错音跑到第一行去了")

    def test_short_song_table_has_no_trailing_note_line(self) -> None:
        renderer = _renderer()
        for song in SONGS:
            trial = PracticeRound(song)
            trial.finish()
            canvas = result_frame(renderer, trial)
            total = len(song.pitches)
            top = 243 + total * 31
            self.assertLessEqual(top + 14, canvas.shape[0], msg="这条断言的位置出了画布")
            self.assertLess(float(canvas[top:top + 14, 48:732].std()), 1.0,
                            msg=f"{song.title} 多画了一行说明（短曲不该有）")


# ---------------------------------------------------------------------------
# ④ 结算逐音表：错音优先 + "另有 N 个"
# ---------------------------------------------------------------------------

class ResultOrderTest(unittest.TestCase):
    def test_wrong_notes_come_first_then_skipped_then_correct(self) -> None:
        trial = _trial(40, wrong=(25,), skipped=(30,), retried=(35,), unplayed=(38, 39))
        rows = result_rows(trial, RESULT_ROWS)
        self.assertEqual(len(rows), RESULT_ROWS)
        self.assertEqual(rows[:5], [25, 30, 38, 39, 35],
                         msg="次序该是 未弹对 → 已跳过 → 未完成 → 重试后弹对")
        self.assertEqual(rows[5:], list(range(13)), msg="同档里仍按音号")

    def test_every_wrong_note_is_listed_when_they_all_fit(self) -> None:
        wrong = (3, 7, 11)
        rows = result_rows(_trial(107, wrong=wrong), RESULT_ROWS)
        self.assertEqual(len(rows), 18)
        self.assertEqual(rows[:3], list(wrong))
        self.assertEqual(rows[3:6], [0, 1, 2],
                         msg="补满的那几个该是音序里最靠前的弹对的音")

    def test_the_hidden_count_and_how_many_are_correct(self) -> None:
        # 20 个音弹错 > 18 行：连错音都列不全，于是"其中多少个弹对"才有话可说。
        trial = _trial(40, wrong=tuple(range(20)))
        rows = result_rows(trial, RESULT_ROWS)
        self.assertEqual(rows, list(range(18)))
        self.assertEqual(result_note_line(trial, rows),
                         "… 错音优先；另有 22 个音未逐条列出（其中 20 个弹对），共 40 音")

    def test_all_hidden_being_correct_is_said_in_one_breath(self) -> None:
        trial = _trial(107, wrong=(5,))
        rows = result_rows(trial, RESULT_ROWS)
        self.assertEqual(rows[0], 5)
        self.assertEqual(result_note_line(trial, rows),
                         "… 错音优先；另有 89 个音都弹对了，未逐条列出（共 107 音）")

    def test_long_tables_still_stop_at_eighteen_rows(self) -> None:
        for song in _midi_songs():
            trial = PracticeRound(song)
            trial.finish()
            rows = result_rows(trial, RESULT_ROWS)
            self.assertEqual(rows, list(range(RESULT_ROWS)),
                             msg=f"{song.title} 一处错音都没有时，该退回音序")
        self.assertEqual(RESULT_ROW_STEP_LONG, 26)

    def test_the_wrong_note_is_drawn_on_the_first_row(self) -> None:
        """像素层：把第 26 音弹错，表格第一行跟着变（长曲才这样；短曲见上一组）。"""
        renderer = _renderer()
        wrong = _trial(40, wrong=(25,))
        clean = _trial(40)
        self.assertEqual(result_rows(wrong, RESULT_ROWS)[0], 25)
        self.assertEqual(result_rows(clean, RESULT_ROWS)[0], 0)
        first_row = (232, 254)
        broken = result_frame(renderer, wrong)
        whole = result_frame(renderer, clean)
        self.assertFalse(np.array_equal(broken[first_row[0]:first_row[1], 48:732],
                                        whole[first_row[0]:first_row[1], 48:732]),
                         msg="错音没被顶到第一行")
        self.assertGreater(float(broken[first_row[0]:first_row[1], 48:732].std()), 1.0)

    def test_the_outcome_wording_is_the_round_27_wording(self) -> None:
        """排序变了，印出来的字一个都没变（改了字就是改了结算页）。"""
        self.assertEqual(result_outcome(Attempt(correct_at=1.0)), "正确")
        self.assertEqual(result_outcome(Attempt(correct_at=1.0, wrong_count=2)),
                         "正确（重试 2 次）")
        self.assertEqual(result_outcome(Attempt(skipped=True)), "已跳过")
        self.assertEqual(result_outcome(Attempt(wrong_count=1)), "未弹对")
        self.assertEqual(result_outcome(Attempt()), "未完成")

    def test_each_tier_matches_the_word_it_prints(self) -> None:
        """排序档位与显示文字同源：不许出现"标着已跳过却被当成错音排前面"。"""
        pairs = (
            (Attempt(wrong_count=1), "未弹对"),
            (Attempt(skipped=True), "已跳过"),
            (Attempt(), "未完成"),
            (Attempt(correct_at=1.0, wrong_count=3), "正确（重试 3 次）"),
            (Attempt(correct_at=1.0), "正确"),
        )
        ranks = [result_category(attempt) for attempt, _ in pairs]
        self.assertEqual(ranks, sorted(ranks), msg="档位顺序与这里的次序对不上")
        self.assertEqual(len(set(ranks)), len(ranks), msg="两档撞在一起了")
        for attempt, word in pairs:
            self.assertEqual(result_outcome(attempt), word)


# ---------------------------------------------------------------------------
# ⑤ 节拍分析：最值得看的 16 处
# ---------------------------------------------------------------------------

class RhythmRowsTest(unittest.TestCase):
    def test_short_songs_list_every_step_in_order(self) -> None:
        for song in SONGS:
            trial = PracticeRound(song)
            for index in range(len(song.pitches)):
                trial.attempts[index].correct_at = 10.0 + index
            report = analyze_rhythm(song, trial.attempts)
            total = len(song.beats) - 1
            self.assertEqual(rhythm_rows(report, total), list(range(total)))
            self.assertEqual(rhythm_note(total, total, 0, 0), "")
        self.assertEqual(RHYTHM_LIMIT, RHYTHM_PER_COLUMN * 2)

    def test_off_tempo_steps_come_first(self) -> None:
        report = Rhythm(None, {2: "稳定", 5: "偏慢", 9: "偏快"}, True)
        rows = rhythm_rows(report, 30)
        self.assertEqual(len(rows), RHYTHM_LIMIT)
        self.assertEqual(rows[:2], [5, 9], msg="偏快/偏慢该排在前面（同档按序号）")
        self.assertEqual(rows[2], 2)
        self.assertEqual(rows[3:], [0, 1, 3, 4, 6, 7, 8, 10, 11, 12, 13, 14, 15],
                         msg="剩下的按序号补满")

    def test_the_note_line_says_how_many_steps_there_really_are(self) -> None:
        self.assertEqual(rhythm_note(106, 16, 5, 7),
                         "… 共 106 处间隔，只列出最值得看的 16 处（5 处偏快 · 7 处偏慢优先）")
        self.assertEqual(rhythm_note(16, 16, 0, 0), "")

    def test_the_note_line_is_drawn_only_for_long_songs(self) -> None:
        """像素层：长曲表下多一行，短曲表下没有。"""
        renderer = _renderer()
        line_y = 265 + RHYTHM_PER_COLUMN * 44
        rows = (line_y - 12, line_y + 4)
        long_lesson = PracticeRound(_midi_songs()[0])        # 奇异恩典：98 音
        for index in range(len(long_lesson.song.pitches)):
            long_lesson.attempts[index].correct_at = 10.0 + index
        long_lesson.index = len(long_lesson.song.pitches)
        long_frame = rhythm_frame(renderer, long_lesson)
        self.assertGreater(_ink_columns(long_frame, rows, (48, 732)).size, 0,
                           msg="长曲的节拍分析表下没有说明")
        short_lesson = PracticeRound(SONGS[4])               # 划船歌：17 音 = 16 处
        for index in range(len(short_lesson.song.pitches)):
            short_lesson.attempts[index].correct_at = 10.0 + index
        short_lesson.index = len(short_lesson.song.pitches)
        short_frame = rhythm_frame(renderer, short_lesson)
        self.assertEqual(_ink_columns(short_frame, rows, (48, 732)).size, 0,
                         msg="短曲不该有那行说明")


if __name__ == "__main__":
    unittest.main()
