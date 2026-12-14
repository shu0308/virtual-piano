"""成绩历史（第 29 轮）：`config/user.json` 里的 `scores` + 结算页那一行。

第 16 轮把偏移/速度/视图存进了 `user.json`，第 29 轮加的是"这首曲子的最好成绩"。
它和那些项是同一类东西（本机状态、不参与判定），所以**不另写一套存储**，只加一个
白名单项。文件格式：

```json
"scores": {"小星星": {"best": 12, "plays": 3, "total": 14}}
```

`best` 是历史最高分（得分 = 正确音数），`plays` 是练了几次，`total` 是那一局的音数
（**曲子的版本标记**：音数不同 = 曲子改过，旧纪录作废）。

本文件按六层钉住：

| 分组 | 钉的是什么 |
| --- | --- |
| ① 记录规则 | 首次=1 次、破纪录换 best、平分不覆盖、更差不下降、`plays` 单调递增；`total` 变了重记 |
| ② 清理与容量 | 曲名 1~64 字（含中文与空格）、三个字段非负整数、坏条目整条丢、上限 50 条丢最早的 |
| ③ 往返 | 存盘能读回来；不抹掉别的键；手改坏的数据读出来是干净的；`DEFAULTS` 不被污染 |
| ④ 写入时机 | 弹完 / 跳完 / 点「结束练习」各记一次；同一局不重复；重开算新的一次；不落盘时只改内存 |
| ⑤ 展示 | `history_line` 的文案；结算页那一行画在"得分"行右半边、不越右边距、默认调用点逐位不变 |
| ⑥ 守卫 | 整份测试跑下来，仓库里那份 `config/user.json` 一个字节都没变 |

写盘全部指向 `tempfile.TemporaryDirectory()`（与 `test_user_settings.py` 同一套做法）。
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.app.game_window import PANEL_X, STAGE_HEIGHT, GameView, Viewport
from src.app.practice import (
    RESULT_HISTORY_SIZE, SONGS, PracticeRound, history_line, result_frame,
)
from src.app.render import APP_BACKGROUND, PianoRenderer, text_width
from src.core import user_settings as us
from src.core.types import TapEvent
from tools.night.render_pages import StubSound, render_page

ROOT = Path(__file__).resolve().parents[1]
REAL_USER_FILE = ROOT / "config" / "user.json"
BACKGROUND = np.array(APP_BACKGROUND)


def real_user_snapshot() -> tuple[bool, int, str]:
    """仓库里那份 `config/user.json` 的指纹：(存在?, 字节数, sha256)。

    与 `test_user_settings.py` / `test_settings_wiring.py` 同一条守卫：要守的是
    "测试不许往真实路径写"，不是"这个文件必须不存在"（真人跑过 App 就会有）。
    """
    if not REAL_USER_FILE.is_file():
        return (False, 0, "")
    data = REAL_USER_FILE.read_bytes()
    return (True, len(data), hashlib.sha256(data).hexdigest())


REAL_BEFORE = real_user_snapshot()


# ---------------------------------------------------------------------------
# 共用小工具
# ---------------------------------------------------------------------------

def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _renderer() -> PianoRenderer:
    return PianoRenderer(_config())


def _view(settings=None, *, settings_root=None, song: int = 0,
          mode: str = "practice") -> GameView:
    """按 `run_game` 的顺序建一个视图：出厂值打底 + 传入的覆盖层。"""
    config = _config()
    view = GameView(_renderer(), StubSound(), "home", config=config,
                    settings=settings, settings_root=settings_root)
    view.open_library(mode)
    view.choose_song(song)
    return view


def _play_through(view: GameView, *, correct: int | None = None) -> None:
    """弹完这一局：前 `correct` 个音弹对，剩下的跳过（默认全部弹对）。"""
    practice = view.practice
    pitches = practice.song.pitches
    limit = len(pitches) if correct is None else correct
    for pitch in pitches[:limit]:
        view.accept_tap(TapEvent(0.0, 1, pitch, .8, 1.0))
    for _ in range(len(pitches) - limit):
        view.skip_note()


def _ink_columns(image: np.ndarray, rows: tuple[int, int],
                 cols: tuple[int, int]) -> np.ndarray:
    """一块矩形里"不是背景色"的像素列号（相对 `cols[0]`）。"""
    region = image[rows[0]:rows[1], cols[0]:cols[1]]
    mask = (region != BACKGROUND).any(axis=2)
    return np.nonzero(mask.any(axis=0))[0]


class TempRootTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def saved(self) -> dict:
        return dict(us.load(self.root))


# ---------------------------------------------------------------------------
# ① 记录规则：纯函数 `record_score`
# ---------------------------------------------------------------------------

class RecordRuleTest(unittest.TestCase):
    """一局成绩怎么并进历史表。全是不带盘、不带界面的纯函数调用。"""

    def test_first_record_is_one_play_with_this_score(self) -> None:
        scores = us.record_score({}, "小星星", 11, 14)
        self.assertEqual(scores, {"小星星": {"best": 11, "plays": 1, "total": 14}})

    def test_a_better_score_becomes_the_new_best(self) -> None:
        scores = us.record_score({"小星星": {"best": 11, "plays": 1, "total": 14}},
                                 "小星星", 14, 14)
        self.assertEqual(scores["小星星"], {"best": 14, "plays": 2, "total": 14})

    def test_a_tie_keeps_the_best_and_only_counts_a_play(self) -> None:
        """平分不覆盖：12 分打了两次，best 还是 12，次数变 2。"""
        scores = us.record_score({"小星星": {"best": 12, "plays": 1, "total": 14}},
                                 "小星星", 12, 14)
        self.assertEqual(scores["小星星"], {"best": 12, "plays": 2, "total": 14})

    def test_a_worse_score_never_lowers_the_best(self) -> None:
        scores = {"小星星": {"best": 13, "plays": 4, "total": 14}}
        for points in (0, 3, 12):
            scores = us.record_score(scores, "小星星", points, 14)
        self.assertEqual(scores["小星星"], {"best": 13, "plays": 7, "total": 14})

    def test_plays_only_grows_and_best_only_climbs(self) -> None:
        """连弹 6 局（3 / 9 / 5 / 9 / 14 / 2 分）：次数单调 +1，best 单调不减。"""
        scores, plays_seen, best_seen = {}, [], []
        for points in (3, 9, 5, 9, 14, 2):
            scores = us.record_score(scores, "小星星", points, 14)
            plays_seen.append(scores["小星星"]["plays"])
            best_seen.append(scores["小星星"]["best"])
        self.assertEqual(plays_seen, [1, 2, 3, 4, 5, 6])
        self.assertEqual(best_seen, [3, 9, 9, 9, 14, 14])

    def test_changed_total_voids_the_old_record(self) -> None:
        """曲子改了（音数不同）→ 旧纪录作废、按第一次重记（这就是"版本标记"）。"""
        old = {"小星星": {"best": 13, "plays": 6, "total": 14}}
        scores = us.record_score(old, "小星星", 20, 107)
        self.assertEqual(scores["小星星"], {"best": 20, "plays": 1, "total": 107})

    def test_a_score_is_clamped_into_the_song_length(self) -> None:
        self.assertEqual(us.record_score({}, "小星星", 99, 14)["小星星"]["best"], 14)
        self.assertEqual(us.record_score({}, "小星星", -5, 14)["小星星"]["best"], 0)

    def test_recording_never_mutates_the_input_table(self) -> None:
        """纯函数：调用方手里的那份表（可能是设置里的对象）不能被就地改掉。"""
        original = {"小星星": {"best": 11, "plays": 1, "total": 14}}
        frozen = json.dumps(original, sort_keys=True)
        us.record_score(original, "小星星", 14, 14)
        us.record_score(original, "欢乐颂", 3, 15)
        self.assertEqual(json.dumps(original, sort_keys=True), frozen)

    def test_an_impossible_round_is_not_recorded(self) -> None:
        """曲名空/音数 0/得分为小数/曲名是 None：这一局不记，旧表原样（清理后）返回。"""
        old = {"小星星": {"best": 11, "plays": 1, "total": 14}}
        for title, points, total in (("", 5, 14), ("   ", 5, 14), (None, 5, 14),
                                     ("小星星", 5.5, 14), ("小星星", 5, 0),
                                     ("小星星", 5, None), ("小星星", True, 14)):
            with self.subTest(title=title, score=points, total=total):
                self.assertEqual(us.record_score(old, title, points, total), old)


# ---------------------------------------------------------------------------
# ② 清理与容量：坏数据进不来、表不会无限长
# ---------------------------------------------------------------------------

class CleanScoresTest(unittest.TestCase):
    def test_chinese_titles_and_spaces_are_valid_keys(self) -> None:
        for title in ("小星星", "欢乐颂（双声部）", "My Song", "玛丽 有只小羊羔"):
            with self.subTest(title=title):
                scores = us.record_score({}, title, 3, 13)
                self.assertIn(title, scores)

    def test_a_padded_title_is_stored_trimmed(self) -> None:
        scores = us.record_score({}, "  小星星  ", 3, 14)
        self.assertEqual(list(scores), ["小星星"])

    def test_title_length_is_bounded(self) -> None:
        self.assertIn("x" * us.SCORE_TITLE_MAX,
                      us.record_score({}, "x" * us.SCORE_TITLE_MAX, 1, 1))
        self.assertEqual(us.record_score({}, "x" * (us.SCORE_TITLE_MAX + 1), 1, 1), {})

    def test_broken_entries_are_dropped_whole(self) -> None:
        payload = {"scores": {
            "好的": {"best": 3, "plays": 2, "total": 9},
            "不是字典": [1, 2, 3],
            "缺字段": {"best": 3, "plays": 2},
            "小数分": {"best": 3.5, "plays": 2, "total": 9},
            "布尔分": {"best": True, "plays": 2, "total": 9},
            "零次": {"best": 0, "plays": 0, "total": 9},
            "零音": {"best": 0, "plays": 1, "total": 0},
            "": {"best": 1, "plays": 1, "total": 9},
            "x" * 65: {"best": 1, "plays": 1, "total": 9},
        }}
        clean = us.sanitize(payload)["scores"]
        self.assertEqual(list(clean), ["好的"])
        self.assertEqual(clean["好的"], {"best": 3, "plays": 2, "total": 9})

    def test_best_outside_the_song_length_is_clamped_not_dropped(self) -> None:
        """手改成 best=999 / best=-3 的旧文件只夹紧这一个数，不做整条丢弃（信息仍在）。"""
        clean = us.sanitize({"scores": {
            "太大": {"best": 999, "plays": 2, "total": 14},
            "负数": {"best": -3, "plays": 2, "total": 14},
        }})["scores"]
        self.assertEqual(clean["太大"], {"best": 14, "plays": 2, "total": 14})
        self.assertEqual(clean["负数"], {"best": 0, "plays": 2, "total": 14})

    def test_scores_must_be_an_object(self) -> None:
        for value in ([], "scores", 3, None):
            with self.subTest(value=value):
                self.assertEqual(us.sanitize({"scores": value}).get("scores"), None)

    def test_the_table_stops_at_fifty_entries(self) -> None:
        self.assertEqual(us.SCORE_ENTRIES_MAX, 50)
        scores = {}
        for index in range(us.SCORE_ENTRIES_MAX):
            scores = us.record_score(scores, f"曲目{index:02d}", 1, 5)
        self.assertEqual(len(scores), us.SCORE_ENTRIES_MAX, msg="不该从下面顶掉")
        for index in range(us.SCORE_ENTRIES_MAX, us.SCORE_ENTRIES_MAX + 5):
            scores = us.record_score(scores, f"曲目{index:02d}", 1, 5)
        self.assertEqual(len(scores), us.SCORE_ENTRIES_MAX)
        self.assertNotIn("曲目00", scores, msg="超上限要丢**最早**的那几条")
        self.assertIn("曲目54", scores)

    def test_re_recording_keeps_the_queue_position(self) -> None:
        """重记一首老曲子不该把它挪到队尾——“最早”是插入顺序，不是最后修改时间。"""
        scores = {}
        for index in range(us.SCORE_ENTRIES_MAX):
            scores = us.record_score(scores, f"曲目{index:02d}", 1, 5)
        scores = us.record_score(scores, "曲目00", 5, 5)      # 又练了一次老曲子
        self.assertEqual(list(scores)[0], "曲目00")
        scores = us.record_score(scores, "曲目新", 1, 5)
        self.assertNotIn("曲目00", scores, msg="重记之后它仍然是最早的那条")


# ---------------------------------------------------------------------------
# ③ 与 user_settings 的往返
# ---------------------------------------------------------------------------

class RoundTripTest(TempRootTest):
    def test_scores_survive_save_and_load(self) -> None:
        scores = us.record_score({}, "欢乐颂（双声部）", 100, 107)
        ok, reason = us.save(self.root, {"scores": scores})
        self.assertTrue(ok, msg=reason)
        self.assertEqual(us.load(self.root)["scores"], scores)

    def test_on_disk_they_sit_under_a_top_level_scores_key(self) -> None:
        us.save(self.root, {"scores": {"小星星": {"best": 12, "plays": 3, "total": 14}}})
        disk = json.loads(us.path_for(self.root).read_text(encoding="utf-8"))
        self.assertEqual(disk["_version"], us.VERSION)
        self.assertEqual(disk["scores"]["小星星"], {"best": 12, "plays": 3, "total": 14})

    def test_saving_scores_does_not_wipe_the_other_keys(self) -> None:
        us.save(self.root, {"offset_ms": 41.0, "practice.metronome_bpm": 88})
        us.save(self.root, {"scores": us.record_score({}, "小星星", 9, 14)})
        values = self.saved()
        self.assertEqual((values["offset_ms"], values["practice.metronome_bpm"]), (41.0, 88))
        self.assertEqual(values["scores"]["小星星"]["best"], 9)

    def test_a_hand_edited_table_is_read_back_clean(self) -> None:
        path = us.path_for(self.root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"scores": {
            "小星星": {"best": 12, "plays": 3, "total": 14},
            "坏的": {"best": "十二", "plays": 3, "total": 14},
            "太长的" + "y" * 80: {"best": 1, "plays": 1, "total": 1},
        }}, ensure_ascii=False), encoding="utf-8")
        self.assertEqual(self.saved()["scores"], {"小星星": {"best": 12, "plays": 3, "total": 14}})

    def test_load_hands_out_its_own_empty_table(self) -> None:
        """`DEFAULTS["scores"]` 是模块级的可变的空表：`load` 不能把同一个对象发出去。"""
        values = us.load(self.root)
        values["scores"]["小星星"] = {"best": 1, "plays": 1, "total": 1}
        self.assertEqual(us.DEFAULTS["scores"], {}, msg="出厂值被一次练习改掉了")

    def test_scores_are_one_whitelist_item(self) -> None:
        self.assertIn("scores", us.WHITELIST)
        self.assertEqual(us.DEFAULTS["scores"], {})
        self.assertEqual(tuple(us.DEFAULTS), us.WHITELIST)

    def test_reset_drops_the_history(self) -> None:
        us.save(self.root, {"scores": us.record_score({}, "小星星", 9, 14)})
        self.assertTrue(us.reset(self.root)[0])
        self.assertEqual(self.saved()["scores"], {})


# ---------------------------------------------------------------------------
# ④ 写入时机：结算入口只有一条，且每局只记一次
# ---------------------------------------------------------------------------

class SettleTest(TempRootTest):
    def test_playing_the_song_to_the_end_records_one_play(self) -> None:
        view = _view(settings_root=self.root)
        self.assertIsNone(view.score_history(), msg="还没弹就有纪录")
        _play_through(view)
        self.assertTrue(view.practice.finished)
        self.assertEqual(self.saved()["scores"],
                         {"小星星": {"best": 14, "plays": 1, "total": 14}})

    def test_one_round_can_only_be_settled_once(self) -> None:
        view = _view(settings_root=self.root)
        _play_through(view)
        self.assertEqual(view.settle_practice(), False)
        # 结算之后再敲一下（accept_tap 里的早退）也不该多记一次
        view.accept_tap(TapEvent(0.0, 1, view.practice.song.pitches[0], .8, 1.0))
        self.assertEqual(self.saved()["scores"]["小星星"]["plays"], 1)

    def test_skipping_the_last_note_records_the_round_once(self) -> None:
        view = _view(settings_root=self.root)
        for _ in view.practice.song.pitches:
            view.skip_note()
        self.assertTrue(view.practice.finished)
        self.assertEqual(view.settle_practice(), False)
        self.assertEqual(self.saved()["scores"]["小星星"],
                         {"best": 0, "plays": 1, "total": 14})

    def test_ending_the_round_early_records_the_partial_score(self) -> None:
        view = _view(settings_root=self.root)
        for pitch in view.practice.song.pitches[:9]:
            view.accept_tap(TapEvent(0.0, 1, pitch, .8, 1.0))
        view.finish_practice()
        self.assertEqual(self.saved()["scores"]["小星星"],
                         {"best": 9, "plays": 1, "total": 14})

    def test_a_restart_is_a_new_play_but_not_a_double_count(self) -> None:
        view = _view(settings_root=self.root)
        _play_through(view)
        view.restart_practice()
        self.assertFalse(view.practice.finished)
        self.assertIsNone(view.score_history(), msg="没结束的一局不该显示成绩历史")
        self.assertEqual(view.settle_practice(), False, msg="未结束的一局不该被记")
        self.assertEqual(self.saved()["scores"]["小星星"]["plays"], 1)
        _play_through(view)
        self.assertEqual(self.saved()["scores"]["小星星"]["plays"], 2,
                         msg="再弹一次就该是第 2 次练习")

    def test_a_better_second_round_raises_the_best(self) -> None:
        view = _view(settings_root=self.root)
        _play_through(view, correct=6)
        view.restart_practice()
        _play_through(view)
        self.assertEqual(self.saved()["scores"]["小星星"],
                         {"best": 14, "plays": 2, "total": 14})
        self.assertEqual(view.score_history(), (14, 2))

    def test_the_history_is_per_song(self) -> None:
        view = _view(settings_root=self.root)
        _play_through(view)
        view.choose_song(1)
        self.assertIsNone(view.score_history(), msg="换了曲子还显示上一首的最好成绩")
        _play_through(view, correct=4)
        scores = self.saved()["scores"]
        self.assertEqual(set(scores), {"小星星", "欢乐颂"})
        self.assertEqual(scores["欢乐颂"]["best"], 4)

    def test_without_a_settings_root_only_memory_changes(self) -> None:
        """`settings_root=None`（离屏渲染、测试）时一个字节都不写，但这一局照样能显示。"""
        view = _view()
        self.assertIsNone(view.settings_root)
        with mock.patch.object(us, "save", side_effect=AssertionError("不该写盘")):
            _play_through(view)
        self.assertEqual(view.score_history(), (14, 1))

    def test_a_failed_write_does_not_raise_and_keeps_the_session_working(self) -> None:
        view = _view(settings_root=self.root)
        with mock.patch.object(us, "save", return_value=(False, "磁盘满")):
            _play_through(view)
        self.assertEqual(view.score_history(), (14, 1), msg="写失败不该让这一局白练")

    def test_a_teaching_round_is_not_recorded(self) -> None:
        """教学页没有得分口径（只有弹对/弹错），不记"最好成绩"。"""
        view = _view(settings_root=self.root, mode="teaching")
        _play_through(view)
        self.assertTrue(view.practice.finished)
        self.assertEqual(view.settle_practice(), False)
        self.assertEqual(view.score_history(), None)
        self.assertEqual(self.saved()["scores"], {},
                         msg="教学页不该往成绩历史里写东西")


# ---------------------------------------------------------------------------
# ⑤ 展示：结算页右上那一行
# ---------------------------------------------------------------------------

class HistoryLineTest(unittest.TestCase):
    def test_the_first_round_says_so(self) -> None:
        self.assertEqual(history_line((6, 1), 14), "首次练习")

    def test_later_rounds_show_best_and_count(self) -> None:
        self.assertEqual(history_line((12, 3), 14), "最好成绩 12/14 · 第 3 次练习")

    def test_no_history_means_no_line(self) -> None:
        for history in (None, (), []):
            with self.subTest(history=history):
                self.assertEqual(history_line(history, 14), "")


class ResultFrameTest(unittest.TestCase):
    """像素断言：那一行画在"得分"行的右半边，不压正文、不越右边距。"""

    BAND = (82, 122)          # y=108 那一行文字的实际高度范围（92~110）留点余量
    RIGHT_EDGE = 780 - 48     # 与表格左右边距同一个数

    def setUp(self) -> None:
        self.renderer = _renderer()
        self.practice = PracticeRound(SONGS[0])
        self.practice.finish()
        self.practice.score = 12

    def test_the_line_lands_right_of_the_score_row(self) -> None:
        canvas = result_frame(self.renderer, self.practice, (12, 3))
        columns = _ink_columns(canvas, self.BAND, (420, 780))
        self.assertGreater(columns.size, 0, msg="右上那一行没画出来")
        left, right = 420 + int(columns.min()), 420 + int(columns.max())
        self.assertGreater(left, 400, msg=f"压到「得分」那一行：x={left}")
        self.assertLessEqual(right, self.RIGHT_EDGE, msg=f"越出右边距：x={right}")
        self.assertEqual((canvas.shape[1], self.RIGHT_EDGE), (780, 732))

    def test_the_line_fits_the_font_size_budget(self) -> None:
        width = text_width("最好成绩 107/107 · 第 12 次练习", RESULT_HISTORY_SIZE)
        self.assertLess(width, self.RIGHT_EDGE - 420,
                        msg="最长的那条读数会越过「得分」行")
        self.assertLessEqual(RESULT_HISTORY_SIZE, .78, msg="字号大过「得分」那一行")

    def test_callers_without_history_get_the_old_frame(self) -> None:
        """旧调用点（不给 history）一个像素都不变：新行只在有数据时才出现。"""
        plain = result_frame(self.renderer, self.practice)
        self.assertEqual(_ink_columns(plain, self.BAND, (420, 780)).size, 0)
        self.assertTrue(np.array_equal(plain, result_frame(self.renderer, self.practice, None)))

    def test_the_rows_below_are_untouched(self) -> None:
        """逐音表（y≥192）不能被那一行挤动：有/没有历史，表格区逐位相同。"""
        plain = result_frame(self.renderer, self.practice)
        with_history = result_frame(self.renderer, self.practice, (12, 3))
        self.assertTrue(np.array_equal(plain[185:], with_history[185:]))


class ResultPageTest(TempRootTest):
    """整页渲染（`render_page`）：那一行落在面板里，不越界、不糊在侧边栏上。"""

    def test_the_line_is_inside_the_panel_on_the_real_page(self) -> None:
        view = _view(settings_root=self.root)
        _play_through(view)
        viewport = Viewport.fit(1440, 900)
        image, native = render_page(view, viewport, 5.0)
        self.assertEqual(image.shape[:2], (viewport.height, viewport.width))
        self.assertEqual(native.shape[:2], (STAGE_HEIGHT, 1120))
        top = view.panel_y
        columns = _ink_columns(native, (top + 82, top + 122),
                               (PANEL_X + 420, PANEL_X + 780))
        self.assertGreater(columns.size, 0, msg="结算页上没画出「首次练习」")
        right = PANEL_X + 420 + int(columns.max())
        self.assertLessEqual(right, PANEL_X + 732, msg=f"那一行越出面板右边距：x={right}")
        self.assertLess(top + 122, STAGE_HEIGHT)

    def test_the_second_round_shows_best_and_count_on_the_page(self) -> None:
        view = _view(settings_root=self.root)
        _play_through(view)
        view.restart_practice()
        _play_through(view)
        self.assertEqual(view.score_history(), (14, 2))
        _image, native = render_page(view, Viewport.fit(1440, 900), 5.0)
        top = view.panel_y
        columns = _ink_columns(native, (top + 82, top + 122),
                               (PANEL_X + 420, PANEL_X + 780))
        self.assertGreater(columns.size, 0)
        left = PANEL_X + 420 + int(columns.min())
        self.assertLess(left, PANEL_X + 660, msg="「最好成绩 …」比「首次练习」还窄，说明没换成读数")


# ---------------------------------------------------------------------------
# ⑥ 守卫：测试不许碰真实设置
# ---------------------------------------------------------------------------

class RealPathGuardTest(unittest.TestCase):
    def test_this_file_never_touches_the_real_user_settings(self) -> None:
        after = real_user_snapshot()
        self.assertEqual(
            after, REAL_BEFORE,
            msg=(f"测试改动了真实的设置文件：{REAL_USER_FILE}\n"
                 f"  之前 {REAL_BEFORE} → 现在 {after}\n"
                 "  （如果是你自己开着 App 让它自动保存，重跑一次即可）"))


if __name__ == "__main__":
    unittest.main()
