"""MIDI 曲目接进练习曲库（第 27 轮）。

曲库原来只有 `practice.py` 里硬编码的 8 首单音曲；`assets/charts/` 的 4 份 MIDI
只被自检和判定器用着。这一轮把它们转成 `Song` 加到曲库后面，本文件按七层钉住：

| 分组 | 钉的是什么 |
| --- | --- |
| ① 真 MIDI | 4 份都能转成 `Song`：音数、首尾音、onset 顺序单调非降 |
| ② 和弦展平 | 同一时刻两音相邻且按 key 升序、共用一份拍数、`chords` 标得准、节奏分析跳过和弦内部 |
| ③ 拍数口径 | 每组拍数 = 到下一个 onset 的间隔 ÷ 首速度的一拍秒数；各组之和 × 每拍秒数 = 曲长 |
| ④ 键号越界 | 夹到 0…24（不丢音）；空音轨报中文错 |
| ⑤ 加载失败 | 缺文件 / 坏 MIDI → 中文说明，内置 8 首原样保留，曲库页那行变红 |
| ⑥ 曲库页 | 12 个按钮不越界不重叠、点了能切曲、长曲目能结算 |
| ⑦ 旧行为 | 8 首内置曲的数据、整局轨迹、乐谱格与结算表**逐位不变** |

口径与容差都写在断言旁边：时间比较一律用 `1e-6 s`（`midi.load` 的输出是 float，
四份文件都不长，浮点累加误差比这个容差小几个数量级）；拍数之按 **onset 组**
（每组取第一个音）统计——同一 onset 的两个音共用一份间隔，按音数求和会把和弦
那一份重复算一次（绿袖子多 26 份、欢乐颂多 44 份）。

无头、不出声：声音一律走 `tools.night.render_pages.StubSound`（只记键号）。
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

from src.app.game_window import (
    HOME_BUTTON, LIBRARY_HINT_Y, MIDI_SECTION_LABEL_Y, SIDEBAR_LEFT, SONG_BUTTONS,
    STAGE_HEIGHT, STAGE_WIDTH, VIEW_BUTTON, GameView, Viewport, contains,
    sidebar_song_bounds,
)
from src.app.practice import (
    SCORE_HEIGHT, SCORE_PAGE, SCORE_TOP, SONGS, PracticeRound, analyze_rhythm, result_frame,
    score_page_note, score_window,
)
from src.app.render import PianoRenderer
from src.app.song_library import KEY_COUNT, chart_title, load_midi_songs, song_from_track
from src.core.audio.midi import Note, NoteTrack, load
from src.core.types import TapEvent
from tools.night.render_pages import StubSound, render_page

ROOT = Path(__file__).resolve().parents[1]
CHARTS = ROOT / "assets" / "charts"
TOL = 1e-6          # 时间比较容差（秒）：float 累加误差比这小几个数量级
SPB_TOL = 1e-9      # 拍数比较容差（拍）

# 四份真 MIDI 的事实：文件名 → (曲名, 展平后的待弹音数, 和弦组数)。
# 音数 = `midi.load` 读出的音数（展平不丢音）；和弦组数是"同一时刻两个音"的
# 组数：绿袖子 26 组、欢乐颂 44 组，对应 `Song.chords` 里的 52 / 88 个下标。
EXPECTED = (
    ("amazing.mid", "奇异恩典", 98, 0),
    ("greensleeves.mid", "绿袖子", 93, 26),
    ("minuet.mid", "小步舞曲", 66, 0),
    ("ode.mid", "欢乐颂（双声部）", 107, 44),
)


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _renderer() -> PianoRenderer:
    return PianoRenderer(_config())


def _view(**kwargs) -> GameView:
    return GameView(_renderer(), StubSound(), "home", **kwargs)


def _viewport() -> Viewport:
    return Viewport.fit(1440, 900)


def _scale() -> float:
    return _viewport().width / STAGE_WIDTH


def _center(bounds):
    left, top, right, bottom = bounds
    return (left + right) // 2, (top + bottom) // 2


def _track(name: str) -> NoteTrack:
    return load(CHARTS / name)


def _onsets(track: NoteTrack) -> list[list]:
    """**独立**的分组：只按"onset 完全相同（<1e-6）"归组，组内按 key 升序。

    不复用 `song_library.group_notes`（那个用 0.03s 窗口），这样"展平后的顺序"
    是拿另一套判据算出来的、再和实现对账。四份文件的最小 onset 间隔是 0.054s，
    远大于 1e-6，所以两套判据在真实数据上必然给出同样的分组。
    """
    groups: list[list] = []
    for note in sorted(track.notes, key=lambda item: (item.ts, item.key_id)):
        if groups and note.ts - groups[-1][0].ts < TOL:
            groups[-1].append(note)
        else:
            groups.append([note])
    return [sorted(group, key=lambda item: item.key_id) for group in groups]


def _seconds_per_beat(track: NoteTrack) -> float:
    return 60.0 / track.bpm


def _span_index(filename: str) -> list[tuple[int, int]]:
    """每组在展平序列里的下标区间 `(start, stop)`。"""
    spans, cursor = [], 0
    for group in _onsets(_track(filename)):
        spans.append((cursor, cursor + len(group)))
        cursor += len(group)
    return spans


def _song(songs, title: str):
    return next(song for song in songs if song.title == title)


# ---------------------------------------------------------------------------
# ① 四份真 MIDI：都能转成 Song，长度、首尾音、时间顺序
# ---------------------------------------------------------------------------

class RealChartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.songs, cls.notice = load_midi_songs(CHARTS)
        cls.by_title = {song.title: song for song in cls.songs}

    def test_all_four_charts_load_without_a_notice(self) -> None:
        self.assertEqual(len(self.songs), len(EXPECTED))
        self.assertEqual(self.notice, "", msg="四份都在，不该有任何加载提示")
        self.assertEqual(tuple(song.title for song in self.songs),
                         tuple(title for _file, title, _n, _c in EXPECTED),
                         msg="曲库里的顺序应与 MIDI_CHARTS 一致")

    def test_titles_do_not_collide_with_the_builtin_songs(self) -> None:
        """`last.song` 存的是曲名：重名会让"上次弹的那首"框到另一首上。"""
        builtin = {song.title for song in SONGS}
        for song in self.songs:
            self.assertNotIn(song.title, builtin)

    def test_unknown_file_falls_back_to_its_stem(self) -> None:
        self.assertEqual(chart_title("greensleeves.mid"), "绿袖子")
        self.assertEqual(chart_title("moonlight.mid"), "moonlight")
        self.assertEqual(chart_title("D:/some/where/moonlight.mid"), "moonlight")

    def test_note_counts_match_the_charts(self) -> None:
        """展平不丢音：MIDI 里每个音都变成恰好一个待弹音。"""
        for filename, title, count, _chords in EXPECTED:
            self.assertEqual(len(self.by_title[title].pitches), count, msg=filename)
            self.assertEqual(len(self.by_title[title].pitches), len(_track(filename).notes),
                             msg=f"{filename}：展平后音数与 MIDI 里的音数不一致")

    def test_pitches_and_beats_have_the_same_length(self) -> None:
        for song in self.songs:
            self.assertEqual(len(song.pitches), len(song.beats), msg=song.title)

    def test_first_and_last_notes_come_from_the_first_and_last_onset(self) -> None:
        for filename, title, _count, _chords in EXPECTED:
            groups = _onsets(_track(filename))
            song = self.by_title[title]
            self.assertEqual(song.pitches[0], min(note.key_id for note in groups[0]), msg=title)
            self.assertEqual(song.pitches[-1], max(note.key_id for note in groups[-1]), msg=title)

    def test_every_pitch_is_a_playable_key(self) -> None:
        for song in self.songs:
            self.assertTrue(all(0 <= key < KEY_COUNT for key in song.pitches), msg=song.title)

    def test_every_beat_count_is_positive(self) -> None:
        for song in self.songs:
            self.assertTrue(all(beats > 0 for beats in song.beats), msg=song.title)

    def test_flattened_order_reproduces_the_onset_order(self) -> None:
        """按 onset 从早到晚、组内按 key 升序排出来的键号序列 == `Song.pitches`。

        这同时钉住"时间单调非降"：序列来自一条按 ts 排好序的遍历，
        对不上就说明实现把某个音挪到了别的拍子上。
        """
        for filename, title, _count, _chords in EXPECTED:
            groups = _onsets(_track(filename))
            stamps = [group[0].ts for group in groups]
            self.assertEqual(stamps, sorted(stamps), msg=f"{filename}：onset 不是非降的")
            expected = [note.key_id for group in groups for note in group]
            self.assertEqual(list(self.by_title[title].pitches), expected, msg=filename)


# ---------------------------------------------------------------------------
# ② 和弦展平
# ---------------------------------------------------------------------------

class ChordFlattenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.songs, _notice = load_midi_songs(CHARTS)
        cls.by_title = {song.title: song for song in cls.songs}

    def test_chord_members_are_adjacent_and_ascending(self) -> None:
        for filename, title, _count, chord_groups in EXPECTED:
            if not chord_groups:
                continue
            song = self.by_title[title]
            for start, stop in _span_index(filename):
                if stop - start < 2:
                    continue
                keys = list(song.pitches[start:stop])
                self.assertEqual(keys, sorted(keys),
                                 msg=f"{title}：同一时刻的音没有按 key 升序展平")
                self.assertEqual(stop - start, 2, msg=f"{title}：这份文件里只有双音")

    def test_chord_indexes_are_marked_in_the_song(self) -> None:
        for filename, title, _count, chord_groups in EXPECTED:
            song = self.by_title[title]
            spans = _span_index(filename)
            expected = sorted(index for start, stop in spans
                              if stop - start > 1 for index in range(start, stop))
            self.assertEqual(list(song.chords), expected, msg=title)
            self.assertEqual(sum(1 for start, stop in spans if stop - start > 1),
                             chord_groups, msg=f"{title}：和弦组数与预期不一致")

    def test_single_voice_charts_have_no_chord_marks(self) -> None:
        for title in ("奇异恩典", "小步舞曲"):
            self.assertEqual(self.by_title[title].chords, (), msg=title)

    def test_chord_members_share_one_beat_count(self) -> None:
        """两音各自继承"到下一个 onset 的间隔"，所以拍数是同一个数（不是均分）。"""
        for filename, title, _count, chord_groups in EXPECTED:
            if not chord_groups:
                continue
            song, groups = self.by_title[title], _onsets(_track(filename))
            unit = _seconds_per_beat(_track(filename))
            spans = _span_index(filename)
            for index, (start, stop) in enumerate(spans):
                if stop - start < 2:
                    continue
                shared = song.beats[start]
                for position in range(start + 1, stop):
                    self.assertAlmostEqual(song.beats[position], shared, delta=SPB_TOL,
                                           msg=f"{title}：和弦里的拍数不一致（均分了？）")
                if index + 1 < len(groups):
                    gap = groups[index + 1][0].ts - groups[index][0].ts
                    self.assertAlmostEqual(shared * unit, gap, delta=TOL,
                                           msg=f"{title}：和弦的拍数不是到下一个 onset 的间隔")

    def test_last_note_uses_its_own_duration(self) -> None:
        for filename, title, _count, _chords in EXPECTED:
            track, song = _track(filename), self.by_title[title]
            last = _onsets(track)[-1]
            duration = max(note.duration for note in last)
            self.assertAlmostEqual(song.beats[-1] * _seconds_per_beat(track), duration,
                                   delta=TOL, msg=f"{title}：最后一音的拍数不是它自己的时值")

    def test_rhythm_analysis_skips_steps_inside_a_chord(self) -> None:
        """和弦内部那一步不是"先后"关系：它不该出现在节奏方向表里。

        每两步之间都按"前一个音的拍数 × 0.5s"留时间（`analyze_rhythm` 正是拿
        `elapsed / beats[i]` 算速度的），所以非和弦的间隔全是"稳定"；如果实现没
        跳过和弦内部，那一步（和弦第二个音紧跟第一个音）会被判成"偏快"。
        """
        song = self.by_title["绿袖子"]
        practice = PracticeRound(song)
        stamp = 0.0
        practice.tap(TapEvent(stamp, 1, song.pitches[0], .8, 1.0))
        while not practice.finished:
            stamp += song.beats[practice.index - 1] * .5
            practice.tap(TapEvent(stamp, 1, song.pitches[practice.index], .8, 1.0))
        report = analyze_rhythm(song, practice.attempts)
        self.assertTrue(report.reliable, msg="几十个可比间隔，样本不该不足")
        self.assertAlmostEqual(report.seconds_per_beat, .5, delta=1e-6)
        chords = set(song.chords)
        self.assertTrue(chords, msg="绿袖子应该有和弦")
        for index, direction in report.directions.items():
            self.assertNotIn(index, chords, msg=f"和弦内的第 {index + 1} 步不该参与分析")
            self.assertNotIn(index + 1, chords, msg=f"进入和弦的第 {index + 1} 步不该参与分析")
            self.assertEqual(direction, "稳定", msg=f"第 {index + 1} 步应判为稳定")


# ---------------------------------------------------------------------------
# ③ 拍数口径：每组 = 到下一个 onset 的间隔；总和 = 曲长
# ---------------------------------------------------------------------------

class BeatAccountingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.songs, _notice = load_midi_songs(CHARTS)

    def test_group_beats_equal_the_gap_to_the_next_onset(self) -> None:
        for filename, title, _count, _chords in EXPECTED:
            song = _song(self.songs, title)
            track = _track(filename)
            unit = _seconds_per_beat(track)
            groups = _onsets(track)
            cursor = 0
            for index, group in enumerate(groups):
                beats = song.beats[cursor]
                if index + 1 < len(groups):
                    expected = (groups[index + 1][0].ts - group[0].ts) / unit
                else:
                    expected = max(note.duration for note in group) / unit
                self.assertAlmostEqual(beats, expected, delta=SPB_TOL,
                                       msg=f"{title}：第 {index + 1} 组的拍数不对")
                cursor += len(group)

    def test_beat_total_times_seconds_per_beat_matches_the_chart_length(self) -> None:
        """按 onset 求和 × 每拍秒数 == 曲长（`duration` 减去第一个音的时刻）。

        按**音数**求和会多出和弦那一份（绿袖子 +26 份、欢乐颂 +44 份），
        所以这里统计的是"每组第一份"。
        """
        for filename, title, _count, _chords in EXPECTED:
            song = _song(self.songs, title)
            track = _track(filename)
            groups = _onsets(track)
            total, cursor = 0.0, 0
            for group in groups:
                total += song.beats[cursor]
                cursor += len(group)
            length = track.duration - min(note.ts for note in track.notes)
            self.assertAlmostEqual(total * _seconds_per_beat(track), length, delta=TOL,
                                   msg=f"{title}：拍数总和与曲长对不上")


# ---------------------------------------------------------------------------
# ④ 键号越界与空音轨
# ---------------------------------------------------------------------------

class KeyRangeTest(unittest.TestCase):
    def test_out_of_range_keys_are_clamped_to_the_keyboard(self) -> None:
        track = NoteTrack(notes=[Note(0.0, -3, .5), Note(1.0, 30, .5),
                                 Note(2.0, 4, .5)], bpm=60.0, duration=2.5)
        song = song_from_track(track, "越界测试")
        self.assertEqual(song.pitches, (0, KEY_COUNT - 1, 4),
                         msg="越界键号应夹到 0 与 24（丢音会打乱节奏）")

    def test_clamping_follows_the_configured_key_count(self) -> None:
        track = NoteTrack(notes=[Note(0.0, 30, .5)], bpm=60.0, duration=0.5)
        self.assertEqual(song_from_track(track, "窄键盘", key_count=12).pitches, (11,))

    def test_clamping_keeps_the_note_count(self) -> None:
        track = NoteTrack(notes=[Note(index * .5, -1 if index % 2 else 40, .4)
                                 for index in range(6)], bpm=60.0, duration=3.0)
        song = song_from_track(track, "全越界")
        self.assertEqual(len(song.pitches), 6, msg="夹紧不该丢音")
        self.assertEqual(set(song.pitches), {0, KEY_COUNT - 1})

    def test_empty_chart_is_rejected_with_a_chinese_reason(self) -> None:
        with self.assertRaises(ValueError) as caught:
            song_from_track(NoteTrack(notes=[], bpm=60.0), "空音轨")
        self.assertIn("没有可弹的音", str(caught.exception))


# ---------------------------------------------------------------------------
# ⑤ 缺文件 / 坏 MIDI：中文说明，内置曲目一条不少
# ---------------------------------------------------------------------------

class BrokenChartTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="vp_charts_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def test_missing_file_is_reported_in_chinese(self) -> None:
        songs, notice = load_midi_songs(self.root, charts=(("nope.mid", "不存在"),))
        self.assertEqual(songs, ())
        self.assertIn("加载失败", notice)
        self.assertIn("nope.mid", notice)
        self.assertIn("已保留内置曲目", notice)

    def test_broken_midi_does_not_raise(self) -> None:
        (self.root / "broken.mid").write_bytes(b"this is not a midi file")
        songs, notice = load_midi_songs(self.root, charts=(("broken.mid", "坏的"),))
        self.assertEqual(songs, ())
        self.assertIn("broken.mid", notice)

    def test_good_files_still_load_next_to_a_broken_one(self) -> None:
        shutil.copyfile(CHARTS / "greensleeves.mid", self.root / "greensleeves.mid")
        (self.root / "amazing.mid").write_bytes(b"\x00\x01garbage")
        songs, notice = load_midi_songs(self.root, charts=(
            ("amazing.mid", "奇异恩典"), ("greensleeves.mid", "绿袖子")))
        self.assertEqual([song.title for song in songs], ["绿袖子"],
                         msg="坏一份不该连累另一份")
        self.assertIn("amazing.mid", notice)

    def test_view_keeps_every_builtin_song_when_the_charts_dir_is_empty(self) -> None:
        view = _view(midi_dir=self.root)
        self.assertEqual(view.builtin_songs, SONGS, msg="内置 8 首必须原样保留")
        self.assertEqual(view.songs, SONGS)
        self.assertTrue(view.midi_error)

    def test_library_page_turns_the_midi_line_red_on_failure(self) -> None:
        def red_pixels(frame) -> int:
            band = frame[MIDI_SECTION_LABEL_Y - 14:MIDI_SECTION_LABEL_Y + 4, 74:900]
            red = band[:, :, 2].astype(int)
            return int(((red - band[:, :, 1] > 60) & (red - band[:, :, 0] > 60)).sum())

        broken = _view(midi_dir=self.root)
        broken.open_library("practice")
        self.assertGreater(red_pixels(broken.library()), 0, msg="加载失败那行应为红色提示")

        healthy = _view()
        healthy.open_library("practice")
        self.assertEqual(red_pixels(healthy.library()), 0, msg="正常时那行不该是红的")


# ---------------------------------------------------------------------------
# ⑥ 曲库页：多出来的那一排能点、能切曲、不越界
# ---------------------------------------------------------------------------

class LibraryPageTest(unittest.TestCase):
    def test_view_loads_all_twelve_songs(self) -> None:
        view = _view()
        self.assertEqual(len(view.builtin_songs), 8)
        self.assertEqual(len(view.midi_songs), 4)
        self.assertEqual(view.songs, view.builtin_songs + view.midi_songs)
        self.assertEqual(view.midi_error, "")

    def test_buttons_stay_inside_the_stage_and_do_not_overlap(self) -> None:
        view = _view()
        view.open_library("practice")
        self.assertEqual(len(SONG_BUTTONS), len(view.songs),
                         msg="按钮数要与曲目数对齐（Tab 顺序靠 SONG_BUTTONS[:len(songs)]）")
        self.assertEqual(view.controls(), (HOME_BUTTON, *SONG_BUTTONS))
        for index, bounds in enumerate(SONG_BUTTONS):
            left, top, right, bottom = bounds
            self.assertTrue(0 <= left < right <= STAGE_WIDTH, msg=f"第 {index} 个按钮横向越界")
            self.assertTrue(0 <= top < bottom <= STAGE_HEIGHT, msg=f"第 {index} 个按钮纵向越界")
            self.assertLess(bottom, LIBRARY_HINT_Y, msg=f"第 {index} 个按钮压到提示行了")
            self.assertFalse(contains(bounds, _center(HOME_BUTTON)), msg="压到返回按钮")
            for other in SONG_BUTTONS[index + 1:]:
                overlap = not (bounds[2] < other[0] or other[2] < bounds[0]
                               or bounds[3] < other[1] or other[3] < bounds[1])
                self.assertFalse(overlap, msg=f"第 {index} 个按钮与 {other} 重叠")

    def test_midi_row_is_actually_drawn_on_the_library_page(self) -> None:
        view = _view()
        view.open_library("practice")
        image, _native = render_page(view, _viewport(), 0.0)
        scale = _scale()
        row = image[int(826 * scale):int(920 * scale), int(72 * scale):int(1048 * scale)]
        self.assertGreater(float(row.std()), 3.0, msg="MIDI 那一排没画出来")

    def test_clicking_a_midi_button_picks_that_song(self) -> None:
        view = _view()
        view.open_library("practice")
        index = len(view.builtin_songs)
        self.assertEqual(view.song_at(_center(SONG_BUTTONS[index])), index)
        self.assertIsNone(view.song_at(_center(HOME_BUTTON)), msg="返回按钮不是曲目按钮")
        view.choose_song(index)
        self.assertEqual(view.page, "practice")
        self.assertEqual(view.practice.song.title, "奇异恩典")
        self.assertFalse(view.practice.finished)
        self.assertEqual(view.practice.score, 0)

    def test_switching_between_a_builtin_and_a_midi_song_restarts_the_round(self) -> None:
        view = _view()
        view.open_library("practice")
        view.choose_song(0)
        for _ in range(3):
            view.accept_tap(TapEvent(0.0, 1, view.practice.song.pitches[view.practice.index],
                                     .8, 1.0))
        self.assertEqual(view.practice.score, 3)
        view.choose_song(len(view.builtin_songs))
        self.assertEqual(view.practice.song.title, "奇异恩典")
        self.assertEqual((view.practice.index, view.practice.score), (0, 0))
        view.choose_song(0)
        self.assertEqual(view.practice.song.title, "小星星")
        self.assertEqual((view.practice.index, view.practice.score), (0, 0))

    def test_sidebar_lists_every_song_without_reaching_the_view_button(self) -> None:
        view = _view()
        last = sidebar_song_bounds(len(view.songs) - 1)
        self.assertGreaterEqual(last[0], SIDEBAR_LEFT)
        self.assertLessEqual(last[3], VIEW_BUTTON[1], msg="曲目表顶到「视图」按钮上了")

    def test_long_midi_song_plays_to_the_end(self) -> None:
        view = _view()
        view.open_library("practice")
        view.choose_song(len(view.builtin_songs))
        while not view.practice.finished:
            view.practice.skip()
        self.assertTrue(view.practice.finished)
        frame = result_frame(view.renderer, view.practice)
        self.assertEqual(frame.shape[0], view.renderer.background.shape[0] + SCORE_HEIGHT)

    def test_practice_page_renders_for_a_chord_song(self) -> None:
        view = _view()
        view.open_library("practice")
        view.choose_song(len(view.builtin_songs) + 1)      # 绿袖子：带和弦
        _image, native = render_page(view, _viewport(), 0.0)
        self.assertEqual(native.shape[:2], (STAGE_HEIGHT, STAGE_WIDTH))
        band = native[SCORE_TOP:SCORE_TOP + SCORE_HEIGHT, 28:800]
        self.assertGreater(float(band.std()), 3.0, msg="成绩带上没画出和弦曲目")


# ---------------------------------------------------------------------------
# ⑦ 8 首内置曲：数据与行为逐位不变
# ---------------------------------------------------------------------------

class BuiltinSnapshotTest(unittest.TestCase):
    """旧行为快照：曲名、音数、键号之和、拍数之和、整局轨迹，全是硬编码的旧值。"""

    SNAPSHOT = (
        # (曲名, 音数, sum(pitches), sum(beats))
        ("小星星", 14, 61, 16.0),
        ("欢乐颂", 15, 52, 16.0),
        ("玛丽有只小羊羔", 13, 44, 16.0),
        ("生日快乐", 13, 169, 13.0),
        ("划船歌", 17, 87, 10.5),
        ("友谊地久天长", 10, 127, 11.0),
        ("伦敦桥", 13, 136, 16.0),
        ("平安夜", 14, 124, 24.0),
    )

    def test_builtin_song_data_is_untouched(self) -> None:
        self.assertEqual(len(SONGS), len(self.SNAPSHOT))
        for song, (title, count, pitch_sum, beat_sum) in zip(SONGS, self.SNAPSHOT):
            self.assertEqual((song.title, len(song.pitches), sum(song.pitches),
                              sum(song.beats)), (title, count, pitch_sum, beat_sum))
            self.assertEqual(song.chords, (), msg=f"{title}：内置曲不该有和弦标记")

    def test_builtin_practice_trace_is_untouched(self) -> None:
        """弹错一次 → 弹对两个 → 跳过 → 一路跳到结束 → 结束后再弹一下。"""
        practice = PracticeRound(SONGS[0])
        trace = []

        def step(action: str, key: int = 0) -> None:
            if action == "skip":
                practice.skip()
            else:
                practice.tap(TapEvent(float(len(trace)), 1, key, .8, 1.0))
            trace.append((practice.index, practice.score, practice.finished, practice.feedback))

        step("tap", 3)      # 第 1 音要 C4
        step("tap", 0)
        step("tap", 0)
        step("skip")
        while not practice.finished:
            step("skip")
        step("tap", 0)      # 已经 finished：什么都不该变
        self.assertEqual(trace[:5], [
            (0, 0, False, "音符不对，请重试"),
            (1, 1, False, "正确  +1"),
            (2, 2, False, "正确  +1"),
            (3, 2, False, "已跳过"),
            (4, 2, False, "已跳过"),
        ])
        self.assertEqual(len(trace), 16)
        self.assertEqual(trace[-1], (14, 2, True, "已跳过"))

    def test_score_band_never_pages_for_builtin_songs(self) -> None:
        for song in SONGS:
            self.assertEqual(score_window(len(song.pitches), 0), (0, len(song.pitches)))
            self.assertEqual(score_window(len(song.pitches), len(song.pitches) - 1),
                             (0, len(song.pitches)))
            self.assertEqual(score_page_note(len(song.pitches), 3), "")

    def test_score_band_pages_only_when_a_song_is_longer_than_a_page(self) -> None:
        self.assertEqual(SCORE_PAGE, 18)
        self.assertEqual(score_window(107, 0), (0, 18))
        self.assertEqual(score_window(107, 17), (0, 18))
        self.assertEqual(score_window(107, 18), (18, 36))
        self.assertEqual(score_window(107, 106), (90, 107))
        self.assertEqual(score_page_note(107, 18), "第 19~36 音 / 共 107 音")
        self.assertEqual(score_page_note(14, 18), "")

    def test_builtin_result_table_lists_every_note(self) -> None:
        """17 个音的内置曲目仍逐条列到第 17 行（243 + 16×31 = 739），第 18 行是空的。"""
        practice = PracticeRound(SONGS[4])          # 划船歌：17 音，内置曲里最长
        practice.finish()
        canvas = result_frame(_renderer(), practice)
        self.assertGreater(float(canvas[730:748, 48:900].std()), 1.0, msg="第 17 行没画")
        self.assertLess(float(canvas[766:784, 48:900].std()), 1.0, msg="第 18 行不该有内容")

    def test_long_song_result_table_stops_at_the_page_and_says_so(self) -> None:
        """107 个音：列 18 行就停（26px 行距），第 20 行位置空着，超出的音数写在表下。"""
        view = _view()
        view.open_library("practice")
        view.choose_song(len(view.builtin_songs) + 3)   # 欢乐颂（双声部）：107 音
        while not view.practice.finished:
            view.practice.skip()
        canvas = result_frame(view.renderer, view.practice)
        last_row = 243 + 17 * 26
        self.assertGreater(float(canvas[last_row:last_row + 18, 48:900].std()), 1.0,
                           msg="第 18 行没画")
        note_row = 243 + 18 * 26
        self.assertGreater(float(canvas[note_row:note_row + 18, 48:900].std()), 1.0,
                           msg="「其余未逐条列出」那行没画")
        beyond = 243 + 19 * 26
        self.assertLess(float(canvas[beyond:beyond + 16, 48:900].std()), 1.0,
                        msg="第 20 行不该有内容")


if __name__ == "__main__":
    unittest.main()
