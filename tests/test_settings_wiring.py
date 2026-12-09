"""用户设置接进界面：启动时读、改了就存、诊断页能存/能恢复。

上一层的 `tests/test_user_settings.py` 只保证"文件读得进、写得对"；这一层管的是
**它到底有没有生效**——存下来的偏移有没有进判定器、视图模式有没有改到视图、
BPM 有没有到练习页、点按钮时有没有真的落盘、恢复默认后当前会话是不是立刻回到
出厂值。

本文件按五层钉住：

| 分组 | 钉的是什么 |
| --- | --- |
| ① 默认不变 | 没有 `config/user.json` 时，`GameView` 的状态与接入设置之前逐位相同（硬编码快照），**整帧像素也逐位相同** |
| ② 读进来 | 启动时读到的 offset / view_mode / bpm / 开关 / A-B / 模式真的分别进了判定器、视图、练习页与曲库 |
| ③ 存出去 | 节拍器开关、速度、A-B、曲目、模式、视图、对齐结果在**变化的那一刻**落盘 |
| ④ 诊断页 | 「保存当前设置」写的是此刻真正生效的值；「恢复默认设置」删文件 + 当前会话立刻生效 + 页面回显 |
| ⑤ 不落盘 | `settings_root=None`（离屏渲染、测试）时一个字节都不写；真实的 `config/user.json` 永远不会被这些测试碰到 |

写盘全部指向 `tempfile.TemporaryDirectory()`：仓库里那份 `config/user.json` 不是
测试该碰的东西（末尾有专门的断言盯着它）。
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from queue import Empty, SimpleQueue
from types import SimpleNamespace

import numpy as np

from src.app.camera_play import CameraPlay, CameraSnapshot
from src.app.game_window import (
    HOME_BUTTON, GameView, PLAY_PAGES, RESET_SETTINGS_BUTTON, ROOT, SAVE_SETTINGS_BUTTON,
    SIDEBAR_LEFT, SONG_BUTTONS, STAGE_HEIGHT, STAGE_WIDTH, VIEW_BUTTON, Viewport, contains,
    factory_settings,
)
from src.app.practice import METRONOME_DEFAULT_BPM, METRONOME_MAX_BPM, PracticeRound, SONGS
from src.app.render import PianoRenderer
from src.core import user_settings as us
from src.core.types import TapEvent
from tools.night.render_pages import StubSound, render_page

REAL_USER_FILE = Path(ROOT) / "config" / "user.json"


def real_user_snapshot() -> tuple[bool, int, str]:
    """仓库里那份 `config/user.json` 的指纹：(存在?, 字节数, sha256)。

    守的是"测试不许往真实路径写"，不是"这个文件必须不存在"——真人跑过 App
    就会生成它，拿"不存在"当守卫会在作者自己的机器上误报。
    """
    if not REAL_USER_FILE.is_file():
        return (False, 0, "")
    data = REAL_USER_FILE.read_bytes()
    return (True, len(data), hashlib.sha256(data).hexdigest())


REAL_BEFORE = real_user_snapshot()

FRAME_STEP_S = 0.024
TAP_KEY = 11              # 对齐只关心时刻，取一个不在《小星星》里的键

# **旧行为快照**：没有 user.json 时界面必须还是这一套（接入设置之前的值）。
# (视图模式, 判定偏移, 节拍器速度, 节拍器开关, 从哪个模式进曲库, A, B, 循环)
OLD_BEHAVIOUR = ("merged", 0.0, METRONOME_DEFAULT_BPM, False, "practice", None, None, False)


def _config() -> dict:
    return json.loads((Path(ROOT) / "config" / "dev.json").read_text(encoding="utf-8"))


def _center(bounds) -> tuple[int, int]:
    left, top, right, bottom = bounds
    return (left + right) // 2, (top + bottom) // 2


def _drain(queue) -> list:
    items = []
    while True:
        try:
            items.append(queue.get_nowait())
        except Empty:
            return items


class _StubCamera:
    """`GameView` 会用到的那几样：快照、命令队列、停止位、线程。"""

    def __init__(self, *, calibrated: bool = True) -> None:
        self.snapshot = CameraSnapshot(
            "已标定",
            preview=np.zeros((16, 16, 3), dtype=np.uint8) if calibrated else None,
            calibrated=calibrated, hover=12, hand_age_s=0.2)
        self.commands: SimpleQueue = SimpleQueue()
        self.taps: SimpleQueue = SimpleQueue()
        self.stop_event = SimpleNamespace(is_set=lambda: False)
        self.thread = SimpleNamespace(is_alive=lambda: True)


def _view(settings: dict | None = None, *, settings_root=None,
          page: str = "home") -> GameView:
    """按 `run_game` 的顺序建一个视图：出厂值打底 + 传入的覆盖层。"""
    config = _config()
    return GameView(PianoRenderer(config), StubSound(), page, config=config,
                    settings=settings, settings_root=settings_root)


def _practice(settings: dict | None = None, *, settings_root=None,
              song: int = 0, camera: bool = False) -> GameView:
    view = _view(settings, settings_root=settings_root)
    view.open_library("practice")
    view.choose_song(song)
    if camera:
        view.camera = _StubCamera()
    return view


def _snapshot(view: GameView) -> tuple:
    practice = view.practice if isinstance(view.practice, PracticeRound) else None
    return (view.view_mode, view.offset_ms, view.metronome.bpm, view.metronome.running,
            view.lesson_mode,
            None if practice is None else practice.loop_a,
            None if practice is None else practice.loop_b,
            False if practice is None else practice.looping)


def _aligned(view: GameView, *, taps: int, delay_ms: float, start: float = 1000.0) -> float:
    """按 24ms 一帧跑完一轮「对齐节拍」，返回结束时刻（与 test_latency 同一条链路）。"""
    view.start_latency_check(start)
    now, fed = start, 0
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


class TempRootTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def saved(self) -> dict:
        """把临时根目录里那份 user.json 读成扁平字典（测试里做"真的写了"的证据）。"""
        return dict(us.load(self.root))


# ---------------------------------------------------------------------------
# ① 没有 user.json 时行为不变
# ---------------------------------------------------------------------------

class DefaultUnchangedTest(TempRootTest):
    def test_just_starting_up_writes_nothing(self) -> None:
        view = _view(us.load(self.root), settings_root=self.root)
        self.assertEqual(_snapshot(view), OLD_BEHAVIOUR)
        self.assertEqual(view.settings_note, "")
        self.assertFalse(us.path_for(self.root).exists(),
                         msg="只是启动一次就写出了 user.json")

    def test_state_without_a_user_file_is_the_old_behaviour(self) -> None:
        view = _practice(us.load(self.root), settings_root=self.root)
        self.assertEqual(_snapshot(view), OLD_BEHAVIOUR)
        # 选一首曲子只该写"上次弹的是哪首"，别的一格都不许动（否则就成了
        # "用出厂值把用户的覆盖层刷了一遍"）。
        changed = {key: value for key, value in self.saved().items()
                   if value != us.DEFAULTS[key]}
        self.assertEqual(changed, {"last.song": SONGS[0].title},
                         msg="选曲顺手写的应该只有 last.song 一项")

    def test_frames_are_pixel_identical_without_a_user_file(self) -> None:
        """"读了一份空设置"不能改变任何一个像素——这是"默认不变"最硬的证明。

        诊断页例外：它故意多显示一行"设置在哪儿"（`settings_summary`），
        那正是接进来之后要给用户看的信息，所以不在比对之列。
        """
        plain = _practice()
        loaded = _practice(us.load(self.root), settings_root=self.root)
        viewport = Viewport.fit(1440, 900)
        for page in ("practice", "free", "library", "home"):
            plain.enter(page)
            loaded.enter(page)
            if page in PLAY_PAGES:
                plain.choose_song(0)
                loaded.choose_song(0)
            self.assertTrue(
                np.array_equal(render_page(plain, viewport, now=1.0)[0],
                               render_page(loaded, viewport, now=1.0)[0]),
                msg=f"{page} 页在读了一份空设置之后画得不一样了")


# ---------------------------------------------------------------------------
# ② 启动时读到的值真的生效
# ---------------------------------------------------------------------------

class StartupTest(TempRootTest):
    def test_saved_offset_reaches_the_judge_chain(self) -> None:
        """偏移要一路走到判定器：视图 → 摄像头线程命令 → 当前会话的 judge。"""
        view = _practice({"offset_ms": 42.0})
        self.assertEqual(view.offset_ms, 42.0)
        camera = _StubCamera()
        view.camera = camera
        view.apply_settings()
        self.assertIn(("offset", 42.0), _drain(camera.commands),
                      msg="偏移没有经摄像头线程送到当前会话")
        applied: list[float] = []
        CameraPlay.apply_offset(SimpleNamespace(offset_ms=0.0), 42.0,
                                SimpleNamespace(set_offset_ms=applied.append))
        self.assertEqual(applied, [42.0])

    def test_saved_view_mode_drives_the_merged_view(self) -> None:
        merged = _practice({"ui.view_mode": "merged"}, camera=True)
        split = _practice({"ui.view_mode": "split"}, camera=True)
        self.assertEqual(split.view_mode, "split")
        self.assertTrue(merged.merged_active, msg="merged 模式下已标定的画面该顶替主键盘")
        self.assertFalse(split.merged_active, msg="split 模式还在走合并视图")

    def test_saved_metronome_settings_land_on_the_practice_page(self) -> None:
        view = _practice({"practice.metronome_bpm": 152, "practice.metronome_on": True})
        self.assertEqual(view.metronome.bpm, 152)
        self.assertTrue(view.metronome.running)
        # 越界的速度仍然按界面那套夹紧规则走
        clamped = _practice({"practice.metronome_bpm": 999})
        self.assertEqual(clamped.metronome.bpm, METRONOME_MAX_BPM)

    def test_saved_loop_comes_back_on_the_same_song(self) -> None:
        title = SONGS[0].title
        view = _practice({"last.song": title, "practice.loop_a": 3, "practice.loop_b": 7,
                          "practice.loop_on": True})
        practice = view.practice
        self.assertEqual((practice.loop_a, practice.loop_b, practice.looping), (3, 7, True))

    def test_loop_is_not_carried_over_to_another_song(self) -> None:
        """A/B 是"上一首的第几个音"：《小星星》的 3~7 套到别的曲子上没有意义。"""
        view = _practice({"last.song": SONGS[0].title, "practice.loop_a": 3,
                          "practice.loop_b": 7, "practice.loop_on": True}, song=1)
        practice = view.practice
        self.assertEqual((practice.loop_a, practice.loop_b, practice.looping),
                         (None, None, False))

    def test_loop_beyond_this_song_length_is_ignored(self) -> None:
        """白名单只把关到"25 键"，具体一首歌有几个音得在这里再验一次。"""
        song = SONGS[0]
        view = _practice({"last.song": song.title,
                          "practice.loop_a": len(song.pitches) - 1,
                          "practice.loop_b": len(song.pitches),
                          "practice.loop_on": True})
        self.assertIsNone(view.practice.loop_b, msg="B 越过了这首歌的音数却仍被套上")

    def test_saved_mode_is_the_default_lesson_mode(self) -> None:
        view = _view({"last.mode": "teaching"})
        self.assertEqual(view.lesson_mode, "teaching")
        self.assertEqual(set(us.MODE_VALUES), set(PLAY_PAGES),
                         msg="设置层认的模式名与界面上的播放页对不上")

    def test_library_pre_focuses_the_last_song(self) -> None:
        """上次弹的那首要被框住：回车直接开局，不必再选一遍。"""
        view = _view({"last.song": SONGS[2].title})
        view.open_library("practice")
        self.assertEqual(view.focus_index, 3, msg="HOME 占 controls()[0]，所以是下标 +1")
        self.assertEqual(view.controls()[view.focus_index], SONG_BUTTONS[2])

    def test_library_focus_is_untouched_without_a_saved_song(self) -> None:
        view = _view()
        view.open_library("practice")
        self.assertIsNone(view.focus_index, msg="没有 user.json 却预先框住了一首歌")
        unknown = _view({"last.song": "一首不存在的曲子"})
        unknown.open_library("practice")
        self.assertIsNone(unknown.focus_index, msg="曲名找不到时该回到“从头选”")

    def test_a_broken_file_is_reported_on_the_diagnostics_page(self) -> None:
        """坏文件不抛异常只是第一步；用户得能在页面上看到"为什么我的设置没生效"。"""
        us.path_for(self.root).parent.mkdir(parents=True)
        us.path_for(self.root).write_text("{oops", encoding="utf-8")
        view = _practice(us.load(self.root), settings_root=self.root)
        self.assertEqual(_snapshot(view), OLD_BEHAVIOUR, msg="坏文件必须整体退回默认")
        self.assertIn("出厂值", view.settings_note)


# ---------------------------------------------------------------------------
# ③ 改了就存
# ---------------------------------------------------------------------------

class AutoSaveTest(TempRootTest):
    def test_metronome_switch_is_saved_when_toggled(self) -> None:
        view = _practice(settings_root=self.root)
        view.click_practice_tools((365, 117), 1.0)      # 「节拍器」按钮中心
        self.assertTrue(self.saved()["practice.metronome_on"])
        view.click_practice_tools((365, 117), 2.0)
        self.assertFalse(self.saved()["practice.metronome_on"])

    def test_speed_is_saved_when_stepped(self) -> None:
        view = _practice(settings_root=self.root)
        view.click_practice_tools((495, 117), 1.0)      # 「+」
        self.assertEqual(self.saved()["practice.metronome_bpm"], METRONOME_DEFAULT_BPM + 5)

    def test_loop_marks_are_saved(self) -> None:
        view = _practice(settings_root=self.root)
        view.practice.index = 3
        view.click_practice_tools((551, 117), 1.0)      # 「设A」
        view.practice.index = 7
        view.click_practice_tools((623, 117), 2.0)      # 「设B」
        view.click_practice_tools((696, 117), 3.0)      # 「循环」
        saved = self.saved()
        self.assertEqual((saved["practice.loop_a"], saved["practice.loop_b"],
                          saved["practice.loop_on"]), (3, 7, True))

    def test_song_and_mode_are_saved_when_a_song_is_chosen(self) -> None:
        view = _view(settings_root=self.root)
        view.open_library("teaching")
        view.choose_song(2)
        saved = self.saved()
        self.assertEqual(saved["last.song"], SONGS[2].title)
        self.assertEqual(saved["last.mode"], "teaching")

    def test_changing_the_song_clears_the_old_loop_from_disk(self) -> None:
        view = _practice({"last.song": SONGS[0].title, "practice.loop_a": 3,
                          "practice.loop_b": 7, "practice.loop_on": True},
                         settings_root=self.root)
        view.choose_song(1)
        saved = self.saved()
        self.assertEqual(saved["last.song"], SONGS[1].title)
        self.assertIsNone(saved["practice.loop_a"], msg="换了歌却把上一首的区间留在盘上")

    def test_view_switch_is_saved(self) -> None:
        view = _practice(settings_root=self.root)
        point = (SIDEBAR_LEFT + 10, VIEW_BUTTON[1] + 10)
        self.assertEqual(view.click_sidebar(point), "view:split")
        self.assertEqual(self.saved()["ui.view_mode"], "split")

    def test_successful_alignment_saves_the_offset_and_says_so(self) -> None:
        view = _practice(settings_root=self.root, camera=True)
        _aligned(view, taps=8, delay_ms=38.0)
        self.assertAlmostEqual(self.saved()["offset_ms"], view.offset_ms, places=3)
        notice = view.latency_notice()
        self.assertIn("已保存", notice[1][0], msg="存下来了就该在提示里说这一句")

    def test_failed_alignment_saves_nothing(self) -> None:
        view = _practice(settings_root=self.root, camera=True)
        us.reset(self.root)          # 先把"选曲"顺手写的 last.* 清掉，只看对齐这一下
        _aligned(view, taps=3, delay_ms=38.0)
        self.assertFalse(us.path_for(self.root).exists(),
                         msg="样本不足却也写了 user.json")
        self.assertIn("未改动", view.latency_notice()[1][0])

    def test_a_failed_write_is_reported_in_the_notice_not_raised(self) -> None:
        """目录写不进去：偏移照用，但提示里必须说"没存下来"，不能假装存好了。"""
        (self.root / "config").write_text("not a directory", encoding="utf-8")
        view = _practice(settings_root=self.root, camera=True)
        _aligned(view, taps=8, delay_ms=38.0)
        self.assertAlmostEqual(view.offset_ms, 38.0, places=3)
        self.assertIn("没能", view.latency_notice()[1][0])


# ---------------------------------------------------------------------------
# ④ 诊断页的两个按钮
# ---------------------------------------------------------------------------

class DiagnosticsButtonsTest(TempRootTest):
    def _page(self, **kwargs) -> GameView:
        view = _view(**kwargs)
        view.enter("diagnostics")
        return view

    def test_two_buttons_are_on_the_page_and_clickable(self) -> None:
        view = self._page(settings_root=self.root)
        controls = view.controls()
        self.assertIn(SAVE_SETTINGS_BUTTON, controls)
        self.assertIn(RESET_SETTINGS_BUTTON, controls)
        for bounds in (SAVE_SETTINGS_BUTTON, RESET_SETTINGS_BUTTON):
            self.assertFalse(contains(HOME_BUTTON, _center(bounds)))
        image = view.frame(now=1.0)
        self.assertEqual(image.shape[:2], (STAGE_HEIGHT, STAGE_WIDTH))
        said = " ".join(line.text for line in view.selfcheck.layout(
            camera_text=view.camera_text(), width=STAGE_WIDTH, height=STAGE_HEIGHT,
            settings=view.settings_summary(), settings_note=view.settings_note))
        self.assertIn("用户设置", said)

    def test_save_button_writes_the_values_in_force_right_now(self) -> None:
        view = _practice(settings_root=self.root)
        view.set_metronome_bpm(140, 1.0)
        view.enter("diagnostics")
        self.assertEqual(view.click_home(_center(SAVE_SETTINGS_BUTTON)), "save-settings")
        saved = self.saved()
        self.assertEqual(saved["practice.metronome_bpm"], 140)
        self.assertEqual(saved["last.song"], SONGS[0].title)
        self.assertIn("已保存当前设置", view.settings_note)

    def test_reset_button_takes_effect_in_the_current_session(self) -> None:
        """恢复默认之后不重启也必须回到出厂值——这是"点了就生效"的全部意思。"""
        view = _practice({"offset_ms": 42.0, "ui.view_mode": "split",
                          "practice.metronome_bpm": 152, "practice.metronome_on": True,
                          "last.mode": "teaching"}, settings_root=self.root)
        camera = _StubCamera()
        view.camera = camera
        view.enter("diagnostics")
        self.assertEqual(view.click_home(_center(RESET_SETTINGS_BUTTON)), "reset-settings")
        self.assertEqual((view.offset_ms, view.view_mode, view.metronome.bpm,
                          view.metronome.running, view.lesson_mode),
                         (0.0, "merged", METRONOME_DEFAULT_BPM, False, "practice"))
        self.assertIn(("offset", 0.0), _drain(camera.commands),
                      msg="恢复默认没有把偏移送回判定器")
        self.assertFalse(us.path_for(self.root).exists(), msg="user.json 没有被删掉")

    def test_reset_also_clears_the_loop_of_the_open_round(self) -> None:
        """A-B 区间也要当场清掉：否则界面上还圈着一段，落盘的却已经没了。"""
        title = SONGS[0].title
        view = _practice({"last.song": title, "practice.loop_a": 3, "practice.loop_b": 7,
                          "practice.loop_on": True}, settings_root=self.root)
        self.assertEqual(view.practice.loop_b, 7)
        view.reset_settings_now()
        practice = view.practice
        self.assertEqual((practice.loop_a, practice.loop_b, practice.looping),
                         (None, None, False))

    def test_reset_note_is_echoed_on_the_page(self) -> None:
        view = self._page(settings_root=self.root)
        view.click_home(_center(RESET_SETTINGS_BUTTON))
        self.assertEqual(view.settings_note, "已恢复出厂设置")
        texts = [line.text for line in view.selfcheck.layout(
            camera_text=view.camera_text(), width=STAGE_WIDTH, height=STAGE_HEIGHT,
            settings=view.settings_summary(), settings_note=view.settings_note)]
        self.assertIn("已恢复出厂设置", texts)

    def test_page_says_where_the_settings_live(self) -> None:
        view = self._page(settings_root=self.root)
        where, items = view.settings_summary()
        self.assertIn("user.json", where)
        self.assertEqual(items, "全部出厂值")
        us.save(self.root, {"offset_ms": 12.0})
        view.settings = dict(us.load(self.root))
        where, items = view.settings_summary()
        self.assertIn("字节", where, msg="存过之后该显示真实字节数")
        self.assertIn("offset_ms", items)


# ---------------------------------------------------------------------------
# ⑤ 不落盘：离屏/测试路径绝不在仓库里造文件
# ---------------------------------------------------------------------------

class NoDiskWritesTest(TempRootTest):
    def test_without_a_root_nothing_is_written(self) -> None:
        """`settings_root=None`（`run_game` 之外的任何用法）只改内存。"""
        view = _practice()
        view.click_practice_tools((365, 117), 1.0)
        view.set_loop_mark("a", 2.0)
        view.enter("diagnostics")
        view.click_home(_center(SAVE_SETTINGS_BUTTON))
        self.assertIsNone(view.settings_root)
        self.assertEqual(dict(us.load(self.root)), us.DEFAULTS)   # 临时根目录本来就是空的
        self.assertEqual(real_user_snapshot(), REAL_BEFORE,
                         msg="仓库里被写出了 config/user.json")

    def test_save_is_never_called_through_the_module_when_there_is_no_root(self) -> None:
        """同样的事再从"有没有调用 save"这一侧看一遍（只改内存 = 连函数都不进）。"""
        calls = []
        original = us.save
        us.save = lambda *args, **kwargs: calls.append((args, kwargs)) or (True, "")
        self.addCleanup(setattr, us, "save", original)
        view = _practice()
        view.set_metronome_bpm(120, 1.0)
        view.switch_mode("free")
        self.assertEqual(calls, [])
        self.assertEqual(view.settings["practice.metronome_bpm"], 120, msg="内存里也没更新")

    def test_the_real_user_settings_file_is_never_created(self) -> None:
        self.assertEqual(real_user_snapshot(), REAL_BEFORE,
                         msg=f"测试碰到了真实路径：{REAL_USER_FILE}（指纹变了）")


if __name__ == "__main__":
    unittest.main()
