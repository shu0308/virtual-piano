"""把“系统看到的现状”翻译成一句可操作的话（第 8 轮）。

前几轮把诊断做成了数字：落键 / 下压深度与口径 / 帧率 / 标定残差 / 3D 使用率。
数字齐了，但真人卡住时看的是“屏幕上什么都没变”，两种最常遇到的死路是：

1. 手离开画面（去拿谱子）—— 只看到“落键 —”，不知道发生了什么；
2. 标定好了但一直没反应（手太低/太偏/光线暗）—— 不知道下一步该干嘛。

本轮链路：`PianoSession` 用会话自己的时间基（`frame.ts`）记“最近一次有手/敲击”
→ `CameraSnapshot` 带着 `hand_age_s`/`since_last_tap_s` 走 →
`GameView.coach_hint()` 给出 `(文案, 级别)` → 状态带首行 + 练习页键盘上方一行。

本文件按层钉住：①会话时长 → ②快照字段 → ③四条提示规则与优先级 →
④状态带/练习页真的把字画进了像素（无头渲染，中文读不出来，只能量像素宽度）。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import numpy as np

from src.app.camera_play import CameraSnapshot
from src.app.game_window import (
    HAND_LOST_S, HINT_HAND_LOST, HINT_LOW_3D, HINT_NO_HAND, PANEL_X, STAGE_HEIGHT,
    STAGE_WIDTH, STATUS_STRIP, WORLD_USE_FLOOR, GameView,
)
from src.app.practice import SCORE_TOP
from src.app.render import SURFACE, PianoRenderer, text_width
from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.schema import Hand as VisionHand
from src.core.vision.schema import HandFrame as VisionHandFrame
from tools.night.tilt_model import (
    STYLE_CURL, Camera, HandPose, paper_calibration, to_hand_local, to_image,
)

ROOT = Path(__file__).resolve().parents[1]
DT = 1.0 / 30.0
KEY_ID = 12          # 中央 C 右侧的白键，避开黑键覆盖区（与既有测试一致）
IMAGE_NOISE_PX = 1.5
WORLD_NOISE_MM = 1.0
SEED = 20261209


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _cjk_count(text: str) -> int:
    return sum(1 for char in text if "\u4e00" <= char <= "\u9fff")


# ---------------------------------------------------------------------------
# 造手：图像关键点 + 3D 世界坐标（沿用 tools/night/tilt_model 的简化手模型）
# ---------------------------------------------------------------------------

def _pose_at_key(paper: dict, key_id: int, *, angles, tip_height=45.0) -> HandPose:
    from dataclasses import replace

    from src.app.keyboard import KeyboardLayout

    layout = KeyboardLayout(paper)
    key = next(k for k in layout.white_keys if k.key_id == key_id)
    target = np.array([(key.left + key.right) / 2.0,
                       layout.top + (layout.bottom - layout.top) * 0.62])
    pose = HandPose(angles_deg=angles, contact_xy=(float(target[0]), float(target[1])),
                    tip_height_mm=tip_height)
    tip = pose.world()[8]
    shift = tip[:2] - target
    return replace(pose, contact_xy=(float(target[0] - shift[0]),
                                     float(target[1] - shift[1])))


def _hand_frame(pose: HandPose, camera: Camera, ts: float,
                rng: np.random.Generator) -> VisionHandFrame:
    world_mm = pose.world()
    image = to_image(world_mm, camera)
    image[:, 0] += rng.normal(0.0, IMAGE_NOISE_PX / camera.width, size=21)
    image[:, 1] += rng.normal(0.0, IMAGE_NOISE_PX / camera.height, size=21)
    world = to_hand_local(world_mm) + rng.normal(
        0.0, WORLD_NOISE_MM / 1000.0, size=(21, 3))
    return VisionHandFrame(
        ts=float(ts),
        hands=[VisionHand(image.astype(np.float32), "Right", score=0.95, world=world)],
    )


class _FakeClock:
    started = True

    def now(self) -> float:
        return 0.0


class _FakeSynth:
    def __init__(self) -> None:
        self.clock = _FakeClock()
        self.played: list[tuple[int, float]] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.played.append((key_id, velocity))


def _session() -> tuple[PianoSession, Camera, dict]:
    config = _config()
    camera = Camera.from_pitch(45.0)
    session = PianoSession(config, _FakeSynth(), NoteTrack(),
                           paper_calibration(camera, config["keyboard_paper"]))
    return session, camera, config["keyboard_paper"]


# ---------------------------------------------------------------------------
# ① 会话层：手/敲击的时长（会话自己的时间基，不用墙钟）
# ---------------------------------------------------------------------------

class SessionHandAgeTest(unittest.TestCase):
    def test_never_seen_a_hand_reports_none(self) -> None:
        """从没见过手 → None（与“0.1 秒前刚有手”必须区分开）。"""
        session, camera, _paper = _session()
        self.assertIsNone(session.hand_age_s(0.0))
        for index in range(10):  # 只有空帧：时间在走，但“有手时刻”仍是未知
            session.process(VisionHandFrame(ts=index * DT, hands=[]),
                            camera.width, camera.height)
        self.assertIsNone(session.hand_age_s(1.0))
        self.assertIsNone(session.last_hand_ts)

    def test_hand_age_grows_on_frames_without_hands(self) -> None:
        """有手 → 空帧照样每帧 process，`hand_age_s` 必须一路长起来。"""
        session, camera, paper = _session()
        rng = np.random.default_rng(SEED)
        rest = _pose_at_key(paper, KEY_ID, angles=STYLE_CURL["rest"])
        session.process(_hand_frame(rest, camera, 0.05, rng), camera.width, camera.height)
        self.assertEqual(session.last_hand_ts, 0.05)
        self.assertAlmostEqual(session.hand_age_s(0.15), 0.10, places=6)
        # 手离开画面 3 秒：每帧仍然 process（无手帧不刷新 last_hand_ts）
        now = 0.15
        for _ in range(60):
            now += 0.05
            session.process(VisionHandFrame(ts=now, hands=[]),
                            camera.width, camera.height)
        self.assertAlmostEqual(session.hand_age_s(now), now - 0.05, places=6)
        self.assertGreater(session.hand_age_s(now), HAND_LOST_S,
                           msg="3 秒无手仍没被判成“手走了”")
        self.assertEqual(session.last_hand_ts, 0.05, msg="无手帧把‘有手时刻’刷新了")
        # 时间倒流（乱序帧）时不返回负数
        self.assertEqual(session.hand_age_s(0.0), 0.0)

    def test_since_last_tap_counts_from_a_real_tap(self) -> None:
        """还没敲过 → None；真的敲出事件后按会话时间基计时。"""
        session, camera, paper = _session()
        rng = np.random.default_rng(SEED)
        rest = _pose_at_key(paper, KEY_ID, angles=STYLE_CURL["rest"])
        press = _pose_at_key(paper, KEY_ID, angles=STYLE_CURL["press"], tip_height=1.0)
        self.assertIsNone(session.since_last_tap_s(0.0))
        dt, ts = DT, 0.05
        # 先悬停 2 秒把基线/速度估计稳下来（与 test_tap_detector_world 同一套合成手）
        for _ in range(60):
            session.process(_hand_frame(rest, camera, ts, rng), camera.width, camera.height)
            ts += dt
        self.assertIsNone(session.last_tap_ts, msg="悬停就触发了敲击")
        for _ in range(2):  # 真敲一下
            session.process(_hand_frame(press, camera, ts, rng),
                            camera.width, camera.height)
            ts += dt
        # 敲击在“抬起”那一帧确认（RELEASE_GRACE），所以还要喂一帧悬停
        session.process(_hand_frame(rest, camera, ts, rng), camera.width, camera.height)
        self.assertIsNotNone(session.last_tap_ts, msg="真敲击没有留下时间戳")
        tap_ts = session.last_tap_ts
        self.assertAlmostEqual(session.since_last_tap_s(tap_ts + 1.5), 1.5, places=6)
        self.assertEqual(session.since_last_tap_s(tap_ts - 1.0), 0.0)


# ---------------------------------------------------------------------------
# ② 快照：两个新字段默认 None，且能带着值走
# ---------------------------------------------------------------------------

class SnapshotFieldTest(unittest.TestCase):
    def test_new_fields_default_to_none(self) -> None:
        snapshot = CameraSnapshot("已标定")
        self.assertIsNone(snapshot.hand_age_s)
        self.assertIsNone(snapshot.since_last_tap_s)
        filled = CameraSnapshot("已标定", hand_age_s=0.25, since_last_tap_s=4.0)
        self.assertEqual((filled.hand_age_s, filled.since_last_tap_s), (0.25, 4.0))

    def test_snapshot_carries_session_readings(self) -> None:
        """session 的读数能被装配进快照（与 camera_play 里那三行同构）。"""
        session, camera, paper = _session()
        rng = np.random.default_rng(SEED)
        rest = _pose_at_key(paper, KEY_ID, angles=STYLE_CURL["rest"])
        session.process(_hand_frame(rest, camera, 0.05, rng), camera.width, camera.height)
        now = 2.45
        snapshot = CameraSnapshot(
            "已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8), calibrated=True,
            hand_age_s=session.hand_age_s(now),
            since_last_tap_s=session.since_last_tap_s(now))
        self.assertAlmostEqual(snapshot.hand_age_s, 2.40, places=6)
        self.assertIsNone(snapshot.since_last_tap_s, msg="没敲过不该有“距上次敲击”")


# ---------------------------------------------------------------------------
# ③ 规则：四条提示 + 优先级（纯函数，不看 self 状态）
# ---------------------------------------------------------------------------

def _view(page: str = "free") -> GameView:
    view = GameView(PianoRenderer(_config()), None, page)
    view.page = page
    return view


def _snapshot(*, calibrated: bool = True, preview: bool = True,
              hand_age_s: float | None = 0.25,
              world_use_rate: float | None = None) -> CameraSnapshot:
    return CameraSnapshot(
        "已标定",
        preview=np.zeros((16, 16, 3), dtype=np.uint8) if preview else None,
        calibrated=calibrated, hover=12, depth_mm=18.4, depth_channel="world",
        fps=29.7, reproj_mm=0.36,
        world_use_rate=world_use_rate, hand_age_s=hand_age_s)


class CoachHintRuleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.view = _view()

    def test_uncalibrated_or_without_preview_is_silent(self) -> None:
        """未标定/没预览时不抢话（那种情况状态带已经写着标定提示）。"""
        self.assertIsNone(self.view.coach_hint(None))
        self.assertIsNone(self.view.coach_hint(_snapshot(calibrated=False)))
        self.assertIsNone(self.view.coach_hint(_snapshot(preview=False)))
        # 明确用 warn 的情形也不能在未标定时漏出来
        self.assertIsNone(self.view.coach_hint(
            _snapshot(calibrated=False, hand_age_s=None)))

    def test_never_seen_a_hand_asks_to_raise_it(self) -> None:
        hint = self.view.coach_hint(_snapshot(hand_age_s=None))
        self.assertEqual(hint, (HINT_NO_HAND, "warn"))
        self.assertIn("20~40cm", hint[0], msg="没说清手的合适距离")
        self.assertLessEqual(_cjk_count(hint[0]), 18)

    def test_hand_gone_for_three_seconds(self) -> None:
        hint = self.view.coach_hint(_snapshot(hand_age_s=3.0))
        self.assertEqual(hint, (HINT_HAND_LOST, "warn"))
        self.assertLessEqual(_cjk_count(hint[0]), 18)

    def test_fresh_hand_is_silent(self) -> None:
        """刚有手（含 3D 使用率正常）就闭嘴，不要打扰正在弹的人。"""
        self.assertIsNone(self.view.coach_hint(_snapshot(hand_age_s=0.05)))
        self.assertIsNone(self.view.coach_hint(
            _snapshot(hand_age_s=0.3, world_use_rate=0.9)))
        # 阈值边界：正好 = HAND_LOST_S 还不算“走了”（用 > 判定）
        self.assertIsNone(self.view.coach_hint(_snapshot(hand_age_s=HAND_LOST_S)))

    def test_low_world_use_rate_is_info(self) -> None:
        hint = self.view.coach_hint(_snapshot(hand_age_s=0.25, world_use_rate=0.3))
        self.assertEqual(hint, (HINT_LOW_3D, "info"))
        self.assertLessEqual(_cjk_count(hint[0]), 18)

    def test_high_world_use_rate_is_silent(self) -> None:
        self.assertIsNone(self.view.coach_hint(
            _snapshot(hand_age_s=0.25, world_use_rate=0.9)))
        # 边界：正好 = WORLD_USE_FLOOR 不提示（与 status_detail 的黄灯线一致）
        self.assertIsNone(self.view.coach_hint(
            _snapshot(hand_age_s=0.25, world_use_rate=WORLD_USE_FLOOR)))

    def test_missing_hand_beats_low_3d(self) -> None:
        """手都不在画面里，说“3D 跟踪不稳”是答非所问：先取无手那条。"""
        hint = self.view.coach_hint(_snapshot(hand_age_s=None, world_use_rate=0.2))
        self.assertEqual(hint, (HINT_NO_HAND, "warn"))
        hint = self.view.coach_hint(_snapshot(hand_age_s=3.5, world_use_rate=0.2))
        self.assertEqual(hint, (HINT_HAND_LOST, "warn"))
        # 手刚回来但 3D 很差 → 这时才轮到 info 那条
        hint = self.view.coach_hint(_snapshot(hand_age_s=0.2, world_use_rate=0.3))
        self.assertEqual(hint, (HINT_LOW_3D, "info"))


# ---------------------------------------------------------------------------
# ④ 渲染：状态带首行 & 练习页键盘上方（无头，靠像素宽度反推画了哪句话）
# ---------------------------------------------------------------------------

def _ink_columns(box: np.ndarray) -> tuple[int, int] | None:
    """一块图里“被画过”的列范围（与底色 SURFACE 明显不同的像素）。"""
    diff = np.abs(box.astype(np.int16) - np.asarray(SURFACE, dtype=np.int16))
    mask = diff.max(axis=2) > 16
    columns = np.nonzero(mask.any(axis=0))[0]
    if columns.size == 0:
        return None
    return int(columns.min()), int(columns.max())


def _ink_rows(box: np.ndarray) -> tuple[int, int] | None:
    diff = np.abs(box.astype(np.int16) - np.asarray(SURFACE, dtype=np.int16))
    mask = diff.max(axis=2) > 16
    rows = np.nonzero(mask.any(axis=1))[0]
    if rows.size == 0:
        return None
    return int(rows.min()), int(rows.max())


class _StubCamera:
    def __init__(self, snapshot) -> None:
        self.snapshot = snapshot

    stop_event = SimpleNamespace(is_set=lambda: False)
    commands = SimpleQueue()
    taps = SimpleQueue()
    thread = SimpleNamespace(is_alive=lambda: True)


class StatusStripHintTest(unittest.TestCase):
    def _stage_with(self, snapshot) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        view = _view("free")
        view.camera = _StubCamera(snapshot)
        left, top, right, bottom = view.keybed_rect()
        stage = np.zeros((STAGE_HEIGHT, STAGE_WIDTH, 3), dtype=np.uint8)
        view.draw_status_strip(stage)
        return stage, (left, bottom + 8, right, bottom + 8 + STATUS_STRIP - 8)

    def test_hint_text_lands_in_the_top_row(self) -> None:
        """状态带上半行画的就是 hint 那句话：像素宽度必须对上它的字宽。"""
        for snapshot, text in (
            (_snapshot(hand_age_s=None), HINT_NO_HAND),
            (_snapshot(hand_age_s=3.0), HINT_HAND_LOST),
            (_snapshot(hand_age_s=0.25, world_use_rate=0.3), HINT_LOW_3D),
        ):
            stage, (left, y, right, _bottom) = self._stage_with(snapshot)
            top_row = stage[y + 3:y + 19, left + 2:right - 2]
            ink = _ink_columns(top_row)
            self.assertIsNotNone(ink, msg=f"状态带首行没画出字：{text}")
            expected_start = 12 - 2  # put_text 的起点 left+12，减去裁掉的 2px
            expected_end = 12 + text_width(text, .46) - 2
            self.assertLessEqual(abs(ink[0] - expected_start), 4,
                                 msg=f"首行起点不对：{ink} vs {expected_start}")
            self.assertLessEqual(abs(ink[1] - expected_end), 8,
                                 msg=f"首行不是“{text}”（右端 {ink[1]} vs {expected_end}）")

    def test_hint_differs_from_the_numbers_only_band(self) -> None:
        """同一条快照，只有 hand_age 变了：状态带首行像素必须明显不同。

        只比首行那一条（y+3~y+19）：没有提示时那里是空白，有提示时是整句字，
        差值才不会被下面那行读数稀释。
        """
        quiet, (left, y, right, _bottom) = self._stage_with(_snapshot(hand_age_s=0.2))
        loud, (left2, y2, right2, _bottom2) = self._stage_with(_snapshot(hand_age_s=3.0))
        self.assertEqual((left, y, right), (left2, y2, right2))
        top = (slice(y + 3, y + 19), slice(left + 2, right - 2))
        diff = float(np.abs(quiet.astype(int) - loud.astype(int))[top].mean())
        self.assertGreater(diff, 2.0,
                           msg="“手走了”与“手还在”的首行画出了同一块像素")

    def test_two_lines_stay_inside_the_46px_band(self) -> None:
        """最满的一屏（下压/帧率/残差/3D/半键盘全在）也不能溢出 46×684。"""
        snapshot = CameraSnapshot(
            "已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8), calibrated=True,
            hover=12, depth_mm=18.4, depth_channel="world", fps=29.7, reproj_mm=0.36,
            world_use_rate=0.3, restricted_band=(40.0, 120.0), hand_age_s=None)
        stage, (left, y, right, bottom) = self._stage_with(snapshot)
        band = stage[y + 2:bottom - 1, left + 2:right - 2]
        ink = _ink_columns(band)
        self.assertIsNotNone(ink)
        self.assertLess(ink[1], right - left - 4, msg=f"状态带文字越过右边界：{ink}")
        rows = _ink_rows(band)
        self.assertIsNotNone(rows)
        self.assertLessEqual(rows[1], bottom - y - 3, msg=f"状态带文字压到底边：{rows}")


class PracticeHintLineTest(unittest.TestCase):
    def _practice_stage(self, snapshot) -> tuple[np.ndarray, int, int]:
        view = GameView(PianoRenderer(_config()), None, "home")
        view.open_library("practice")
        view.choose_song(0)
        view.camera = _StubCamera(snapshot)
        stage = view.frame(now=1.0, viewport=None)
        return stage, view.panel_y, view.practice.finished

    def test_hint_appears_above_the_keyboard_on_the_practice_page(self) -> None:
        """练习页在成绩带标题行右侧再画一行同一句话（键盘上方，不遮谱）。"""
        quiet, panel_y, finished = self._practice_stage(_snapshot(hand_age_s=0.2))
        self.assertFalse(finished)
        loud, quiet_y, _ = self._practice_stage(_snapshot(hand_age_s=3.0))
        self.assertEqual((panel_y, quiet_y), (panel_y, panel_y))
        baseline = panel_y + SCORE_TOP + 51
        band = (slice(baseline - 15, baseline + 4),
                slice(PANEL_X + 380, PANEL_X + 740))
        diff = float(np.abs(quiet.astype(int) - loud.astype(int))[band].mean())
        self.assertGreater(diff, 2.0, msg="键盘上方那行提示没有画出来")
        # 提示靠右：左半边（歌名/副标题）不该被改动
        left_band = (slice(baseline - 15, baseline + 4), slice(PANEL_X, PANEL_X + 300))
        left_diff = float(np.abs(quiet.astype(int) - loud.astype(int))[left_band].mean())
        self.assertLess(left_diff, 1.0, msg="提示压到了左侧歌名/副标题上")

    def test_no_hint_line_when_nothing_to_say(self) -> None:
        quiet, _panel_y, _ = self._practice_stage(_snapshot(hand_age_s=0.2))
        same, _panel_y, _ = self._practice_stage(
            _snapshot(hand_age_s=0.2, world_use_rate=0.95))
        diff = float(np.abs(quiet.astype(int) - same.astype(int)).mean())
        self.assertLess(diff, 0.5, msg="没什么可说的时候仍然画了提示")

    def test_teaching_page_puts_the_hint_on_the_title_row(self) -> None:
        """教学页没有成绩带：提示落在标题行右侧，同样靠右、不压标题。"""

        def stage(snapshot):
            view = GameView(PianoRenderer(_config()), None, "home")
            view.open_library("teaching")
            view.choose_song(0)
            view.camera = _StubCamera(snapshot)
            return view.frame(now=view.flash_at + 1.0, viewport=None), view.panel_y

        quiet, panel_y = stage(_snapshot(hand_age_s=0.2))
        loud, quiet_y = stage(_snapshot(hand_age_s=None))
        self.assertEqual(panel_y, quiet_y)
        baseline = panel_y + 74
        right_band = (slice(baseline - 15, baseline + 4),
                      slice(PANEL_X + 380, PANEL_X + 740))
        self.assertGreater(
            float(np.abs(quiet.astype(int) - loud.astype(int))[right_band].mean()), 2.0,
            msg="教学页标题行右侧没有出现提示")
        title_band = (slice(baseline - 20, baseline + 6), slice(PANEL_X, PANEL_X + 330))
        self.assertLess(
            float(np.abs(quiet.astype(int) - loud.astype(int))[title_band].mean()), 1.0,
            msg="提示压到了教学页标题上")


if __name__ == "__main__":
    unittest.main()
