"""应用内诊断页（第 17 轮）：入口、排版、自检表、后台线程、摄像头红线。

为什么值得单独钉：
    这一页是"用户报障时的那张截图"。它一旦出错，害的不是玩的人，而是**排查问题的人**：
    版本号写错、路径指错、自检表少一项、失败项还画成绿的——每一种都会把人带偏。

四条断言边界（按可以诚实验证的层次划分）：
    ① 路由：点诊断能进、Esc/返回能回，且 home/library 现有键位语义逐项没变；
    ② 排版：两种 viewport 下都非空白、每行字都落在画布内（用 `text_width` 与像素反推）；
    ③ 自检表：注入"全 OK"与"带失败项"两批结果，断言行文、颜色与像素；
    ④ 不阻塞 / 不碰摄像头：用假自检（含 sleep）证明首帧远比自检便宜，
       并用 spy 断言调用时 `probe_camera=False`——本文件绝不需要真的 import mediapipe，
       也绝不点亮摄像头。
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 让 python tests/test_diagnostics.py 不设 PYTHONPATH 也能跑
    sys.path.insert(0, str(ROOT))

from src.app import diagnostics_page as dp  # noqa: E402
from src.app.game_window import (  # noqa: E402
    DIAG_BUTTON, FREE_BUTTON, HOME_BUTTON, HOME_BUTTONS, PLAY_BUTTON, REFRESH_BUTTON,
    SONG_BUTTONS, STAGE_HEIGHT, STAGE_WIDTH, TEACH_BUTTON, GameView, Viewport, escape_action,
)
from src.app.practice import RED  # noqa: E402
from src.app.render import APP_BACKGROUND, WHITE, PianoRenderer  # noqa: E402
from src.app.selfcheck import Check  # noqa: E402
from tools.night.render_pages import render_page  # noqa: E402

# 假自检的耗时。所有"不阻塞"的断言都以它为基准做**相对**比较，不写死毫秒阈值：
# 机器负载会变，写死 50ms 这种数字迟早误报。
CHECK_SLEEP_S = 0.35
SLOW_SLEEP_S = 0.60
EDGE = 8  # 允许贴近画布边缘的余量

OK_CHECKS = (
    Check("Python 版本", True, "3.13.15（需要 ≥3.10）"),
    Check("手部模型", True, r"models\hand_landmarker.task 7,819,105 字节"),
)
FAIL_CHECKS = (
    Check("Python 版本", True, "3.13.15（需要 ≥3.10）"),
    Check("手部模型", False, r"models\hand_landmarker.task 缺失。先跑 scripts/fetch_models.py"),
)


# ---------------------------------------------------------------------------
# 假对象：声卡 / 自检 / 摄像头
# ---------------------------------------------------------------------------

class StubSound:
    """PianoSound 的替身：主页会读 `error`，诊断页会通过它发声（本页其实不发）。"""

    error = False

    def play(self, *_args, **_kwargs) -> None:
        pass


class SpyCollect:
    """记录调用参数的假自检：既给结果，也能证明调用时 `probe_camera=False`。"""

    def __init__(self, checks=OK_CHECKS, sleep: float = 0.0) -> None:
        self.checks = checks
        self.sleep = sleep
        self.calls: list[tuple[Path, dict]] = []

    def __call__(self, root, **kwargs):
        self.calls.append((Path(root), dict(kwargs)))
        if self.sleep:
            time.sleep(self.sleep)
        return list(self.checks)


class SpyCamera:
    """只允许读 `snapshot` 的假相机：证明诊断页没有偷偷调其它东西。"""

    def __init__(self, snapshot) -> None:
        object.__setattr__(self, "snapshot", snapshot)
        object.__setattr__(self, "touched", [])

    def __getattr__(self, name):
        self.touched.append(name)
        raise AssertionError(f"诊断页不该碰相机的 `{name}`")


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _environment(config: dict) -> dp.Environment:
    return dp.Environment(
        version_line="纸上虚拟钢琴 1.1.0 (dev, commit d69aa62, dirty)",
        files=(("仓库根", str(ROOT)),
               ("配置文件", r"config\dev.json  3,363 字节"),
               ("模型文件", r"models\hand_landmarker.task  7,819,105 字节")),
        params=dp.read_params(config))


def _view(*, page: str = "home", collect: SpyCollect | None = None,
          config: dict | None = None, camera=None) -> GameView:
    config = config or _config()
    panel = dp.DiagnosticsPage(ROOT, config=config, collect=collect or SpyCollect(),
                               environment=lambda: _environment(config))
    view = GameView(PianoRenderer(config), StubSound(), page, config=config, selfcheck=panel)
    view.camera = camera
    return view


def _center(bounds) -> tuple[int, int]:
    return (bounds[0] + bounds[2]) // 2, (bounds[1] + bounds[3]) // 2


def _overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _texts(view: GameView) -> list[str]:
    return [line.text for line in
            view.selfcheck.layout(camera_text=view.camera_text(),
                                  width=STAGE_WIDTH, height=STAGE_HEIGHT)]


def _rows(view: GameView, needle: str) -> list[dp.Line]:
    return [line for line in
            view.selfcheck.layout(camera_text=view.camera_text(),
                                  width=STAGE_WIDTH, height=STAGE_HEIGHT)
            if needle in line.text]


def _ink(image: np.ndarray) -> tuple[int, int, int, int]:
    """(最左列, 最右列, 最上行, 最下行) 的"画过"范围；全空时返回 -1。"""
    diff = np.abs(image.astype(np.int16) - np.asarray(APP_BACKGROUND, dtype=np.int16))
    mask = diff.max(axis=2) > EDGE
    columns = np.nonzero(mask.any(axis=0))[0]
    rows = np.nonzero(mask.any(axis=1))[0]
    if columns.size == 0 or rows.size == 0:
        return -1, -1, -1, -1
    return int(columns.min()), int(columns.max()), int(rows.min()), int(rows.max())


def _red_pixels(image: np.ndarray) -> int:
    """偏红像素数（失败色 RED 是 BGR (117,131,246)：R 明显高于 G/B，且不是琥珀色）。"""
    blue = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    red = image[:, :, 2].astype(np.int16)
    mask = (red > 120) & (red - green > 60) & (red - blue > 60)
    return int(mask.sum())


# ---------------------------------------------------------------------------
# ① 路由：进得去、回得来，且没改别处的键位语义
# ---------------------------------------------------------------------------

class RoutingTest(unittest.TestCase):
    def test_home_has_the_diagnostics_button_and_nothing_moved(self) -> None:
        view = _view()
        controls = view.controls()
        self.assertIn(DIAG_BUTTON, controls)
        self.assertEqual(controls.index(DIAG_BUTTON), len(HOME_BUTTONS) - 1,
                         msg="诊断按钮应排在三个主按钮之后（Tab 顺序不插队）")
        for bounds in (TEACH_BUTTON, PLAY_BUTTON, FREE_BUTTON):
            self.assertFalse(_overlap(DIAG_BUTTON, bounds),
                             msg=f"诊断按钮压到了 {bounds}")

    def test_home_and_library_controls_are_unchanged_in_front(self) -> None:
        """加按钮不许改变"前三个是什么"与选曲页的 Tab 顺序——那是现有键位语义的一部分。"""
        view = _view()
        self.assertEqual(view.controls()[:3], (TEACH_BUTTON, PLAY_BUTTON, FREE_BUTTON))
        view.open_library("teaching")
        self.assertEqual(view.controls(),
                         (HOME_BUTTON, *SONG_BUTTONS[:len(view.songs)]))

    def test_clicking_the_button_enters_the_page_and_starts_a_check(self) -> None:
        spy = SpyCollect()
        view = _view(collect=spy)
        self.assertEqual(view.page, "home")
        self.assertEqual(view.click_home(_center(DIAG_BUTTON)), "diagnostics")
        self.assertEqual(view.page, "diagnostics")
        self.assertTrue(view.selfcheck.running, msg="进页面就该起一轮自检")
        self.assertTrue(view.selfcheck.wait(10))
        self.assertEqual(len(spy.calls), 1)

    def test_escape_returns_to_home_from_the_diagnostics_page(self) -> None:
        view = _view()
        view.click_home(_center(DIAG_BUTTON))
        self.assertEqual(escape_action(view.page, fullscreen=False), "back")
        self.assertEqual(view.back_target(), "home")
        # Esc 的"回上一层"在 run_game 里就是这两步：算动作 → 进 back_target()。
        view.enter(view.back_target())
        self.assertEqual(view.page, "home")

    def test_escape_semantics_for_home_and_library_are_untouched(self) -> None:
        view = _view(page="home")
        self.assertEqual(escape_action("home", fullscreen=False), "quit")
        self.assertEqual(escape_action("home", fullscreen=True), "fullscreen")
        self.assertEqual(escape_action("library", fullscreen=False), "back")
        view.open_library("practice")
        self.assertEqual(view.back_target(), "home", msg="还没选曲：返回该回主页")
        view.choose_song(0)
        self.assertEqual(view.back_target(), "library", msg="选曲页回主页、演奏页回选曲")

    def test_back_button_on_the_page_goes_home(self) -> None:
        view = _view()
        view.click_home(_center(DIAG_BUTTON))
        self.assertEqual(view.click_home(_center(HOME_BUTTON)), "home")
        self.assertEqual(view.page, "home")
        self.assertEqual(view.controls(), HOME_BUTTONS)

    def test_refresh_button_re_runs_the_check_without_leaving(self) -> None:
        spy = SpyCollect()
        view = _view(collect=spy)
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.wait(10))
        self.assertEqual(len(spy.calls), 1)
        self.assertEqual(view.click_home(_center(REFRESH_BUTTON)), "refresh")
        self.assertEqual(view.page, "diagnostics", msg="重新检查不该离开页面")
        self.assertTrue(view.selfcheck.wait(10))
        self.assertEqual(len(spy.calls), 2)


# ---------------------------------------------------------------------------
# ② 排版：非空白、不越界、该有的字都在
# ---------------------------------------------------------------------------

class LayoutTest(unittest.TestCase):
    def test_every_line_fits_inside_the_stage(self) -> None:
        view = _view(collect=SpyCollect(FAIL_CHECKS))
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.wait(10))
        lines = view.selfcheck.layout(camera_text=view.camera_text(),
                                      width=STAGE_WIDTH, height=STAGE_HEIGHT)
        self.assertGreater(len(lines), 10)
        for line in lines:
            self.assertGreaterEqual(line.x, EDGE, msg=f"左边越界：{line.text}")
            self.assertLessEqual(line.right(), STAGE_WIDTH - EDGE,
                                 msg=f"右边越界：{line.text}（右端 {line.right():.1f}）")
            self.assertLessEqual(line.baseline, STAGE_HEIGHT - EDGE,
                                 msg=f"底部越界：{line.text}")

    def test_page_is_not_blank_at_two_viewports(self) -> None:
        view = _view()
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.wait(10))
        for size in ((1440, 900), (1280, 720)):
            viewport = Viewport.fit(*size)
            image, _native = render_page(view, viewport, now=1.0)
            self.assertEqual(image.shape[:2], (viewport.height, viewport.width))
            self.assertGreater(float(image.std()), 5.0,
                               msg=f"{size} 下诊断页几乎空白（std={image.std():.2f}）")
            left, right, top, bottom = _ink(image)
            self.assertGreaterEqual(left, 0, msg=f"{size} 下什么都没画")
            self.assertGreaterEqual(left, EDGE)
            self.assertLessEqual(right, viewport.width - EDGE,
                                 msg=f"{size} 下有像素越过右边界：{right}")
            self.assertLessEqual(bottom, viewport.height - EDGE,
                                 msg=f"{size} 下有像素越过下边界：{bottom}")
            self.assertGreaterEqual(top, 0)

    def test_version_paths_and_params_are_all_on_the_page(self) -> None:
        view = _view()
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.wait(10))
        texts = _texts(view)
        joined = "\n".join(texts)
        self.assertIn(_environment(_config()).version_line, joined,
                      msg="版本行（含 commit/dirty）没画出来")
        for needle in (str(ROOT), r"config\dev.json", r"models\hand_landmarker.task",
                       "detector.depth_source", "ui.view_mode", "vision.median_window",
                       "judge.offset_ms", "摄像头"):
            self.assertIn(needle, joined, msg=f"页面上缺了「{needle}」")

    def test_running_state_says_it_is_checking(self) -> None:
        view = _view(collect=SpyCollect(sleep=SLOW_SLEEP_S))
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.running)
        texts = _texts(view)
        self.assertTrue(any("正在检查" in text for text in texts),
                        msg="自检还没跑完时应当先画“正在检查…”")
        self.assertFalse(any(text.startswith("[OK]") for text in texts),
                         msg="结果还没到就画出了自检行")
        self.assertTrue(view.selfcheck.wait(10))

    def test_wrapping_keeps_long_text_inside_the_width(self) -> None:
        long_detail = "缺失。" + "目录里没有这一项；" * 12
        parts = dp.wrap_text(f"[失败] 手部模型 —— {long_detail}", .5, 400)
        self.assertGreater(len(parts), 1, msg="这么长的文案居然没折行")
        self.assertLessEqual(len(parts), 2, msg="折行数应受控（否则整表会溢出）")
        for part in parts:
            self.assertLessEqual(dp.text_width(part, .5), 400 + 1e-6,
                                 msg=f"折出来的行仍然超宽：{part}")
        self.assertTrue(dp.elide("很长" * 200, .5, 300).endswith("…"),
                        msg="截断没收口，读者不知道后面还有内容")


# ---------------------------------------------------------------------------
# ③ 自检表：全 OK 与带失败项
# ---------------------------------------------------------------------------

class SelfCheckTableTest(unittest.TestCase):
    def _done(self, checks) -> GameView:
        view = _view(collect=SpyCollect(checks))
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.wait(10))
        return view

    def test_all_ok_table_is_white_and_says_ok(self) -> None:
        view = self._done(OK_CHECKS)
        rows = [line for line in
                view.selfcheck.layout(camera_text=view.camera_text(),
                                      width=STAGE_WIDTH, height=STAGE_HEIGHT)
                if line.text.startswith("[OK]") or line.text.startswith("[失败]")]
        self.assertEqual(len(rows), len(OK_CHECKS), msg="自检行数与结果条数对不上")
        for line in rows:
            self.assertEqual(line.color, WHITE, msg=f"全 OK 的行不该有别的颜色：{line.text}")
            self.assertIn("——", line.text, msg="行内缺少「名称 —— 说明」")
        self.assertTrue(any("2/2 通过" in text for text in _texts(view)))

    def test_failed_row_is_red_and_says_failed(self) -> None:
        view = self._done(FAIL_CHECKS)
        rows = _rows(view, "手部模型")
        self.assertTrue(rows, msg="失败项没有画出来")
        head = rows[0]
        self.assertTrue(head.text.startswith("[失败]"), msg=f"失败行标记不对：{head.text}")
        self.assertEqual(head.color, RED, msg="失败行不是红系颜色")
        self.assertIn("缺失", head.text)
        summary = [line for line in
                   view.selfcheck.layout(camera_text=view.camera_text(),
                                         width=STAGE_WIDTH, height=STAGE_HEIGHT)
                   if "通过" in line.text][0]
        self.assertIn("1 项未通过", summary.text)
        self.assertEqual(summary.color, RED, msg="有失败项时右上角的统计也该是红的")

    def test_failure_color_reaches_the_pixels(self) -> None:
        ok_view = self._done(OK_CHECKS)
        fail_view = self._done(FAIL_CHECKS)
        viewport = Viewport.fit(1440, 900)
        ok_image, _ = render_page(ok_view, viewport, now=1.0)
        fail_image, _ = render_page(fail_view, viewport, now=1.0)
        self.assertEqual(_red_pixels(ok_image), 0, msg="全 OK 的页面里出现了红字")
        self.assertGreater(_red_pixels(fail_image), 100,
                           msg="带失败项的页面里找不到红字（颜色没画到像素上）")
        # 只比失败行那一条：整页均值会被大片深色背景稀释，说明不了问题。
        baseline = _rows(fail_view, "手部模型")[0].baseline
        scale = viewport.height / STAGE_HEIGHT
        band = slice(max(0, round((baseline - 18) * scale)),
                     round((baseline + 30) * scale))
        diff = float(np.abs(ok_image.astype(int) - fail_image.astype(int))[band].mean())
        self.assertGreater(diff, 1.0, msg="失败行与全 OK 行画出了同一块像素")

    def test_result_lands_only_after_the_background_thread_reports(self) -> None:
        view = _view(collect=SpyCollect(OK_CHECKS, sleep=CHECK_SLEEP_S))
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.running)
        self.assertEqual(view.selfcheck.checks, ())
        self.assertIsNone(view.selfcheck.runner.elapsed_s)
        self.assertTrue(view.selfcheck.wait(10))
        self.assertFalse(view.selfcheck.running)
        self.assertEqual(len(view.selfcheck.checks), len(OK_CHECKS))
        self.assertGreater(view.selfcheck.runner.elapsed_s, CHECK_SLEEP_S - 0.05,
                           msg="自检耗时应当是真测出来的，不是估的")

    def test_missing_judge_key_is_shown_as_unset(self) -> None:
        config = _config()
        config.pop("judge", None)
        params = dict(dp.read_params(config))
        text = params["判定偏移 judge.offset_ms"]
        self.assertTrue(text.startswith("未设置"), msg=f"没有 judge 键时应写未设置：{text}")
        self.assertIn("offset_ms", text, msg="应顺带指出有效值其实来自顶层 offset_ms")
        config["judge"] = {"offset_ms": 25}
        self.assertEqual(dict(dp.read_params(config))["判定偏移 judge.offset_ms"], "25 ms")


# ---------------------------------------------------------------------------
# ④ 不阻塞 / 不碰摄像头
# ---------------------------------------------------------------------------

class NonBlockingTest(unittest.TestCase):
    def test_first_frame_is_far_cheaper_than_the_check_itself(self) -> None:
        spy = SpyCollect(OK_CHECKS, sleep=CHECK_SLEEP_S)
        view = _view(collect=spy)
        started = time.perf_counter()
        view.click_home(_center(DIAG_BUTTON))
        image = view.frame(now=0.0)
        elapsed = time.perf_counter() - started
        self.assertEqual(image.shape[:2], (STAGE_HEIGHT, STAGE_WIDTH))
        self.assertLess(elapsed, CHECK_SLEEP_S / 5,
                        msg=f"首帧 {elapsed * 1000:.1f}ms，超过假自检 "
                            f"{CHECK_SLEEP_S * 1000:.0f}ms 的 1/5——界面被自检卡住了")
        self.assertTrue(view.selfcheck.running, msg="首帧之后自检应该还在后台跑")
        self.assertTrue(view.selfcheck.wait(10))

    def test_frames_while_checking_stay_cheap(self) -> None:
        spy = SpyCollect(FAIL_CHECKS, sleep=SLOW_SLEEP_S)
        view = _view(collect=spy)
        view.click_home(_center(DIAG_BUTTON))
        for index in range(5):
            started = time.perf_counter()
            view.frame(now=index * 0.024)
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, SLOW_SLEEP_S / 5,
                            msg=f"第 {index} 帧耗时 {elapsed * 1000:.1f}ms，"
                                f"超过假自检 {SLOW_SLEEP_S * 1000:.0f}ms 的 1/5")
        self.assertTrue(view.selfcheck.running, msg="这几帧画完，自检应该还在跑")
        self.assertTrue(view.selfcheck.wait(10))

    def test_frames_after_the_result_stay_cheap(self) -> None:
        view = _view(collect=SpyCollect(OK_CHECKS, sleep=SLOW_SLEEP_S))
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.wait(10))
        for index in range(3):
            started = time.perf_counter()
            view.frame(now=1.0 + index * 0.024)
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, SLOW_SLEEP_S / 5,
                            msg=f"结果落地后第 {index} 帧仍要 {elapsed * 1000:.1f}ms")

    def test_selfcheck_is_always_asked_not_to_probe_the_camera(self) -> None:
        spy = SpyCollect()
        view = _view(collect=spy)
        view.click_home(_center(DIAG_BUTTON))
        self.assertTrue(view.selfcheck.wait(10))
        self.assertEqual(len(spy.calls), 1)
        root, kwargs = spy.calls[0]
        self.assertEqual(root, ROOT)
        self.assertEqual(kwargs, {"probe_camera": False},
                         msg="诊断页必须写死 probe_camera=False（摄像头指示灯不能被点亮）")

    def test_the_page_only_reads_an_already_open_camera(self) -> None:
        snapshot = SimpleNamespace(preview=np.zeros((480, 640, 3), dtype=np.uint8))
        camera = SpyCamera(snapshot)
        view = _view(camera=camera)
        self.assertEqual(view.camera_text(), "640×480（实时画面）")
        view.click_home(_center(DIAG_BUTTON))
        image = view.frame(now=0.0)  # 渲染整页：只允许读 snapshot
        self.assertEqual(image.shape[:2], (STAGE_HEIGHT, STAGE_WIDTH))
        self.assertEqual(camera.touched, [], msg=f"诊断页碰了相机的 {camera.touched}")
        self.assertTrue(view.selfcheck.wait(10))

    def test_camera_row_says_off_when_no_camera_is_open(self) -> None:
        view = _view()
        self.assertIn("未开启", view.camera_text())
        self.assertIn("1280×720", view.camera_text(),
                      msg="没开相机时应退到配置里的分辨率，而不是留空")


if __name__ == "__main__":
    unittest.main()
