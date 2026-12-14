"""多分辨率 / 窗口尺寸适配（第 32 轮）：四个真实尺寸下的版面、最小尺寸守卫与降级。

为什么这一轮要单独钉：
    界面原来只在 1440×900（视口 984×900）与 1280×720 下验过，而真实笔记本常见
    1366×768 与 1920×1080，用户还会把窗口拉小。舞台是固定的 1120×1024、
    `Viewport.fit` 只做等比缩放，所以"某个尺寸下会不会溢出"不能靠眼睛看截图判断：
    要么用矩形数学把每页的关键框算出来（快、稳、与像素无关），要么就什么都证明不了。

四条断言边界：
    ① 矩形：每页"必须留在舞台里 / 必须互不重叠"的框，在四个尺寸下逐条过一遍；
    ② 像素：出图非空白、墨迹不贴在视口边上（与矩形口径互为交叉验证）；
    ③ 守卫：900×600 以下只画一句提示、不画整页；四条尺寸（含扣掉标题栏的真实
       客户区）都必须走"正常整页"这一支；`run_game` 的循环真的能跑过提示那一支；
    ④ 长内容：长曲目结算页 18 行逐音表、诊断页压到 `TABLE_MAX_Y` 的自检表，
       都在自己的画布内收住。

无头、不出声、不碰摄像头：页面状态一律走 `tools/night/render_pages` 那套构造
（假相机 + 假声卡），诊断页用注入的假自检（要的是**最坏版面**，不是本机数字）。
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 让 python tests/test_layout_sizes.py 不设 PYTHONPATH 也能跑
    sys.path.insert(0, str(ROOT))

from src.app import diagnostics_page as dp  # noqa: E402
from src.app.game_window import (  # noqa: E402
    CHROME_HEIGHT, CHROME_WIDTH, LOOP_TOGGLE_BUTTON, MIN_VISIBLE, MIN_VIEWPORT_HEIGHT,
    MIN_VIEWPORT_WIDTH, SIDEBAR_LEFT, SKIP_BUTTON, STAGE_HEIGHT, STAGE_WIDTH,
    TOO_SMALL_HINT, Viewport, initial_window, layout_guard, run_game, too_small_frame,
)
from src.app.practice import RESULT_ROWS, RESULT_ROW_STEP, RESULT_ROW_STEP_LONG  # noqa: E402
from src.app.render import PianoRenderer  # noqa: E402
from src.app.selfcheck import Check  # noqa: E402
from tools.night import layout_sweep as sweep  # noqa: E402
from tools.night.render_pages import render_page  # noqa: E402

SIZES = sweep.SIZES
TITLE_BAR_PX = sweep.TITLE_BAR_PX
EDGE = 4          # 墨迹到视口四条边至少留这么多像素（实测最小值是 9）
EDGE_LINE = 8     # 诊断页每行字到画布边的余量（与 test_diagnostics 同一口径）


def hits(a, b) -> bool:
    """两个矩形真的打起来（两轴都有重叠，不只是擦边）。"""
    return all(value > 0 for value in sweep.overlap(a, b))

# 注入的自检结果：**最坏版面**（10 项、其中一项要折两行），不是本机数字。
CHECKS = tuple(
    Check(f"检查项 {index}", index % 3 != 0,
          "细节。" + "这一项要折行，因为报障时这一行经常很长；" * (2 if index == 0 else 1))
    for index in range(10))


class StubSound:
    """声卡替身：本文件只读 `error`，绝不打开设备。"""

    error = False

    def play(self, *_args, **_kwargs) -> None:
        pass

    def close(self) -> None:
        pass


def fake_collect(_root, **_kwargs):
    return list(CHECKS)


def _config() -> dict:
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    config["debug_taps"] = False
    return config


# ---------------------------------------------------------------------------
# 共用的页面夹具：与 `layout_sweep` 出图用的是同一批页面
# ---------------------------------------------------------------------------

class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _config()
        cls.renderer = PianoRenderer(cls.config)
        cls.views = sweep.build_views(cls.config, cls.renderer, StubSound(),
                                      collect=fake_collect)
        cls.renders: dict[tuple[str, tuple[int, int]], np.ndarray] = {}

    def image(self, name: str, size) -> np.ndarray:
        """某个页面在某个窗口尺寸下的一帧（同一个组合只渲一次）。"""
        key = (name, size)
        if key not in self.renders:
            viewport = Viewport.fit(*size)
            image, _native = render_page(self.views[name], viewport, time.perf_counter())
            self.renders[key] = image
        return self.renders[key]


# ---------------------------------------------------------------------------
# ① 矩形：每页的关键框在四个尺寸下都不越界、不互相压住
# ---------------------------------------------------------------------------

class RectLayoutTest(Fixture):
    def test_every_rect_stays_inside_the_stage_at_every_size(self) -> None:
        for size in SIZES:
            for name, view in self.views.items():
                for label, rect in sweep.rects_for(view, self.renderer).items():
                    edges = sweep.overflow(rect)
                    self.assertEqual(sum(edges.values()), 0,
                                     msg=f"{size} 下 {name} 的「{label}」越界：{rect} → {edges}")

    def test_sweep_measures_all_four_sizes_without_overflow(self) -> None:
        for size in SIZES:
            record = sweep.measure_size(size, self.views, self.renderer, pixels={})
            for name, page in record["pages"].items():
                self.assertEqual(page["overflow_stage_max"], 0,
                                 msg=f"{size} 下 {name} 有矩形越界")
                self.assertEqual(page["overflow_viewport_px"], 0,
                                 msg=f"{size} 下 {name} 在视口里也溢出")
                self.assertFalse(page["clash_failures"],
                                 msg=f"{size} 下 {name} 的关键矩形打起来了：{page['clash_failures']}")

    def test_viewport_fit_keeps_the_aspect_and_centres_the_stage(self) -> None:
        stage_ratio = STAGE_WIDTH / STAGE_HEIGHT
        for size in SIZES:
            viewport = Viewport.fit(*size)
            self.assertLessEqual(viewport.width, size[0])
            self.assertLessEqual(viewport.height, size[1])
            self.assertAlmostEqual(viewport.width / viewport.height, stage_ratio, delta=.01,
                                   msg=f"{size} 下舞台被拉变形了")
            # 居中等分：左右黑边、上下黑边的差不超过 1px
            self.assertLessEqual(abs(viewport.x - (size[0] - viewport.width - viewport.x)), 1)
            self.assertLessEqual(abs(viewport.y - (size[1] - viewport.height - viewport.y)), 1)

    def test_tool_row_clears_the_score_box_and_the_sidebar(self) -> None:
        """练习页那一行止步 x=730：与「得分」盒（736 起）只隔 6px，与侧边栏隔 226px。"""
        for name in ("06_practice", "06_practice_split", "15_practice_metronome"):
            view = self.views[name]
            rects = sweep.rects_for(view, self.renderer)
            row = rects["按钮行"]
            self.assertEqual(row, (SKIP_BUTTON[0], SKIP_BUTTON[1],
                                   LOOP_TOGGLE_BUTTON[2], LOOP_TOGGLE_BUTTON[3]))
            self.assertLessEqual(row[2], SIDEBAR_LEFT, msg=f"{name}：按钮行钻到侧边栏底下")
            self.assertFalse(hits(row, rects["得分盒"]), msg=f"{name}：按钮行压住了「得分」盒")
            self.assertGreaterEqual(sweep.gap(row, rects["得分盒"])[0], 4,
                                    msg=f"{name}：按钮行与得分盒之间没有余量")
            # 按钮行也不许压住键盘、右上角那一列、侧边栏
            self.assertFalse(hits(row, rects["键盘"]), msg=f"{name}：压住键盘")
            self.assertFalse(hits(row, rects["右上列"]), msg=f"{name}：压住右上一列")
            self.assertFalse(hits(row, rects["侧边栏"]), msg=f"{name}：压住侧边栏")

    def test_keyboard_and_sidebar_keep_their_54px_apart(self) -> None:
        for name in ("06_practice", "06_practice_split", "07_teaching", "04_free_未标定"):
            rects = sweep.rects_for(self.views[name], self.renderer)
            self.assertGreaterEqual(sweep.gap(rects["键盘"], rects["侧边栏"])[0], 40,
                                    msg=f"{name}：键盘与侧边栏挤在一起")


# ---------------------------------------------------------------------------
# ② 像素：四个尺寸都画得出来，墨迹不贴边（与矩形口径交叉验证）
# ---------------------------------------------------------------------------

class PixelLayoutTest(Fixture):
    def test_practice_pages_render_non_blank_at_every_size(self) -> None:
        for size in SIZES:
            viewport = Viewport.fit(*size)
            for name in ("06_practice", "06_practice_split", "15_practice_metronome",
                         "17_result_long"):
                image = self.image(name, size)
                self.assertEqual(image.shape[:2], (viewport.height, viewport.width),
                                 msg=f"{size} 下 {name} 没有铺满视口")
                self.assertGreater(float(image.std()), 5.0,
                                   msg=f"{size} 下 {name} 几乎空白（std={image.std():.2f}）")

    def test_ink_stays_inside_the_viewport_at_every_size(self) -> None:
        for size in SIZES:
            viewport = Viewport.fit(*size)
            for name in self.views:
                image = self.image(name, size)
                bounds = sweep.ink_bounds(image)
                self.assertIsNotNone(bounds, msg=f"{size} 下 {name} 什么都没画")
                left, top, right, bottom = bounds
                margins = (left, top, viewport.width - 1 - right, viewport.height - 1 - bottom)
                self.assertGreaterEqual(min(margins), EDGE,
                                        msg=f"{size} 下 {name} 的内容贴到视口边上了：{margins}")

    def test_home_page_is_drawn_at_the_viewport_size(self) -> None:
        """主页是唯一按视口尺寸出图的页（`home(width, height)`），不是舞台缩放。"""
        for size in SIZES:
            viewport = Viewport.fit(*size)
            image = self.image("01_home", size)
            self.assertEqual(image.shape[:2], (viewport.height, viewport.width))
            self.assertGreater(float(image.std()), 5.0)


# ---------------------------------------------------------------------------
# ③ 最小尺寸守卫
# ---------------------------------------------------------------------------

class GuardTest(Fixture):
    def test_four_target_sizes_and_their_client_areas_still_draw(self) -> None:
        for size in SIZES:
            self.assertEqual(layout_guard(*size), "draw", msg=f"{size} 被守卫挡了")
            client = (size[0], size[1] - TITLE_BAR_PX)
            self.assertEqual(layout_guard(*client), "draw",
                             msg=f"{size} 扣掉标题栏后只剩 {client}，被守卫挡了")

    def test_guard_hints_between_the_floor_and_the_fragment_zone(self) -> None:
        for size in ((560, 410), (800, 700), (899, 600), (900, 599), (1000, 599),
                     (640, 480)):
            self.assertEqual(layout_guard(*size), "hint", msg=f"{size} 应该只画提示")

    def test_guard_boundary_is_exactly_the_constants(self) -> None:
        self.assertEqual(layout_guard(MIN_VIEWPORT_WIDTH, MIN_VIEWPORT_HEIGHT), "draw")
        self.assertEqual(layout_guard(MIN_VIEWPORT_WIDTH - 1, MIN_VIEWPORT_HEIGHT), "hint")
        self.assertEqual(layout_guard(MIN_VIEWPORT_WIDTH, MIN_VIEWPORT_HEIGHT - 1), "hint")
        # 最常见的笔记本客户区（1280×720 屏扣标题栏 / 1366×768 屏扣标题栏）留有余量
        for size in ((1280, 720 - TITLE_BAR_PX), (1366, 768 - TITLE_BAR_PX)):
            viewport = Viewport.fit(*size)
            self.assertGreater(viewport.height, MIN_VIEWPORT_HEIGHT)
            self.assertEqual(layout_guard(*size), "draw", msg=f"{size} 被挡在门外")

    def test_guard_skips_a_canvas_that_is_not_laid_out_yet(self) -> None:
        for size in ((0, 0), (1, 1), (MIN_VISIBLE - 1, 900), (900, MIN_VISIBLE - 1)):
            self.assertEqual(layout_guard(*size), "skip", msg=f"{size} 不该画")

    def test_too_small_frame_says_one_thing_in_the_middle(self) -> None:
        for size in ((640, 480), (900, 600)):
            frame = too_small_frame(*size)
            self.assertEqual(frame.shape[:2], (size[1], size[0]))
            bounds = sweep.ink_bounds(frame)
            self.assertIsNotNone(bounds, msg=f"{size} 的提示屏是空白的")
            left, top, right, bottom = bounds
            centre = (left + right) / 2
            self.assertLessEqual(abs(centre - size[0] / 2), size[0] * .1,
                                 msg=f"{size} 的提示没有居中")
            self.assertLessEqual(top, size[1] // 2, msg="提示跑到下半屏去了")
            self.assertGreaterEqual(bottom, size[1] // 2, msg="提示跑到上半屏去了")

    def test_too_small_frame_survives_a_tiny_canvas(self) -> None:
        for size in ((MIN_VISIBLE, MIN_VISIBLE), (120, 80), (400, 240)):
            frame = too_small_frame(*size)
            self.assertEqual(frame.shape[:2], (size[1], size[0]))
            self.assertFalse(np.isnan(frame).any())
        # 提示语只有一句，别在窗口里换行换出一堆碎片
        self.assertLess(len(TOO_SMALL_HINT), 30)

    def test_initial_window_never_exceeds_the_stage_and_uses_the_screen(self) -> None:
        for screen in ((1280, 720), (1366, 768), (1440, 900), (1920, 1080), (1024, 768)):
            width, height = initial_window(*screen)
            self.assertLessEqual(width, STAGE_WIDTH, msg=f"{screen} 开窗比舞台还宽")
            self.assertLessEqual(height, STAGE_HEIGHT, msg=f"{screen} 开窗比舞台还高")
            self.assertGreater(width, 0)
            self.assertGreater(height, 0)
            # 扣掉边框后仍要落在屏幕内（否则窗口下半截会被切掉）
            self.assertLessEqual(width, screen[0])
            self.assertLessEqual(height + TITLE_BAR_PX + 48, screen[1],
                                 msg=f"{screen} 上开窗会超出屏幕（标题栏 + 任务栏已计入）")
            # 开出来就得能画整页，不能一启动就落在"窗口太小"里
            self.assertEqual(layout_guard(width, height), "draw", msg=f"{screen} 开窗太小")
        # 回归钉：旧公式把窗口缩成舞台比例，1366×768 上只有 730×668（本项目 §32 前）
        self.assertEqual(initial_window(1366, 768), (STAGE_WIDTH, 768 - CHROME_HEIGHT))
        self.assertGreater(initial_window(1366, 768)[0], 730)

    def test_headless_loop_survives_the_too_small_branch(self) -> None:
        """把守卫钉到 `hint` 再跑真事件循环：那一支不炸、不画按钮、能自己退出。"""
        import src.app.game_window as gw

        original = gw.layout_guard
        gw.layout_guard = lambda width, height: "hint"
        try:
            run_game(PianoRenderer(self.config), "practice", False, config=self.config,
                     headless=True, frames=4)
        finally:
            gw.layout_guard = original


# ---------------------------------------------------------------------------
# ④ 长内容：结算页 18 行逐音表、诊断页压到 TABLE_MAX_Y 的自检表
# ---------------------------------------------------------------------------

class LongContentTest(Fixture):
    def test_long_result_table_stays_inside_the_panel_and_the_stage(self) -> None:
        view = self.views["17_result_long"]
        total = len(view.practice.song.pitches)
        self.assertGreater(total, RESULT_ROWS, msg="这一页本该用超长曲目（MIDI 曲）")
        rect = sweep.result_table_rect(view)
        panel = sweep.panel_rect(view, self.renderer)
        self.assertLessEqual(rect[3], panel[3],
                             msg=f"逐音表压到面板外：表底 {rect[3]} > 面板底 {panel[3]}")
        self.assertLessEqual(rect[3], STAGE_HEIGHT, msg="逐音表超出舞台")
        # 最坏情况就是 18 行 × 26px + 一行"其余未列出"
        self.assertEqual(rect[3], view.panel_y + 243 + RESULT_ROWS * RESULT_ROW_STEP_LONG + 8)

    def test_short_song_result_table_uses_the_wider_row_step(self) -> None:
        view = sweep.long_result_page(self.renderer, StubSound())
        view.choose_song(0)                       # 小星星：14 个音，走 31px 行距
        for _ in range(len(view.practice.song.pitches)):
            view.practice.skip()
        view.practice.finish()
        total = len(view.practice.song.pitches)
        self.assertLessEqual(total, RESULT_ROWS)
        rect = sweep.result_table_rect(view)
        self.assertEqual(rect[3], view.panel_y + 243 + (total - 1) * RESULT_ROW_STEP + 10)
        self.assertLess(rect[3], sweep.result_table_rect(self.views["17_result_long"])[3])

    def test_diagnostics_table_stops_before_the_bottom_hint(self) -> None:
        """诊断页最坏版面：14 项、带折行、再叠上设置/触键/麦克风三行读数。"""
        checks = tuple(
            Check(f"第 {index} 项", index % 2 == 0,
                  "缺失。" + "目录里没有这一项，先跑 scripts/fetch_models.py；" * 3)
            for index in range(14))
        environment = dp.Environment(
            version_line="纸上虚拟钢琴 1.1.0 (dev, commit 0000000, dirty)",
            files=(("仓库根", str(ROOT)), ("配置文件", r"config\dev.json 4,443 字节"),
                   ("模型文件", r"models\hand_landmarker.task 7,819,105 字节")),
            params=(("检测口径 detector.depth_source", "auto"),
                    ("视图模式 ui.view_mode", "merged"),
                    ("中值窗口 vision.median_window", "1"),
                    ("判定偏移 judge.offset_ms", "未设置（顶层 offset_ms = 0 生效）")),
        )
        lines = dp.build_layout(
            environment, checks, running=False, camera_text="未开启（配置 1280×720）",
            width=STAGE_WIDTH, height=STAGE_HEIGHT,
            settings=(r"config\user.json 233 字节", "全部出厂值"),
            contact_text="规则（开关关闭）",
            mic_text="麦克风辅助 未启动（摄像头未开启）")
        baselines = [line.baseline for line in lines if line.text != dp.PURPOSE]
        self.assertLessEqual(max(baselines), dp.TABLE_MAX_Y + dp.WRAP_STEP,
                             msg="自检表越过了 TABLE_MAX_Y 一整行")
        self.assertLessEqual(max(baselines), STAGE_HEIGHT - 84,
                             msg="自检表压到了底部那行说明")
        for line in lines:
            self.assertGreaterEqual(line.x, EDGE_LINE)
            self.assertLessEqual(line.right(), STAGE_WIDTH - EDGE_LINE,
                                 msg=f"诊断页越右界：{line.text}")
            self.assertLessEqual(line.baseline, STAGE_HEIGHT - EDGE_LINE,
                                 msg=f"诊断页越下界：{line.text}")
        self.assertTrue(any("另有" in line.text for line in lines),
                        msg="14 项塞不下时应当明说还有几项，而不是硬画")

    def test_diagnostics_page_renders_at_every_size(self) -> None:
        for size in SIZES:
            viewport = Viewport.fit(*size)
            image = self.image("13_diagnostics", size)
            self.assertEqual(image.shape[:2], (viewport.height, viewport.width))
            self.assertGreater(float(image.std()), 5.0, msg=f"{size} 下诊断页几乎空白")


# ---------------------------------------------------------------------------
# ⑤ 字号账：随窗口大小真的会变的只有"最小的字还剩几个像素"
# ---------------------------------------------------------------------------

class LegibilityTest(unittest.TestCase):
    def test_smallest_label_at_each_size_stays_above_the_floor(self) -> None:
        """最小字号（练习页 BPM 单位 .36 档 = 10 stage px）在屏幕上的实际像素。

        实测（`_output/layout_sweep.json`）：1280×720 → 6.7px、1366×768 → 7.2px、
        1440×900 → 8.5px、1920×1080 → 10.2px。守卫线下限（900×600）是 5.9px，
        再小就不该画了——这几个数字就是"多分辨率"这一轮真正的边界。
        """
        floor_scale = min(MIN_VIEWPORT_WIDTH / STAGE_WIDTH, MIN_VIEWPORT_HEIGHT / STAGE_HEIGHT)
        self.assertAlmostEqual(round(10 * floor_scale, 1), 5.9, delta=.15,
                               msg="守卫线对应的最小字号变了，§29 那张表要同步")
        expected = {"1280x720": 6.7, "1366x768": 7.2, "1440x900": 8.5, "1920x1080": 10.2}
        for size in SIZES:
            client = Viewport.fit(size[0], size[1] - TITLE_BAR_PX)
            em = sweep.PAGE_MIN_TEXT_EM["06_practice"]
            stage_px = round(em * 29)          # 字号先落在 stage 像素上，再按缩放折算
            pixels = round(stage_px * (client.width / STAGE_WIDTH), 1)
            key = f"{size[0]}x{size[1]}"
            self.assertAlmostEqual(pixels, expected[key], delta=.4,
                                   msg=f"{key} 的最小字号与实测表不一致：{pixels}")
            self.assertGreater(pixels, 10 * floor_scale, msg=f"{key} 比守卫线还小")

    def test_no_page_uses_a_font_below_the_library_floor(self) -> None:
        """所有页的最小字号都不小于 .36 档（10 stage px）：再小就连题目都看不清。"""
        self.assertGreaterEqual(min(sweep.PAGE_MIN_TEXT_EM.values()), .36)
        self.assertEqual(sweep.PAGE_MIN_TEXT_EM["06_practice"], .36)


if __name__ == "__main__":
    unittest.main()
