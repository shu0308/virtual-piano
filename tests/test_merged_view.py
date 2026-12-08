"""合并视图与侧边栏的离屏测试。

对应群里提的两件事：
1. “屏幕里上下两组键盘可以干脆合并了”→ 已标定时把俯视纸键盘直接贴进键床，
   屏幕上只剩一套键盘，且贴图与矢量键位逐列对齐；
2. “选曲/模式放侧边栏，回首页摄像头就关、重新识别很慢”→ 播放页常驻侧边栏，
   切换曲目/模式不碰摄像头线程，页面切换也不停流。
"""

from __future__ import annotations

import json
import unittest
from queue import SimpleQueue
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.vision_demo import draw_overlay, load_layout
from src.app.camera_play import CAMERA_PREVIEW_SIZE, CameraSnapshot, rectify_preview
from src.app.game_window import (
    MODE_BUTTONS, PANEL_X, SIDEBAR_LEFT, STAGE_HEIGHT, STAGE_WIDTH, STATUS_STRIP,
    VIEW_BUTTON, GameView, sidebar_song_bounds,
)
from src.app.render import TOP, PianoRenderer
from src.core.vision import Calibration

ROOT = Path(__file__).resolve().parents[1]


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _calibration(config: dict) -> Calibration:
    paper = config["keyboard_paper"]
    width, height = 640, 480
    paper_w, paper_h = paper["page_mm"]
    sx = paper_w / (600 - 40)
    sy = paper_h / (450 - 30)
    return Calibration(
        homography=np.array([[sx, 0.0, -40.0 * sx], [0.0, sy, -30.0 * sy], [0.0, 0.0, 1.0]]),
        paper_size_mm=(float(paper_w), float(paper_h)),
        reproj_err_px=0.2,
        layout=load_layout(paper),
        meta={"paper": paper, "image_size": [width, height], "mirrored": False},
    )


def _preview(config: dict) -> np.ndarray:
    paper = config["keyboard_paper"]
    calibration = _calibration(config)
    frame = np.full((480, 640, 3), (30, 30, 30), dtype=np.uint8)
    # 在“纸面”上画一块独特颜色的区域，便于在合成结果里定位
    frame[60:420, 80:560] = (200, 120, 40)
    overlay = draw_overlay(cv2, frame, None, calibration, calibration.layout, None, 0.0, {})
    return rectify_preview(cv2, overlay, calibration, paper)


class MergedViewTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _config()
        self.renderer = PianoRenderer(self.config)
        self.view = GameView(self.renderer, None, "free")
        self.view.page = "free"
        self.preview = _preview(self.config)
        self.view.camera = SimpleNamespace(
            snapshot=CameraSnapshot("已标定", preview=self.preview, calibrated=True,
                                    hover=12, depth_mm=18.4, depth_channel="world", fps=29.7),
            stop_event=SimpleNamespace(is_set=lambda: False),
            commands=SimpleNamespace(put=lambda *a: None),
            taps=SimpleQueue(),
            thread=SimpleNamespace(is_alive=lambda: True),
        )

    def test_merged_active_only_when_calibrated_on_play_page(self) -> None:
        self.assertTrue(self.view.merged_active)
        self.view.page = "home"
        self.assertFalse(self.view.merged_active)
        self.view.page = "free"
        self.view.camera.snapshot = CameraSnapshot("未标定", preview=None)
        self.assertFalse(self.view.merged_active)
        # 有预览但没标定（原始相机画面铺满框）也不能合并，否则会把整张相机画面当成键盘
        self.view.camera.snapshot = CameraSnapshot("未标定", preview=self.preview,
                                                   calibrated=False)
        self.assertFalse(self.view.merged_active)

    def test_keybed_rect_matches_vector_keyboard(self) -> None:
        left, top, right, bottom = self.view.keybed_rect()
        self.assertEqual(right - left, self.renderer.right - self.renderer.left)
        self.assertEqual(bottom - top, self.renderer.bottom - TOP)
        self.assertEqual(left, PANEL_X + self.renderer.left)
        left, top, right, bottom = self.view.keybed_rect()
        self.assertEqual((right - left, bottom - top), CAMERA_PREVIEW_SIZE[:1] + (291,))

    def test_merge_pastes_paper_keyboard_into_keybed(self) -> None:
        frame = self.view.background.copy()
        # 先在键床区域涂成纯黑，合并后这些像素应该来自摄像头预览
        left, top, right, bottom = self.view.keybed_rect()
        frame[top:bottom, left:right] = 0
        merged = self.view.merge_camera(frame, hover=None, active=None, level=0.0)
        region = merged[top:bottom, left:right]
        self.assertGreater(float(region.mean()), 30.0, msg="键床区域没有被摄像头画面覆盖")
        # 预览本身是亮色纸面，合并后不应再是纯黑
        self.assertFalse(np.all(region == 0))

    def test_merged_hides_the_second_keyboard(self) -> None:
        stage = self.view.frame(now=0.0, viewport=None)
        # 分屏视图会在键床下方再贴一块 684×380 的预览；合并视图只留一条状态带。
        left, top, right, bottom = self.view.keybed_rect()
        strip = stage[bottom + 8:bottom + 8 + STATUS_STRIP - 8, left:right]
        self.assertGreater(float(strip.std()), 1.0, msg="状态带没有内容")
        below = stage[bottom + STATUS_STRIP + 12:bottom + STATUS_STRIP + 200, left:right]
        self.assertLess(float(below.std()), 6.0, msg="键床下方仍有一大块画面（应为空背景）")

    def test_restricted_band_dims_the_untrusted_half(self) -> None:
        """同侧两角标的临时标定：不可信的一半键床要在画面上变暗。"""
        paper = self.config["keyboard_paper"]
        left, top, right, bottom = paper["keybed_mm"]
        mid = (top + bottom) / 2.0
        base = self.view.frame(0.0, None)
        band_snapshot = CameraSnapshot(
            "已标定", preview=self.preview, calibrated=True, hover=12,
            restricted_band=(top, mid), reproj_mm=0.36, elevation_deg=42.0)
        self.view.camera.snapshot = band_snapshot
        dimmed = self.view.frame(0.0, None)
        x0, y0, x1, y1 = self.view.keybed_rect()
        # 可信的上半段：两张图应基本一致
        upper_base = float(base[y0 + 10:y0 + 40, x0 + 10:x1 - 10].mean())
        upper_dimmed = float(dimmed[y0 + 10:y0 + 40, x0 + 10:x1 - 10].mean())
        self.assertLess(abs(upper_base - upper_dimmed), 25.0)
        # 不可信的下半段：变暗后明显更暗
        lower_base = float(base[y1 - 40:y1 - 10, x0 + 10:x1 - 10].mean())
        lower_dimmed = float(dimmed[y1 - 40:y1 - 10, x0 + 10:x1 - 10].mean())
        self.assertLess(lower_dimmed, lower_base - 20.0,
                        msg=f"带外区域应明显变暗：{lower_base:.0f} → {lower_dimmed:.0f}")

    def test_sidebar_covers_modes_songs_and_view_toggle(self) -> None:
        controls = self.view.sidebar_controls()
        self.assertGreaterEqual(len(controls), 3 + len(self.view.songs) + 1)
        self.assertIn(VIEW_BUTTON, controls)
        for bounds in MODE_BUTTONS:
            self.assertIn(bounds, controls)
        self.assertIn(sidebar_song_bounds(0), controls)
        # 侧边栏所有矩形都必须落在舞台内，且不压住键盘本体
        for x0, y0, x1, y1 in controls:
            self.assertGreaterEqual(x0, SIDEBAR_LEFT)
            self.assertLessEqual(x1, STAGE_WIDTH)
            self.assertLessEqual(y1, STAGE_HEIGHT)
        self.assertGreater(SIDEBAR_LEFT, PANEL_X + self.renderer.right)

    def test_switching_song_keeps_the_camera_thread(self) -> None:
        camera = self.view.camera
        self.view.choose_song(2)
        self.view.switch_mode("teaching")
        self.assertIs(self.view.camera, camera, msg="切歌/切模式不应重建摄像头对象")
        self.assertFalse(self.view.camera.stop_event.is_set())

    def test_sidebar_click_switches_mode_song_and_view(self) -> None:
        """点侧边栏要真的生效，而且不能重建摄像头对象。"""
        from src.app.game_window import MODE_BUTTONS, VIEW_BUTTON

        camera = self.view.camera
        center = lambda bounds: ((bounds[0] + bounds[2]) // 2, (bounds[1] + bounds[3]) // 2)

        action = self.view.click_sidebar(center(MODE_BUTTONS[0]))
        self.assertEqual(action, "mode:teaching")
        self.assertEqual(self.view.page, "teaching")
        self.assertIs(self.view.camera, camera)

        action = self.view.click_sidebar(center(sidebar_song_bounds(3)))
        self.assertEqual(action, "song:3")
        self.assertEqual(self.view.practice.song.title, self.view.songs[3].title)
        self.assertIs(self.view.camera, camera)

        before = self.view.view_mode
        action = self.view.click_sidebar(center(VIEW_BUTTON))
        self.assertEqual(action, f"view:{'split' if before == 'merged' else 'merged'}")
        self.assertNotEqual(self.view.view_mode, before)

        # 空白处不产生动作
        self.assertIsNone(self.view.click_sidebar((1, 1)))

    def test_depth_ab_toggle_queues_command(self) -> None:
        # F2 现场 A/B：切口径不能重启摄像头，只往命令队列塞一条
        from queue import SimpleQueue

        commands = SimpleQueue()
        self.view.camera.commands = commands
        self.assertEqual(self.view.depth_ab, "auto")
        self.assertEqual(self.view.toggle_depth_source(), "image")
        self.assertEqual(commands.get_nowait(), ("depth", "image"))
        self.assertEqual(self.view.toggle_depth_source(), "auto")
        self.assertEqual(commands.get_nowait(), ("depth", "auto"))
        self.assertIsNotNone(self.view.camera, msg="切口径不应销毁摄像头对象")

    def test_page_change_does_not_stop_camera(self) -> None:
        # 旧实现：只要离开演奏页就 stop_event.set()，于是每次回首页都要重开摄像头。
        self.view.page = "home"
        self.view.poll_camera()
        self.assertFalse(self.view.camera.stop_event.is_set(),
                         msg="离开演奏页不应关闭摄像头")
        self.assertIsNotNone(self.view.camera)


if __name__ == "__main__":
    unittest.main()
