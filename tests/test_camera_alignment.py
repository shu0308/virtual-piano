"""摄像头预览布局与键盘左右边框对齐的离屏测试。

验证任务 3/4：
- 预览放大后放在键盘正下方，宽度与键盘一致；
- 预览里的虚拟键盘左右边框（俯视重投影后的键床边缘）与游戏界面键盘左右边框重合；
- 同一列白键的横向位置误差不超过 1px。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.vision_demo import draw_overlay, load_layout
from src.app.camera_play import (
    CAMERA_PREVIEW_SIZE, CameraSnapshot, _NoteSink, _VisionClock, fit_preview,
    preview_homography, rectify_preview,
)
from src.app.game_window import PANEL_X, STAGE_HEIGHT, STAGE_WIDTH, GameView
from src.app.practice import SCORE_HEIGHT
from src.app.render import PianoRenderer
from src.core.vision import Calibration

ROOT = Path(__file__).resolve().parents[1]
BORDER_BGR = (60, 200, 255)  # draw_overlay 里键床外框的颜色


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _synthetic_calibration(config: dict) -> tuple[Calibration, np.ndarray]:
    """造一张 640×480 的合成相机画面和对应的像素→桌面毫米单应性。"""
    paper = config["keyboard_paper"]
    width, height = 640, 480
    # 纸面在画面里占 x∈[40,600]、y∈[30,450]
    paper_w, paper_h = paper["page_mm"]
    sx = paper_w / (600 - 40)
    sy = paper_h / (450 - 30)
    homography = np.array([
        [sx, 0.0, -40.0 * sx],
        [0.0, sy, -30.0 * sy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    calibration = Calibration(
        homography=homography,
        paper_size_mm=(float(paper_w), float(paper_h)),
        reproj_err_px=0.2,
        layout=load_layout(paper),
        meta={"paper": paper, "image_size": [width, height], "mirrored": False},
    )
    frame = np.full((height, width, 3), (25, 25, 25), dtype=np.uint8)
    return calibration, frame


def _border_xs(image: np.ndarray) -> np.ndarray:
    """找出键床外框颜色的像素横坐标。"""
    b, g, r = image[:, :, 0], image[:, :, 1], image[:, :, 2]
    mask = (b >= 35) & (b <= 85) & (g >= 175) & (g <= 225) & (r >= 230)
    return np.nonzero(mask)[1]


class CameraAlignmentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = _config()
        self.paper = self.config["keyboard_paper"]
        self.renderer = PianoRenderer(self.config)
        self.calibration, self.frame = _synthetic_calibration(self.config)

    def test_preview_keyboard_edges_match_game_keyboard(self) -> None:
        overlay = draw_overlay(
            cv2, self.frame.copy(), None, self.calibration,
            self.calibration.layout, None, 0.0, {},
        )
        preview = rectify_preview(cv2, overlay, self.calibration, self.paper)
        self.assertEqual(preview.shape[:2], (CAMERA_PREVIEW_SIZE[1], CAMERA_PREVIEW_SIZE[0]))

        xs = _border_xs(preview)
        self.assertGreater(len(xs), 0, "预览里没有检测到键床外框")
        # 键床左右边缘应落在预览画布的最左、最右一列附近
        self.assertLessEqual(int(xs.min()), 2)
        self.assertGreaterEqual(int(xs.max()), CAMERA_PREVIEW_SIZE[0] - 3)

    def test_columns_align_and_preview_sits_below_keyboard(self) -> None:
        view = GameView(self.renderer, None, "free")
        view.page = "free"
        left, top, width, height = view.camera_preview_rect()
        # 宽度与键盘一致，左边界对齐键盘左边界
        self.assertEqual(width, self.renderer.right - self.renderer.left)
        self.assertEqual(left, PANEL_X + self.renderer.left)
        self.assertEqual(left + width, PANEL_X + self.renderer.right)
        # 位于键盘正下方
        keyboard_bottom = view.panel_y + self.renderer.bottom
        self.assertGreaterEqual(top, keyboard_bottom)

        # 每一列白键：预览里的 x 与游戏键盘的 x 误差 ≤ 1px
        keybed_left, _keybed_top, keybed_right, _keybed_bottom = self.paper["keybed_mm"]
        for key in self.renderer.layout.white_keys:
            preview_x = (key.left - keybed_left) / (keybed_right - keybed_left) * width
            # 预览坐标从预览左边缘算起；游戏键盘从 renderer.left 算起。
            # 预览贴到 renderer.left 之后，比较的是相对键盘左边缘的列位置。
            game_x = round((key.left - self.renderer.layout.left) * self.renderer.scale)
            self.assertLessEqual(abs(preview_x - game_x), 1.0,
                                 msg=f"键 {key.key_id} 横向未对齐")

        # 把预览贴到 stage 上，量取两条边框的实际 x，与上方键盘边框比较
        overlay = draw_overlay(
            cv2, self.frame.copy(), None, self.calibration,
            self.calibration.layout, None, 0.0, {},
        )
        preview = rectify_preview(cv2, overlay, self.calibration, self.paper)
        # 走真实的 GameView.draw_camera 合成路径，而不是手工贴图。
        # 注意：默认视图已改为“合并视图”（摄像头纸键盘直接当主键盘），
        # 这个用例验证的是**分屏视图**下的对齐，所以显式切到 split。
        view.camera = SimpleNamespace(
            snapshot=CameraSnapshot("已标定", preview=preview, calibrated=True, hover=12),
            stop_event=SimpleNamespace(is_set=lambda: False),
        )
        view.view_mode = "split"
        stage = view.background.copy()
        view.draw_camera(stage)
        xs = _border_xs(stage)
        self.assertGreater(len(xs), 0)
        self.assertLessEqual(abs(int(xs.min()) - (PANEL_X + self.renderer.left)), 2)
        self.assertLessEqual(abs(int(xs.max()) - (PANEL_X + self.renderer.right)), 2)

    def test_camera_hover_reaches_main_keyboard(self) -> None:
        # 旧版主键盘只认鼠标，相机算出的 hover 不传给主键盘 → 标定成功也不亮。
        # 现在 hover_key() 应优先采用相机快照里的指尖落键。
        view = GameView(self.renderer, None, "free")
        view.pointer = None
        view.camera = SimpleNamespace(snapshot=CameraSnapshot("已标定", hover=12))
        self.assertEqual(view.hover_key(), 12)
        # 没有相机时退回原来的鼠标逻辑（这里鼠标也不在键上 → None）
        view.camera = None
        self.assertIsNone(view.hover_key())

    def test_practice_page_preview_fits_below_keyboard(self) -> None:
        view = GameView(self.renderer, None, "practice")
        view.page = "practice"
        left, top, width, height = view.camera_preview_rect()
        keyboard_bottom = view.panel_y + self.renderer.bottom + SCORE_HEIGHT
        self.assertGreaterEqual(top, keyboard_bottom)
        self.assertLessEqual(top + height, STAGE_HEIGHT)

    def test_camera_note_sink_forwards_to_app_audio(self) -> None:
        # 摄像头线程不再自己开声卡：音符必须转交给界面线程的 PianoSound 回调。
        notes = []
        clock = _VisionClock()
        sink = _NoteSink(clock, lambda key, velocity: notes.append((key, velocity)))
        sink.play(7, 0.6)
        self.assertTrue(clock.started)
        self.assertEqual(notes, [(7, 0.6)])
        self.assertEqual(sink.sent, 1)

    def test_camera_note_sink_survives_audio_failure(self) -> None:
        # 音频回调抛异常不能杀死摄像头线程（否则预览和识别会一起消失）。
        def broken(key, velocity):
            raise RuntimeError("audio device lost")

        sink = _NoteSink(_VisionClock(), broken)
        sink.play(3, 1.0)  # 不应抛出
        self.assertEqual(sink.sent, 1)

    def test_uncalibrated_preview_fills_frame_without_black_bars(self) -> None:
        # 未标定时旧版用 contain + 黑边，画面窄小；新版必须铺满整个预览框。
        frame = np.full((720, 1280, 3), (10, 200, 10), dtype=np.uint8)
        preview = fit_preview(cv2, frame)
        self.assertEqual(preview.shape[:2],
                         (CAMERA_PREVIEW_SIZE[1], CAMERA_PREVIEW_SIZE[0]))
        # 纯色画面铺满后不应再出现背景黑边
        self.assertFalse(np.any(np.all(preview == (24, 24, 25), axis=2)))
        self.assertTrue(np.all(preview[0, 0] == (10, 200, 10)))

    def test_preview_homography_maps_keybed_corners_to_canvas(self) -> None:
        matrix = preview_homography(self.calibration, self.paper,
                                    CAMERA_PREVIEW_SIZE)
        keybed = np.array(self.paper["keybed_mm"], dtype=np.float64)  # left, top, right, bottom
        source_pixels = self.calibration.to_desk  # 仅用于说明坐标方向
        # 直接把键床四角（毫米）经单应性逆变换回像素，再过 matrix 回到预览画布
        corners_mm = np.array([
            [keybed[0], keybed[1]], [keybed[2], keybed[1]],
            [keybed[2], keybed[3]], [keybed[0], keybed[3]],
        ])
        inv = np.linalg.inv(self.calibration.homography)
        pixels = cv2.perspectiveTransform(corners_mm.reshape(-1, 1, 2), inv).reshape(-1, 2)
        mapped = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        width, height = CAMERA_PREVIEW_SIZE
        # 横向仍精确铺满；纵向保持与横向相同的 px/mm 比例并把键床垂直居中，
        # 额外高度显示键床上下的纸面（预览加高到 380 后上下各约 44px）。
        scale = width / (keybed[2] - keybed[0])
        keybed_height = scale * (keybed[3] - keybed[1])
        offset = (height - keybed_height) / 2
        expected = np.array([
            [0, offset], [width, offset],
            [width, offset + keybed_height], [0, offset + keybed_height],
        ], dtype=np.float64)
        np.testing.assert_allclose(mapped, expected, atol=1e-6)
        # 键床宽高比必须与实际 352.5×150mm 一致，不能为了加高而纵向拉伸
        preview_ratio = (mapped[2, 1] - mapped[0, 1]) / (mapped[1, 0] - mapped[0, 0])
        paper_ratio = (keybed[3] - keybed[1]) / (keybed[2] - keybed[0])
        self.assertAlmostEqual(preview_ratio, paper_ratio, places=6)
        self.assertGreater(offset, 0)  # 上下确实多出了纸面区域
        self.assertIsNotNone(source_pixels)


if __name__ == "__main__":
    unittest.main()
