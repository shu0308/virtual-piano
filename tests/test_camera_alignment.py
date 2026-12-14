"""摄像头预览布局与键盘左右边框对齐的离屏测试。

验证任务 3/4：
- 预览放大后放在键盘正下方，两侧各多 32px 手部活动区；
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
    CAMERA_PREVIEW_SIZE, PREVIEW_BOTTOM_MM, PREVIEW_TOP_MM, CameraSnapshot, _NoteSink,
    _VisionClock, fit_preview, preview_homography, rectify_preview,
)
from src.app.camera_play import PREVIEW_SIDE_PX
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
        # 键床左右边缘位于两侧边距的内侧；边距本身用于保留拇指/小指活动区。
        self.assertLessEqual(abs(int(xs.min()) - PREVIEW_SIDE_PX), 4)
        self.assertLessEqual(abs(int(xs.max()) - (CAMERA_PREVIEW_SIZE[0] - PREVIEW_SIDE_PX - 1)), 4)

    def test_columns_align_and_preview_sits_below_keyboard(self) -> None:
        view = GameView(self.renderer, None, "free")
        view.page = "free"
        left, top, width, height = view.camera_preview_rect()
        # 预览比键盘向两侧各多 PREVIEW_SIDE_PX；加上这段偏移后键床仍严格对齐。
        self.assertEqual(width, self.renderer.right - self.renderer.left + 2 * PREVIEW_SIDE_PX)
        self.assertEqual(left, PANEL_X + self.renderer.left - PREVIEW_SIDE_PX)
        self.assertEqual(left + width, PANEL_X + self.renderer.right + PREVIEW_SIDE_PX)
        # 位于键盘正下方
        keyboard_bottom = view.panel_y + self.renderer.bottom
        self.assertGreaterEqual(top, keyboard_bottom)

        # 每一列白键：预览里的 x 与游戏键盘的 x 误差 ≤ 1px
        keybed_left, _keybed_top, keybed_right, _keybed_bottom = self.paper["keybed_mm"]
        for key in self.renderer.layout.white_keys:
            preview_x = (key.left - keybed_left) / (keybed_right - keybed_left) * (
                width - 2 * PREVIEW_SIDE_PX)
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
        # 走真实的 GameView.draw_camera 合成路径，而不是手工贴图
        view.camera = SimpleNamespace(
            snapshot=CameraSnapshot("已标定", preview=preview, calibrated=True, hover=12),
            stop_event=SimpleNamespace(is_set=lambda: False),
        )
        stage = view.background.copy()
        view.draw_camera(stage)
        xs = _border_xs(stage)
        self.assertGreater(len(xs), 0)
        self.assertLessEqual(abs(int(xs.min()) - (PANEL_X + self.renderer.left)), 4)
        self.assertLessEqual(abs(int(xs.max()) - (PANEL_X + self.renderer.right)), 4)

    def test_camera_hover_alone_does_not_light_a_key(self) -> None:
        # 悬停用于诊断和选键；正式演奏只给目标音和已触发的音亮灯。
        view = GameView(self.renderer, None, "free")
        view.camera = SimpleNamespace(snapshot=CameraSnapshot("已标定", hover=None),
                                      stop_event=SimpleNamespace(is_set=lambda: False))
        before = view.frame(1.)
        view.camera.snapshot = CameraSnapshot("已标定", hover=12)
        after = view.frame(1.)
        np.testing.assert_array_equal(before, after)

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
        # 横向：键床左右边落在两侧边距的内侧；贴图框同步外扩后与主键盘对齐。
        # 纵向：取景重心下移——上方只留 PREVIEW_TOP_MM（看到键床上沿），
        # 下方留 PREVIEW_BOTTOM_MM（手掌、手腕区）。
        scale_x = (width - 2 * PREVIEW_SIDE_PX) / (keybed[2] - keybed[0])
        scale_y = height / ((keybed[3] - keybed[1]) + PREVIEW_TOP_MM + PREVIEW_BOTTOM_MM)
        top = PREVIEW_TOP_MM * scale_y
        keybed_height = (keybed[3] - keybed[1]) * scale_y
        expected = np.array([
            [PREVIEW_SIDE_PX, top], [width - PREVIEW_SIDE_PX, top],
            [width - PREVIEW_SIDE_PX, top + keybed_height],
            [PREVIEW_SIDE_PX, top + keybed_height],
        ], dtype=np.float64)
        np.testing.assert_allclose(mapped, expected, atol=1e-6)
        self.assertGreater(scale_x, 0)
        self.assertIsNotNone(source_pixels)
        # 上方余量要小（只够看到键床上沿），下方余量要大（手掌/手腕）
        bottom_margin = height - (top + keybed_height)
        self.assertLessEqual(top, 40.0, msg="键床上方的留白不应再占大块画面")
        self.assertGreaterEqual(bottom_margin, 150.0, msg="键床下方必须留出手掌/手腕区")
        self.assertGreater(bottom_margin, top * 4)
        # 键床下方 100mm 处（手掌、手腕根部）必须落在画布内
        wrist_mm = np.array([[keybed[0], keybed[3] + 100.0],
                             [keybed[2], keybed[3] + 100.0]])
        wrist_pixels = cv2.perspectiveTransform(
            wrist_mm.reshape(-1, 1, 2), inv).reshape(-1, 2)
        wrist_mapped = cv2.perspectiveTransform(
            wrist_pixels.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        self.assertTrue(np.all(wrist_mapped[:, 1] > 0))
        self.assertTrue(np.all(wrist_mapped[:, 1] < height))

    def test_c4_side_has_thumb_room_without_moving_keybed(self) -> None:
        # C4 左侧 12mm 的拇指尖以前会被裁掉；现在应落在新增的左侧区域内，
        # 而键床左边缘本身仍精确位于 PREVIEW_SIDE_PX，不发生横向漂移。
        matrix = preview_homography(self.calibration, self.paper, CAMERA_PREVIEW_SIZE)
        left, top, right, bottom = self.paper["keybed_mm"]
        middle_y = (top + bottom) / 2
        points_mm = np.array([[left - 12.0, middle_y], [left, middle_y],
                              [right + 12.0, middle_y]], dtype=np.float64)
        inv = np.linalg.inv(self.calibration.homography)
        pixels = cv2.perspectiveTransform(points_mm.reshape(-1, 1, 2), inv).reshape(-1, 2)
        mapped = cv2.perspectiveTransform(pixels.reshape(-1, 1, 2), matrix).reshape(-1, 2)
        self.assertEqual(CAMERA_PREVIEW_SIZE, (748, 405))
        self.assertGreater(mapped[0, 0], 0)
        self.assertLess(mapped[0, 0], PREVIEW_SIDE_PX)
        self.assertAlmostEqual(mapped[1, 0], PREVIEW_SIDE_PX, places=6)
        self.assertGreater(mapped[2, 0], CAMERA_PREVIEW_SIZE[0] - PREVIEW_SIDE_PX)
        self.assertLess(mapped[2, 0], CAMERA_PREVIEW_SIZE[0])


if __name__ == "__main__":
    unittest.main()
