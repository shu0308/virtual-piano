"""正式游戏 A→B 链路的端到端离屏测试。

用真实 ArUco 检测 + 真实配置造一张“拍到的标定纸”，再合成手部关键点，
验证：标定 → 像素/毫米映射 → key_at_stable → TapDetector → 声音回放 这条链路。
同时覆盖相机画面上下颠倒（用户现场文字是倒的）时标定仍然正确。
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.vision_demo import FingertipFocus, load_layout
from src.app.keyboard import KeyboardLayout as PaperLayout
from src.core.audio.midi import NoteTrack
from src.core.audio.synth import Synth
from src.core.session import PianoSession
from src.core.vision import calibration_from_marker_corners, detect_markers
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame

ROOT = Path(__file__).resolve().parents[1]
SCALE = 4.0  # 合成照片：1mm = 4px


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _paper_image(paper: dict, rotate: bool = False) -> np.ndarray:
    """按 config 里的角标位置/字典，画一张 4 倍放大的标定纸照片。"""
    page_w, page_h = paper["page_mm"]
    width, height = int(page_w * SCALE), int(page_h * SCALE)
    image = np.full((height, width), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, paper["marker_dictionary"])
    )
    size = int(round(paper["marker_size_mm"] * SCALE))
    for key, center in paper["marker_centers_mm"].items():
        marker = cv2.aruco.generateImageMarker(dictionary, int(key), size)
        cx, cy = center[0] * SCALE, center[1] * SCALE
        x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
        image[y0:y0 + size, x0:x0 + size] = marker
    if rotate:  # 模拟摄像头俯拍时画面上下颠倒
        image = cv2.rotate(image, cv2.ROTATE_180)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def _calibrate(image: np.ndarray, config: dict):
    paper = config["keyboard_paper"]
    layout = load_layout(paper)
    centers = {int(key): value for key, value in paper["marker_centers_mm"].items()}
    markers = detect_markers(image, dictionary=paper["marker_dictionary"])
    calibration = calibration_from_marker_corners(
        markers,
        paper_size_mm=paper["page_mm"],
        marker_size_mm=paper["marker_size_mm"],
        marker_ids=tuple(centers),
        marker_centers_mm=centers,
        layout=layout,
        extra_meta={"paper": paper, "image_size": [image.shape[1], image.shape[0]]},
    )
    return calibration, markers


class CalibrationChainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _config()
        cls.paper = cls.config["keyboard_paper"]
        cls.image = _paper_image(cls.paper)
        cls.calibration, cls.markers = _calibrate(cls.image, cls.config)

    def test_detects_all_four_markers_and_calibrates(self) -> None:
        self.assertEqual(sorted(self.markers), [0, 1, 2, 3])
        self.assertLess(self.calibration.reproj_err_px, 1.0)
        self.assertTrue(self.calibration.is_healthy)

    def test_every_key_center_maps_back_to_itself(self) -> None:
        # 标定像素 → 毫米 → key_at 的整条映射；任何系统偏移都会在这里暴露
        inv = np.linalg.inv(self.calibration.homography)
        keybed_left, keybed_top, keybed_right, keybed_bottom = self.paper["keybed_mm"]
        for key in self.calibration.layout.keys:
            center = key.polygon.mean(axis=0)
            pixel = cv2.perspectiveTransform(
                center.reshape(1, 1, 2).astype(np.float64), inv).reshape(2)
            self.assertEqual(self.calibration.key_at(tuple(pixel)), key.key_id,
                             msg=f"键 {key.key_id} 的纸面中心映射不回自身")

    def test_preview_hover_hysteresis_at_key_seam(self) -> None:
        # 预览高亮用的 Calibration.key_at 也带 3mm 滞回：
        # 指尖在键缝上抖动时不会在相邻键之间闪断。
        from src.app.keyboard import KeyboardLayout as PaperLayout
        paper_layout = PaperLayout(self.paper)
        seam = paper_layout.white_keys[0].right
        y = (paper_layout.black_keys[0].bottom + paper_layout.bottom) / 2
        inv = np.linalg.inv(self.calibration.homography)

        def to_pixel(point_mm):
            return tuple(cv2.perspectiveTransform(
                np.asarray(point_mm, dtype=np.float64).reshape(1, 1, 2), inv).reshape(2))

        just_right = to_pixel((seam + 1.0, y))
        self.assertEqual(self.calibration.key_at(just_right), 2)
        self.assertEqual(self.calibration.key_at(
            just_right, last_key_id=0, hysteresis_mm=3.0), 0)

    def test_black_key_highlight_beats_white_hysteresis(self) -> None:
        # 黑键正好压在两白键交界上。旧版 Calibration.key_at 先看“上一个白键的
        # 3mm 滞回”，黑键中心到白键边界距离为 0，于是永远被判成白键 → 黑键不高亮。
        # 新版 FingertipFocus 用纸面布局的 key_at_stable（黑键严格命中优先）。
        paper_layout = PaperLayout(self.paper)
        inv = np.linalg.inv(self.calibration.homography)
        width, height = self.image.shape[1], self.image.shape[0]

        def to_pixel(point_mm):
            return cv2.perspectiveTransform(
                np.asarray(point_mm, dtype=np.float64).reshape(1, 1, 2), inv).reshape(2)

        def vision_frame(point_mm):
            px = to_pixel(point_mm)
            landmarks = np.zeros((21, 3), dtype=np.float32)
            landmarks[:, 0] = 0.5
            landmarks[:, 1] = 0.5
            landmarks[8, 0] = px[0] / width
            landmarks[8, 1] = px[1] / height
            return VisionHandFrame(ts=0.0, hands=[VisionHand(landmarks, "Right")])

        black = paper_layout.black_keys[0]
        # 先在白键 0 上建立“上一个键=白键”，再移到黑键中心
        white_y = (black.bottom + paper_layout.bottom) / 2
        white_point = ((paper_layout.white_keys[0].left + black.left) / 2, white_y)
        black_point = ((black.left + black.right) / 2, paper_layout.top + 20.0)

        focus = FingertipFocus(("index",), layout=paper_layout)
        first = focus.pick(vision_frame(white_point), self.calibration, width, height, None)
        self.assertEqual(first[2], paper_layout.white_keys[0].key_id)
        picked = focus.pick(vision_frame(black_point), self.calibration, width, height, None)
        self.assertEqual(picked[2], black.key_id)

    def test_upside_down_camera_still_maps_keys(self) -> None:
        # 用户现场画面里的琴键文字是倒的：纸被转 180° 后标定仍必须正确
        rotated = _paper_image(self.paper, rotate=True)
        calibration, markers = _calibrate(rotated, self.config)
        self.assertEqual(sorted(markers), [0, 1, 2, 3])
        self.assertTrue(calibration.is_healthy)
        inv = np.linalg.inv(calibration.homography)
        for key in calibration.layout.keys:
            center = key.polygon.mean(axis=0)
            pixel = cv2.perspectiveTransform(
                center.reshape(1, 1, 2).astype(np.float64), inv).reshape(2)
            self.assertEqual(calibration.key_at(tuple(pixel)), key.key_id)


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


def _vision_frame(t: float, tip_px, hover_px, width: int, height: int) -> VisionHandFrame:
    landmarks = np.zeros((21, 3), dtype=np.float32)
    landmarks[:, 0] = 0.5
    landmarks[:, 1] = hover_px[1] / height
    landmarks[8, 0] = tip_px[0] / width
    landmarks[8, 1] = tip_px[1] / height
    return VisionHandFrame(ts=t, hands=[VisionHand(landmarks, "Right", score=1.0)])


class SessionTapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = _config()
        cls.paper = cls.config["keyboard_paper"]
        cls.image = _paper_image(cls.paper)
        cls.calibration, _ = _calibrate(cls.image, cls.config)
        cls.width, cls.height = cls.image.shape[1], cls.image.shape[0]
        cls.key = cls.calibration.layout.keys
        # 选白键 12（中央 C 右侧），确保中心不在黑键覆盖范围内
        cls.key_id = 12
        key = next(k for k in cls.key if k.key_id == cls.key_id)
        center_mm = key.polygon.mean(axis=0)
        inv = np.linalg.inv(cls.calibration.homography)
        cls.contact_px = tuple(cv2.perspectiveTransform(
            center_mm.reshape(1, 1, 2).astype(np.float64), inv).reshape(2))
        cls.hover_px = (cls.contact_px[0], cls.contact_px[1] - 60.0)

    def _run_tap(self, dt: float, down_frames: int = 2, *,
                 contact_px=None, hover_px=None) -> list[tuple[int, float]]:
        contact = self.contact_px if contact_px is None else contact_px
        hover = self.hover_px if hover_px is None else hover_px
        synth = _FakeSynth()
        session = PianoSession(self.config, synth, NoteTrack(), self.calibration)
        frames = []
        t = 0.05
        for _ in range(6):  # 预热基线
            frames.append(_vision_frame(t, hover, hover, self.width, self.height))
            t += dt
        for _ in range(down_frames):  # 下压到键面
            frames.append(_vision_frame(t, contact, hover, self.width, self.height))
            t += dt
        frames.append(_vision_frame(t, hover, hover,
                                    self.width, self.height))  # 抬起
        for frame in frames:
            session.process(frame, self.width, self.height)
        return synth.played

    def test_calibrated_tap_reaches_synth(self) -> None:
        played = self._run_tap(1.0 / 30.0)
        self.assertEqual([key for key, _ in played], [self.key_id])

    def test_tap_produces_real_audio_samples(self) -> None:
        """端到端：合成敲击 → 真实 Synth.play → 渲染出非零音频样本。

        只断言 key_id 不够：这里检查音符确实进入混音队列，并且 render_block
        能产生可听见的波形，证明“事件 → 发声调用 → 音频”整条链路是通的。
        """
        synth = Synth(backend="null", config=self.config)
        synth.clock.tick(256)  # 启动音频时钟（null 后端，无需声卡）
        session = PianoSession(self.config, synth, NoteTrack(), self.calibration)
        frames = []
        t = 0.05
        for _ in range(6):
            frames.append(_vision_frame(t, self.hover_px, self.hover_px,
                                        self.width, self.height))
            t += 1.0 / 30.0
        for _ in range(2):
            frames.append(_vision_frame(t, self.contact_px, self.hover_px,
                                        self.width, self.height))
            t += 1.0 / 30.0
        frames.append(_vision_frame(t, self.hover_px, self.hover_px,
                                    self.width, self.height))
        for frame in frames:
            session.process(frame, self.width, self.height)

        queued = list(synth.pending)
        self.assertEqual([key for key, _ in queued], [self.key_id])
        self.assertGreater(queued[0][1], 0.0)
        block = synth.render_block(256)
        self.assertGreater(float(np.max(np.abs(block))), 1e-4)
        self.assertGreaterEqual(len(synth._voices), 1)

    def test_black_key_tap_reaches_synth(self) -> None:
        # 黑键必须能真正发声（旧版高亮卡在白键，用户也误以为“黑键不响”）。
        paper_layout = PaperLayout(self.paper)
        black = paper_layout.black_keys[0]
        center_mm = ((black.left + black.right) / 2, paper_layout.top + 20.0)
        inv = np.linalg.inv(self.calibration.homography)
        contact = tuple(cv2.perspectiveTransform(
            np.asarray(center_mm, dtype=np.float64).reshape(1, 1, 2), inv).reshape(2))
        hover = (contact[0], contact[1] - 60.0)
        played = self._run_tap(1.0 / 30.0, contact_px=contact, hover_px=hover)
        self.assertEqual([key for key, _ in played], [black.key_id])

    def test_low_fps_single_press_frame_still_plays(self) -> None:
        # 15fps 下快速敲击只被采到 1 帧；配置 min_press_frames=1 后仍应出声
        played = self._run_tap(1.0 / 15.0, down_frames=1)
        self.assertEqual([key for key, _ in played], [self.key_id])

    def test_mic_assist_inject_tap_reaches_synth(self) -> None:
        """麦克风辅助通道：不经过视觉阈值，也能直接发声并计入判定。"""
        synth = _FakeSynth()
        session = PianoSession(self.config, synth, NoteTrack(), self.calibration)
        result = session.inject_tap(self.key_id, .85, 1)
        self.assertIsNotNone(result)
        event, _judgement = result
        self.assertEqual([key for key, _ in synth.played], [self.key_id])
        self.assertGreater(event.velocity, 0.0)
        # 非法键号直接忽略，不能崩
        self.assertIsNone(session.inject_tap(None))
        session.mark_tapped(None, 0.0)


if __name__ == "__main__":
    unittest.main()
