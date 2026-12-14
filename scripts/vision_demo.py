"""实时演示：摄像头 → 手部追踪 → 平滑 → 键位命中，屏幕上叠加显示。

用途：验收 A 模块。跑通它，就说明"摄像头 → 手 → 敲哪个键"这条链路在真实设备上成立。

用法（在仓库根目录）::

    python scripts/vision_demo.py --config config/dev.json --live-taps
    python scripts/vision_demo.py --video demo.mp4 --config config/dev.json

按键：
    q / ESC   退出
    c         用当前画面立刻做一次标定（需要四个角标都在画面里）
    s         把当前标定存成 config/calibration.json
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import sys
import time
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app.keyboard import KeyboardLayout
from src.core.audio.midi import NoteTrack
from src.core.audio.synth import Synth
from src.core.detector_types import FINGERS
from src.core.session import PianoSession
from src.core.vision import (
    Calibration, CameraCapture, FINGER_TIPS, HandTracker, Key, KeyLayout,
    VideoFileCapture, VisionSmoother, apply_homography,
    calibration_from_marker_corners, detect_markers, merge_marker_corners,
)

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="A 模块实时演示")
    p.add_argument("--camera", type=int, default=None, help="摄像头序号，默认 0")
    p.add_argument("--video", type=str, default=None, help="改用视频文件（离线演示/联调）")
    p.add_argument("--model", type=str, default="models/hand_landmarker.task")
    p.add_argument("--config", type=str, default="config/dev.json", help="键位与参数配置")
    p.add_argument("--calibration", type=str, default=None, help="已有标定文件（json）")
    p.add_argument("--live-taps", action="store_true", help="Play detected taps through the audio output")
    p.add_argument("--max-hands", type=int, default=None, help="最多检测几只手，默认读配置（2）")
    return p.parse_args(argv)


def load_layout(paper: dict) -> KeyLayout:
    layout = KeyboardLayout(paper)
    return KeyLayout([
        Key(key.key_id, np.asarray([
            [key.left, layout.top], [key.right, layout.top],
            [key.right, key.bottom], [key.left, key.bottom],
        ]))
        for key in (*layout.black_keys, *layout.white_keys)
    ])


def calibrate_paper(frame, paper, layout):
    """单帧标定（保留给 scripts/vision_demo.py 的 c 键使用）。"""
    centers = {int(key): value for key, value in paper["marker_centers_mm"].items()}
    return calibration_from_marker_corners(
        detect_markers(frame, dictionary=paper["marker_dictionary"]),
        paper_size_mm=paper["page_mm"],
        marker_size_mm=paper["marker_size_mm"],
        marker_ids=tuple(centers),
        marker_centers_mm=centers,
        layout=layout,
        extra_meta={"image_size": list(frame.shape[1::-1]), "mirrored": False, "paper": paper},
    )


def calibrate_paper_samples(samples, paper, layout, image_size):
    """多帧标定：逐角点取中值后再求单应性。

    samples 是连续多帧 detect_markers() 的结果。相比单帧：
    - 角点随机抖动被中值压掉，映射到键位更稳；
    - 偶发的一帧误检不会毁掉整次标定。
    """
    centers = {int(key): value for key, value in paper["marker_centers_mm"].items()}
    merged = merge_marker_corners(samples, tuple(centers))
    return calibration_from_marker_corners(
        merged,
        paper_size_mm=paper["page_mm"],
        marker_size_mm=paper["marker_size_mm"],
        marker_ids=tuple(centers),
        marker_centers_mm=centers,
        layout=layout,
        extra_meta={
            "image_size": [int(image_size[0]), int(image_size[1])],
            "mirrored": False,
            "paper": paper,
            "calibration_frames": len(samples),
        },
    )


class FingertipFocus:
    """高亮指尖选择器。

    为每只手的每根手指维护一份“悬停基线”，用相对基线的下压深度决定谁最值得高亮：
    1. 本帧刚产生敲击的手指优先（triggered_finger）；
    2. 否则选相对自身基线压得最深（最接近触发阈值）的指尖。

    这样食指按完抬起、改用中指下压时，黄色光圈会跟着中指走，
    而不是固定钉在食指上。
    """

    def __init__(self, fingers=None, alpha: float = 0.05, *,
                 layout: KeyboardLayout | None = None,
                 hysteresis_mm: float = 3.0) -> None:
        if fingers is None:
            fingers = tuple(FINGER_TIPS)
        if isinstance(fingers, str):
            fingers = (fingers,)
        enabled = set(fingers)
        # 高亮只在这个启用集合里选，和 TapDetector 的 active_fingers 保持一致，
        # 避免“光圈亮了但该指根本不参与判定”的误导。
        self._fingers = tuple(name for name in FINGER_TIPS if name in enabled) or tuple(FINGER_TIPS)
        self._alpha = float(alpha)  # 基线慢速跟随系数
        # 纸面键位布局。传入时用 key_at_stable（黑键严格命中优先）判定，
        # 否则退回 Calibration.key_at——后者“先看滞回再看严格命中”，
        # 黑键正好压在两白键交界上，会被上一个白键的滞回永久占住。
        self._layout = layout
        self._hysteresis_mm = float(hysteresis_mm)
        self._rest: dict[tuple[str, str], float] = {}  # (手别, 手指) -> 悬停像素 y
        self._last_key: dict[tuple[str, str], int] = {}  # 指尖上一帧命中的键，用于键缝滞回

    def reset(self) -> None:
        """重新标定/画面尺寸变化时丢弃旧基线与旧键位。"""
        self._rest.clear()
        self._last_key.clear()

    def _baseline(self, side: str, finger: str, y: float) -> float:
        """更新并返回该指尖的悬停基线（手指抬高时快速跟随，下压时缓慢跟随）。"""
        key = (side, finger)
        rest = self._rest.get(key)
        if rest is None or y < rest:  # 抬得比基线还高：立刻跟上
            rest = y
        else:  # 下压期间只做很慢的跟随，避免把真实下压吃掉
            rest = rest + self._alpha * (y - rest)
        self._rest[key] = rest
        return rest

    def pick(self, hand_frame, calib, width: int, height: int,
             triggered_finger: str | None = None):
        """返回 (hand_index, finger, key_id, (x, y), depth_px)，没有可用指尖时返回 None。

        `depth_px` 是这根指尖**相对自己悬停基线**往下沉了多少像素（≥0）。第 30 轮加它是
        为了让麦克风辅助能判断"这根手指是真的压下去了"——旧调用点只用到前四项下标，
        多返回一个数不改变任何既有行为。
        """
        if hand_frame is None or calib is None:
            return None
        tips = []  # (手下标, 手指名, 键号, x, y, 相对深度)
        for hand_index, hand in enumerate(hand_frame.hands):
            # 基线与键缝滞回都按“同一只手”记忆：槽位优先，没有槽位才退回手别。
            # 双手被标成同一侧时只按手别取 key，两只手会共用一套基线，画面会来回跳。
            side = (str(getattr(hand, "slot", None) or "")
                    or str(getattr(hand, "handedness", "")) or f"hand{hand_index}")
            for finger in self._fingers:
                landmark = FINGER_TIPS[finger]
                x = float(hand.landmarks[landmark, 0]) * width
                y = float(hand.landmarks[landmark, 1]) * height
                rest = self._baseline(side, finger, y)  # 每根手指独立基线
                tracker_key = (side, finger)
                # 键缝滞回：指尖在 1~2mm 内抖动时保持上一个键，避免高亮左右闪断。
                if self._layout is not None:
                    # 先像素 → 桌面毫米，再用“黑键严格命中优先”的纸面布局判定。
                    desk = calib.to_desk(np.asarray([[x, y]], dtype=np.float64))[0]
                    key = self._layout.key_at_stable(
                        (float(desk[0]), float(desk[1])),
                        last_key_id=self._last_key.get(tracker_key),
                        hysteresis_mm=self._hysteresis_mm,
                    )
                else:
                    key = calib.key_at(
                        (x, y), last_key_id=self._last_key.get(tracker_key),
                        hysteresis_mm=self._hysteresis_mm)
                if key is not None:
                    self._last_key[tracker_key] = key
                tips.append((hand_index, finger, key, x, y, y - rest))
        pool = [tip for tip in tips if tip[2] is not None]  # 只考虑落在键床上的指尖
        if triggered_finger is not None:
            preferred = [tip for tip in pool if tip[1] == triggered_finger]
            if preferred:  # 本帧触发者优先，多只手同指时取压得更深的
                pool = preferred
        if not pool:
            return None
        best = max(pool, key=lambda tip: tip[5])
        hand_index, finger, key, x, y, depth_px = best
        return hand_index, finger, key, (int(round(x)), int(round(y))), float(depth_px)


class _KeyGeometry:
    """一份「键位几何 → 相机像素」的投影结果。

    `keys` 每项是 `(key_id, pts(N,1,2) int32, center(x, y))`，`outline` 是键床外框
    的 4 个像素点。全都是 `cv2.polylines`/`cv2.putText` 直接吃的形状。
    """

    __slots__ = ("keys", "outline")

    def __init__(self, keys, outline) -> None:
        self.keys = keys
        self.outline = outline


class _KeyGeometryCache:
    """单槽缓存：`(布局, 单应性, 画幅)` 没变就复用上一份投影。

    为什么可以缓存：`apply_homography(H_inv, key.polygon)` 是（单应性、键位多边形）
    的纯函数，而这两者在两次标定之间逐帧不变——每帧重算一遍纯属白做
    （实测 25 个键 0.20ms/帧，占整帧约 1%，与画面分辨率无关）。复用的是
    **同一次浮点运算的结果**，不是近似值，所以画出来的像素一个都不会变。

    为什么只留一份：布局/画幅一换就是新的一份，多份缓存只会占内存。持有布局对象
    的强引用是为了让 `is` 判等可靠（对象被回收后 id 会被复用）。

    并发：视觉线程单线程使用。两个线程同时调用最坏是互相踢掉缓存、白算一次，
    不可能拿到与入参不匹配的结果——`get()` 每次都比对全部三个键。
    """

    def __init__(self) -> None:
        self._layout = None
        self._homography = None
        self._shape = None
        self._value = None

    def get(self, layout, homography, shape):
        if self._value is None or self._layout is not layout or self._shape != shape:
            return None
        if self._homography is homography or np.array_equal(self._homography, homography):
            return self._value
        return None

    def put(self, layout, homography, shape, value):
        self._layout = layout
        self._homography = np.array(homography, dtype=np.float64, copy=True)
        self._shape = shape
        self._value = value
        return value

    def clear(self) -> None:
        self._layout = self._homography = self._value = None
        self._shape = None


_KEY_GEOMETRY = _KeyGeometryCache()

# 指尖光圈的尺寸规则（见 `focus_radius_px` 的说明）。0.30 是"圈最多占键宽三成"，
# 上界 9px 与原来的观感一致，下界 3px 保证缩到再小也还看得见。
FOCUS_RADIUS_RATIO = 0.30
FOCUS_RADIUS_MIN = 3
FOCUS_RADIUS_MAX = 9


def key_geometry(layout, calib, shape) -> _KeyGeometry:
    """取（必要时重算）键位几何的像素投影；`shape` 是相机画面 `(h, w)`。"""
    homography = calib.homography
    cached = _KEY_GEOMETRY.get(layout, homography, tuple(shape))
    if cached is not None:
        return cached
    H_inv = np.linalg.inv(np.asarray(homography, dtype=np.float64))
    keys = []
    for key in layout.keys:
        pts = np.round(apply_homography(H_inv, key.polygon)).astype(np.int32)
        pts = pts.reshape(-1, 1, 2)
        # 键号标注画在多边形重心：与 pts 同一份取整结果，缓存前后逐位一致。
        keys.append((key.key_id, pts, tuple(pts.reshape(-1, 2).mean(axis=0).astype(int))))
    corners = np.vstack([key.polygon for key in layout.keys])
    left, top = corners.min(axis=0)
    right, bottom = corners.max(axis=0)
    outline = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
    outline_px = np.round(apply_homography(H_inv, outline)).astype(np.int32)
    return _KEY_GEOMETRY.put(layout, homography, tuple(shape),
                             _KeyGeometry(keys, outline_px.reshape(-1, 1, 2)))


def focus_radius_px(geometry, key_id) -> int:
    """指尖黄色光圈的半径（像素），按命中键的**实际像素宽度**缩放。

    为什么不能写死：这个圈是给用户看"这一下打中哪个键"的。预览在 1280×720 时
    一个白键约 40px，9px 的圈很合适；但同一套逻辑在 460×252 的画面上一个白键
    只有 11px，9px 的圈（加上 3px 线宽）会横跨到相邻键上，用户看到的结论是
    "我没按它却亮了/它盖住了邻键"——这就是"光晕太大导致误判"的来源。

    规则：半径 = 键宽 × 0.30，夹到 [3, 9]px；拿不到键就退回 9px（保守，不变小到看不见）。
    """
    if geometry is not None and key_id is not None:
        for kid, pts, _center in geometry.keys:
            if kid != key_id:
                continue
            width = float(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            if width > 0:
                scaled = int(round(width * FOCUS_RADIUS_RATIO))
                return max(FOCUS_RADIUS_MIN, min(FOCUS_RADIUS_MAX, scaled))
    return FOCUS_RADIUS_MAX


def draw_overlay(cv2, frame, hand_frame, calib, layout, last_key, fps, stats, *,
                 hud: bool = True, focus_tip: tuple[int, int] | None = None,
                 banner: str | None = None, banner_color=(0, 0, 190),
                 keybed_outline: bool = True):
    """在相机画面上叠加键位多边形、手骨架与状态。

    focus_tip 是当前最该高亮的指尖像素坐标；只对它画黄色大光圈，
    不再固定画在食指上。banner 用于显示“未标定 / 标定失败 / 标定成功”等醒目提示。
    """
    h, w = frame.shape[:2]
    # 未标定时没有键位几何，但“只有手指、没有标定”这条路上仍可能传进来一个高亮指尖
    # （预演画面 / 无头测试）。`focus_radius_px` 本来就把几何为 None 当作“拿不到键宽，
    # 退回最大半径”，所以这里显式初始化成 None，而不是让它在光圈那一步抛
    # UnboundLocalError（第 30 轮补上；不影响任何像素输出与阈值）。
    geometry = None
    if calib is not None and layout is not None:
        geometry = key_geometry(layout, calib, (h, w))

        def paint_key(key_id, pts, center):
            active = key_id == last_key
            color = (0, 215, 255) if active else (120, 120, 120)
            # 键位线从 1px 加粗到 2px，命中键 3px，远看也能分辨。
            cv2.polylines(frame, [pts], True, color, 3 if active else 2, cv2.LINE_AA)
            cv2.putText(frame, str(key_id), center, cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, 1, cv2.LINE_AA)

        # 分两遍画：先画所有未命中的键，最后画命中键。
        # layout 里黑键排在白键前面（命中时黑键优先），若按原顺序绘制，
        # 后画的白键轮廓会盖住黑键的 3px 高亮线——表现就是“黑键永远不亮”。
        for key_id, pts, center in geometry.keys:
            if key_id != last_key:
                paint_key(key_id, pts, center)
        for key_id, pts, center in geometry.keys:
            if key_id == last_key:
                paint_key(key_id, pts, center)
        # 键床外框最后画：避免被最外侧琴键的边线盖掉。
        # 它是“虚拟键盘左右边界”的醒目基准，也是前端对齐验收量取 x 的依据。
        # 合并视图里主键盘就是这张照片本身，这圈亮黄边会显得像没做完，所以可关。
        if keybed_outline:
            cv2.polylines(frame, [geometry.outline], True, (60, 200, 255), 3,
                          cv2.LINE_AA)

    if hand_frame and hand_frame.hands:
        for hand in hand_frame.hands:
            pts = np.column_stack([hand.landmarks[:, 0] * w, hand.landmarks[:, 1] * h]).astype(int)
            for a, b in HAND_EDGES:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 160, 255), 1, cv2.LINE_AA)
            for x, y in pts:
                cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 120), -1, cv2.LINE_AA)
            # 手别标签固定在食指附近，避免高亮切换时文字乱跳
            anchor = pts[8]
            cv2.putText(frame, hand.handedness, (int(anchor[0]) + 8, int(anchor[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        if focus_tip is not None:
            # 只有当前“实际在敲 / 最接近触发”的指尖才有黄色光圈；半径按键宽缩放，
            # 小预览里不会再横跨到邻键上（见 focus_radius_px）。
            radius = focus_radius_px(geometry, last_key)
            cv2.circle(frame, tuple(focus_tip), radius, (0, 255, 255),
                       max(1, min(3, radius // 3)), cv2.LINE_AA)
            cv2.circle(frame, tuple(focus_tip), max(1, radius // 3), (0, 255, 255),
                       -1, cv2.LINE_AA)

    text = banner
    if text is None and calib is None:
        # 未标定时必须醒目提示：否则用户只看到骨架，不知道要先按 C 标定。
        text = "未标定：按 C 标定琴键纸（四个角标全部入镜）"
    y0 = 26
    if text:
        cv2.rectangle(frame, (0, 0), (w, 36), banner_color, cv2.FILLED)
        cv2.putText(frame, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                    (255, 255, 255), 2, cv2.LINE_AA)
        y0 = 62

    if hud:
        lines = [
            f"FPS {fps:5.1f}",
            f"key {last_key if last_key is not None else '-'}",
            f"dropped {int(stats.get('dropped', 0))}",
        ]
        if hand_frame is not None:
            lines.append("HOLD" if hand_frame.interpolated else "live")
        if calib is not None:
            lines.append(f"reproj {calib.reproj_err_mm:.2f}mm  elev {calib.plane_elevation_deg():.0f}deg")
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (10, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (240, 240, 240), 1, cv2.LINE_AA)
    return frame


def main(argv=None) -> int:
    args = parse_args(argv)
    import cv2

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    paper = config["keyboard_paper"]
    layout = load_layout(paper)
    if args.live_taps and args.video:
        raise SystemExit("--live-taps requires a live camera")
    if not Path(args.model).is_file():
        raise SystemExit(f"Missing model: {args.model}. Run python -m scripts.fetch_models")
    calib = Calibration.load(args.calibration) if args.calibration else None
    if calib is not None:
        if calib.meta.get("paper") != paper or calib.meta.get("mirrored") is not False:
            raise SystemExit("Calibration does not match this paper. Run without --calibration and press C.")
        calib.layout = layout

    session = None
    last_key = None
    fps, last_t = 0.0, time.monotonic()
    frames = 0
    with ExitStack() as resources:
        resources.callback(cv2.destroyAllWindows)
        synth = resources.enter_context(Synth(config=config)) if args.live_taps else None
        capture_clock = synth.clock.now if synth else time.monotonic
        camera = config["camera"]
        source = resources.enter_context(
            VideoFileCapture(args.video, mirror=False) if args.video else
            CameraCapture(index=camera["index"] if args.camera is None else args.camera,
                          width=camera["width"], height=camera["height"],
                          fps=camera["target_fps"], mirror=False, now=capture_clock)
        )
        cam_cfg = config["camera"]
        num_hands = args.max_hands if args.max_hands is not None else int(cam_cfg.get("num_hands", 2))
        tracker = resources.enter_context(HandTracker(
            model_path=args.model,
            num_hands=num_hands,
            mirror=False,
            # 手别标签是否交换只读相机配置，和图像镜像彻底分开。
            swap_handedness=bool(cam_cfg.get("swap_handedness", False)),
            min_hand_detection_confidence=float(cam_cfg.get("min_hand_detection_confidence", 0.4)),
            min_hand_presence_confidence=float(cam_cfg.get("min_hand_presence_confidence", 0.4)),
            min_tracking_confidence=float(cam_cfg.get("min_tracking_confidence", 0.55)),
        ))
        vcfg = config.get("vision", {})
        smoother = VisionSmoother(
            min_cutoff=float(vcfg.get("x_min_cutoff", 2.5)),
            beta=float(vcfg.get("x_beta", 8.0)),
            d_cutoff=float(vcfg.get("d_cutoff", 1.0)),
            y_min_cutoff=float(vcfg.get("y_min_cutoff", 10.0)),
            y_beta=float(vcfg.get("y_beta", 20.0)),
            median_window=int(vcfg.get("median_window", 1)),
            max_step=float(vcfg.get("max_step", 0.18)),
            reset_after_s=float(vcfg.get("reset_after_s", 0.5)),
            hold_s=float(vcfg.get("hold_s", 0.5)),
            # 拇指横向摆幅大，单独用更跟手的滤波参数
            thumb_min_cutoff=float(vcfg.get("thumb_x_min_cutoff", 6.0)),
            thumb_beta=float(vcfg.get("thumb_x_beta", 16.0)),
            thumb_y_min_cutoff=float(vcfg.get("thumb_y_min_cutoff", 16.0)),
            thumb_y_beta=float(vcfg.get("thumb_y_beta", 30.0)),
            thumb_median_window=int(vcfg.get("thumb_median_window", 1)),
        )
        # 高亮跟随“本帧触发/压得最深”的指尖，只在启用的手指集合里选
        focus = FingertipFocus(config.get("detector", {}).get("active_fingers"),
                               layout=KeyboardLayout(paper))
        banner_text, banner_color, banner_until = None, (0, 0, 190), 0.0
        while True:
            item = source.read(timeout=0.05)
            if item is None:
                if args.video or cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            frame, ts = item
            height, width = frame.shape[:2]
            hand_frame = smoother.process(tracker.detect(frame, ts=ts), ts)
            if calib is not None and calib.meta["image_size"] != [width, height]:
                print("画面尺寸变化，旧标定已失效，请按 C 重新标定。", flush=True)
                calib = session = None
                focus.reset()
            last_key = None
            focus_tip = None
            triggered_finger = None
            if calib is not None:
                if synth is not None and synth.clock.started:
                    if session is None:
                        session = PianoSession(config, synth, NoteTrack(), calib)
                    for event, _ in session.process(hand_frame, width, height):
                        # TapEvent.finger 是 FINGERS 里的下标；高亮优先跟这根手指走
                        triggered_finger = FINGERS[event.finger]
                        print(f"tap {event.key_id:02} {config['key_names'][event.key_id]}", flush=True)
                picked = focus.pick(hand_frame, calib, width, height, triggered_finger)
                if picked is not None:
                    last_key = picked[2]
                    focus_tip = picked[3]

            frames += 1
            now = time.monotonic()
            dt = now - last_t
            if dt >= 0.5:
                fps = frames / dt
                frames = 0
                last_t = now

            active_banner = banner_text if now < banner_until else None
            preview = draw_overlay(
                cv2, frame.copy(), hand_frame, calib, layout, last_key, fps,
                source.stats() if hasattr(source, "stats") else {},
                focus_tip=focus_tip, banner=active_banner, banner_color=banner_color,
            )
            cv2.imshow("A · vision demo", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                try:
                    candidate = calibrate_paper(frame, paper, layout)
                    if not (np.isfinite(candidate.reproj_err_px) and candidate.is_healthy):
                        raise ValueError(
                            f"角标定位残差过大（重投影 {candidate.reproj_err_px:.2f}mm，需 <3mm）"
                        )
                except Exception as exc:  # noqa: BLE001 - 标定失败要把可读原因回显给用户
                    calib = session = None
                    focus.reset()
                    banner_text = f"标定失败：{exc}"
                    banner_color = (0, 0, 170)
                    banner_until = now + 4.0
                    print(
                        f"标定失败：{exc}\n"
                        "  → 请让四个角标全部入镜、把纸压平、避开反光后按 C 重试。",
                        flush=True,
                    )
                else:
                    calib = candidate
                    session = None
                    focus.reset()
                    banner_text = (
                        f"已标定 · 重投影 {calib.reproj_err_px:.2f}mm · 可以敲击琴键纸"
                    )
                    banner_color = (30, 140, 40)
                    banner_until = now + 3.0
                    print(
                        f"标定成功：重投影残差 {calib.reproj_err_px:.3f}mm，"
                        "已启用键位高亮与敲击判定。",
                        flush=True,
                    )
            if key == ord("s"):
                if calib is None:
                    print("[warn] 还没有标定，先按 c")
                else:
                    out = Path("config/calibration.json")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    calib.save(out)
                    print(f"[info] 标定已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
