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
                 hysteresis_mm: float = 3.0,
                 near_margin_mm: float = 14.0) -> None:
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
        # 指尖在键床边缘外这么近时，也允许“吸附”到最近的键用于高亮。
        # 无名指/小指常压在键床下沿附近，严格判定会导致光圈永远轮不到它们。
        self._near_mm = max(0.0, float(near_margin_mm))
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
        """返回 (hand_index, finger, key_id, (x, y), 相对基线下沉像素, 是否在键床内)。

        第 5 项是“该指尖相对自身悬停基线压下去多少像素”，麦克风辅助判定
        用它确认“手指确实在往下敲”，而不是随便响一声。
        第 6 项 inside=False 表示这个键是把指尖“吸附”到键床边缘得到的，
        只用于高亮显示，不允许据此发声（避免凭空多出音符）。
        """
        if hand_frame is None or calib is None:
            return None
        tips = []  # (手下标, 手指名, 键号, x, y, 相对深度, 是否在键床内)
        for hand_index, hand in enumerate(hand_frame.hands):
            side = str(getattr(hand, "handedness", "")) or f"hand{hand_index}"
            for finger in self._fingers:
                landmark = FINGER_TIPS[finger]
                x = float(hand.landmarks[landmark, 0]) * width
                y = float(hand.landmarks[landmark, 1]) * height
                rest = self._baseline(side, finger, y)  # 每根手指独立基线
                tracker_key = (side, finger)
                # 键缝滞回：指尖在 1~2mm 内抖动时保持上一个键，避免高亮左右闪断。
                inside = True
                if self._layout is not None:
                    # 先像素 → 桌面毫米，再用“黑键严格命中优先”的纸面布局判定。
                    desk = calib.to_desk(np.asarray([[x, y]], dtype=np.float64))[0]
                    key = self._layout.key_at_stable(
                        (float(desk[0]), float(desk[1])),
                        last_key_id=self._last_key.get(tracker_key),
                        hysteresis_mm=self._hysteresis_mm,
                    )
                    if key is None:
                        # 边缘吸附：键床外一点点（默认 14mm）也映射到最近的键，
                        # 只用于点亮光圈——无名指、小指常压在键床下沿附近。
                        key, inside = self._near_key(desk), False
                        if key is None:
                            key, inside = None, True
                else:
                    key = calib.key_at(
                        (x, y), last_key_id=self._last_key.get(tracker_key),
                        hysteresis_mm=self._hysteresis_mm)
                if key is not None and inside:
                    self._last_key[tracker_key] = key
                tips.append((hand_index, finger, key, x, y, y - rest, inside))
        pool = [tip for tip in tips if tip[2] is not None]  # 只考虑有键可指的指尖
        if triggered_finger is not None:
            preferred = [tip for tip in pool if tip[1] == triggered_finger]
            if preferred:  # 本帧触发者优先，多只手同指时取压得更深的
                pool = preferred
        if not pool:
            return None
        best = max(pool, key=lambda tip: tip[5])
        hand_index, finger, key, x, y, depth, inside = best
        return (hand_index, finger, key, (int(round(x)), int(round(y))),
                float(depth), bool(inside))

    def _near_key(self, desk) -> int | None:
        """把键床外的点按最近距离吸附到键床边缘，返回该处键号。

        仅用于高亮：距离超过 ``near_margin_mm`` 或没有布局信息时返回 None。
        """
        layout = self._layout
        if layout is None or self._near_mm <= 0.0:
            return None
        x, y = float(desk[0]), float(desk[1])
        left, top, right, bottom = layout.left, layout.top, layout.right, layout.bottom
        dx = max(left - x, 0.0, x - right)
        dy = max(top - y, 0.0, y - bottom)
        if (dx * dx + dy * dy) ** 0.5 > self._near_mm:
            return None
        cx = min(max(x, left), right - 1e-3)
        cy = min(max(y, top), bottom - 1e-3)
        return layout.key_at_stable((cx, cy), last_key_id=None, hysteresis_mm=0.0)


def draw_overlay(cv2, frame, hand_frame, calib, layout, last_key, fps, stats, *,
                 hud: bool = True, focus_tip: tuple[int, int] | None = None,
                 banner: str | None = None, banner_color=(0, 0, 190),
                 fingertip_rings: bool = False):
    """在相机画面上叠加键位多边形、手骨架与状态。

    focus_tip 是当前最该高亮的指尖像素坐标；只对它画黄色大光圈，
    不再固定画在食指上。banner 用于显示“未标定 / 标定失败 / 标定成功”等醒目提示。
    """
    h, w = frame.shape[:2]
    if calib is not None and layout is not None:
        H_inv = np.linalg.inv(calib.homography)

        def paint_key(key):
            pts = apply_homography(H_inv, key.polygon)
            pts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
            active = key.key_id == last_key
            color = (0, 215, 255) if active else (120, 120, 120)
            # 键位线从 1px 加粗到 2px，命中键 3px，远看也能分辨。
            cv2.polylines(frame, [pts], True, color, 3 if active else 2, cv2.LINE_AA)
            center = pts.reshape(-1, 2).mean(axis=0).astype(int)
            cv2.putText(frame, str(key.key_id), tuple(center), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, 1, cv2.LINE_AA)

        # 分两遍画：先画所有未命中的键，最后画命中键。
        # layout 里黑键排在白键前面（命中时黑键优先），若按原顺序绘制，
        # 后画的白键轮廓会盖住黑键的 3px 高亮线——表现就是“黑键永远不亮”。
        active_keys = [key for key in layout.keys if key.key_id == last_key]
        for key in layout.keys:
            if key.key_id != last_key:
                paint_key(key)
        for key in active_keys:
            paint_key(key)
        # 键床外框最后画：避免被最外侧琴键的边线盖掉。
        # 它是“虚拟键盘左右边界”的醒目基准，也是前端对齐验收量取 x 的依据。
        corners = np.vstack([key.polygon for key in layout.keys])
        left, top = corners.min(axis=0)
        right, bottom = corners.max(axis=0)
        outline = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
        outline_px = np.round(apply_homography(H_inv, outline)).astype(np.int32)
        cv2.polylines(frame, [outline_px.reshape(-1, 1, 2)], True, (60, 200, 255), 3,
                      cv2.LINE_AA)

    if hand_frame and hand_frame.hands:
        for hand in hand_frame.hands:
            if fingertip_rings:
                radius = max(5, round(min(h, w) * .011))
                for index in FINGER_TIPS.values():
                    x, y = hand.landmarks[index, :2]
                    if not (0 <= x < 1 and 0 <= y < 1):
                        continue
                    center = (round(float(x) * w), round(float(y) * h))
                    cv2.circle(frame, center, radius, (20, 20, 20), 4, cv2.LINE_AA)
                    cv2.circle(frame, center, radius, (255, 225, 120), 2, cv2.LINE_AA)
                continue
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
            # 只有当前“实际在敲 / 最接近触发”的指尖才有黄色大光圈
            cv2.circle(frame, tuple(focus_tip), 9, (0, 255, 255), 3, cv2.LINE_AA)
            cv2.circle(frame, tuple(focus_tip), 3, (0, 255, 255), -1, cv2.LINE_AA)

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
            lines.append(f"reproj {calib.reproj_err_px:.2f}px")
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
            median_window=int(vcfg.get("median_window", 3)),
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
                            f"角标定位误差过大（重投影 {candidate.reproj_err_px:.2f}px，需 <3px）"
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
                        f"已标定 · 重投影 {calib.reproj_err_px:.2f}px · 可以敲击琴键纸"
                    )
                    banner_color = (30, 140, 40)
                    banner_until = now + 3.0
                    print(
                        f"标定成功：重投影误差 {calib.reproj_err_px:.3f}px，"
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
