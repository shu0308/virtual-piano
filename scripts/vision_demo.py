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
from src.core.session import PianoSession
from src.core.vision import (
    Calibration, CameraCapture, HandTracker, Key, KeyLayout, VideoFileCapture,
    VisionSmoother, apply_homography, calibration_from_marker_corners, detect_markers,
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
    p.add_argument("--max-hands", type=int, default=1)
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
    import cv2

    centers = {int(key): value for key, value in paper["marker_centers_mm"].items()}
    markers = detect_markers(frame, dictionary=paper["marker_dictionary"])
    # The nearer row appears larger in perspective, regardless of paper orientation.
    rows = {}
    for marker_id, (_, y) in centers.items():
        rows.setdefault(y, []).append(marker_id)
    candidates = [tuple(row) for row in rows.values()
                  if len(row) == 2 and all(marker_id in markers for marker_id in row)]
    near_pair = max(candidates, default=(), key=lambda row: sum(
        cv2.contourArea(markers[marker_id].astype(np.float32)) for marker_id in row))
    return calibration_from_marker_corners(
        markers,
        paper_size_mm=paper["page_mm"],
        marker_size_mm=paper["marker_size_mm"],
        marker_ids=tuple(centers),
        marker_centers_mm=centers,
        layout=layout,
        extra_meta={"image_size": list(frame.shape[1::-1]), "mirrored": False,
                    "paper": paper, "near_marker_ids": near_pair},
    )


def draw_overlay(cv2, frame, hand_frame, calib, layout, last_key, fps, stats):
    h, w = frame.shape[:2]
    if calib is not None and layout is not None:
        H_inv = np.linalg.inv(calib.homography)
        for key in layout.keys:
            pts = apply_homography(H_inv, key.polygon)
            pts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
            color = (0, 200, 255) if key.key_id == last_key else (90, 90, 90)
            cv2.polylines(frame, [pts], True, color, 1, cv2.LINE_AA)
            center = pts.reshape(-1, 2).mean(axis=0).astype(int)
            cv2.putText(frame, str(key.key_id), tuple(center), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, color, 1, cv2.LINE_AA)

    if hand_frame and hand_frame.hands:
        red = (20, 35, 255)
        line_width = max(2, round(w / 200))
        for hand in hand_frame.hands:
            pts = np.column_stack([hand.landmarks[:, 0] * w, hand.landmarks[:, 1] * h]).astype(int)
            for a, b in HAND_EDGES:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (12, 12, 12), line_width + 2, cv2.LINE_AA)
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), red, line_width, cv2.LINE_AA)
            for x, y in pts:
                cv2.circle(frame, (int(x), int(y)), line_width, red, -1, cv2.LINE_AA)
            tip = pts[8]
            cv2.circle(frame, tuple(tip), 7, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, hand.handedness, (int(tip[0]) + 8, int(tip[1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    lines = [
        f"FPS {fps:5.1f}",
        f"key {last_key if last_key is not None else '-'}",
        f"dropped {int(stats.get('dropped', 0))}",
    ]
    if hand_frame is not None:
        lines.append("HOLD" if hand_frame.interpolated else "live")
    if calib is not None:
        lines.append(f"reproj {calib.reproj_err_px:.2f}px")
    for i, text in enumerate(lines):
        cv2.putText(frame, text, (10, 26 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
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
        tracker = resources.enter_context(HandTracker(
            model_path=args.model, num_hands=args.max_hands, mirror=False))
        smoother = VisionSmoother()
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
                print("Frame size changed. Press C to recalibrate.")
                calib = session = None
            last_key = None
            if calib is not None:
                tip = hand_frame.tip("index") if not hand_frame.interpolated else None
                if tip is not None:
                    last_key = calib.key_at((tip[0] * width, tip[1] * height))
                if synth is not None and synth.clock.started:
                    if session is None:
                        session = PianoSession(config, synth, NoteTrack(), calib)
                    for event, _ in session.process(hand_frame, width, height):
                        print(f"tap {event.key_id:02} {config['key_names'][event.key_id]}", flush=True)

            frames += 1
            now = time.monotonic()
            dt = now - last_t
            if dt >= 0.5:
                fps = frames / dt
                frames = 0
                last_t = now

            preview = draw_overlay(cv2, frame.copy(), hand_frame, calib, layout, last_key, fps, source.stats() if hasattr(source, "stats") else {})
            cv2.imshow("A · vision demo", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                try:
                    calib = calibrate_paper(frame, paper, layout)
                    session = None
                    print(f"Calibration ready: {calib.reproj_err_px:.3f} px")
                except ValueError as exc:
                    print(f"Calibration failed: {exc}")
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
