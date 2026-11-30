"""实时演示：摄像头 → 手部追踪 → 平滑 → 键位命中，屏幕上叠加显示。

用途：验收 A 模块。跑通它，就说明"摄像头 → 手 → 敲哪个键"这条链路在真实设备上成立。

用法（在仓库根目录）::

    python scripts/vision_demo.py --config config/dev.json --mirror
    python scripts/vision_demo.py --video demo.mp4 --config config/dev.json

按键：
    q / ESC   退出
    c         用当前画面立刻做一次标定（需要四个角标都在画面里）
    s         把当前标定存成 config/calibration.json
    m         切换镜像
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

# 同时支持"在仓库里跑"和"单独拿这个文件夹跑"
try:
    from src.core.vision import (  # type: ignore
        Calibration,
        CameraCapture,
        HandTracker,
        KeyLayout,
        VideoFileCapture,
        VisionSmoother,
        apply_homography,
        calibration_from_marker_corners,
        detect_markers,
    )
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "core"))
    from vision import (  # type: ignore
        Calibration,
        CameraCapture,
        HandTracker,
        KeyLayout,
        VideoFileCapture,
        VisionSmoother,
        apply_homography,
        calibration_from_marker_corners,
        detect_markers,
    )

# MediaPipe 21 点的手部连接关系（画骨架用）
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
    p.add_argument("--camera", type=int, default=0, help="摄像头序号，默认 0")
    p.add_argument("--video", type=str, default=None, help="改用视频文件（离线演示/联调）")
    p.add_argument("--model", type=str, default="models/hand_landmarker.task")
    p.add_argument("--config", type=str, default="config/dev.json", help="键位与参数配置")
    p.add_argument("--calibration", type=str, default=None, help="已有标定文件（json）")
    p.add_argument("--paper", type=str, default="420x297", help="纸面尺寸 mm，如 420x297（A3 横向）")
    p.add_argument("--inset", type=float, default=20.0, help="角标距纸边 mm")
    p.add_argument("--marker-size", type=float, default=40.0, help="角标边长 mm")
    p.add_argument("--n-keys", type=int, default=12, help="键数（12 键用 0..11）")
    p.add_argument("--mirror", dest="mirror", action="store_true", default=True)
    p.add_argument("--no-mirror", dest="mirror", action="store_false")
    p.add_argument("--max-hands", type=int, default=1)
    return p.parse_args(argv)


def load_layout(config_path: str, n_keys: int) -> KeyLayout:
    import json

    path = Path(config_path)
    if path.exists():
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(cfg.get("keys"), (dict, list)):
                return KeyLayout.from_config(cfg["keys"])
        except Exception as exc:  # 配置格式不对就退回默认栅格，不让 demo 起不来
            print(f"[warn] 读 {config_path} 的 keys 失败（{exc}），改用默认栅格")
    return KeyLayout.grid(n_keys, key_w_mm=35.0, key_h_mm=120.0)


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
        for hand in hand_frame.hands:
            pts = np.column_stack([hand.landmarks[:, 0] * w, hand.landmarks[:, 1] * h]).astype(int)
            for a, b in HAND_EDGES:
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 160, 255), 1, cv2.LINE_AA)
            for x, y in pts:
                cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 120), -1, cv2.LINE_AA)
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

    pw, ph = (float(v) for v in args.paper.lower().split("x"))
    layout = load_layout(args.config, args.n_keys)

    calib = None
    if args.calibration and Path(args.calibration).exists():
        calib = Calibration.load(args.calibration)
        print(f"[info] 已载入标定 {args.calibration}，重投影误差 {calib.reproj_err_px:.2f} px")

    source = (
        VideoFileCapture(args.video, mirror=args.mirror)
        if args.video
        else CameraCapture(index=args.camera, mirror=args.mirror)
    )
    source.start()
    tracker = HandTracker(model_path=args.model, num_hands=args.max_hands, mirror=args.mirror)
    smoother = VisionSmoother()

    last_key = None
    fps, last_t = 0.0, time.monotonic()
    frames = 0
    try:
        while True:
            item = source.read()
            if item is None:
                if args.video:
                    break
                time.sleep(0.001)
                continue
            frame, ts = item
            raw_hands = tracker.detect(frame, ts=ts)
            hand_frame = smoother.process(raw_hands, ts)

            if calib is not None and hand_frame and not hand_frame.interpolated:
                tip = hand_frame.tip("index")
                if tip is not None:
                    px = (tip[0] * frame.shape[1], tip[1] * frame.shape[0])
                    last_key = calib.key_at(px, last_key_id=last_key)

            frames += 1
            now = time.monotonic()
            dt = now - last_t
            if dt >= 0.5:
                fps = frames / dt
                frames = 0
                last_t = now

            frame = draw_overlay(cv2, frame, hand_frame, calib, layout, last_key, fps, source.stats() if hasattr(source, "stats") else {})
            cv2.imshow("A · vision demo", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                tracker.mirror = not tracker.mirror
                source.mirror = tracker.mirror
                smoother.reset()
                print(f"[info] mirror = {tracker.mirror}")
            if key == ord("c"):
                try:
                    markers = detect_markers(frame)
                    calib = calibration_from_marker_corners(
                        markers,
                        paper_size_mm=(pw, ph),
                        marker_inset_mm=args.inset,
                        marker_size_mm=args.marker_size,
                        layout=layout,
                    )
                    calib.meta["image_size"] = [int(frame.shape[1]), int(frame.shape[0])]
                    last_key = None
                    print(f"[info] 标定完成，重投影误差 {calib.reproj_err_px:.3f} px")
                except Exception as exc:
                    print(f"[error] 标定失败：{exc}")
            if key == ord("s"):
                if calib is None:
                    print("[warn] 还没有标定，先按 c")
                else:
                    out = Path("config/calibration.json")
                    out.parent.mkdir(parents=True, exist_ok=True)
                    calib.save(out)
                    print(f"[info] 标定已写入 {out}")
    finally:
        source.close()
        tracker.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
