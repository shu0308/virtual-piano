"""用真实画面验证“手部 3D 世界坐标 → 下压深度”这条新链路。

数据来源：群里发来的 App 录屏（1280×672）。录屏里那块摄像头预览是**真实相机画面**，
所以从里面裁出手部区域，喂给真正的 MediaPipe，就能回答：

- `hand_world_landmarks` 在真实相机画面上到底有没有值？
- 由它算出的掌长是否落在合理区间（成年人腕→食指 MCP 约 60~110mm）？
- 连续帧的下压深度是否稳定、是否随手指屈伸变化？

这不是标定精度测试，只是“接口在真机上确实通”的证据。用法::

    python -m tools.night.real_hand_check --video <录屏.mp4> --seconds 6,12,18,24
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.core.vision.depth import PalmDepthEstimator, palm_size_mm
from src.core.vision.hands import HandTracker

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "hand_landmarker.task"
# 录屏里摄像头预览的位置（1280×672 帧）：手部/纸面都在这个框里
PREVIEW_BOX = (400, 420, 860, 672)


def _frames(video: Path, seconds: list[float]):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"打不开视频：{video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    for second in seconds:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(second * fps))
        ok, frame = cap.read()
        if ok:
            out.append((second, frame))
    cap.release()
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--seconds", default="6,12,18,24")
    parser.add_argument("--save-crops", action="store_true")
    args = parser.parse_args()

    seconds = [float(value) for value in args.seconds.split(",")]
    frames = _frames(args.video, seconds)
    left, top, right, bottom = PREVIEW_BOX
    estimator = PalmDepthEstimator(smoothing=0.55)
    rows = []
    with HandTracker(model_path=MODEL, num_hands=2, mirror=False) as tracker:
        for second, frame in frames:
            crop = frame[top:bottom, left:right]
            if args.save_crops:
                out = ROOT / "_output" / f"crop_{second:.0f}s.png"
                out.parent.mkdir(exist_ok=True)
                cv2.imencode(".png", crop)[1].tofile(str(out))
            hands = tracker.detect(crop, ts=second)
            for hand in hands:
                world = hand.world
                palm = float(palm_size_mm(np.asarray(world) * 1000.0)) if world is not None else float("nan")
                depths = estimator.depths(world, hand.handedness, second)
                rows.append({
                    "second": second,
                    "handedness": hand.handedness,
                    "score": round(hand.score, 3),
                    "has_world": world is not None,
                    "palm_mm": round(palm, 1),
                    "depths_mm": {k: round(v, 1) for k, v in depths.items()},
                })
            if not hands:
                rows.append({"second": second, "handedness": None, "has_world": False})
    print(f"{'秒':>5} {'手':>6} {'置信度':>7} {'有世界点':>9} {'掌长mm':>8} {'食指深度mm':>11}")
    for row in rows:
        depth = row.get("depths_mm", {}).get("index", float("nan"))
        print(f"{row['second']:>5} {str(row.get('handedness')):>6} "
              f"{row.get('score', float('nan')):>7} {str(row.get('has_world')):>9} "
              f"{row.get('palm_mm', float('nan')):>8} "
              f"{(f'{depth:.1f}' if depth == depth else '—'):>11}")
    out = ROOT / "_output" / "real_hand_check.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
