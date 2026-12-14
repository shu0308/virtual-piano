"""拇指换参照点：MCP(2) vs CMC(1)，看相对法向位移能不能回到与其他手指同一量级。

`depth.py` 对每根手指都用"指尖 − 该指 MCP"沿掌面法向作下压量。上面那份
`thumb_motion_axes.json` 显示：拇指的**绝对**运动和其他指一样，但**相对 MCP** 的
分量只有一半——因为拇指敲击时整根拇指（包括 MCP）一起走。那就换更近端的参照点试。

这里只做测量，不改产品代码：对两种参照各算一遍每帧"指尖相对参照点"的位移量，
比较其分布（p50/p90）以及越过 6mm 阈值的帧比例。
"""

import json
import pathlib
import statistics
from collections import defaultdict

import cv2
import numpy as np

from src.core.vision.hands import HandTracker

VIDEO = pathlib.Path("_output/taps_20261209-000321.mp4")
MODEL = pathlib.Path("models/hand_landmarker.task")
OUT = pathlib.Path("_output/thumb_anchor_compare.json")

THRESH_MM = 6.0
TIPS = {"thumb": 4, "index": 8}
ANCHORS = {
    "thumb": {"mcp": 2, "cmc": 1, "wrist": 0},
    "index": {"mcp": 5},
}
WRIST, IDX_MCP, PINKY_MCP = 0, 5, 17


def palm_normal(world_mm: np.ndarray):
    n = np.cross(world_mm[IDX_MCP] - world_mm[WRIST], world_mm[PINKY_MCP] - world_mm[WRIST])
    norm = float(np.linalg.norm(n))
    return None if norm < 1e-9 else n / norm


def main() -> int:
    cap = cv2.VideoCapture(str(VIDEO))
    tracker = HandTracker(model_path=str(MODEL), num_hands=2, mirror=False)
    series = defaultdict(list)
    frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        for hand in tracker.detect(frame, 30.0 * frames):
            world = np.asarray(hand.world, dtype=np.float64) * 1000.0
            if world.shape != (21, 3) or not np.all(np.isfinite(world)):
                continue
            if not (45.0 <= float(np.linalg.norm(world[IDX_MCP] - world[WRIST])) <= 160.0):
                continue
            n = palm_normal(world)
            if n is None:
                continue
            for finger, tip in TIPS.items():
                for name, anchor in ANCHORS[finger].items():
                    value = float(np.dot(world[tip] - world[anchor], n))
                    series[(finger, name)].append(abs(value))
    cap.release()

    report = {}
    for (finger, name), values in sorted(series.items()):
        if len(values) < 50:
            continue
        values.sort()
        p50 = values[len(values) // 2]
        p90 = values[int(len(values) * 0.9)]
        over = sum(1 for v in values if v >= THRESH_MM) / len(values)
        report[f"{finger}:{name}"] = {
            "p50_mm": round(p50, 2), "p90_mm": round(p90, 2),
            "share_over_6mm": round(over, 4), "n": len(values),
        }
    payload = {"video": VIDEO.name, "frames": frames,
               "note": f"|dot(tip-anchor, palm_normal)| 的分布；阈值 {THRESH_MM}mm",
               "rows": report}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'参照':14s} {'p50':>7s} {'p90':>7s} {'≥6mm帧占比':>11s}")
    for key, row in report.items():
        print(f"{key:14s} {row['p50_mm']:7.2f} {row['p90_mm']:7.2f} {row['share_over_6mm']:11.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
