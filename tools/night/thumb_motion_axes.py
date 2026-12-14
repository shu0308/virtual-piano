"""拇指的下压到底发生在"掌面法向"上，还是"掌面内"？——决定归因。

`depth.py` 的下压量是 `dot(tip - MCP, palm_normal)`。如果拇指敲击时指尖主要沿
**掌面内**移动，那么这个投影天然就小（几何事实），再准的模型也救不回来；
反过来若拇指的运动主要在法向上、只是被测小了，那就是模型/尺度问题。

做法：相邻两帧取同一只手的指尖位移 d（世界坐标毫米），用掌面法向 n 分解：
  normal = |(d·n)|
  inplane = |d - (d·n)n|
对五根手指分别累计，比 normal / inplane。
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
OUT = pathlib.Path("_output/thumb_motion_axes.json")

TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
MCPS = {"thumb": 2, "index": 5, "middle": 9, "ring": 13, "pinky": 17}
WRIST, IDX_MCP, PINKY_MCP = 0, 5, 17


def palm_normal(world_mm: np.ndarray):
    n = np.cross(world_mm[IDX_MCP] - world_mm[WRIST], world_mm[PINKY_MCP] - world_mm[WRIST])
    norm = float(np.linalg.norm(n))
    return None if norm < 1e-9 else n / norm


def main() -> int:
    cap = cv2.VideoCapture(str(VIDEO))
    tracker = HandTracker(model_path=str(MODEL), num_hands=2, mirror=False)
    normal_abs = defaultdict(list)
    inplane_abs = defaultdict(list)
    depth_change = defaultdict(list)
    prev = {}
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
            palm = float(np.linalg.norm(world[IDX_MCP] - world[WRIST]))
            if not (45.0 <= palm <= 160.0):
                continue
            n = palm_normal(world)
            if n is None:
                continue
            key = hand.slot or hand.side
            last = prev.get(key)
            if last is not None:
                last_world, last_n = last
                for finger, tip in TIPS.items():
                    d = world[tip] - last_world[tip]
                    along = float(np.dot(d, n))
                    normal_abs[finger].append(abs(along))
                    inplane_abs[finger].append(float(np.linalg.norm(d - along * n)))
                    # 相对自己 MCP 的"法向净变动"，就是 depth.py 测的量
                    d_now = float(np.dot(world[tip] - world[MCPS[finger]], n))
                    d_prev = float(np.dot(last_world[tip] - last_world[MCPS[finger]], last_n))
                    depth_change[finger].append(abs(d_now - d_prev))
            prev[key] = (world, n)
    cap.release()

    report = {}
    for finger in TIPS:
        if not normal_abs[finger]:
            continue
        nm = statistics.fmean(normal_abs[finger])
        im = statistics.fmean(inplane_abs[finger])
        report[finger] = {
            "normal_mm_per_frame": round(nm, 3),
            "inplane_mm_per_frame": round(im, 3),
            "ratio_normal_over_inplane": round(nm / im, 3) if im else None,
            "depth_change_mm_per_frame": round(statistics.fmean(depth_change[finger]), 3),
            "n": len(normal_abs[finger]),
        }
    payload = {"video": VIDEO.name, "frames": frames,
               "note": "normal=沿掌面法向的运动，inplane=掌面内的运动；ratio 越小说明该指的"
                       "动作主要发生在掌面内、投影到法向天然就小", "per_finger": report}
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'finger':8s} {'法向mm/帧':>10s} {'掌面内mm/帧':>12s} {'法向/掌面内':>11s} {'depth变化':>10s}")
    for finger, row in report.items():
        print(f"{finger:8s} {row['normal_mm_per_frame']:10.3f} {row['inplane_mm_per_frame']:12.3f} "
              f"{row['ratio_normal_over_inplane']:11.3f} {row['depth_change_mm_per_frame']:10.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
