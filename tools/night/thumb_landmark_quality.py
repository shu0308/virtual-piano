"""拇指到底是"阈值/几何问题"还是"模型能力问题"——用骨长稳定性来判。

原理：手指各段骨头长度是**常量**（人手不会伸缩）。所以同一根手指的骨长在所有帧上
应该几乎不变；如果某根手指的骨长在帧间剧烈波动，那只能是**模型对该手指的关键点
估计不准**（关键点抖动/错位），而不是阈值或标定的问题。

对每根手指算三段骨的（世界坐标，毫米）：
  CV = std / mean        越小越稳
  以及 2D 归一化坐标下的同指标（模型是在图像上工作的）
再看拇指指尖相对"掌心中心"的距离稳定性：模型若把拇指判到别处，这个距离会乱跳。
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
OUT = pathlib.Path("_output/thumb_landmark_quality.json")

# 每指的骨链（MediaPipe 21 点拓扑）
BONES = {
    "thumb": ((1, 2), (2, 3), (3, 4)),
    "index": ((5, 6), (6, 7), (7, 8)),
    "middle": ((9, 10), (10, 11), (11, 12)),
    "ring": ((13, 14), (14, 15), (15, 16)),
    "pinky": ((17, 18), (18, 19), (19, 20)),
}
PALM = (0, 5, 9, 13, 17)


def main() -> int:
    cap = cv2.VideoCapture(str(VIDEO))
    tracker = HandTracker(model_path=str(MODEL), num_hands=2, mirror=False)
    bones3d = defaultdict(list)
    bones2d = defaultdict(list)
    thumb_offsets = []
    palm_sizes = []
    frames = hands_seen = 0
    per_finger_missing = defaultdict(int)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        ts = frames / 30.0
        for hand in tracker.detect(frame, ts):
            hands_seen += 1
            world = np.asarray(hand.world, dtype=np.float64) * 1000.0
            if world.shape != (21, 3) or not np.all(np.isfinite(world)):
                continue
            lm = np.asarray(hand.landmarks, dtype=np.float64)
            palm = float(np.linalg.norm(world[5] - world[0]))
            if not (45.0 <= palm <= 160.0):
                continue
            palm_sizes.append(palm)
            for finger, segs in BONES.items():
                for a, b in segs:
                    bones3d[f"{finger}{a}-{b}"].append(float(np.linalg.norm(world[a] - world[b])))
                    bones2d[f"{finger}{a}-{b}"].append(float(np.linalg.norm(lm[a, :2] - lm[b, :2])))
            center = world[list(PALM)].mean(axis=0)
            thumb_offsets.append(float(np.linalg.norm(world[4] - center)))
            for finger, segs in BONES.items():
                tips = {4: "thumb", 8: "index", 12: "middle", 16: "ring", 20: "pinky"}
                for tip, name in tips.items():
                    if name == finger and not np.isfinite(world[tip]).all():
                        per_finger_missing[name] += 1
    cap.release()

    def summarize(rows: dict, key: str) -> dict:
        out = {}
        for name, values in sorted(rows.items()):
            if len(values) < 30:
                continue
            mean = statistics.fmean(values)
            sd = statistics.pstdev(values)
            out[name] = {"mean": mean, "std": sd, "cv": sd / mean if mean else None, "n": len(values)}
        return out

    s3 = summarize(bones3d, "3d")
    s2 = summarize(bones2d, "2d")

    def finger_cv(report: dict) -> dict:
        agg = defaultdict(list)
        for bone, info in report.items():
            finger = bone.split(str(bone[5:6]))[0] if False else None
            for name in BONES:
                if bone.startswith(name):
                    agg[name].append(info["cv"])
                    break
        return {name: {"cv_mean": statistics.fmean(v), "cv_max": max(v), "bones": len(v)}
                for name, v in agg.items()}

    payload = {
        "video": VIDEO.name,
        "frames": frames,
        "hands_seen": hands_seen,
        "note": "骨长是常量；CV 越大说明模型对该指的估计越不稳",
        "bones_3d_mm": s3,
        "bones_2d_norm": s2,
        "per_finger_3d": finger_cv(s3),
        "per_finger_2d": finger_cv(s2),
        "thumb_offset_mm": {
            "mean": statistics.fmean(thumb_offsets) if thumb_offsets else None,
            "cv": (statistics.pstdev(thumb_offsets) / statistics.fmean(thumb_offsets))
            if thumb_offsets else None,
            "n": len(thumb_offsets),
        },
        "palm_mm": {"mean": statistics.fmean(palm_sizes) if palm_sizes else None,
                    "cv": (statistics.pstdev(palm_sizes) / statistics.fmean(palm_sizes))
                    if palm_sizes else None},
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"帧 {frames}，检出 {hands_seen} 次手")
    print(f"{'finger':8s} {'3D骨长CV均值':>12s} {'3D最大':>8s} {'2D骨长CV均值':>13s} {'2D最大':>8s}")
    for name in BONES:
        a = payload["per_finger_3d"][name]
        b = payload["per_finger_2d"][name]
        print(f"{name:8s} {a['cv_mean']:12.4f} {a['cv_max']:8.4f} {b['cv_mean']:13.4f} {b['cv_max']:8.4f}")
    t = payload["thumb_offset_mm"]
    print(f"\n拇指尖到掌心距离：mean={t['mean']:.1f}mm  CV={t['cv']:.4f}")
    print(f"掌长：mean={payload['palm_mm']['mean']:.1f}mm  CV={payload['palm_mm']['cv']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
