"""测出写报告要用的那几个数，直接输出 markdown 表格行。

三个子命令：

1. 标定精度与耗时（只需要一张照片，不需要摄像头）

       python scripts/bench_vision.py calibrate --image paper.png --repeat 20

2. 静止指尖抖动（需要一段"手放纸上不动 3 秒"的视频）

       python scripts/bench_vision.py jitter --video still.mp4

3. 掉帧率与恢复速度（需要一段"手敲几下 → 移出画面 → 再回来"的视频）

       python scripts/bench_vision.py dropout --video dropout.mp4

输出的行可以直接粘进阶段小结的「实测数据」表。

注意：标定耗时里含 ArUco 检测（调一次 cv2），这部分是扫码开销；
      真正解 H 的部分单独计时给出，报告里两个数都写，别只写好看的那个。
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

try:
    from src.core.vision import (  # type: ignore
        HandTracker,
        KeyLayout,
        VideoFileCapture,
        VisionSmoother,
        calibration_from_marker_corners,
        detect_markers,
    )
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "core"))
    from vision import (  # type: ignore
        HandTracker,
        KeyLayout,
        VideoFileCapture,
        VisionSmoother,
        calibration_from_marker_corners,
        detect_markers,
    )


def cmd_calibrate(args) -> int:
    import cv2

    img = cv2.imread(args.image)
    if img is None:
        print(f"[error] 读不到图片 {args.image}")
        return 2
    pw, ph = (float(v) for v in args.paper.lower().split("x"))
    layout = KeyLayout.grid(args.n_keys, key_w_mm=args.key_w_mm, key_h_mm=args.key_h_mm)

    detect_times, solve_times, errors = [], [], []
    for _ in range(args.repeat):
        t0 = time.perf_counter()
        markers = detect_markers(img, dictionary=args.dictionary)
        t1 = time.perf_counter()
        calib = calibration_from_marker_corners(
            markers,
            paper_size_mm=(pw, ph),
            marker_inset_mm=args.inset,
            marker_size_mm=args.marker_size,
            layout=layout,
        )
        t2 = time.perf_counter()
        detect_times.append((t1 - t0) * 1000.0)
        solve_times.append((t2 - t1) * 1000.0)
        errors.append(calib.reproj_err_px)

    h, w = img.shape[:2]
    print("")
    print(f"图片 {args.image}  {w}×{h}  重复 {args.repeat} 次")
    print(f"检出 marker 数 {len(markers)}，重投影误差（16 点，中位数）"
          f" {statistics.median(errors):.3f} px")
    print("")
    print("| 指标 | 数值 | 条件 |")
    print("|---|---|---|")
    print(f"| 重投影误差 | **{statistics.median(errors):.3f} px** | "
          f"{int(pw)}×{int(ph)} mm 纸，4×4 角点，取中位数 |")
    print(f"| 标定求解耗时（解 H，不含检测） | **{statistics.median(solve_times):.3f} ms** | "
          f"{args.repeat} 次中位数 |")
    print(f"| ArUco 检测耗时 | {statistics.median(detect_times):.1f} ms | "
          f"同图，{w}×{h} |")
    print(f"| 单帧标定总耗时 | {statistics.median(detect_times) + statistics.median(solve_times):.1f} ms | "
          f"检测 + 求解 |")
    return 0


def _iterate(video: str, model: str, mirror: bool):
    source = VideoFileCapture(video, mirror=mirror).start()
    tracker = HandTracker(model_path=model, mirror=mirror)
    smoother = VisionSmoother()
    try:
        while True:
            item = source.read()
            if item is None:
                return
            frame, ts = item
            hands = tracker.detect(frame, ts=ts)
            yield frame.shape, smoother.process(hands, ts)
    finally:
        source.close()
        tracker.close()


def cmd_jitter(args) -> int:
    samples = []
    for shape, hf in _iterate(args.video, args.model, not args.no_mirror):
        if not hf or hf.interpolated:
            continue
        tip = hf.tip(args.finger)
        if tip is None:
            continue
        h, w = shape[:2]
        samples.append((tip[0] * w, tip[1] * h))

    if len(samples) < 10:
        print(f"[error] 有效帧太少（{len(samples)}），先录一段手静止 3 秒的视频")
        return 2

    arr = np.asarray(samples)
    diffs = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    # 抖动 ≈ 相邻帧位移的中位数（真实移动会拉高均值，中位数更接近"静止时的抖"）
    jitter_px = float(np.median(diffs))
    print("")
    print(f"有效帧 {len(samples)}，指尖 = landmark {args.finger}")
    print("")
    print("| 指标 | 数值 | 条件 |")
    print("|---|---|---|")
    print(f"| 静止指尖抖动（平滑后） | **{jitter_px:.2f} px/帧** | "
          f"手静止段，相邻帧位移中位数 |")
    return 0


def cmd_dropout(args) -> int:
    runs, current, seen = [], 0, 0
    total = 0
    for _shape, hf in _iterate(args.video, args.model, not args.no_mirror):
        total += 1
        detected = bool(hf) and not hf.interpolated
        if detected:
            seen += 1
            if current:
                runs.append(current)
                current = 0
        else:
            current += 1
    if current:
        runs.append(current)

    drop_ratio = 1.0 - seen / max(total, 1)
    print("")
    print(f"总帧 {total}，检出手的帧 {seen}，掉帧率 {drop_ratio * 100:.1f}%")
    if runs:
        print(f"掉帧段数 {len(runs)}，最长 {max(runs)} 帧，平均 {statistics.mean(runs):.1f} 帧")
    print("")
    print("| 指标 | 数值 | 条件 |")
    print("|---|---|---|")
    print(f"| 掉帧率 | **{drop_ratio * 100:.1f}%** | {args.video} 全片 |")
    if runs:
        print(f"| 掉帧恢复 | 平均 {statistics.mean(runs):.1f} 帧 / 最长 {max(runs)} 帧 | "
              f"连续未检出的帧数 |")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="A 模块实测数据")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="标定精度与耗时")
    c.add_argument("--image", required=True)
    c.add_argument("--paper", default="420x297")
    c.add_argument("--inset", type=float, default=20.0)
    c.add_argument("--marker-size", type=float, default=40.0)
    c.add_argument("--dictionary", default="DICT_6X6_250")
    c.add_argument("--repeat", type=int, default=20)
    c.add_argument("--n-keys", type=int, default=12)
    c.add_argument("--key-w-mm", type=float, default=35.0)
    c.add_argument("--key-h-mm", type=float, default=120.0)
    c.set_defaults(func=cmd_calibrate)

    j = sub.add_parser("jitter", help="静止指尖抖动")
    j.add_argument("--video", required=True)
    j.add_argument("--model", default="models/hand_landmarker.task")
    j.add_argument("--finger", type=int, default=8, help="landmark 下标，默认 8（食指指尖）")
    j.add_argument("--no-mirror", action="store_true")
    j.set_defaults(func=cmd_jitter)

    d = sub.add_parser("dropout", help="掉帧率与恢复")
    d.add_argument("--video", required=True)
    d.add_argument("--model", default="models/hand_landmarker.task")
    d.add_argument("--no-mirror", action="store_true")
    d.set_defaults(func=cmd_dropout)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
