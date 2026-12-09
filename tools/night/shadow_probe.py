"""阴影证据在这段录屏上的**阳性率**：回答"否决 0 条"到底是好事还是启发式根本没响过。

为什么要单独量这一个数
----------------------
`offline_eval --shadow-veto` 只说"否决了 n 条"。n=0 有两种完全不同的解释：

1. 这段录屏里手部**没有**"悬空误响"（3D 深度门自己就把悬停挡住了）——那是否决层的
   收益在这份素材上无从验证，但也没有代价；
2. 队友那套判据在 **460×252** 这种低分辨率画面上根本不可能成立（要亮缝 ≥155 的亮度、
   沿射线 2~12px 找暗带、步长 ≤2.2px）——那 n=0 说明的是"这层在真机分辨率以下失效"，
   与前者不能混为一谈。

本脚本把**每一个指尖样本**（不只是真的敲出事件的那些）都喂给
`shadow_veto.shadow_separates`，统计它说"悬空"的比例，并顺手记下指尖周围的纸面亮度
——判据要求亮缝中位数 ≥155，纸本身不够亮时整层就永远不会触发。

口径
----
- 样本 = (帧, 手, 活动手指)；只用**白键上**、指尖与指节坐标齐全的样本（其余条件
  否决层本来就会提前放行）；
- 亮度：指尖周围 21×21 像素窗口的中位数与 p95。中位数回答"纸够不够亮"，
  p95 回答"有没有可能凑出 ≥155 的亮缝"。两者都是 BGR 三通道均值；
- 与 `offline_eval` 用同一套标定（`calibrate_from_video`）与同一个平滑器
  （`live_check._smoother_from_config`），所以两边的手指位置是同一份坐标。

用法::

    python -m tools.night.shadow_probe                 # 自动选 _output 里最大的录屏
    python -m tools.night.shadow_probe --max-frames 240
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.keyboard import KeyboardLayout  # noqa: E402
from src.core.vision.capture import VideoFileCapture  # noqa: E402
from src.core.vision.hands import HandTracker  # noqa: E402
from src.core.vision.fingertip_shadow import has_separated_shadow  # noqa: E402
from src.core.vision.shadow_veto import (  # noqa: E402
    JOINTS, TIPS, _to_normalized, is_white_key_id, key_ids_at, shadow_separates,
)
from tools.night.live_check import _smoother_from_config, percentile  # noqa: E402
from tools.night.offline_eval import MODEL, calibrate_from_video, probe_video  # noqa: E402

# 与 config/dev.json 的 detector.active_fingers 同一个集合：否决层只可能在这几根手指上
# 有机会说话（其他手指不参与敲击判定，事件根本不会产生）。
DEFAULT_FINGERS = ("thumb", "index", "middle")
# 指尖周围统计亮度的窗口边长（像素）。
PATCH = 21


def _inject(image, tip_px, joint_px):
    """在指尖前方**画**出一条"亮缝 + 独立暗带"，返回新图（不改原帧）。

    为什么需要它：这段录屏的纸不够亮（见 `read`），判据永远不响，"阳性 0"分不清是
    "素材里没有悬空"还是"我们这层适配根本不会触发"。往真实帧上沿真实手部方向注入一条
    判据认可的花纹，如果链路是通的，它就应该 100% 被否决——这是**链路自检**，
    不是收益证据（花纹是人造的）。

    花纹按队友函数自己的几何摆：沿 `指尖 − 指节` 方向，步长用与它内部同一个公式
    （`clip(指长/8, 1, 2.2)`）。采样点落在距离 `(2+k)·step` 上，`start=2` 那一档要
    "前两个采样亮且平整、接下来三个暗"，所以亮缝盖 `[1.2, 3.8]·step`、暗带盖
    `[3.9, 7.2]·step`。

    用 `fillConvexPoly` 而不是 `cv2.line`：粗线的端帽会向外多画约半个线宽，
    正好把亮缝的第 2 个采样点涂成暗带（第一次实现就栽在这里，自检 0/780）。
    """
    finger = np.asarray(tip_px, dtype=float) - np.asarray(joint_px, dtype=float)
    length = float(np.linalg.norm(finger))
    if not np.isfinite(length) or length < 1e-6:
        return None
    direction = finger / length
    perpendicular = np.array([-direction[1], direction[0]])
    step = min(2.2, max(1.0, length / 8.0))
    tip = np.asarray(tip_px, dtype=float)
    out = image.copy()

    def paint(near: float, far: float, value: int, half_width: float = 3.0) -> None:
        head = tip + direction * (near * step)
        tail = tip + direction * (far * step)
        quad = np.rint(np.array([head + perpendicular * half_width,
                                 tail + perpendicular * half_width,
                                 tail - perpendicular * half_width,
                                 head - perpendicular * half_width])).astype(np.int32)
        cv2.fillConvexPoly(out, quad, (value, value, value))

    paint(1.2, 3.8, 250)   # 亮缝：中位数要 ≥155 且整段平整
    paint(3.9, 7.2, 160)   # 独立暗带：要落在 [0.40×纸, 纸−28]
    return out


def _patch_stats(image, tip_px) -> tuple[float, float]:
    """指尖周围 `PATCH`×`PATCH` 窗口的亮度中位数与 p95（BGR 均值）。"""
    height, width = image.shape[:2]
    half = PATCH // 2
    x = int(round(float(tip_px[0])))
    y = int(round(float(tip_px[1])))
    x0, x1 = max(0, x - half), min(width, x + half + 1)
    y0, y1 = max(0, y - half), min(height, y + half + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0
    colors = image[y0:y1, x0:x1].astype(float).reshape(-1, 3)
    light = sorted(colors.mean(axis=1).tolist())
    return float(percentile(light, 50)), float(percentile(light, 95))


def _geometry(calibration, layout, meta) -> dict | None:
    """一个像素等于多少毫米、以及"沿射线搜 2~12px"在纸面上能走多远。

    为什么量这个：队友函数的搜索半径是**像素**（2~12px），而真人的指尖有 15~20mm 宽。
    如果 1px 便宜到 0.8mm，12px 只有不到 1cm——采样点还在指尖自己身上，够不到"指尖
    前方的纸面"，判据在几何上就不可能成立。这条数字比"阳性 0 次"更能说明原因。
    """
    if calibration is None:
        return None
    key = layout.white_keys[len(layout.white_keys) // 2]
    center = ((key.left + key.right) / 2.0, (layout.top + layout.bottom) / 2.0)
    try:
        import numpy as np  # noqa: PLC0415 - 只有真算几何时才需要

        inverse = np.linalg.inv(np.asarray(calibration.homography, dtype=float))
        # 纸面中心 1mm 在图像上走多少像素（横/纵取平均，避开前缩短缩的极端方向）
        origin = (inverse @ np.array([center[0], center[1], 1.0]))
        origin = origin[:2] / origin[2]
        step_x = (inverse @ np.array([center[0] + 1.0, center[1], 1.0]))
        step_x = step_x[:2] / step_x[2]
        px_per_mm = float(np.linalg.norm(step_x - origin))
    except Exception:  # noqa: BLE001 - 几何算不出来就不写这一段
        return None
    if px_per_mm <= 1e-9:
        return None
    mm_per_px = 1.0 / px_per_mm
    return {
        "mm_per_px": round(mm_per_px, 3),
        "px_per_mm": round(px_per_mm, 3),
        "white_key_px": round((key.right - key.left) * px_per_mm, 1),
        "search_reach_mm": [round(2 * mm_per_px, 2), round(12 * mm_per_px, 2)],
        "note": "射线上采样距离 2~12px 折算成纸面毫米；指尖宽约 15~20mm，"
                "够不到指尖前方就看不到纸缝",
    }


def probe(video: Path, config: dict, model: Path, *, max_frames: int = 0,
          fingers=DEFAULT_FINGERS, inject: bool = False) -> dict:
    """跑一遍录屏，统计"阴影证据说悬空"的样本比例。

    `inject=True` 时另对着**注入了亮缝+暗带**的副本再算一次，用来做链路自检：
    链路是通的话，注入样本应该几乎 100% 判成"悬空"。
    """
    started_at = time.perf_counter()
    config = dict(config)
    config["debug_taps"] = False
    camera_cfg = dict(config.get("camera") or {})
    paper = config["keyboard_paper"]
    layout = KeyboardLayout(paper)
    meta = probe_video(video)
    calibration, calib_info = calibrate_from_video(video, config)
    stats = {"samples": 0, "white_on_key": 0, "positive": 0,
             "black_key": 0, "off_keybed": 0, "out_of_frame": 0}
    injected = {"samples": 0, "positive": 0, "any": 0}
    paper_median: list = []
    paper_p95: list = []
    positives: list = []
    frames = 0
    source = VideoFileCapture(str(video), mirror=False).start()
    tracker = HandTracker(
        model_path=str(model),
        mirror=False,
        swap_handedness=bool(camera_cfg.get("swap_handedness", False)),
        num_hands=int(camera_cfg.get("num_hands", 2)),
        min_hand_detection_confidence=float(camera_cfg.get("min_hand_detection_confidence", 0.4)),
        min_hand_presence_confidence=float(camera_cfg.get("min_hand_presence_confidence", 0.4)),
        min_tracking_confidence=float(camera_cfg.get("min_tracking_confidence", 0.55)),
    )
    try:
        with tracker:
            smoother = _smoother_from_config(dict(config.get("vision") or {}))
            while True:
                if max_frames and frames >= int(max_frames):
                    break
                item = source.read()
                if item is None:
                    break
                frame, ts = item
                height, width = frame.shape[:2]
                hand_frame = smoother.process(tracker.detect(frame, ts), ts)
                if calibration is not None:
                    for hand in hand_frame.hands:
                        marks = hand.landmarks
                        for finger in fingers:
                            stats["samples"] += 1
                            tip_px = marks[TIPS[finger], :2] * (width, height)
                            joint_px = marks[JOINTS[finger], :2] * (width, height)
                            if ((tip_px < 0).any() or (tip_px >= (width, height)).any()
                                    or (joint_px < 0).any()
                                    or (joint_px >= (width, height)).any()):
                                stats["out_of_frame"] += 1
                                continue
                            key = key_ids_at([tip_px], layout, calibration)[0]
                            if key is None:
                                stats["off_keybed"] += 1
                                continue
                            if not is_white_key_id(layout, key):
                                stats["black_key"] += 1
                                continue
                            stats["white_on_key"] += 1
                            median, p95 = _patch_stats(frame, tip_px)
                            paper_median.append(median)
                            paper_p95.append(p95)
                            if shadow_separates(frame, tip_px, joint_px, layout=layout,
                                                calibration=calibration, key_id=key,
                                                mirrored=False):
                                stats["positive"] += 1
                                positives.append({
                                    "t": round(float(ts), 3), "finger": finger,
                                    "key_id": int(key), "patch_median": round(median, 1),
                                })
                            if inject:
                                painted = _inject(frame, tip_px, joint_px)
                                if painted is not None:
                                    injected["samples"] += 1
                                    # 两次判决只差一个"同键"约束：
                                    # ① 宽松谓词（恒真）= 花纹几何是否被接受 + 坐标换算是否通；
                                    # ② 真谓词（同一把白键）= 再加上"整段采样都在一把键上"的代价。
                                    # 两者的差额就是这道约束在这段分辨率上吃掉的比例。
                                    normalized_pair = _to_normalized(
                                        np.vstack([tip_px, joint_px]), width, height)
                                    if has_separated_shadow(painted, normalized_pair[0],
                                                            normalized_pair[1], lambda _px: True):
                                        injected["any"] += 1
                                    if shadow_separates(painted, tip_px, joint_px,
                                                        layout=layout,
                                                        calibration=calibration,
                                                        key_id=key, mirrored=False):
                                        injected["positive"] += 1
                frames += 1
                if frames % 300 == 0:
                    print(f"  …{frames} 帧（阳性 {stats['positive']}）", flush=True)
    finally:
        source.close()

    samples = stats["white_on_key"]
    report = {
        "tool": "shadow_probe",
        "video": {"name": video.name, "width": meta["width"], "height": meta["height"],
                  "fps": meta["fps"], "declared_frames": meta["declared_frames"]},
        "frames": frames,
        "seconds_processed": round(frames / meta["fps"], 3) if meta["fps"] else 0.0,
        "calibration": calib_info,
        "fingers": list(fingers),
        "counts": stats,
        "positive_rate": round(stats["positive"] / samples, 4) if samples else 0.0,
        "injection": {
            "samples": injected["samples"],
            "geometry_ok": injected["any"],
            "same_key_ok": injected["positive"],
            "rate": (round(injected["positive"] / injected["samples"], 4)
                     if injected["samples"] else 0.0),
            "geometry_rate": (round(injected["any"] / injected["samples"], 4)
                              if injected["samples"] else 0.0),
            "note": "在真实帧上沿真实手部方向注入亮缝+暗带后的触发率：geometry_ok 用宽松谓词"
                    "（只看花纹几何与坐标换算），same_key_ok 用真谓词（还要求整段采样落在"
                    "同一把白键上）。链路自检，不是收益证据",
        } if inject else None,
        "geometry": _geometry(calibration, layout, meta),
        "paper_light": {
            "median": {"p5": round(float(percentile(sorted(paper_median), 5)), 1),
                       "p50": round(float(percentile(sorted(paper_median), 50)), 1),
                       "p95": round(float(percentile(sorted(paper_median), 95)), 1)}
            if paper_median else None,
            "p95": {"p5": round(float(percentile(sorted(paper_p95), 5)), 1),
                    "p50": round(float(percentile(sorted(paper_p95), 50)), 1),
                    "p95": round(float(percentile(sorted(paper_p95), 95)), 1)}
            if paper_p95 else None,
            "note": "指尖周围 21×21 窗口 BGR 均值的分位数；判据要求亮缝中位数 ≥155",
        },
        "positives": positives[:40],
        "wall_seconds": round(time.perf_counter() - started_at, 2),
        "read": _read(samples, stats["positive"], paper_median),
    }
    return report


def _read(samples: int, positive: int, paper_median: list) -> str:
    if not samples:
        return "没有落在白键上的指尖样本，无法判断"
    bright = float(percentile(sorted(paper_median), 50)) if paper_median else 0.0
    if positive:
        return (f"阴影证据在 {samples} 个白键指尖样本里说过 {positive} 次“悬空”；"
                f"纸面亮度中位 {bright:.0f}（判据要 ≥155）")
    if bright < 155:
        return (f"阴影证据一次都没响：纸面亮度中位只有 {bright:.0f} < 155，"
                f"这套判据在这段素材上根本不可能成立（不是“没有悬空误响”）")
    return (f"阴影证据一次都没响，但纸面亮度够（中位 {bright:.0f} ≥155）："
            f"这段录屏里没有可被它抓住的“悬空”样本")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="阴影证据的阳性率探针（不出声、不接摄像头）")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "dev.json")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "_output")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--fingers", type=str, default=",".join(DEFAULT_FINGERS))
    parser.add_argument("--inject", action="store_true",
                        help="另在真实帧上注入亮缝+暗带，做链路自检（人造花纹，不是收益证据）")
    args = parser.parse_args(argv)

    from tools.night.run_all import _video_for_replay  # noqa: PLC0415 - 与 run_all 同一选法

    video = Path(args.video) if args.video is not None else _video_for_replay()
    if video is None or not Path(video).is_file():
        print("没有可用的录屏（_output/taps_*.mp4），本次无法评测。", flush=True)
        return 2
    model = Path(args.model)
    if not model.is_absolute():
        model = ROOT / model
    if not model.exists():
        print(f"找不到手部模型：{model}", flush=True)
        return 2
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    fingers = tuple(name.strip() for name in str(args.fingers).split(",") if name.strip())
    print(f"开始探针 {Path(video).name}（手指 {'/'.join(fingers)}；不出声、不接摄像头）…",
          flush=True)
    report = probe(Path(video), config, model, max_frames=max(0, int(args.max_frames)),
                   fingers=fingers, inject=bool(args.inject))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "shadow_probe.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    counts = report["counts"]
    print(f"帧 {report['frames']} / {report['seconds_processed']}s；"
          f"白键指尖样本 {counts['white_on_key']}（总样本 {counts['samples']}）；"
          f"阴影证据阳性 {counts['positive']}（{report['positive_rate'] * 100:.2f}%）", flush=True)
    light = report["paper_light"]["median"]
    if light:
        print(f"纸面亮度（21×21 窗口中位数）p5/p50/p95 = "
              f"{light['p5']} / {light['p50']} / {light['p95']}", flush=True)
    print(f"结论：{report['read']}", flush=True)
    injection = report.get("injection")
    if injection:
        print(f"链路自检（注入亮缝+暗带）：花纹几何通过 "
              f"{injection['geometry_ok']}/{injection['samples']}"
              f"（{injection['geometry_rate'] * 100:.1f}%）；再加上“同一把白键”约束后 "
              f"{injection['same_key_ok']}/{injection['samples']}"
              f"（{injection['rate'] * 100:.1f}%）——人造花纹，不是收益证据", flush=True)
    print(f"只写了这一份 JSON：{out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


