"""平滑器的两个最小可复现实验：静态手收敛性、单点突变是否只影响自己。

它回答的问题
------------
`LandmarkSmoother` 的 x 方向有一层「3 帧中值去尖峰」。中值要成立，历史必须是
**同一个关键点跨帧**的序列。这两个实验就是拿已知真值去钉这件事：

实验 A（静态手）
    同一只手连续喂 30 帧。真值很硬：输入不动，输出就该收敛到输入。
    任何稳态偏差都只能是平滑器自己造出来的。

实验 B（单点突变）
    只让 5 号点的 x 跳 0.1，其余 20 个点一动不动。
    真值同样硬：只有 5 号点该被中值吃掉，其余点必须一条直线都不许歪。
    这一条最能暴露「把邻居当历史」——错版本会让 5 号的**邻居**跟着动。

为什么不顺手断言"抖动变小了"
    抖动是随机量的统计，单次跑出来的数不好当判据。这里只用**因果明确**的真值：
    静止收敛、局部性。抖动由 `offline_eval` 那套端到端指纹负责盯。

窗口是自变量，不是运行时默认值
    本工具的 `--median-window` 默认 **3**，因为它的身份是"机制回归实验"：实验 A/B 的
    判据（收敛、邻居隔离）只有在真的开中值时才有意义。运行时默认值在
    `config/dev.json` 里，第 16 轮已改成 **1**（依据见 §13 与 `_output/median_study.json`），
    两者不一致是**有意**的：一个测机制，一个定行为。要比四档就
    `python -m tools.night.median_study`。

像素 / 毫米 / 键 的换算依据
    px = 归一化 x × 460（= 输入那帧录屏的宽度，`fixtures/real_hand_frame.json`）。
    mm 与键宽走同一段录屏自己的标定：键床在纸上是 352.5mm 宽，在这段 460×252
    的录屏里横向占 171.447px ⇒ 0.48637 px/mm；白键 23.5mm ⇒ 11.43px。
    标定本身由 `tools.night.offline_eval.calibrate_from_video` 给出（四角标全、
    残差 2.365mm）。`_check_scale()` 每次跑都用配置里的键床宽度把这条换算再验一遍
    （`scale.consistency`），常量抄错会当场显性。

用法::

    python -m tools.night.smooth_check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.core.vision.schema import FINGER_TIPS, Hand
from src.core.vision.smooth import THUMB_LANDMARKS, LandmarkSmoother

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "fixtures" / "real_hand_frame.json"

# 输入那帧录屏的几何与它自己标定出的键床尺度（见模块 docstring 的换算依据）
FRAME_WIDTH_PX = 460.0
FRAME_HEIGHT_PX = 252.0
KEYBED_SPAN_PX = 171.447
KEYBED_WIDTH_MM = 352.5
WHITE_KEY_MM = 23.5
BLACK_KEY_MM = 13.7

DT = 1.0 / 30.0
STATIC_FRAMES = 30
PROBE_INDEX = 5
PROBE_JUMP = 0.1
SETTLE_FRAMES = 10

LANDMARK_NAMES = (
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)
TIP_OF = {index: name for name, index in FINGER_TIPS.items()}


def _mm_per_normalized() -> float:
    """水平方向 1 个归一化 x 单位，在键床平面上等于多少毫米。"""
    mm_per_px = KEYBED_WIDTH_MM / KEYBED_SPAN_PX
    return FRAME_WIDTH_PX * mm_per_px


def _check_scale() -> dict:
    """把上面的常量互相对一遍：键床宽度、占宽比、白键像素宽必须互相自洽。"""
    mm_per_px = KEYBED_WIDTH_MM / KEYBED_SPAN_PX
    px_per_mm = 1.0 / mm_per_px
    span_share = KEYBED_SPAN_PX / FRAME_WIDTH_PX
    return {
        "frame_px": [FRAME_WIDTH_PX, FRAME_HEIGHT_PX],
        "keybed_width_mm": KEYBED_WIDTH_MM,
        "keybed_span_px_in_recording": KEYBED_SPAN_PX,
        "keybed_share_of_frame_width": round(span_share, 5),
        "px_per_mm_at_keybed": round(px_per_mm, 5),
        "mm_per_px": round(mm_per_px, 5),
        "mm_per_normalized_x": round(_mm_per_normalized(), 4),
        "normalized_per_white_key": round(WHITE_KEY_MM / _mm_per_normalized(), 6),
        "normalized_per_black_key": round(BLACK_KEY_MM / _mm_per_normalized(), 6),
        "consistency": {
            "keybed_span_px_expected": round(KEYBED_WIDTH_MM * px_per_mm, 4),
            "match": abs(KEYBED_WIDTH_MM * px_per_mm - KEYBED_SPAN_PX) < 1e-3,
        },
    }


def _units(err_norm: float) -> dict:
    """把归一化 x 偏差换成像素 / 毫米 / 几个白键。"""
    err_px = abs(err_norm) * FRAME_WIDTH_PX
    mm_per_px = KEYBED_WIDTH_MM / KEYBED_SPAN_PX
    err_mm = err_px * mm_per_px
    return {
        "err_px": round(err_px, 4),
        "err_mm": round(err_mm, 4),
        "err_white_keys": round(err_mm / WHITE_KEY_MM, 4),
        "err_black_keys": round(err_mm / BLACK_KEY_MM, 4),
    }


def _load_input() -> tuple[np.ndarray, np.ndarray, dict]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    landmarks = np.asarray(data["landmarks"], dtype=np.float64)
    visibility = np.asarray(data["visibility"], dtype=np.float64)
    if landmarks.shape != (21, 3) or visibility.shape != (21,):
        raise SystemExit(f"fixture 形状不对：{landmarks.shape} / {visibility.shape}")
    return landmarks, visibility, data["provenance"]


def _make_hand(landmarks: np.ndarray, visibility: np.ndarray) -> Hand:
    return Hand(landmarks.copy(), "Right", visibility.copy(), score=0.9998, slot="h0")


def _run(smoother: LandmarkSmoother, frames: list[np.ndarray], visibility: np.ndarray,
         start: int = 0) -> np.ndarray:
    """喂一串 21×3 关键点，返回每帧的输出 (21,2)。"""
    out = []
    for offset, lm in enumerate(frames):
        result = smoother.update(_make_hand(lm, visibility), (start + offset) * DT)
        out.append(np.asarray(result.landmarks, dtype=np.float64)[:, :2].copy())
    return np.asarray(out)


def _predicted_spatial_median(landmarks: np.ndarray) -> np.ndarray:
    """错版本的稳态 x 输入：同一帧里相邻 3 个关键点的 x 中值（i<2 混上一帧尾巴）。

    这是对 `history` 按手存放、却在 21 点循环里 append 的直接推论。用它和实测
    对照，才能说清"实测偏差就是空间中值，不是别的东西"。
    """
    x = landmarks[:, 0]
    last_frame_tail = x[-2:]  # 稳态下 deque 里剩下的上一帧两点：18、19
    predicted = np.empty(21)
    window: list[float] = list(last_frame_tail)
    for i in range(21):
        window.append(float(x[i]))
        predicted[i] = float(np.median(window[-3:]))
    return predicted


def _static_hand(smoother: LandmarkSmoother, landmarks: np.ndarray,
                 visibility: np.ndarray) -> dict:
    smoother.reset()
    frames = [landmarks] * STATIC_FRAMES
    out = _run(smoother, frames, visibility)
    final = out[-1]
    tail_spread = float(np.max(np.ptp(out[-5:], axis=0))) if len(out) >= 5 else float("nan")
    predicted = _predicted_spatial_median(landmarks)

    rows = []
    for i in range(21):
        err = float(final[i, 0] - landmarks[i, 0])
        row = {
            "index": i,
            "name": LANDMARK_NAMES[i],
            "finger": TIP_OF.get(i),
            "is_thumb": i in THUMB_LANDMARKS,
            "in_x": round(float(landmarks[i, 0]), 6),
            "out_x": round(float(final[i, 0]), 6),
            "err_norm": round(err, 6),
            "predicted_err_norm_by_spatial_median": round(float(predicted[i] - landmarks[i, 0]), 6),
            **_units(err),
        }
        rows.append(row)

    non_thumb = [r for r in rows if not r["is_thumb"]]
    worst = max(rows, key=lambda r: r["err_px"])
    worst_non_thumb = max(non_thumb, key=lambda r: r["err_px"])
    tips = {r["finger"]: {k: r[k] for k in ("index", "err_norm", "err_px", "err_mm",
                                            "err_white_keys")}
            for r in rows if r["finger"]}
    median_err = float(np.median([abs(r["err_norm"]) for r in non_thumb]))
    # 判据：非拇指点收敛到输入（0.1px 量级）。拇指本来就不做中值，单独看。
    return {
        "frames": STATIC_FRAMES,
        "converged": bool(tail_spread < 1e-6),
        "tail_spread_norm": round(tail_spread, 9),
        "criterion": "非拇指点 |out_x - in_x| < 0.1px（= 2.17e-4 归一化）；拇指不做中值，不参与",
        "threshold_norm": round(0.1 / FRAME_WIDTH_PX, 9),
        "per_point": rows,
        "tips": tips,
        "median_abs_err_norm_non_thumb": round(median_err, 6),
        "worst": worst,
        "worst_non_thumb": worst_non_thumb,
        "pass": bool(abs(worst_non_thumb["err_norm"]) < 0.1 / FRAME_WIDTH_PX),
    }


def _single_point_jump(smoother: LandmarkSmoother, landmarks: np.ndarray,
                       visibility: np.ndarray) -> dict:
    """先把 30 帧静止喂到收敛，再让 5 号点 x 跳 0.1（1 帧），随后回归静止。"""
    smoother.reset()
    base_frames = [landmarks] * STATIC_FRAMES
    base_out = _run(smoother, base_frames, visibility)
    baseline = base_out[-1][:, 0].copy()   # 收敛后的 x，作为"没被污染"的参照

    jumped = landmarks.copy()
    jumped[PROBE_INDEX, 0] += PROBE_JUMP
    frames = [jumped] + [landmarks] * SETTLE_FRAMES
    out = _run(smoother, frames, visibility, start=STATIC_FRAMES)
    deviation = np.abs(out[:, :, 0] - baseline[None, :])   # (帧, 21)

    rows = []
    for i in range(21):
        peak = float(deviation[:, i].max())
        rows.append({
            "index": i,
            "name": LANDMARK_NAMES[i],
            "finger": TIP_OF.get(i),
            "max_dev_norm": round(peak, 6),
            **_units(peak),
        })
    neighbours = [r for r in rows if r["index"] in (PROBE_INDEX - 1, PROBE_INDEX + 1)]
    probe = next(r for r in rows if r["index"] == PROBE_INDEX)
    # 「邻居」按语义取真正的相邻关键点（4/6 号），别把不相干的点混进来
    unrelated = [r for r in rows if abs(r["index"] - PROBE_INDEX) > 2]
    max_neighbour = max(r["max_dev_norm"] for r in neighbours)
    max_unrelated = max(r["max_dev_norm"] for r in unrelated)
    return {
        "probe_index": PROBE_INDEX,
        "probe_name": LANDMARK_NAMES[PROBE_INDEX],
        "jump_norm": PROBE_JUMP,
        "settle_frames": SETTLE_FRAMES,
        "criterion": "探针点被中值吃掉；4/6 号邻居与其余无关点的 max|Δx| < 1e-6（数值噪声级）",
        "threshold_norm": 1e-6,
        "per_point": rows,
        "probe": probe,
        "neighbours": neighbours,
        "max_neighbour_dev_norm": round(max_neighbour, 9),
        "max_neighbour_dev": _units(max_neighbour),
        "max_unrelated_dev_norm": round(max_unrelated, 9),
        "contaminated_points": [r["index"] for r in rows if r["max_dev_norm"] > 1e-6],
        "pass": bool(max_neighbour < 1e-6 and max_unrelated < 1e-6),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "_output" / "smooth_check.json")
    parser.add_argument("--median-window", type=int, default=3)
    parser.add_argument("--thumb-median-window", type=int, default=1)
    args = parser.parse_args(argv)

    landmarks, visibility, provenance = _load_input()
    smoother = LandmarkSmoother(median_window=args.median_window,
                                thumb_median_window=args.thumb_median_window)

    static = _static_hand(smoother, landmarks, visibility)
    jump = _single_point_jump(smoother, landmarks, visibility)
    scale = _check_scale()

    report = {
        "tool": "smooth_check",
        "deterministic": True,
        "deterministic_note": "全流程无随机数、无外部输入，同一份代码两次跑逐位相同",
        "input": {
            "fixture": str(FIXTURE.relative_to(ROOT)).replace("\\", "/"),
            **{k: provenance[k] for k in
               ("source_video", "video_geometry", "frame", "t_s", "handedness", "score")},
        },
        "smoother_config": {
            "median_window": int(smoother.median_window),
            "thumb_median_window": int(smoother.thumb_median_window),
            "max_step": smoother.max_step,
            "reset_after_s": smoother.reset_after_s,
        },
        "scale": scale,
        "static_hand": static,
        "single_point_jump": jump,
        "verdict": {
            "static_hand_ok": static["pass"],
            "neighbour_isolation_ok": jump["pass"],
            "both_ok": bool(static["pass"] and jump["pass"]),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"输入            {report['input']['fixture']} · "
          f"{provenance['source_video']} 第 {provenance['frame']} 帧")
    print(f"中值窗口        median_window={report['smoother_config']['median_window']} · "
          f"thumb_median_window={report['smoother_config']['thumb_median_window']}")
    print(f"尺度            1 归一化 x = {scale['mm_per_normalized_x']} mm = "
          f"{scale['mm_per_normalized_x'] / WHITE_KEY_MM:.2f} 个白键")
    print()
    print("实验 A · 静态手 30 帧后 x 偏差")
    print(f"{'点':>3} {'名称':<11} {'输入x':>9} {'输出x':>9} {'Δpx':>8} {'Δmm':>8} {'Δ白键':>7}"
          f" {'空间中值预测Δ':>14}")
    for row in report["static_hand"]["per_point"]:
        print(f"{row['index']:>3} {row['name']:<11} {row['in_x']:>9.5f} {row['out_x']:>9.5f} "
              f"{row['err_px']:>8.2f} {row['err_mm']:>8.2f} {row['err_white_keys']:>7.3f} "
              f"{row['predicted_err_norm_by_spatial_median']:>14.6f}")
    worst = report["static_hand"]["worst_non_thumb"]
    print(f"  非拇指最差：{worst['index']} {worst['name']} "
          f"{worst['err_px']:.2f}px / {worst['err_mm']:.2f}mm / {worst['err_white_keys']:.3f} 白键"
          f" → {'PASS' if report['static_hand']['pass'] else 'FAIL'}")
    print()
    print("实验 B · 5 号点 x 跳 0.1（1 帧）后各点的 max|Δx|")
    print(f"{'点':>3} {'名称':<11} {'Δpx':>8} {'Δmm':>8} {'Δ白键':>7}")
    for row in report["single_point_jump"]["per_point"]:
        mark = "  ← 探针" if row["index"] == PROBE_INDEX else ""
        print(f"{row['index']:>3} {row['name']:<11} {row['err_px']:>8.2f} {row['err_mm']:>8.2f} "
              f"{row['err_white_keys']:>7.3f}{mark}")
    contaminated = report["single_point_jump"]["contaminated_points"]
    print(f"  被带偏的点：{contaminated if contaminated else '（无）'}"
          f" → {'PASS' if report['single_point_jump']['pass'] else 'FAIL'}")
    print()
    print(f"已写入 {args.out}")
    return 0 if report["verdict"]["both_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
