"""两角/三角/四角标定的定位误差：可复算的数值实验。

要回答的问题
------------
群里提议"只让两个角入镜就够了，只要识别前半段琴键"，理由是"四个角才是方方正正的
平面"。这里用数字把两种说法拆开：

1. **几何上够不够？** 2 个角标 = 8 个角点 = 16 个方程，而单应性只有 8 个自由度。
   所以"两角信息不足"是错的——无噪声角点时，两角、三角、四角解出的 H 在琴键区的
   误差都是 1e-13 mm 量级（本脚本第 1 张表）。**"必须四个角"在几何上不成立。**
2. **噪声下够不够？** 一对角标只围出 393×27mm 的长条，纵向基线极窄，H 的透视项
   几乎由噪声决定。所以真正的判据是"角点噪声被放大了多少倍"（第 2、3 张表）。

为什么必须用"琴键中心真实误差"而不是 DLT 自报的重投影误差
---------------------------------------------------------
8 个点拟合 8 个自由度时系统存在**精确解**，自报残差恒为 0，这个数没有信息量
（第 1 张表里所有子集都是 1e-13）。唯一可信的口径是：把琴键四角的毫米真值经
**真值相机**投成像素，再用**估计出的 H** 投回毫米，与真值比。

两个容易踩的坑，脚本里都绕开了：
- `calibration_from_marker_corners` 自报的 `reproj_err_px` 名字叫 px，其实是
  `reprojection_error` 在**毫米域**算的残差，单位是 mm（本脚本单独算像素域残差做对照）。
- 真值相机用 `tools/night/tilt_model.py` 的 `Camera.from_pitch`，与 App 里
  `paper_calibration` 同一条链路；机位以纸面中心为目标点，保证 16 个角点都进画面。

用法::

    $env:PYTHONPATH="<项目根>"
    python -m tools.night.partial_calib_study        # 打印表格 + 写 _output/partial_calib.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # 允许直接 python tools/night/partial_calib_study.py
    sys.path.insert(0, str(ROOT))

from src.app.keyboard import KeyboardLayout  # noqa: E402  (只读：从它取键位矩形)
from src.core.vision.aruco import (  # noqa: E402
    apply_homography,
    calibration_from_marker_corners,
)
from src.core.vision.partial import calibrate_partial, key_rects_mm  # noqa: E402
from tools.night.tilt_model import Camera  # noqa: E402

PITCHES = (90, 75, 60, 45, 35, 25)
NOISE_LEVELS = (0.0, 0.25, 0.5, 1.0, 2.0)
HEADLINE_NOISE = 1.0        # 主表的角点噪声：单帧亚像素检测的偏悲观值
TRIALS = 40                 # 每个 (俯角, 噪声) 的蒙特卡洛次数
VALIDATION_TRIALS = 5       # 估计器对照用的帧数（partial.py 的估计很稳，5 帧够）
USABLE_MM = 3.0             # 判据一：键中心误差均值
USABLE_P95_MM = 5.0         # 判据二：p95（均值能过线但尾巴很长时仍然不能用）
SEED = 20261208

# (名字, 角标 id 子集, 归类)
SUBSETS = (
    ("0+1 同侧(上)", (0, 1), "同侧"),
    ("2+3 同侧(下)", (2, 3), "同侧"),
    ("0+2 对角", (0, 2), "对角"),
    ("1+3 对角", (1, 3), "对角"),
    ("1+2+3 三角", (1, 2, 3), "三角"),
    ("0+1+2 三角", (0, 1, 2), "三角"),
    ("0+1+2+3 四角", (0, 1, 2, 3), "四角"),
)
NAME_OF = {ids: name for name, ids, _ in SUBSETS}


def _round(value: float, digits: int = 6) -> float:
    """常规四舍五入；1e-13 这种量级保持原值，否则"无噪声=0"的陷阱演示会被抹平。"""
    return value if abs(value) < 10.0 ** -digits else round(value, digits)


def _display_width(text: str) -> int:
    """中文占两列，len() 会少算，表格会错行。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


# --------------------------------------------------------------------------
# 场景搭建
# --------------------------------------------------------------------------


def load_config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def camera_for(pitch: float, paper: dict) -> Camera:
    """按俯角摆机位，目标点取纸面中心（否则纸会偏出 1280×720 画面）。"""
    w, h = (float(v) for v in paper["page_mm"])
    return Camera.from_pitch(float(pitch), target=(w / 2.0, h / 2.0, 0.0))


def true_corners_mm(paper: dict) -> dict[int, np.ndarray]:
    half = float(paper["marker_size_mm"]) / 2.0
    offsets = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    return {int(k): np.asarray(v, float)[None, :] + offsets
            for k, v in paper["marker_centers_mm"].items()}


def true_corners_px(camera: Camera, corners_mm: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    return {i: camera.project(np.column_stack([c, np.zeros(4)]))
            for i, c in corners_mm.items()}


def fit_subset(px: dict[int, np.ndarray], ids, paper: dict):
    """用指定角标子集做标定：走 App 里同一条链路，子集信息经 marker_ids 传进去。

    这里刻意调 `calibration_from_marker_corners` 而不是自己拼 dlt：
    子集选择（marker_ids）和纸面角点位置（marker_centers_mm）都由它解释，
    研究脚本才和真实链路完全一致，也顺便拿到那个"自报重投影误差"做对照。
    """
    return calibration_from_marker_corners(
        px,
        paper_size_mm=tuple(paper["page_mm"]),
        marker_size_mm=float(paper["marker_size_mm"]),
        marker_ids=tuple(ids),
        marker_centers_mm={int(k): list(map(float, v))
                           for k, v in paper["marker_centers_mm"].items()},
    )


def tap_samples(layout: KeyboardLayout) -> tuple[np.ndarray, np.ndarray]:
    """每个键内部 5×5 的落点（离键缝 ≥2mm），真值身份用 key_at 自己给出。

    必须用 key_at 的返回值当身份：黑键压在白键头上一小段，若用"采样自哪个键"
    当身份，空标定也会凭空出现 14% 的"错键"。
    """
    points = []
    for key in (*layout.white_keys, *layout.black_keys):
        for y in np.linspace(layout.top + 4, key.bottom - 4, 5):
            for x in np.linspace(key.left + 2, key.right - 2, 5):
                points.append((float(x), float(y)))
    pts = np.array(points)
    return pts, np.array([layout.key_at(tuple(p)) for p in pts])


# --------------------------------------------------------------------------
# 指标
# --------------------------------------------------------------------------


def measure_errors(
    H: np.ndarray,
    H_true: np.ndarray,
    camera: Camera,
    key_polys: np.ndarray,
    samples: np.ndarray,
    sample_ids: np.ndarray,
    layout: KeyboardLayout,
) -> dict:
    """键床真实误差（毫米）+ 回投像素误差 + 错键率 + 近/远半区分解。"""
    # 毫米真值 → 真值相机像素 → 估计 H → 毫米，与真值比
    key_px = apply_homography(np.linalg.inv(H_true), key_polys)
    back_mm = apply_homography(H, key_px)
    residual = np.linalg.norm(back_mm - key_polys, axis=1)
    per_key = residual.reshape(-1, 4).mean(axis=1)
    # 键床上下两排角点分开算：角标 0/1 在 y=27mm 的上排，它们到上排键沿只有 46mm，
    # 到下排 196mm。误差随"离角标所在行的距离"放大，这两列就是它的量化。
    corner_y = key_polys[:, 1]
    mid_y = 0.5 * (float(np.min(corner_y)) + float(np.max(corner_y)))

    # 回投像素误差：真值像素 vs 估计 H 反投像素
    estimated_px = apply_homography(np.linalg.inv(H), key_polys)
    true_px = camera.project(np.column_stack([key_polys, np.zeros(len(key_polys))]))
    backproj_px = float(np.linalg.norm(estimated_px - true_px, axis=1).mean())

    # 错键率：落点经映射后是否落进别的键
    est_samples = apply_homography(H, apply_homography(np.linalg.inv(H_true), samples))
    wrong = sum(layout.key_at(tuple(p)) != int(t) for p, t in zip(est_samples, sample_ids))

    return {
        "mm_mean": float(residual.mean()),
        "mm_p95": float(np.percentile(residual, 95)),
        "mm_max": float(residual.max()),
        "key_center_mean_mm": float(per_key.mean()),
        "top_edge_mm": float(residual[corner_y <= mid_y].mean()),
        "bottom_edge_mm": float(residual[corner_y > mid_y].mean()),
        "backproj_px": backproj_px,
        "wrong_key_rate": float(wrong / len(samples)),
    }


# --------------------------------------------------------------------------
# 主实验
# --------------------------------------------------------------------------


def run() -> dict:
    config = load_config()
    paper = config["keyboard_paper"]
    layout = KeyboardLayout(paper)
    corners_mm = true_corners_mm(paper)
    rects = key_rects_mm(paper, layout)
    key_polys = np.vstack([poly for _, poly in rects])
    samples, sample_ids = tap_samples(layout)
    image_w, image_h = int(config["camera"]["width"]), int(config["camera"]["height"])

    frames, rows, validation = {}, [], []
    for pitch in PITCHES:
        camera = camera_for(pitch, paper)
        px_true = true_corners_px(camera, corners_mm)
        flat = np.vstack(list(px_true.values()))
        H_true = fit_subset(px_true, (0, 1, 2, 3), paper).homography
        frames[str(pitch)] = {
            "eye_mm": [round(float(v), 1) for v in camera.eye],
            "pitch_deg_actual": round(float(camera.pitch_deg()), 2),
            "corner_u_range": [round(float(flat[:, 0].min()), 1), round(float(flat[:, 0].max()), 1)],
            "corner_v_range": [round(float(flat[:, 1].min()), 1), round(float(flat[:, 1].max()), 1)],
            "all_corners_in_frame": bool(
                flat[:, 0].min() >= 0 and flat[:, 0].max() < image_w
                and flat[:, 1].min() >= 0 and flat[:, 1].max() < image_h),
        }

        for sigma in NOISE_LEVELS:
            rng = np.random.default_rng([int(pitch), int(round(sigma * 1000)), SEED])
            acc = {ids: [] for _, ids, _ in SUBSETS}
            for trial in range(TRIALS):
                noisy = {i: p + rng.normal(0.0, sigma, (4, 2)) for i, p in px_true.items()}
                for _, ids, kind in SUBSETS:
                    calibration = fit_subset(noisy, ids, paper)
                    metrics = measure_errors(calibration.homography, H_true, camera,
                                             key_polys, samples, sample_ids, layout)
                    # 自报值：注意它名字叫 px，实际是毫米域残差（见模块说明）
                    metrics["reproj_self_mm"] = float(calibration.reproj_err_px)
                    acc[ids].append(metrics)
                if sigma == HEADLINE_NOISE and trial < VALIDATION_TRIALS:
                    for _, ids, kind in SUBSETS:
                        # 只把这一子集递进去：calibrate_partial 的语义就是"画面里看见谁就用谁"
                        partial = calibrate_partial(
                            {i: noisy[i] for i in ids}, paper, layout,
                            corner_noise_px=max(sigma, 0.05), seed=SEED)
                        validation.append({
                            "pitch_deg": pitch, "subset": NAME_OF[ids], "kind": kind,
                            "est_mm": round(float(partial.keybed_error_mm), 3),
                            "est_p95_mm": partial.detail["keybed_error_p95_mm"],
                            "quality": partial.quality,
                            "loo_mm": (None if partial.loo_error_mm != partial.loo_error_mm
                                       else round(float(partial.loo_error_mm), 3)),
                            "true_mm": round(float(measure_errors(
                                fit_subset(noisy, ids, paper).homography, H_true,
                                camera, key_polys, samples, sample_ids,
                                layout)["mm_mean"]), 3),
                        })
            for _, ids, kind in SUBSETS:
                agg = acc[ids]
                row = {
                    "pitch_deg": pitch,
                    "subset": NAME_OF[ids],
                    "kind": kind,
                    "marker_ids": list(ids),
                    "n_points": 4 * len(ids),
                    "noise_px": sigma,
                }
                for key in ("reproj_self_mm", "mm_mean", "mm_p95", "mm_max",
                            "key_center_mean_mm", "top_edge_mm", "bottom_edge_mm",
                            "backproj_px", "wrong_key_rate"):
                    row[key] = _round(float(np.mean([m[key] for m in agg])))
                rows.append(row)
        print(f"  俯角 {pitch}° 完成")

    conclusion = build_conclusion(rows, frames)
    return {
        "meta": {
            "purpose": "用琴键中心真实误差评价两角/三角/四角标定，回答'两角够不够'",
            "pitches": list(PITCHES),
            "noise_levels_px": list(NOISE_LEVELS),
            "headline_noise_px": HEADLINE_NOISE,
            "trials": TRIALS,
            "seed": SEED,
            "paper": {k: paper[k] for k in ("page_mm", "marker_size_mm", "marker_centers_mm")},
            "camera": {"model": "tools/night/tilt_model.Camera.from_pitch",
                       "distance_mm": 540.0, "focal_px": 900.0,
                       "image": [image_w, image_h],
                       "target_mm": [float(paper["page_mm"][0]) / 2.0,
                                     float(paper["page_mm"][1]) / 2.0, 0.0]},
            "error_definition": "琴键四角毫米真值 → 真值相机像素 → 估计 H → 毫米，与真值之差",
            "wrong_key_rate_definition": ("每键 5×5 落点（离键缝 ≥2mm）经映射后落进别的键的比例；"
                                          "四角基线也有 4~5%，因为落在键缝 0.4mm 内本就会翻转"),
            "caveat": ("只建模随机角点噪声；真实镜头的桶形畸变无法被单应性表示，"
                       "会进一步惩罚'样本集中在一条长条上'的子集，本实验未建模"),
        },
        "frames": frames,
        "rows": rows,
        "validation": validation,
        "conclusion": conclusion,
    }


def build_conclusion(rows: list[dict], frames: dict) -> dict:
    headline = [r for r in rows if r["noise_px"] == HEADLINE_NOISE]
    ideal = [r for r in rows if r["noise_px"] == 0.0]

    by_subset: dict[str, dict] = {}
    for name, ids, kind in SUBSETS:
        subset_rows = [r for r in headline if r["subset"] == name]
        mean_ok = [r["pitch_deg"] for r in subset_rows if r["mm_mean"] < USABLE_MM]
        p95_ok = [r["pitch_deg"] for r in subset_rows if r["mm_p95"] < USABLE_P95_MM]
        usable = [p for p in mean_ok if p in p95_ok]
        by_subset[name] = {
            "kind": kind,
            "usable_pitches": usable,
            "mean_lt_3mm_pitches": mean_ok,
            "p95_lt_5mm_pitches": p95_ok,
            "mm_mean_by_pitch": {str(r["pitch_deg"]): r["mm_mean"] for r in subset_rows},
            "mm_p95_by_pitch": {str(r["pitch_deg"]): r["mm_p95"] for r in subset_rows},
            "key_edge_by_pitch": {
                str(r["pitch_deg"]): {"键床上排": r["top_edge_mm"],
                                      "键床下排": r["bottom_edge_mm"]}
                for r in subset_rows},
            "wrong_key_rate_by_pitch": {
                str(r["pitch_deg"]): r["wrong_key_rate"] for r in subset_rows},
        }

    def mean_of(name: str, pitch: int) -> float:
        return next(r["mm_mean"] for r in headline
                    if r["subset"] == name and r["pitch_deg"] == pitch)

    ratios = {}
    for pitch in PITCHES:
        same = max(mean_of("0+1 同侧(上)", pitch), mean_of("2+3 同侧(下)", pitch))
        diag = min(mean_of("0+2 对角", pitch), mean_of("1+3 对角", pitch))
        tri = min(mean_of("1+2+3 三角", pitch), mean_of("0+1+2 三角", pitch))
        four = mean_of("0+1+2+3 四角", pitch)
        ratios[str(pitch)] = {
            "same_side_mm": round(same, 3),
            "diagonal_mm": round(diag, 3),
            "triangle_mm": round(tri, 3),
            "four_mm": round(four, 3),
            "same_side_vs_diagonal": round(same / diag, 2),
            "same_side_vs_triangle": round(same / tri, 2),
            "same_side_vs_four": round(same / four, 2),
            "diagonal_vs_triangle": round(diag / tri, 2),
            "diagonal_vs_four": round(diag / four, 2),
        }

    ideal_max = max(r["mm_mean"] for r in ideal)
    ideal_reproj = max(r["reproj_self_mm"] for r in ideal)

    crisp = ratios["45"]
    shallow = ratios["25"]
    edges = {str(p): {name: by_subset[name]["key_edge_by_pitch"][str(p)]
                      for name in ("0+1 同侧(上)", "2+3 同侧(下)", "0+2 对角",
                                   "0+1+2+3 四角")}
             for p in (60, 45, 25)}
    wrong_45 = {name: by_subset[name]["wrong_key_rate_by_pitch"]["45"]
                for name in ("0+1 同侧(上)", "2+3 同侧(下)", "0+2 对角", "0+1+2+3 四角")}
    top_edge_same = edges["45"]["0+1 同侧(上)"]["键床上排"]
    bottom_edge_same = edges["45"]["0+1 同侧(上)"]["键床下排"]
    four_45 = crisp["four_mm"]

    return {
        "criterion": (f"键中心误差均值 < {USABLE_MM}mm 且 p95 < {USABLE_P95_MM}mm 视为可用；"
                      f"角点噪声 {HEADLINE_NOISE}px、每格 {TRIALS} 次蒙特卡洛"),
        "geometry_check": {
            "ideal_noise_free_keybed_error_mm": ideal_max,
            "ideal_self_reported_reproj": ideal_reproj,
            "note": ("无噪声时所有子集的键床误差都是 0：2 个角标 = 8 个角点已超过 8 个自由度，"
                     "信息量足够。'必须四个角'在几何上不成立，差距全部来自噪声放大。"),
        },
        "usable_by_subset": by_subset,
        "ratios_by_pitch": ratios,
        "key_edge_support": {
            "note": ("键床上排(y=73.5mm)离角标 0/1 所在行(27mm)46mm，下排(223.5mm)离 196mm。"
                     "'只识别前半段琴键'的提议等价于只用上排，误差确实小得多，但一碰下排就崩"),
            "values": edges,
        },
        "wrong_key_rate_at_45deg": wrong_45,
        "answer_same_side_pairs": {
            "45deg": {"mean_mm": crisp["same_side_mm"], "vs_diagonal": crisp["same_side_vs_diagonal"],
                      "vs_triangle": crisp["same_side_vs_triangle"],
                      "vs_four": crisp["same_side_vs_four"],
                      "top_edge_mm": top_edge_same, "bottom_edge_mm": bottom_edge_same,
                      "wrong_key_rate": round(max(
                          by_subset["0+1 同侧(上)"]["wrong_key_rate_by_pitch"]["45"],
                          by_subset["2+3 同侧(下)"]["wrong_key_rate_by_pitch"]["45"]), 3)},
            "25deg": {"mean_mm": shallow["same_side_mm"],
                      "vs_diagonal": shallow["same_side_vs_diagonal"],
                      "vs_four": shallow["same_side_vs_four"]},
            "verdict": (
                f"同侧两角在 45° 键床误差均值 {crisp['same_side_mm']:.2f}mm"
                f"（四角 {four_45:.2f}mm，差 {crisp['same_side_vs_four']:.1f} 倍），"
                f"键床上排只有 {top_edge_same:.2f}mm、下排涨到 {bottom_edge_same:.2f}mm；"
                f"错键率 {min(wrong_45['0+1 同侧(上)'], wrong_45['2+3 同侧(下)']) * 100:.1f}%"
                f"~{max(wrong_45['0+1 同侧(上)'], wrong_45['2+3 同侧(下)']) * 100:.1f}%，"
                f"四角只有 {wrong_45['0+1+2+3 四角'] * 100:.1f}%。换成对角两角是 "
                f"{crisp['diagonal_mm']:.2f}mm（比同侧小 "
                f"{crisp['same_side_vs_diagonal']:.1f} 倍），但比三角仍差 "
                f"{crisp['diagonal_vs_triangle']:.1f} 倍、比四角差 {crisp['diagonal_vs_four']:.1f} 倍。"
                "所以结论不是'两角不能标定'（几何上早就够），而是'别挑同侧的那一对'："
                "同侧的代价全在离开角标行的方向上——键床上排还能用，越往下越不能信。"),
        },
        "traps": [
            "8 点拟合 8 自由度时自报残差恒为 0（无噪声时 1e-13），这个数不能用来判级",
            "calibration_from_marker_corners 的 reproj_err_px 实际是毫米域残差，不是像素",
            "2 个角标就已经超定；判级要看远离角标所在行的琴键，而不是拟合残差",
            ("只用两颗角标时**没有任何外部验证手段**：留一验证要剩下一颗角标重新拟合，"
             "等于又一次恰好定解（实测给出几百到几千毫米的无意义数字），所以 "
             "leave_one_out_error 在不足 3 颗时返回 NaN。好与坏只能靠事先的几何判断"),
            "真实镜头的畸变无法被单应性表示，会进一步惩罚把样本集中在一条长条上的子集；本实验未建模",
        ],
        "frames_all_in_frame": all(f["all_corners_in_frame"] for f in frames.values()),
    }


# --------------------------------------------------------------------------
# 打印
# --------------------------------------------------------------------------


def print_tables(result: dict) -> None:
    rows = result["rows"]
    print("\n=== 1. 无噪声角点（几何陷阱）：所有 7 种子集在琴键区的误差都是 0 ===")
    print(f"{'俯角':>4}  {'子集数':<8}{'自报reproj(max)':>17}{'键床mean(max)':>16}"
          f"{'键床max(max)':>15}   说明")
    for pitch in PITCHES:
        group = [r for r in rows if r["pitch_deg"] == pitch and r["noise_px"] == 0.0]
        print(f"{pitch:>4}  {_pad(str(len(group)), 8)}"
              f"{max(r['reproj_self_mm'] for r in group):>17.1e}"
              f"{max(r['mm_mean'] for r in group):>16.1e}"
              f"{max(r['mm_max'] for r in group):>15.1e}"
              f"   2角/3角/4角完全相同")
    print("  → 2 个角标 = 8 个角点 = 16 个方程 > 8 个自由度：几何上早就够了，"
          "差距全部来自噪声放大")

    print(f"\n=== 2. 角点噪声 {HEADLINE_NOISE}px × {TRIALS} 次蒙特卡洛：俯角 × 子集 ===")
    print(f"{'俯角':>4}  {_pad('子集', 14)}{'mean/mm':>9}{'p95/mm':>9}{'max/mm':>9}"
          f"{'上排/mm':>9}{'下排/mm':>9}{'回投px':>8}{'错键率':>8}{'自报/mm':>9}")
    for pitch in PITCHES:
        for name, ids, _ in SUBSETS:
            row = next(r for r in rows if r["pitch_deg"] == pitch
                       and r["subset"] == name and r["noise_px"] == HEADLINE_NOISE)
            print(f"{pitch:>4}  {_pad(name, 14)}{row['mm_mean']:>9.2f}{row['mm_p95']:>9.2f}"
                  f"{row['mm_max']:>9.2f}{row['top_edge_mm']:>9.2f}"
                  f"{row['bottom_edge_mm']:>9.2f}{row['backproj_px']:>8.2f}"
                  f"{row['wrong_key_rate'] * 100:>7.1f}%{row['reproj_self_mm']:>9.2f}")
        print()

    print("=== 3. 角点噪声敏感度（45° 俯角，键床误差均值 mm）===")
    header = "".join(f"{f'{s}px':>9}" for s in NOISE_LEVELS)
    print(f"     {_pad('子集', 16)}{header}")
    for name, ids, _ in SUBSETS:
        cells = "".join(
            f"{next(r['mm_mean'] for r in rows if r['subset'] == name and r['pitch_deg'] == 45 and r['noise_px'] == s):>9.3f}"
            for s in NOISE_LEVELS)
        print(f"     {_pad(name, 16)}{cells}")
    print("  → 误差与角点噪声成正比：把 1px 换成分帧中值融合后的 0.2px，绝对值同比缩小")

    print("\n=== 4. 估计器对照：partial.py 的 keybed_error_mm 能否跟住真值 ===")
    print(f"{'俯角':>4}  {_pad('子集', 14)}{'估计mm':>9}{'真值mm':>9}{'估计/真值':>10}"
          f"{'loo/mm':>9}{'loo/真值':>9}{'判级':>9}")
    for pitch in PITCHES:
        for name, ids, _ in SUBSETS:
            group = [v for v in result["validation"]
                     if v["pitch_deg"] == pitch and v["subset"] == name]
            est = float(np.mean([v["est_mm"] for v in group]))
            true = float(np.mean([v["true_mm"] for v in group]))
            loo = [v["loo_mm"] for v in group if v["loo_mm"] is not None]
            loo_mean = float(np.mean(loo)) if loo else float("nan")
            print(f"{pitch:>4}  {_pad(name, 14)}{est:>9.2f}{true:>9.2f}{est / true:>10.2f}"
                  f"{loo_mean:>9.2f}{loo_mean / true:>9.1f}{group[0]['quality']:>9}")
        print()

    concl = result["conclusion"]
    print("=== 结论 ===")
    print(f"判据：{concl['criterion']}")
    for name, info in concl["usable_by_subset"].items():
        print(f"  {_pad(name, 14)} 可用俯角 {str(info['usable_pitches']):<24} "
              f"（均值<3mm: {info['mean_lt_3mm_pitches']}  p95<5mm: {info['p95_lt_5mm_pitches']}）")
    print()
    for pitch, r in concl["ratios_by_pitch"].items():
        print(f"  {pitch:>3}°  同侧 {r['same_side_mm']:>6.2f}mm | 对角 {r['diagonal_mm']:>5.2f}mm"
              f" | 三角 {r['triangle_mm']:>5.2f}mm | 四角 {r['four_mm']:>5.2f}mm"
              f"   同侧/对角 {r['same_side_vs_diagonal']:>4.1f}x"
              f"  同侧/四角 {r['same_side_vs_four']:>5.1f}x")
    print()
    print(f"  {concl['answer_same_side_pairs']['verdict']}")


def main() -> int:
    print("两角/三角/四角标定的定位误差实验（真值相机：tools/night/tilt_model）")
    result = run()
    print_tables(result)
    out = ROOT / "_output"
    out.mkdir(exist_ok=True)
    path = out / "partial_calib.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
