"""部分角标标定：只用画面里能看到的那几个 ArUco 角标做 DLT，并诚实说明它能不能用。

为什么需要这个文件
------------------
群里提议"只让两个角入镜就够了，只要识别前半段琴键"。这句话对不对，取决于一个
反直觉的事实：

    2 个角标 = 8 个角点 = 16 个方程，而单应性只有 8 个自由度。

也就是说两个角标**早就不再是"信息不足"**：角点完全准确时，只用一对角标解出的 H
与用四个角标解出的 H 完全一样（`tools/night/partial_calib_study.py` 实测两者
键床误差都在 1e-13 mm 量级）。所以"必须四个角才是方方正正的平面"在几何上不成立。

真正让两个角标变差的是**噪声放大**：一对角标只围出一根 393×27mm 的长条，
纵向基线很窄，H 的透视项几乎由噪声决定，一离开这条长条误差就迅速发散。
因此本模块判级不看"解出来没有"，而看**离开角标所在行有多远**：

- `keybed_error_mm`：没有真值相机时的琴键区误差**估计**（误差传播，不是实测）；
- `leave_one_out_error`：留一个角标做外部验证，是唯一**不需要真值相机**的实测
  指标。但它测的是留出角标那 4 个角点，位于样本凸包之外（外推），实测比琴键区
  真误差大 5~20 倍（见研究脚本表 4 的 `loo/真值` 列），所以只用来抓粗大错误
  （角标镜像/错序/漏检），不参与毫米级判级。**只剩两颗角标时它直接返回 NaN**：
  留一颗下来等于又一次恰好定解，会给几百到几千毫米的无意义数字。也就是说
  只用两颗角标时根本拿不到任何外部验证，好不好只能靠事先的几何判断。

诚实边界：这里不读摄像头、不改任何现有文件；`keybed_error_mm` 是估计值，
真实精度必须靠带真值相机的实验（`tools/night/partial_calib_study.py`）核对。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .aruco import (
    DEFAULT_MARKER_IDS,
    Calibration,
    KeyLayout,
    apply_homography,
    calibration_from_marker_corners,
    dlt_homography,
    marker_corners_mm,
)

# 键中心误差均值低于它，就认为这颗标定够用（键宽约 23.5mm，3mm ≈ 1/8 键宽）
USABLE_MM = 3.0
# 单帧 ArUco 亚像素角点的典型抖动；>8 个角点时会用残差自行估计，不再用这个常数
DEFAULT_CORNER_NOISE_PX = 0.5
# 留一验证超过它，说明标定本身崩了（不只是偏），直接判不可用
LOO_UNUSABLE_MM = 50.0
# 两颗角标中心连线与纸长边的夹角小于这个值，算"同一侧"
SAME_SIDE_ANGLE_DEG = 20.0
# 误差传播的蒙特卡洛次数（固定种子 → 结果可复算）
PERTURB_TRIALS = 32

GOOD = "good"
RISKY = "risky"
UNUSABLE = "unusable"

_HALF_CORNER_ORDER = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))


# --------------------------------------------------------------------------
# 纸面几何（毫米）
# --------------------------------------------------------------------------


def marker_centers_mm(paper: dict) -> dict[int, np.ndarray]:
    """纸面配置 → {角标 id: 中心毫米坐标}。优先用显式的 marker_centers_mm。"""
    raw = paper.get("marker_centers_mm")
    if raw:
        return {int(k): np.asarray(v, dtype=np.float64).reshape(2) for k, v in raw.items()}
    size = float(paper.get("marker_size_mm", 40.0))
    inset = float(paper.get("marker_inset_mm", 20.0))
    ids = tuple(paper.get("marker_ids", DEFAULT_MARKER_IDS))
    corners = marker_corners_mm(tuple(paper.get("page_mm", (420.0, 297.0))),
                                inset, size, ids)
    return {int(i): corners[4 * k:4 * k + 4].mean(axis=0) for k, i in enumerate(ids)}


def marker_corners_by_id(paper: dict) -> dict[int, np.ndarray]:
    """{角标 id: (4,2) 理论角点毫米}，角点顺序与 OpenCV/`marker_corners_mm` 一致。"""
    half = float(paper.get("marker_size_mm", 40.0)) / 2.0
    offsets = np.asarray(_HALF_CORNER_ORDER, dtype=np.float64) * half
    return {i: c[None, :] + offsets for i, c in marker_centers_mm(paper).items()}


def key_rects_mm(paper: dict, layout=None) -> list[tuple[int, np.ndarray]]:
    """键位探针：[(key_id, (4,2) 纸面毫米矩形)]。

    `layout` 三种给法都吃：
    - `src.app.keyboard.KeyboardLayout`（有 white_keys / black_keys，白键列 + 黑键头）；
    - `aruco.KeyLayout`（有 keys，取 polygon）；
    - None：就按 `keybed_mm` + `white_key_ids` 均分出白键列。
      黑键只是白键列里的一个子矩形，覆盖键床的作用已经由白键列完成，故意不重复。
    """
    if layout is not None and hasattr(layout, "white_keys"):
        top = float(layout.top)
        rects: list[tuple[int, np.ndarray]] = []
        for key in (*layout.white_keys, *layout.black_keys):
            left, right, bottom = float(key.left), float(key.right), float(key.bottom)
            rects.append((int(key.key_id), np.array(
                [[left, top], [right, top], [right, bottom], [left, bottom]],
                dtype=np.float64)))
        return rects
    if layout is not None and hasattr(layout, "keys"):
        return [(int(k.key_id), np.asarray(k.polygon, dtype=np.float64))
                for k in layout.keys]

    left, top, right, bottom = (float(v) for v in paper["keybed_mm"])
    ids = list(paper.get("white_key_ids") or [])
    if not ids:
        raise ValueError("layout 为空且 paper 里没有 white_key_ids，无法构造键位探针")
    step = (right - left) / len(ids)
    return [
        (int(key_id), np.array(
            [[left + i * step, top], [left + (i + 1) * step, top],
             [left + (i + 1) * step, bottom], [left + i * step, bottom]],
            dtype=np.float64))
        for i, key_id in enumerate(ids)
    ]


def _is_same_side(centers: dict[int, np.ndarray], ids) -> bool:
    """两颗角标的中心连线是否几乎平行于纸长边（x 轴）→ 同一侧。"""
    if len(ids) != 2:
        return False
    a = centers[ids[0]]
    b = centers[ids[1]]
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if np.linalg.norm(d) < 1e-9:
        return True
    angle = math.degrees(math.atan2(abs(d[1]), abs(d[0])))
    return angle < SAME_SIDE_ANGLE_DEG


# --------------------------------------------------------------------------
# 质量估计
# --------------------------------------------------------------------------


def _fit(src_px: np.ndarray, dst_mm: np.ndarray) -> np.ndarray:
    return dlt_homography(src_px, dst_mm)


def estimate_corner_noise_px(H: np.ndarray, src_px: np.ndarray, dst_mm: np.ndarray,
                             n_points: int) -> float:
    """从拟合残差反推角点噪声标准差（**像素域**）。

    注意两个陷阱：
    1. `calibration_from_marker_corners` 自报的 `reproj_err_px` 其实是在**毫米域**
       算的残差（`reprojection_error` 比较的是 H·src 与 dst），名字叫 px，单位是 mm。
       要拿像素噪声必须反过来：用 H⁻¹ 把毫米真值投回像素再比。
    2. 只有 8 个角点（正好 2 个角标）时，16 个方程对 8 个自由度存在精确解，
       残差恒为 0，这个估计退化 → 返回 NaN，由调用方退回经验常数。
    """
    if n_points <= 8:
        return float("nan")
    predicted = apply_homography(np.linalg.inv(H), dst_mm)
    residual = np.linalg.norm(predicted - src_px, axis=1)
    dof = 2 * n_points - 8
    return float(np.sqrt(np.sum(residual ** 2) / dof))


def _propagate_keybed_error(
    H: np.ndarray,
    src_px: np.ndarray,
    dst_mm: np.ndarray,
    probe_mm: np.ndarray,
    sigma_px: float,
    trials: int,
    seed: int,
) -> tuple[float, float]:
    """把角点噪声按 σ 扰动后重新拟合，看键床探针在毫米域被推多远。

    这一步不需要真值相机：把估计出的 H 当作"当前最好的相机"，用 H⁻¹ 把键床探针
    投回像素，再看扰动后的 H 把它们投回毫米时偏了多少。量纲和口径与
    `partial_calib_study.py` 里"键中心真实误差"完全一致，可以直接对表。
    """
    if not math.isfinite(sigma_px) or sigma_px <= 0.0:
        return 0.0, 0.0
    probe_px = apply_homography(np.linalg.inv(H), probe_mm)
    if not np.all(np.isfinite(probe_px)):
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    disps = []
    for _ in range(trials):
        perturbed = src_px + rng.normal(0.0, sigma_px, src_px.shape)
        H2 = _fit(perturbed, dst_mm)
        if not np.all(np.isfinite(H2)):
            continue
        moved = apply_homography(H2, probe_px)
        disps.append(np.linalg.norm(moved - probe_mm, axis=1))
    if not disps:
        return float("nan"), float("nan")
    flat = np.concatenate(disps)
    return float(np.mean(flat)), float(np.percentile(flat, 95))


# --------------------------------------------------------------------------
# 标定结果
# --------------------------------------------------------------------------


@dataclass
class PartialCalibration:
    """一颗"只用了部分角标"的标定，附带它自己靠不靠谱的说明。

    字段含义：
    - `calibration`：真正的标定结果（`aruco.Calibration`，与全角标链路同一个类型）；
    - `used_ids` / `missing_ids`：用了哪些、纸上有哪些没被用；
    - `keybed_error_mm`：琴键区定位误差的**估计值**（误差传播，不是实测）；
    - `quality`：`good` / `risky` / `unusable`；
    - `loo_error_mm`：留一验证的毫米 RMSE（外推口径，见模块说明），不足 3 颗角标时为 NaN；
    - `same_side`：是否"两颗角标都在同一侧"（这正是群里提议的用法）。
    """

    calibration: Calibration
    used_ids: tuple[int, ...]
    missing_ids: tuple[int, ...]
    keybed_error_mm: float
    quality: str
    loo_error_mm: float = float("nan")
    same_side: bool = False
    n_points: int = 0
    detail: dict = field(default_factory=dict)

    @property
    def homography(self) -> np.ndarray:
        return self.calibration.homography

    @property
    def is_trustworthy(self) -> bool:
        """App 里"可信"的最小判据：不是 unusable 就还能用，risky 要提示重摆纸。"""
        return self.quality != UNUSABLE

    def to_desk(self, pts_px) -> np.ndarray:
        return self.calibration.to_desk(pts_px)

    def key_at(self, pt_px, last_key_id: int | None = None,
               hysteresis_mm: float = 2.0) -> int | None:
        """键位命中。只有在 `calibrate_partial` 收到 `aruco.KeyLayout` 时才可用：
        传 `src.app.keyboard.KeyboardLayout` 时它只当键位探针用，这里会抛 RuntimeError。"""
        return self.calibration.key_at(pt_px, last_key_id=last_key_id,
                                       hysteresis_mm=hysteresis_mm)

    def to_json(self) -> dict:
        return {
            "used_ids": list(self.used_ids),
            "missing_ids": list(self.missing_ids),
            "quality": self.quality,
            "keybed_error_mm": round(float(self.keybed_error_mm), 3),
            "loo_error_mm": (None if not math.isfinite(self.loo_error_mm)
                             else round(float(self.loo_error_mm), 3)),
            "same_side": bool(self.same_side),
            "n_points": int(self.n_points),
            # 沿用 `aruco.Calibration` 的字段名，但注意它实际是毫米域残差（见模块说明）
            "reproj_err_px": round(float(self.calibration.reproj_err_px), 3),
            "detail": self.detail,
        }


# --------------------------------------------------------------------------
# 对外接口
# --------------------------------------------------------------------------


def calibrate_partial(
    markers: dict[int, np.ndarray],
    paper: dict,
    layout=None,
    *,
    min_markers: int = 2,
    corner_noise_px: float = DEFAULT_CORNER_NOISE_PX,
    trials: int = PERTURB_TRIALS,
    seed: int = 0,
) -> PartialCalibration:
    """任意一个可见角标子集 → 标定 + 质量判级。

    `markers` 是 {角标 id: (4,2) 像素角点}，通常就是 `detect_markers` 的返回值；
    纸上配置里没登记的 id 会被忽略，缺的 id 记进 `missing_ids`。
    """
    centers = marker_centers_mm(paper)
    used = tuple(sorted(i for i in markers if i in centers))
    missing = tuple(sorted(set(centers) - set(used)))
    if len(used) < max(1, int(min_markers)):
        raise ValueError(
            f"可用角标太少：纸上有 {sorted(centers)}，画面里匹配到 {sorted(markers)}，"
            f"至少要 {min_markers} 个")

    corners_mm = marker_corners_by_id(paper)
    src = np.vstack([np.asarray(markers[i], dtype=np.float64).reshape(4, 2) for i in used])
    dst = np.vstack([corners_mm[i] for i in used])

    cal_layout = layout if isinstance(layout, KeyLayout) else None
    calibration = calibration_from_marker_corners(
        markers,
        paper_size_mm=tuple(paper.get("page_mm", (420.0, 297.0))),
        marker_size_mm=float(paper.get("marker_size_mm", 40.0)),
        layout=cal_layout,
        marker_ids=used,
        extra_meta={"partial": True, "used_ids": list(used)},
        marker_centers_mm={i: list(map(float, centers[i])) for i in used},
    )

    probe = np.vstack([poly for _, poly in key_rects_mm(paper, layout)])
    sigma = estimate_corner_noise_px(calibration.homography, src, dst, n_points=len(src))
    if not math.isfinite(sigma):
        # 只有 8 个角点时残差恒为 0（陷阱），退回经验噪声常数
        sigma_used, sigma_source = float(corner_noise_px), "default"
    else:
        sigma_used, sigma_source = float(min(3.0, max(0.15, sigma))), "residual"

    keybed_error, keybed_p95 = _propagate_keybed_error(
        calibration.homography, src, dst, probe, sigma_used, trials, seed)

    same_side = _is_same_side(centers, used)
    loo = leave_one_out_error(markers, paper)

    quality = GOOD
    reasons = []
    if not np.all(np.isfinite(calibration.homography)) or not math.isfinite(keybed_error):
        quality = UNUSABLE
        reasons.append("H 或误差估计出现非有限值")
    elif keybed_error > LOO_UNUSABLE_MM or max(keybed_p95, 0.0) > 4.0 * LOO_UNUSABLE_MM:
        quality = UNUSABLE
        reasons.append(f"估计键床误差 {keybed_error:.1f}mm 已远超可用范围")
    elif math.isfinite(loo) and loo > LOO_UNUSABLE_MM:
        quality = UNUSABLE
        reasons.append(f"留一验证残差 {loo:.1f}mm，标定本身可能错（镜像/错序/漏检）")
    if quality != UNUSABLE:
        if same_side:
            quality = RISKY
            reasons.append("两颗角标在同一侧：纵向基线只有角标边长，误差随离行距放大")
        if keybed_error > USABLE_MM:
            quality = RISKY
            reasons.append(f"估计键床误差 {keybed_error:.1f}mm > {USABLE_MM}mm")

    return PartialCalibration(
        calibration=calibration,
        used_ids=used,
        missing_ids=missing,
        keybed_error_mm=float(keybed_error),
        quality=quality,
        loo_error_mm=float(loo),
        same_side=same_side,
        n_points=int(len(src)),
        detail={
            "keybed_error_p95_mm": round(float(keybed_p95), 3),
            "corner_noise_px": round(sigma_used, 3),
            "corner_noise_source": sigma_source,
            "n_markers": len(used),
            "trials": int(trials),
            "reasons": reasons,
        },
    )


def leave_one_out_error(markers: dict[int, np.ndarray], paper: dict) -> float:
    """轮换留一个角标：用其余角标拟合，量留出角标 4 个角点的毫米 RMSE。

    两个必须说清楚的边界：
    1. **至少要 3 颗角标**。只剩 2 颗时"留一个"意味着用单个角标的 4 个角点拟合
       （8 个方程对 8 个自由度，又一个恰好定解），再外推 390mm 去猜另一颗——
       实测会给出几百到几千毫米的无意义数字。所以这种情况直接返回 NaN。这也说明
       一件重要的事：**只用两个角标时没有任何外部验证手段**，好不好全靠猜。
    2. 它**偏保守**：留出的角标一定在剩余样本的凸包之外，属于外推，实测比琴键区的
       真误差大 5~20 倍（`tools/night/partial_calib_study.py` 表 4 的 `loo/真值`）。
       所以它只适合抓粗大错误（角标镜像/错序/漏检），不适合当毫米级判据。
    """
    centers = marker_centers_mm(paper)
    corners_mm = marker_corners_by_id(paper)
    usable = tuple(sorted(i for i in markers if i in centers))
    if len(usable) < 3:
        return float("nan")
    squared: list[float] = []
    for held in usable:
        rest = tuple(i for i in usable if i != held)
        src = np.vstack([np.asarray(markers[i], float).reshape(4, 2) for i in rest])
        dst = np.vstack([corners_mm[i] for i in rest])
        H = _fit(src, dst)
        predicted = apply_homography(H, np.asarray(markers[held], float).reshape(4, 2))
        delta = np.linalg.norm(predicted - corners_mm[held], axis=1)
        if np.all(np.isfinite(delta)):
            squared.extend((delta ** 2).tolist())
    if not squared:
        return float("nan")
    return float(np.sqrt(np.mean(squared)))
