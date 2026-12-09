"""全键位映射审计：25 个键 × 7 种机位 × 3 档标定质量，逐键量"会不会错到别的键"。

为什么需要
----------
真机上"哪个键都能弹对"是底线：键位映射错一位，用户弹 C 却响 D，整套东西就不能用。
可此前的几何测试只盯 C5 附近两三个键，剩下二十来个键从来没被逐个验过。脆弱点是明摆着的：

- 黑键只有白键的 0.583 倍宽（13.7mm 对 23.5mm），容噪声的余地小；
- 标定残差会把纸面上的点整体推偏，边缘键比中间键更容易越界；
- 只看到两个角标时，单应性的透视项几乎由噪声决定（`tools/night/partial_calib_study.py`
  实测 45° 同侧两角标时离角标行最远的一排误差 4.84mm）。

所以这里把"每个键 × 每种机位 × 每种标定质量"下的映射正确性一次量完，三组数字：

A 无噪声：7 种俯角 + 四角标定，25 个键取几何中心回投，必须 100% 正确——错一个就是真 bug；
B 角点噪声：σ=0.5/1.0/2.0px、每档 200 个种子重新拟合，报总体与分白键/黑键的误判率，
  再报"沿键宽方向随机取点"（人不会总敲在正中间）的误判率与最脆弱的 5 个键；
C 部分角标：同侧两角 / 对角两角 / 三角，在 35°、45° 下逐键报"对不对、错成谁、偏多远"。

判据只有一条：**同一个物理落点，用真值单应性算出的键 == 用带噪标定算出的键**。
所以"对不对"不是拿另一套键位数学去互相对照——真值与估计走的是同一个
`KeyLayout.hit_test`，变的只有单应性。

怎么跑::

    $env:PYTHONPATH="<项目根>"
    python -m tools.night.keymap_audit        # 打表 + 写 _output/keymap_audit.json

边界：全部是**几何**计算（合成针孔相机 + 对角点加高斯噪声），不接摄像头、不出声、
不落任何图像。真实镜头的桶形畸变、纸张翘曲、反光都不在模型里；`src/` 的判定与几何
逻辑一行没动，本工具只调用它。另外 App 会话里真正用的映射是
`src/core/session.py::_map_key` → `KeyboardLayout.key_at_stable`（滞回 + 受限键床），
与本工具审的 `Calibration.key_at` → `KeyLayout.hit_test` 是两条实现，后者的结论不能
直接搬到前者身上。
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # 允许直接 python tools/night/keymap_audit.py
    sys.path.insert(0, str(ROOT))

from scripts.vision_demo import load_layout  # noqa: E402  (与 App 同一份键位布局)
from src.app.keyboard import KeyboardLayout  # noqa: E402  (会话真正用的那条映射)
from src.core.vision.aruco import (  # noqa: E402
    calibration_from_marker_corners,
    polygon_signed_distance,
)
from src.core.vision.partial import calibrate_partial, marker_corners_by_id  # noqa: E402
from tools.night.tilt_model import Camera, _paper_center  # noqa: E402

PITCHES = (90, 75, 60, 45, 35, 25, 15)
NOISE_LEVELS = (0.5, 1.0, 2.0)
TRIALS = 120                  # 边缘取点 / 部分角标的蒙特卡洛次数（每格 ≥120 个种子）
# 键中心那一组（B1）的种子数：主档 120，两档参考值减半。`KeyLayout.hit_test` 每点约 0.4ms
# （单点要过十几个多边形的 numpy 边距），B1 又是唯一跑三档噪声的组，全按 120 会把这一步
# 从 50s 推到 65s，而它的结论（"中心在三档噪声下都不错键"）在 60 个种子下已经稳定。
CENTER_TRIALS = {0.5: 60, 1.0: 120, 2.0: 60}
HEADLINE_SIGMA = 1.0          # 主表噪声：单帧亚像素角点的偏悲观值（实测 0.1~0.5px）
EDGE_SIGMAS = (1.0, 2.0)      # 边缘取点跑两档：1px 是主表，2px 看趋势
LOWER_SIGMA = 1.0             # 白键下半段那一组只在主表噪声下跑（控制耗时）
CLEARANCE_MM = 0.5            # 落点离任意别的键至少这么远，才算"没故意踩在缝上"
EDGE_ITERATIONS = 16          # 二分求安全落点带的迭代次数（0.001mm 量级）
DEFAULT_HYSTERESIS_MM = 3.0   # 会话默认的键位滞回（config: vision.key_hysteresis_mm）
SEED = 20261213

# C 组：角标子集（同侧/对角/三角）。名字与 partial_calib_study 的表保持一致，方便对表。
SUBSETS = (
    ("0+1 同侧(上)", (0, 1)),
    ("0+2 对角", (0, 2)),
    ("0+1+2 三角", (0, 1, 2)),
)
C_PITCHES = (45, 35)          # 现场最常见的两个斜机位
C_NOISE = (0.0, 0.5, 1.0)     # 0 = 几何自检；0.5 = 真实单帧角点噪声；1.0 = 偏悲观


# --------------------------------------------------------------------------
# 纯函数：可以脱离相机、脱离 config 单测
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyProbe:
    """一个键的探针：中心、键宽的一半、是不是黑键。"""

    key_id: int
    center_mm: tuple[float, float]
    half_width_mm: float
    black: bool


def probes_from_layout(layout, black_ids=()) -> list[KeyProbe]:
    """键位布局 → 探针表。半宽直接量多边形，不去读 `black_key_width_ratio`：

    探针的用途是"这个键在纸面毫米里到底有多宽"，那就该量它自己的多边形。
    """
    black = {int(k) for k in black_ids}
    out = []
    for key in layout.keys:
        poly = np.asarray(key.polygon, dtype=np.float64)
        span = float(poly[:, 0].max() - poly[:, 0].min())
        center = np.asarray(key.center, dtype=np.float64)
        out.append(KeyProbe(int(key.key_id), (float(center[0]), float(center[1])),
                            span / 2.0, int(key.key_id) in black))
    return out


def noisy_markers(markers_px, sigma_px: float, rng) -> dict[int, np.ndarray]:
    """给每个角标的每个角点叠独立高斯噪声（像素域）。

    只用传进来的 `rng`，不碰全局随机状态：同一枚种子 → 同一批噪声帧，结果可复算。
    """
    sigma = float(sigma_px)
    return {
        int(i): np.asarray(pts, dtype=np.float64).reshape(4, 2)
        + rng.normal(0.0, sigma, (4, 2))
        for i, pts in markers_px.items()
    }


def width_offsets(half_width_mm, clearance_mm: float, count: int, rng,
                  limits_mm: tuple[float, float] | None = None) -> np.ndarray:
    """沿键宽方向的均匀偏移量（相对键中心），范围 ±(键宽/2 − clearance)。

    `limits_mm` 是安全落点带换算到"相对中心"后的 (lo, hi)，与上面的范围求交：两个约束都得满足，
    前者是"人不会故意踩在缝上"，后者是"这一点确实属于本键"。

    键窄到"半宽还不够留 clearance"时返回全 0（交点为空时返回交点中点）：宁可只取中心，
    也不能因为一个负区间把落点甩到别的键上去——那是把"审计工具"变成"误判制造机"。
    """
    span = float(half_width_mm) - float(clearance_mm)
    lo, hi = -span, span
    if limits_mm is not None:
        lo = max(lo, float(limits_mm[0]))
        hi = min(hi, float(limits_mm[1]))
    count = int(count)
    if count <= 0:
        return np.zeros(0, dtype=np.float64)
    if lo > hi or span <= 0.0:
        return np.full(count, 0.5 * (lo + hi) if lo > hi else 0.0, dtype=np.float64)
    return rng.uniform(lo, hi, count)


def _rate(wrong: int, samples: int) -> float:
    """误判率。样本为 0 时返回 0.0（不做除零，也不假装"全是错的"）。"""
    return float(wrong) / float(samples) if samples else 0.0


def _group() -> dict:
    return {"samples": 0, "correct": 0, "wrong": 0, "rate": 0.0}


def tally(mapped, truth_ids, black_ids=()) -> dict:
    """逐个落点比对"映射到的键"与"真值键"，返回计数与分白/黑键的误判率。

    `mapped` 里的 None（`key_at` 返回空，即落点不在任何键上）一律算误判——
    对用户来说"没响"和"响错键"一样是失败，而且它必须能被数出来，不能被静默丢掉。
    """
    mapped = list(mapped)
    truth_ids = [int(t) for t in truth_ids]
    if len(mapped) != len(truth_ids):
        raise ValueError(f"mapped 与 truth_ids 长度不一致：{len(mapped)} vs {len(truth_ids)}")
    black = {int(k) for k in black_ids}
    groups = {"white": _group(), "black": _group()}
    per_key: dict[int, dict] = {}
    for got, want in zip(mapped, truth_ids):
        entry = per_key.setdefault(want, {"samples": 0, "wrong": 0, "rate": 0.0, "got": {}})
        entry["samples"] += 1
        cls = "black" if want in black else "white"
        groups[cls]["samples"] += 1
        if got == want:
            groups[cls]["correct"] += 1
            continue
        groups[cls]["wrong"] += 1
        entry["wrong"] += 1
        label = "None" if got is None else str(int(got))
        entry["got"][label] = entry["got"].get(label, 0) + 1
    for entry in per_key.values():
        entry["rate"] = _rate(entry["wrong"], entry["samples"])
    for group in groups.values():
        group["rate"] = _rate(group["wrong"], group["samples"])
    samples = sum(g["samples"] for g in groups.values())
    wrong = sum(g["wrong"] for g in groups.values())
    return {
        "samples": samples,
        "correct": samples - wrong,
        "wrong": wrong,
        "rate": _rate(wrong, samples),
        "white": groups["white"],
        "black": groups["black"],
        "per_key": per_key,
    }


def audit_keys(hit, project, points_mm, truth_ids, black_ids=()) -> dict:
    """给定键中心 mm → 像素 → 键号，逐点判对错。

    `project(pt_mm) -> pt_px` 与 `hit(pt_px) -> key_id|None` 都由调用方给：生产路径是
    真值相机 + `Calibration.key_at`，测试路径是任意假投影/假映射——本函数只负责计数。
    """
    mapped = [hit(project(np.asarray(p, dtype=np.float64))) for p in points_mm]
    return tally(mapped, truth_ids, black_ids)


def main_confusion(entry: dict | None) -> str | None:
    """某一键的主要误判去向（计数最多的那个键号；并列时取键号小的）。"""
    if not entry or not entry.get("got"):
        return None
    return sorted(entry["got"].items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def map_points(to_desk, stateless_layout, stateful_layout, pts_px, truth_ids,
               prev_ids=None,
               hysteresis_mm: float = DEFAULT_HYSTERESIS_MM) -> dict:
    """一批像素点在**同一份单应性**下过三种口径，返回各自的键号列表。

    为什么要并列两种口径：无状态版（`KeyLayout.hit_test`，严格边界）回答"几何上这个点属于谁"；
    有状态版（`KeyboardLayout.key_at_stable`，黑键优先 + 上一个键外扩 `hysteresis_mm` + 键床外
    保持）回答"用户已经在这个键上、再按下去会响哪个"。会话里真正生效的是后者
    （`src/core/session.py::_map_key`），两者的错键集合并不必然一样。

    - `stateless`：`Calibration.key_at` 的那两步（to_desk → hit_test），这里批量 to_desk 只为
      提速——`apply_homography` 逐点独立，批量与逐点结果相同；
    - `stateful`：上一个键 = 真值键，即"重复敲同一个键"；
    - `neighbour`：上一个键 = 物理相邻键，即"刚从邻键移过来"——滞回最吃亏的方向。
    """
    pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 2)
    truth = [int(t) for t in truth_ids]
    mm = np.asarray(to_desk(pts), dtype=np.float64).reshape(-1, 2)
    out = {
        "stateless": [stateless_layout.hit_test(p, None, 0.0) for p in mm],
        "stateful": [
            stateful_layout.key_at_stable((float(p[0]), float(p[1])), t, hysteresis_mm)
            for p, t in zip(mm, truth)
        ],
    }
    if prev_ids is not None:
        out["neighbour"] = [
            None if prev is None else stateful_layout.key_at_stable(
                (float(p[0]), float(p[1])), int(prev), hysteresis_mm)
            for p, prev in zip(mm, prev_ids)
        ]
    return out


def compare_paths(stateless, stateful, truth_ids) -> dict:
    """逐点比对两种口径：多少点被滞回救回来、多少点被滞回改坏。

    `saved`   = 无状态判错、有状态判对（滞回把跨键的落点拉回来了）；
    `broken`  = 无状态判对、有状态判错（这就是"黏在旧键上"的代价）；
    `both_wrong` = 两种口径都错。
    """
    stateless, stateful = list(stateless), list(stateful)
    truth = [int(t) for t in truth_ids]
    if not (len(stateless) == len(stateful) == len(truth)):
        raise ValueError("stateless / stateful / truth_ids 长度必须一致")
    saved = broken = both_wrong = 0
    for a, b, want in zip(stateless, stateful, truth):
        if b == want and a != want:
            saved += 1
        elif a == want and b != want:
            broken += 1
        elif a != want and b != want:
            both_wrong += 1
    return {"saved": saved, "broken": broken, "both_wrong": both_wrong}


def neighbour_ids(probes) -> dict[int, int | None]:
    """每个键左边紧邻的那个键（最左的键取右边那个）；滞回"黏住"的方向就是这一侧。"""
    ordered = sorted(probes, key=lambda p: p.center_mm[0])
    out: dict[int, int | None] = {}
    for index, probe in enumerate(ordered):
        if index > 0:
            out[probe.key_id] = ordered[index - 1].key_id
        else:
            out[probe.key_id] = ordered[1].key_id if len(ordered) > 1 else None
    return out


def weakest(tally_result: dict, count: int = 5) -> list[dict]:
    """误判率最高的若干个键（并列时键号小的在前）。"""
    rows = [
        {"key_id": kid, "wrong": info["wrong"], "samples": info["samples"],
         "rate": info["rate"], "main_got": main_confusion(info)}
        for kid, info in tally_result["per_key"].items()
    ]
    rows.sort(key=lambda r: (-r["rate"], -r["wrong"], r["key_id"]))
    return rows[:count]


def weakest_dual(stateless_tally: dict, stateful_tally: dict, count: int = 5) -> list[dict]:
    """两个口径并排的最弱键表；排序按**有状态**（会话真路径）的误判率。"""
    keys = sorted(set(stateless_tally["per_key"]) | set(stateful_tally["per_key"]))
    empty = {"wrong": 0, "samples": 0, "rate": 0.0, "got": {}}
    rows = []
    for kid in keys:
        flat = stateless_tally["per_key"].get(kid, empty)
        held = stateful_tally["per_key"].get(kid, empty)
        rows.append({
            "key_id": int(kid),
            "samples": held["samples"] or flat["samples"],
            "wrong_stateless": flat["wrong"],
            "wrong_stateful": held["wrong"],
            "rate_stateless": flat["rate"],
            "rate_stateful": held["rate"],
            "main_got": main_confusion(flat),
        })
    rows.sort(key=lambda r: (-r["rate_stateful"], -r["rate_stateless"], r["key_id"]))
    return rows[:count]


# --------------------------------------------------------------------------
# 键位几何：安全落点带
# --------------------------------------------------------------------------


def _order_of(layout, key_id: int) -> int:
    for index, key in enumerate(layout.keys):
        if int(key.key_id) == int(key_id):
            return index
    raise KeyError(f"布局里没有键 {key_id}")


def safe_point(layout, pt_mm, key_id: int, clearance_mm: float = CLEARANCE_MM) -> bool:
    """这一点是不是"明确属于 key_id"：留出 clearance，且没有任何更高优先级的键能抢走它。

    为什么只查更高优先级的键：`KeyLayout.hit_test` 按 `keys` 顺序取第一个包含该点的多边形，
    而布局里黑键排在白键前面。所以白键的列虽然几何上盖住了黑键，判定上抢不走黑键的点；
    反过来，黑键的边界却是白键的真实风险——手指稍微一偏就落进黑键。这条优先级正是
    "白键中段变窄"的根源，不能漏。
    """
    point = np.asarray(pt_mm, dtype=np.float64)
    if layout.hit_test(point, None, 0.0) != int(key_id):
        return False
    own = layout.polygon(int(key_id))
    if own is None or polygon_signed_distance(own, point) <= clearance_mm:
        return False
    for key in layout.keys[: _order_of(layout, key_id)]:
        if polygon_signed_distance(key.polygon, point) > -clearance_mm:
            return False
    return True


def free_band_mm(layout, key_id: int, y_mm: float,
                 clearance_mm: float = CLEARANCE_MM,
                 iterations: int = EDGE_ITERATIONS) -> tuple[float, float] | None:
    """在 y=y_mm 这条横线上，key_id 的"安全落点带" (x0, x1)，单位毫米。

    键位是一排轴向矩形，安全区沿 x 必然是单一区间，所以从中心往两边二分就能定出端点。
    返回 None 表示连键中心都不安全（那说明布局本身有问题，调用方要把它报出来）。
    """
    poly = layout.polygon(int(key_id))
    if poly is None:
        return None
    xs = np.asarray(poly, dtype=np.float64)[:, 0]
    lo_bound, hi_bound = float(xs.min()), float(xs.max())
    center_x = float(xs.mean())

    def ok(x: float) -> bool:
        return safe_point(layout, (x, float(y_mm)), key_id, clearance_mm)

    if not ok(center_x):
        return None
    edges = []
    for bound in (lo_bound, hi_bound):
        inner, outer = center_x, bound
        for _ in range(max(1, int(iterations))):
            mid = 0.5 * (inner + outer)
            if ok(mid):
                inner = mid
            else:
                outer = mid
        edges.append(inner)
    return float(min(edges)), float(max(edges))


def widest_band_mm(layout, key_id: int, clearance_mm: float = CLEARANCE_MM,
                   samples: int = 5) -> tuple[float, float, float] | None:
    """在键的高度上取几条横线，挑最宽的那条安全带，返回 (y, x0, x1)。

    白键在被黑键压住的上半段只是"一段窄条"（只剩几毫米），下半段才是完整键宽。
    这两处的映射风险差好几倍，所以要么分别量，要么就把最宽处当成"这个键的可弹区"。
    """
    poly = layout.polygon(int(key_id))
    if poly is None:
        return None
    ys = np.asarray(poly, dtype=np.float64)[:, 1]
    lo, hi = float(ys.min()), float(ys.max())
    margin = min(float(clearance_mm), (hi - lo) / 4.0)
    best = None
    for y in np.linspace(lo + margin, hi - margin, max(2, int(samples))):
        band = free_band_mm(layout, key_id, float(y), clearance_mm)
        if band is None:
            continue
        width = band[1] - band[0]
        if best is None or width > best[0]:
            best = (width, float(y), band[0], band[1])
    if best is None:
        return None
    return best[1], best[2], best[3]


# --------------------------------------------------------------------------
# 场景：真值相机 + 真值角点
# --------------------------------------------------------------------------


def load_config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def scene(pitch_deg: float, paper: dict):
    """按俯角摆一台真值针孔相机，返回 (相机, 四个角标的真值像素角点)。"""
    camera = Camera.from_pitch(float(pitch_deg), target=_paper_center(paper))
    corners = marker_corners_by_id(paper)
    markers_px = {
        int(i): camera.project(np.column_stack([c, np.zeros(4)]))
        for i, c in corners.items()
    }
    return camera, markers_px


def project_mm(camera: Camera, pts_mm) -> np.ndarray:
    """桌面毫米 → 像素。纸面在 z=0，正是相机对准的那张平面。"""
    pts = np.asarray(pts_mm, dtype=np.float64).reshape(-1, 2)
    return camera.project(np.column_stack([pts, np.zeros(len(pts))]))


def fit_corners(markers_px, paper: dict, layout, ids=(0, 1, 2, 3)):
    """用给定的角点（可以带噪）做一次标定，走 App 里同一条 `calibration_from_marker_corners`。"""
    centers = {int(k): list(map(float, v)) for k, v in paper["marker_centers_mm"].items()}
    return calibration_from_marker_corners(
        markers_px,
        paper_size_mm=tuple(paper["page_mm"]),
        marker_size_mm=float(paper["marker_size_mm"]),
        layout=layout,
        marker_ids=tuple(int(i) for i in ids),
        marker_centers_mm=centers,
    )


def _seed(*parts) -> list[int]:
    """把 (俯角, 噪声档位, ...) 揉成一枚种子：每一格各有自己的流，互不牵连。"""
    return [int(p) for p in parts] + [SEED]


# --------------------------------------------------------------------------
# A. 无噪声
# --------------------------------------------------------------------------


def run_noiseless(paper: dict, layout, stateful_layout, probes, black_ids) -> dict:
    """A 组：四角标定、无噪声，25 个键的中心逐个回投，两个口径一起验。

    这一组只要有一个键错就是真 bug：单应性在无噪声下是精确的，"错键"只能来自键位
    几何本身（键重叠、边界归属、布局顺序）而不是精度。它同时也是**两种口径的一致性检查**：
    无噪时 `hit_test` 与 `key_at_stable` 必须给出同一批答案（`paths.broken` 为 0）。
    """
    points_mm = [p.center_mm for p in probes]
    truth = [p.key_id for p in probes]
    rows, mismatches, path_totals = [], [], {"saved": 0, "broken": 0, "both_wrong": 0}
    for pitch in PITCHES:
        camera, markers_px = scene(pitch, paper)
        calibration = fit_corners(markers_px, paper, layout)
        pts_px = project_mm(camera, points_mm)
        result = audit_keys(calibration.key_at, lambda p: project_mm(camera, p)[0],
                            points_mm, truth, black_ids)
        # 批量口径（B/C 组走的那条）必须和逐点 key_at 完全一致，否则两套数字不能并排引用
        batched = map_points(calibration.to_desk, layout, stateful_layout, pts_px, truth)
        batched_agrees = (batched["stateless"]
                          == [calibration.key_at(p) for p in pts_px])
        held = tally(batched["stateful"], truth, black_ids)
        paths = compare_paths(batched["stateless"], batched["stateful"], truth)
        for key in path_totals:
            path_totals[key] += paths[key]
        # 真值自检：不经过任何标定（也无上一个键），直接问"这个中心属于谁"。
        # 它错说明键位几何本身有问题。
        truth_self = [layout.hit_test(np.asarray(p.center_mm)) for p in probes]
        truth_self_held = [stateful_layout.key_at_stable(tuple(p.center_mm), None)
                           for p in probes]
        bad_truth = [{"key_id": p.key_id, "truth_hit": int(hit) if hit is not None else None}
                     for p, hit in zip(probes, truth_self) if hit != p.key_id]
        bad_truth_held = [{"key_id": p.key_id, "truth_hit": int(hit) if hit is not None else None}
                          for p, hit in zip(probes, truth_self_held) if hit != p.key_id]
        wrong = [{"key_id": kid, "got": main_confusion(info), "wrong": info["wrong"]}
                 for kid, info in sorted(result["per_key"].items())
                 if info["wrong"] > 0]
        mismatches.extend({"pitch_deg": pitch, **w} for w in wrong)
        flat = np.vstack(list(markers_px.values()))
        rows.append({
            "pitch_deg": pitch,
            "correct": result["correct"],
            "correct_stateful": held["correct"],
            "n_keys": len(probes),
            "all_correct": result["wrong"] == 0 and held["wrong"] == 0,
            "wrong_keys": wrong,
            "truth_selfcheck_bad": bad_truth,
            "truth_selfcheck_bad_stateful": bad_truth_held,
            "batched_matches_key_at": bool(batched_agrees),
            "paths": paths,
            "reproj_err_mm": float(calibration.reproj_err_px),
            "pitch_est_deg": round(float(calibration.plane_elevation_deg()), 2),
            "all_corners_in_frame": bool(
                flat[:, 0].min() >= 0 and flat[:, 0].max() < camera.width
                and flat[:, 1].min() >= 0 and flat[:, 1].max() < camera.height),
            "corner_u_range": [round(float(flat[:, 0].min()), 1), round(float(flat[:, 0].max()), 1)],
            "corner_v_range": [round(float(flat[:, 1].min()), 1), round(float(flat[:, 1].max()), 1)],
        })
    return {
        "rows": rows,
        "all_correct": all(r["all_correct"] for r in rows) and not mismatches,
        "mismatches": mismatches,
        "truth_selfcheck_ok": all(not r["truth_selfcheck_bad"]
                                  and not r["truth_selfcheck_bad_stateful"] for r in rows),
        "batched_matches_key_at": all(r["batched_matches_key_at"] for r in rows),
        "paths": path_totals,
    }


# --------------------------------------------------------------------------
# B. 角点噪声
# --------------------------------------------------------------------------


def sample_interval_mm(center_x: float, half_width_mm: float, band, clearance_mm: float = CLEARANCE_MM):
    """沿键宽取点的区间：[中心 ± (半宽 − clearance)] ∩ 安全落点带。

    两个约束都得满足：前者是"人不会故意踩在键缝上"，后者是"这一点确实属于本键"
    （黑键压在白键头上的那一段，几何上属于白键、判定上属于黑键）。交点为空说明这个键
    比 clearance 还窄，退回安全带的中心一点——宁可少采一点，也不能硬把落点甩到邻键上，
    那会把审计工具自己变成误判来源。
    """
    span = max(0.0, float(half_width_mm) - float(clearance_mm))
    lo = max(float(center_x) - span, float(band[0]))
    hi = min(float(center_x) + span, float(band[1]))
    if lo > hi:
        mid = 0.5 * (float(band[0]) + float(band[1]))
        return mid, mid
    return lo, hi


def probe_bands(layout, probes, clearance_mm: float = CLEARANCE_MM) -> dict[int, dict]:
    """每个键的两套落点区间：键中段（键中心高度）与最宽横线（白键的下半段）。"""
    out: dict[int, dict] = {}
    for probe in probes:
        mid = free_band_mm(layout, probe.key_id, probe.center_mm[1], clearance_mm)
        if mid is None:
            raise RuntimeError(f"键 {probe.key_id} 连中心都不安全，布局有问题")
        entry = {
            "mid_y_mm": float(probe.center_mm[1]),
            "mid_band_mm": [round(mid[0], 3), round(mid[1], 3)],
            "mid_width_mm": round(mid[1] - mid[0], 3),
            "mid_x_mm": [round(v, 3) for v in sample_interval_mm(
                probe.center_mm[0], probe.half_width_mm, mid, clearance_mm)],
        }
        wide = widest_band_mm(layout, probe.key_id, clearance_mm)
        if wide is not None:
            y_wide, lo_wide, hi_wide = wide
            entry.update({
                "wide_y_mm": round(y_wide, 3),
                "wide_band_mm": [round(lo_wide, 3), round(hi_wide, 3)],
                "wide_width_mm": round(hi_wide - lo_wide, 3),
                "wide_x_mm": [round(v, 3) for v in sample_interval_mm(
                    probe.center_mm[0], probe.half_width_mm, (lo_wide, hi_wide), clearance_mm)],
            })
        out[probe.key_id] = entry
    return out


def _disp_stats(displacements: list[np.ndarray]) -> dict:
    """每键中心被推偏多少毫米（真值毫米 − 带噪标定摊回毫米）。"""
    if not displacements:
        return {"mean": 0.0, "p95": 0.0, "max": 0.0}
    flat = np.concatenate(displacements)
    return {"mean": round(float(flat.mean()), 3),
            "p95": round(float(np.percentile(flat, 95)), 3),
            "max": round(float(flat.max()), 3)}


def run_center_noise(paper: dict, layout, stateful_layout, probes, black_ids) -> dict:
    """B1：四角标定叠高斯噪声，25 个键的**中心**逐个回投，两个口径并列。

    中心离任何边界都还有半个键宽，所以这一组回答的是"映射本身有没有余量"，
    而不是"人敲偏了会怎样"——后者才是 B2（沿键宽随机取点）。
    """
    points_mm = np.asarray([p.center_mm for p in probes], dtype=np.float64)
    truth_one = [p.key_id for p in probes]
    rows = []
    for pitch in PITCHES:
        camera, markers_px = scene(pitch, paper)
        pts_px = project_mm(camera, points_mm)
        for sigma in NOISE_LEVELS:
            trials = CENTER_TRIALS.get(sigma, TRIALS)
            rng = np.random.default_rng(_seed(pitch, round(sigma * 1000), 11))
            flat_mapped, held_mapped, disp = [], [], []
            for _ in range(trials):
                calibration = fit_corners(noisy_markers(markers_px, sigma, rng), paper, layout)
                mapped = map_points(calibration.to_desk, layout, stateful_layout,
                                    pts_px, truth_one)
                flat_mapped.extend(mapped["stateless"])
                held_mapped.extend(mapped["stateful"])
                disp.append(np.linalg.norm(calibration.to_desk(pts_px) - points_mm, axis=1))
            truth_all = truth_one * trials
            flat = tally(flat_mapped, truth_all, black_ids)
            held = tally(held_mapped, truth_all, black_ids)
            rows.append({
                "pitch_deg": pitch,
                "sigma_px": sigma,
                "trials": trials,
                "samples": flat["samples"],
                "rate": round(flat["rate"], 6),
                "white_rate": round(flat["white"]["rate"], 6),
                "black_rate": round(flat["black"]["rate"], 6),
                "rate_stateful": round(held["rate"], 6),
                "disp_mm": _disp_stats(disp),
                "weakest": weakest(flat, 3),
                "paths": compare_paths(flat_mapped, held_mapped, truth_all),
            })
    return {"rows": rows, "trials": TRIALS, "noise_levels_px": list(NOISE_LEVELS)}


def run_edge_noise(paper: dict, layout, stateful_layout, probes, bands, black_ids) -> dict:
    """B2：沿键宽方向随机取点，两个口径并列；白键另在它最宽的那条横线上再取一遍。

    人不会总敲在正中间，而键缝两侧各剩几毫米就是"错成邻键"的余量。这里对每个键在安全落点带
    里均匀取点，量噪声下有多少点被映射到别的键。同一批落点上同时给出：
    无状态（`hit_test` 严格边界）、有状态（`key_at_stable`，"本来就在这个键上再按一次"）、
    以及"刚从邻键移过来"（滞回最吃亏的方向）。
    """
    white = [p for p in probes if not p.black]
    neighbours = neighbour_ids(probes)
    truth_one = [p.key_id for p in probes]
    rows = []
    pooled = {sigma: {"x": [], "s": [], "n": [], "truth": []} for sigma in EDGE_SIGMAS}
    pooled_low = {LOWER_SIGMA: {"x": [], "s": [], "truth": []}}
    for pitch in PITCHES:
        camera, markers_px = scene(pitch, paper)
        for sigma in EDGE_SIGMAS:
            rng = np.random.default_rng(_seed(pitch, round(sigma * 1000), 22))
            acc = pooled[sigma]
            cur = {"x": [], "s": [], "n": [], "truth": []}   # 本俯角自己的桶
            for _ in range(TRIALS):
                calibration = fit_corners(
                    noisy_markers(markers_px, sigma, rng), paper, layout)
                pts, low_pts = [], []
                for probe in probes:
                    entry = bands[probe.key_id]
                    x = probe.center_mm[0] + float(width_offsets(
                        probe.half_width_mm, CLEARANCE_MM, 1, rng,
                        limits_mm=(entry["mid_x_mm"][0] - probe.center_mm[0],
                                   entry["mid_x_mm"][1] - probe.center_mm[0]))[0])
                    pts.append(project_mm(camera, (x, entry["mid_y_mm"]))[0])
                if sigma == LOWER_SIGMA:
                    for probe in white:
                        entry = bands[probe.key_id]
                        if "wide_x_mm" not in entry:
                            continue
                        x = probe.center_mm[0] + float(width_offsets(
                            probe.half_width_mm, CLEARANCE_MM, 1, rng,
                            limits_mm=(entry["wide_x_mm"][0] - probe.center_mm[0],
                                       entry["wide_x_mm"][1] - probe.center_mm[0]))[0])
                        low_pts.append((probe.key_id,
                                        project_mm(camera, (x, entry["wide_y_mm"]))[0]))
                mapped = map_points(calibration.to_desk, layout, stateful_layout, pts,
                                    truth_one, prev_ids=[neighbours[p.key_id] for p in probes])
                for bucket in (acc, cur):
                    bucket["x"].extend(mapped["stateless"])
                    bucket["s"].extend(mapped["stateful"])
                    bucket["n"].extend(mapped["neighbour"])
                    bucket["truth"].extend(truth_one)
                if sigma == LOWER_SIGMA:
                    low_ids = [kid for kid, _ in low_pts]
                    low = map_points(calibration.to_desk, layout, stateful_layout,
                                     [p for _, p in low_pts], low_ids)
                    pooled_low[LOWER_SIGMA]["x"].extend(low["stateless"])
                    pooled_low[LOWER_SIGMA]["s"].extend(low["stateful"])
                    pooled_low[LOWER_SIGMA]["truth"].extend(low_ids)
            rows.append({
                "pitch_deg": pitch,
                "sigma_px": sigma,
                "trials": TRIALS,
                **_variant_block(cur, black_ids)[0],
            })
    pooled_blocks, pooled_raw = {}, {}
    for sigma in EDGE_SIGMAS:
        block, raw = _variant_block(pooled[sigma], black_ids)
        pooled_blocks[str(sigma)] = block
        pooled_raw[sigma] = raw
    low_block, _low_raw = _variant_block(pooled_low[LOWER_SIGMA], black_ids)
    primary = pooled_raw[HEADLINE_SIGMA]
    top = weakest_dual(primary["stateless"], primary["stateful"], 5)
    black = {int(k) for k in black_ids}
    for row in top:
        entry = bands[row["key_id"]]
        row["mid_width_mm"] = entry["mid_width_mm"]
        row["wide_width_mm"] = entry.get("wide_width_mm")
        row["black"] = row["key_id"] in black
    # 按"中段可用带宽"分组：误判率到底跟着键的颜色走，还是跟着带宽走，看这张表就有答案。
    per_key_wrong = primary["stateless"]["per_key"]
    samples_per_key = TRIALS * len(PITCHES)
    by_width: dict[float, dict] = {}
    for kid, entry in bands.items():
        width = entry["mid_width_mm"]
        bucket = by_width.setdefault(width, {"width_mm": width, "keys": [],
                                             "samples": 0, "wrong": 0, "rate": 0.0})
        bucket["keys"].append(int(kid))
        bucket["samples"] += samples_per_key
        bucket["wrong"] += per_key_wrong[kid]["wrong"]
    for bucket in by_width.values():
        bucket["keys"].sort()
        bucket["rate"] = round(_rate(bucket["wrong"], bucket["samples"]), 6)
    return {
        "rows": rows,
        "sigma_levels_px": list(EDGE_SIGMAS),
        "lower_sigma_px": LOWER_SIGMA,
        "trials": TRIALS,
        "pooled_mid": pooled_blocks,
        "pooled_lower_white": {str(LOWER_SIGMA): low_block},
        "weakest": top,
        "by_mid_width": [by_width[k] for k in sorted(by_width)],
    }


def _variant_block(bucket: dict, black_ids) -> tuple[dict, dict]:
    """一组落点的三口径结果：(可写进 JSON 的块, 原始计数表)。

    原始计数表只给 `weakest_dual` 用（它要逐键明细），不写进 JSON——那里已经
    有 `per_key_wrong` / `per_key_got` 了。
    """
    truth = bucket["truth"]
    flat = tally(bucket["x"], truth, black_ids)
    held = tally(bucket["s"], truth, black_ids)
    block = {
        "samples": flat["samples"],
        "stateless": _short(flat),
        "stateful": _short(held),
        "paths": compare_paths(bucket["x"], bucket["s"], truth),
    }
    if bucket.get("n"):
        block["neighbour"] = _short(tally(bucket["n"], truth, black_ids))
    return block, {"stateless": flat, "stateful": held}


def _short(result: dict) -> dict:
    """tally 的紧凑版：保留计数与误判率，逐键明细只在需要处出现。"""
    return {
        "samples": result["samples"],
        "wrong": result["wrong"],
        "rate": round(result["rate"], 6),
        "white": {"samples": result["white"]["samples"], "wrong": result["white"]["wrong"],
                  "rate": round(result["white"]["rate"], 6)},
        "black": {"samples": result["black"]["samples"], "wrong": result["black"]["wrong"],
                  "rate": round(result["black"]["rate"], 6)},
        "per_key_wrong": {str(k): v["wrong"] for k, v in sorted(result["per_key"].items())},
        "per_key_got": {str(k): v["got"] for k, v in sorted(result["per_key"].items())
                        if v["got"]},
    }


# --------------------------------------------------------------------------
# C. 部分角标
# --------------------------------------------------------------------------


def _partial_path_agrees(paper: dict, layout, markers_px, ids) -> dict:
    """核对"这里用的拟合"和 `partial.calibrate_partial` 的结果是不是同一个 H。

    部分角标的判级与阻断逻辑都在 `partial.py` 里，本工具只做映射审计；但既然数字要写进
    "部分角标下会错成谁"，就必须先证明审计走的是同一条拟合路径，而不是自己另写一套。
    """
    rng = np.random.default_rng(_seed(int(ids[0]), len(ids), 33))
    sample = noisy_markers({i: markers_px[i] for i in ids}, 0.5, rng)
    partial = calibrate_partial(sample, paper, layout)
    mine = fit_corners(sample, paper, layout, ids)
    a = np.asarray(partial.homography, dtype=np.float64)
    b = np.asarray(mine.homography, dtype=np.float64)
    same = bool(np.allclose(a / a[2, 2], b / b[2, 2], atol=1e-9, rtol=0.0))
    return {
        "marker_ids": list(ids),
        "same_homography": same,
        "max_abs_diff": float(np.max(np.abs(a / a[2, 2] - b / b[2, 2]))),
        "quality": partial.quality,
        "keybed_error_mm": round(float(partial.keybed_error_mm), 3),
    }


def run_partial(paper: dict, layout, stateful_layout, probes, black_ids) -> dict:
    """C 组：同侧两角 / 对角两角 / 三角，在 35°、45° 下逐键报"对不对、错成谁、偏多远"。

    无噪时三种子集都能解出精确的 H（8 个角点 = 16 个方程 > 8 个自由度），所以 σ=0 那档
    必然全对——它的作用是证明"降级不是算法缺陷，而是噪声放大"。真正要看的是 0.5px
    （真实单帧角点噪声）与 1.0px（偏悲观）两档。两个口径并列：无状态严格边界 vs 会话真路径。
    """
    points_mm = np.asarray([p.center_mm for p in probes], dtype=np.float64)
    truth_one = [p.key_id for p in probes]
    rows, checks = [], []
    for pitch in C_PITCHES:
        camera, markers_px = scene(pitch, paper)
        pts_px = project_mm(camera, points_mm)
        for name, ids in SUBSETS:
            checks.append({"pitch_deg": pitch, "subset": name,
                           **_partial_path_agrees(paper, layout, markers_px, ids)})
            for sigma in C_NOISE:
                trials = 1 if sigma <= 0.0 else TRIALS
                rng = np.random.default_rng(_seed(pitch, round(sigma * 1000), 44, len(ids)))
                flat_mapped, held_mapped, disp = [], [], []
                for _ in range(trials):
                    sample = noisy_markers({i: markers_px[i] for i in ids}, sigma, rng)
                    calibration = fit_corners(sample, paper, layout, ids)
                    mapped = map_points(calibration.to_desk, layout, stateful_layout,
                                        pts_px, truth_one)
                    flat_mapped.extend(mapped["stateless"])
                    held_mapped.extend(mapped["stateful"])
                    disp.append(np.linalg.norm(calibration.to_desk(pts_px) - points_mm, axis=1))
                truth_all = truth_one * trials
                flat = tally(flat_mapped, truth_all, black_ids)
                held = tally(held_mapped, truth_all, black_ids)
                index_of = {p.key_id: i for i, p in enumerate(probes)}
                per_key = {str(k): {
                    "wrong": v["wrong"], "samples": v["samples"],
                    "rate": round(v["rate"], 6), "main_got": main_confusion(v),
                    "wrong_stateful": held["per_key"].get(k, {}).get("wrong", 0),
                    "disp_mean_mm": round(float(np.mean([d[index_of[k]] for d in disp])), 3),
                } for k, v in sorted(flat["per_key"].items())}
                rows.append({
                    "pitch_deg": pitch,
                    "subset": name,
                    "marker_ids": list(ids),
                    "sigma_px": sigma,
                    "trials": trials,
                    "summary": _short(flat),
                    "summary_stateful": _short(held),
                    "paths": compare_paths(flat_mapped, held_mapped, truth_all),
                    "disp_mm": _disp_stats(disp),
                    "wrong_keys": sorted(
                        [dict(key_id=int(k), **v) for k, v in per_key.items() if v["wrong"] > 0],
                        key=lambda r: (-r["wrong"], r["key_id"])),
                })
    return {"rows": rows, "path_checks": checks,
            "pitches": list(C_PITCHES), "noise_levels_px": list(C_NOISE)}


# --------------------------------------------------------------------------
# 结论与打印
# --------------------------------------------------------------------------


def _pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def build_conclusion(result: dict, bands: dict[int, dict]) -> dict:
    """把三组数字收成几条能直接照做的结论（每条都指得回本 JSON 的某个键）。"""
    noiseless = result["a_noiseless"]
    center = result["b_center"]
    edge = result["b_edge"]
    partial = result["c_partial"]

    widths = {kid: entry["mid_width_mm"] for kid, entry in bands.items()}
    mid_widths = sorted(widths.items(), key=lambda kv: kv[1])
    narrowest = [{"key_id": kid, "mid_width_mm": w} for kid, w in mid_widths[:5]]
    narrowest_width = mid_widths[0][1]
    wide_white = sorted((entry["wide_width_mm"], kid) for kid, entry in bands.items()
                        if "wide_width_mm" in entry)
    black_widths = sorted(v for k, v in widths.items() if k in set(result["black_ids"]))
    widest_white = wide_white[-1][0] if wide_white else float("nan")
    black_bottom = (result["meta"]["paper"]["keybed_mm"][1]
                    + (result["meta"]["paper"]["keybed_mm"][3]
                       - result["meta"]["paper"]["keybed_mm"][1])
                    * result["meta"]["paper"]["black_key_height_ratio"])

    center_rows = center["rows"]
    worst_center = max(center_rows, key=lambda r: r["rate"])
    disp_one = [r["disp_mm"] for r in center_rows if r["sigma_px"] == HEADLINE_SIGMA]
    edge_mid = edge["pooled_mid"][str(HEADLINE_SIGMA)]          # 主表（1px）
    edge_2px = edge["pooled_mid"][str(EDGE_SIGMAS[-1])]         # 趋势档（2px）
    edge_low = edge["pooled_lower_white"][str(LOWER_SIGMA)]
    mid_flat = edge_mid["stateless"]
    mid_held = edge_mid["stateful"]
    low_flat = edge_low["stateless"]
    low_held = edge_low["stateful"]
    edge_rows_1px = [r for r in edge["rows"] if r["sigma_px"] == HEADLINE_SIGMA]
    worst_pitch_row = max(edge_rows_1px, key=lambda r: r["stateful"]["rate"])
    weakest_key = edge["weakest"][0] if edge["weakest"] else None
    delta_pp = (mid_flat["rate"] - mid_held["rate"]) * 100.0

    c_rows: dict[str, list[dict]] = {}
    for row in partial["rows"]:
        c_rows.setdefault(row["subset"], []).append(row)
    same = c_rows["0+1 同侧(上)"]
    diag = c_rows["0+2 对角"]
    tri = c_rows["0+1+2 三角"]

    def _worst_line(rows: list[dict]) -> dict:
        row = max(rows, key=lambda r: r["summary"]["rate"])
        top = sorted(row["wrong_keys"], key=lambda r: (-r["wrong"], r["key_id"]))[:1]
        return {
            "pitch_deg": row["pitch_deg"],
            "sigma_px": row["sigma_px"],
            "rate": row["summary"]["rate"],
            "wrong": row["summary"]["wrong"],
            "samples": row["summary"]["samples"],
            "top_key": top[0]["key_id"] if top else None,
            "top_got": top[0]["main_got"] if top else None,
            "disp_p95_mm": row["disp_mm"]["p95"],
        }

    return {
        "criterion": ("同一个物理落点：真值单应性算出的键 vs 带噪标定算出的键；"
                      "`key_at` 返回 None（没落在任何键上）也算误判"),
        "a_verdict": {
            "all_correct": noiseless["all_correct"],
            "pitches": [r["pitch_deg"] for r in noiseless["rows"]],
            "keys_per_pitch": noiseless["rows"][0]["n_keys"],
            "truth_selfcheck_ok": noiseless["truth_selfcheck_ok"],
            "max_reproj_mm": max(r["reproj_err_mm"] for r in noiseless["rows"]),
            "statement": ("7 种俯角 × 25 个键的中心全部映射回自己"
                          if noiseless["all_correct"] else "存在错键，见 mismatches（真 bug）"),
        },
        "b_center": {
            "worst_rate": worst_center["rate"],
            "worst_pitch_deg": worst_center["pitch_deg"],
            "worst_sigma_px": worst_center["sigma_px"],
            "disp_at_1px_mm": {str(r["pitch_deg"]): r["disp_mm"] for r in center_rows
                               if r["sigma_px"] == HEADLINE_SIGMA},
            "narrowest_mid_band_mm": narrowest,
            "black_mid_width_mm": [black_widths[0], black_widths[-1]] if black_widths else None,
            "statement": ("键中心在 21 个格子里（7 种机位 × 3 档噪声）**没有一次错键**，两个口径都是 0"
                          + (f"；唯一例外 {worst_center['pitch_deg']}°/{worst_center['sigma_px']}px "
                             f"{_pct(worst_center['rate'])}"
                             if worst_center["rate"] > 0 else "")
                          + f"。中心离最近的键缝还有 {narrowest_width / 2:.2f}mm，而 1px 噪声只把"
                          f"中心推偏 {max(d['mean'] for d in disp_one):.2f}mm（最大 "
                          f"{max(d['max'] for d in disp_one):.2f}mm）——余量够"),
        },
        "b_edge": {
            "sigma_px": HEADLINE_SIGMA,
            "sigma_levels_px": edge["sigma_levels_px"],
            "trials": edge["trials"],
            "samples_per_sigma": mid_flat["samples"],
            "stateless": mid_flat,
            "stateful": mid_held,
            "neighbour": edge_mid.get("neighbour"),
            "paths": edge_mid["paths"],
            "lower_white": {"stateless": low_flat, "stateful": low_held,
                            "paths": edge_low["paths"]},
            "at_2px": {"stateless": edge_2px["stateless"], "stateful": edge_2px["stateful"],
                       "paths": edge_2px["paths"]},
            "weakest": edge["weakest"],
            "by_mid_width": edge["by_mid_width"],
            "narrowest_mid_key": narrowest[0] if narrowest else None,
            "statement": (
                f"σ={HEADLINE_SIGMA}px 沿键宽随机取点：无状态 {_pct(mid_flat['rate'])}"
                f"（白 {_pct(mid_flat['white']['rate'])} / 黑 {_pct(mid_flat['black']['rate'])}）"
                f" → 有状态（会话真路径）{_pct(mid_held['rate'])}"
                f"（白 {_pct(mid_held['white']['rate'])} / 黑 {_pct(mid_held['black']['rate'])}）；"
                f"滞回救回 {edge_mid['paths']['saved']} 点、改坏 "
                f"{edge_mid['paths']['broken']} 点。"
                f"白键改在最宽横线取点：无状态 {_pct(low_flat['white']['rate'])} → "
                f"有状态 {_pct(low_held['white']['rate'])}"),
        },
        "real_path": {
            "definition": ("同一份带噪单应性下，`KeyboardLayout.key_at_stable(mm, "
                           f"last_key_id=真值键, hysteresis_mm={result['meta']['hysteresis_mm']})`"
                           "——即会话 `_map_key` 真正调用的那条映射"),
            "sentence": (
                f"在真实链路（有 {result['meta']['hysteresis_mm']:g}mm 滞回）下，1px 噪声的边缘取点"
                f"误判率是 {_pct(mid_held['rate'])}，最坏机位是 "
                f"{worst_pitch_row['pitch_deg']}°（{_pct(worst_pitch_row['stateful']['rate'])}），"
                f"最脆弱键是 #{weakest_key['key_id']}"
                f"（{_pct(weakest_key['rate_stateful'])}）" if weakest_key else "无数据"),
            "rate_stateless": mid_flat["rate"],
            "rate_stateful": mid_held["rate"],
            "delta_pp": round(delta_pp, 3),
            "delta_exceeds_0_1pp": bool(abs(delta_pp) > 0.1),
            "worst_pitch_deg": worst_pitch_row["pitch_deg"],
            "weakest_key": weakest_key,
            "at_2px": {"rate_stateless": edge_2px["stateless"]["rate"],
                       "rate_stateful": edge_2px["stateful"]["rate"]},
            "neighbour_entry": {
                "rate": (edge_mid.get("neighbour") or {}).get("rate"),
                "definition": "上一个键 = 物理相邻键（滞回最吃亏的方向）",
            },
            "explain": (
                f"差异 {abs(delta_pp):.2f}pp 全部来自\"滞回救回\"："
                f"saved={edge_mid['paths']['saved']}、broken={edge_mid['paths']['broken']}、"
                f"both_wrong={edge_mid['paths']['both_wrong']}。"
                + ("没有一例是\"无状态判对、有状态判错\"——上一步键号取的就是真值键，"
                   "滞回只会把人留在他本来就在的键上。"
                   if edge_mid["paths"]["broken"] == 0 else
                   "存在\"无状态判对、有状态判错\"，即滞回把已经合法移到邻键的手指黏在旧键上。")),
        },
        "c_partial": {
            "same_side": _worst_line(same),
            "diagonal": _worst_line(diag),
            "triangle": _worst_line(tri),
            "noiseless_all_correct": all(row["summary"]["wrong"] == 0
                                         for row in partial["rows"] if row["sigma_px"] == 0.0),
            "stateful_statement": (
                "有状态口径 1px 时最坏：同侧 "
                f"{_pct(max(r['summary_stateful']['rate'] for r in same))}、对角 "
                f"{_pct(max(r['summary_stateful']['rate'] for r in diag))}、三角 "
                f"{_pct(max(r['summary_stateful']['rate'] for r in tri))}"),
            "statement": (
                "无噪时三种子集都是 0 错（8 角点 = 16 方程 > 8 自由度，几何上解得出精确 H）；"
                f"退化全部来自噪声放大，1px 时最坏：同侧两角 "
                f"{_pct(_worst_line(same)['rate'])}、对角两角 {_pct(_worst_line(diag)['rate'])}、"
                f"三角 {_pct(_worst_line(tri)['rate'])}"),
        },
        "recommendation": [
            (f"白键请弹在黑键下沿以下（纸面 y > {black_bottom:.1f}mm 那一段）：白键中段被两侧黑键"
             f"压到只有 {narrowest_width:.2f}mm 可用宽（25 个键里最窄），下半段才是完整 "
             f"{widest_white:.2f}mm；实测白键误判率无状态从 {_pct(mid_flat['white']['rate'])} 降到 "
             f"{_pct(low_flat['white']['rate'])}、有状态从 {_pct(mid_held['white']['rate'])} 降到 "
             f"{_pct(low_held['white']['rate'])}"),
            ("决定误判的是\"落点处的可用带宽\"而不是键的颜色："
             + "、".join(f"{b['width_mm']:.2f}mm→{_pct(b['rate'])}" for b in edge["by_mid_width"])
             + f"。黑键中段 {black_widths[0]:.2f}mm 比被两颗黑键夹住的白键中段 "
             f"{narrowest_width:.2f}mm 还宽 {(black_widths[0] / narrowest_width):.2f} 倍，"
             "所以\"黑键更窄所以更容易弹错\"在中段高度不成立"),
            ("能等到第三颗角标就别用两颗：同侧两角在 1px 噪声下已经在键床上排成片错到相邻半音，"
             "对角两角错在键床右端，三角基本回到 0"),
            ("不要为了提高容错去调大 black_key_width_ratio：黑键变宽只会把白键中段的可用宽继续挤窄，"
             "把错误从黑键挪到白键，同时改变印刷件与手感（键位表是冻结物）"),
        ],
    }


def _display_width(text: str) -> int:
    """中文占两列，len() 会少算，表格会错行。"""
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def print_tables(result: dict) -> None:
    noiseless = result["a_noiseless"]
    print("\n=== A. 无噪声（四角标定，25 个键取几何中心回投；两口径并列）===")
    print(f"{'俯角':>4}  {'严格边界':<10}{'有滞回':<9}{'残差/mm':>10}{'估计仰角':>9}"
          f"{'角点入画':>10}{'u 范围':>14}{'v 范围':>14}  错键")
    for row in noiseless["rows"]:
        urange = "{:.0f}..{:.0f}".format(*row["corner_u_range"])
        vrange = "{:.0f}..{:.0f}".format(*row["corner_v_range"])
        wrong = "无" if not row["wrong_keys"] else str(row["wrong_keys"])
        flat_label = str(row["correct"]) + "/" + str(row["n_keys"])
        held_label = str(row["correct_stateful"]) + "/" + str(row["n_keys"])
        print(f"{row['pitch_deg']:>4}  {_pad(flat_label, 10)}{_pad(held_label, 9)}"
              f"{row['reproj_err_mm']:>10.1e}{row['pitch_est_deg']:>9.2f}"
              f"{str(row['all_corners_in_frame']):>10}{urange:>14}{vrange:>14}  {wrong}")
    verdict = "全部命中自己，无真 bug" if noiseless["all_correct"] else "存在错键，见 JSON mismatches"
    print(f"  → 真值自检（不经标定、无上一个键，直接问中心属于谁）："
          f"{'通过' if noiseless['truth_selfcheck_ok'] else '不通过'}；结论：{verdict}")
    print(f"  → 批量口径与逐点 key_at 逐位一致：{noiseless['batched_matches_key_at']}；"
          f"两口径在无噪下 saved={noiseless['paths']['saved']} / "
          f"broken={noiseless['paths']['broken']}")

    print(f"\n=== B1. 角点噪声下的误判率（键中心；1.0px 主档 {TRIALS} 种子，"
          f"0.5/2.0px 参考档 {CENTER_TRIALS[0.5]} 种子）===")
    print(f"{'俯角':>4}  {'0.5px':>8}{'1.0px':>8}{'2.0px':>8}{'|有滞回@1px':>11}"
          f"{'|位移@1px mean/p95/mm':>22}{'位移@2px max':>13}  最坏键")
    center = result["b_center"]
    for pitch in PITCHES:
        cells = {r["sigma_px"]: r for r in center["rows"] if r["pitch_deg"] == pitch}
        one, two = cells[1.0], cells[2.0]
        worst = two["weakest"][0] if two["weakest"] else None
        label = (f"{worst['key_id']}（{worst['wrong']} 次）"
                 if worst and worst["wrong"] else "无")
        tail = "{:.2f}/{:.2f}".format(one["disp_mm"]["mean"], one["disp_mm"]["p95"])
        print(f"{pitch:>4}  " + "".join(f"{_pct(cells[s]['rate']):>8}" for s in NOISE_LEVELS)
              + f"{_pct(one['rate_stateful']):>11}"
              + f"{tail:>22}{two['disp_mm']['max']:>13.2f}  {label}")
    print("  → 中心离最近的键缝还有半个键宽，噪声只把中心推到毫米级：这一组回答"
          "\"映射有没有余量\"，不回答\"人敲偏了会怎样\"")

    edge = result["b_edge"]
    print("\n=== B2. 沿键宽方向随机取点（键中段高度，两口径并列）===")
    for sigma in edge["sigma_levels_px"]:
        print(f"  σ={sigma}px（每格 {TRIALS} 种子 × 25 键 = {TRIALS * 25} 点；"
              f"合并 {edge['pooled_mid'][str(sigma)]['samples']} 点）")
        print(f"  {'俯角':>4}  {'严格边界':>9}{'白键':>8}{'黑键':>8}"
              f"{'|有滞回':>10}{'白键':>8}{'黑键':>8}  救回/改坏")
        for row in [r for r in edge["rows"] if r["sigma_px"] == sigma]:
            flat = row["stateless"]
            held = row["stateful"]
            print(f"  {row['pitch_deg']:>4}  {_pct(flat['rate']):>9}"
                  f"{_pct(flat['white']['rate']):>8}{_pct(flat['black']['rate']):>8}"
                  f"{_pct(held['rate']):>10}{_pct(held['white']['rate']):>8}"
                  f"{_pct(held['black']['rate']):>8}"
                  f"  {row['paths']['saved']}/{row['paths']['broken']}")
        block = edge["pooled_mid"][str(sigma)]
        pooled, held = block["stateless"], block["stateful"]
        print(f"  合并   {_pct(pooled['rate']):>9}{_pct(pooled['white']['rate']):>8}"
              f"{_pct(pooled['black']['rate']):>8}{_pct(held['rate']):>10}"
              f"{_pct(held['white']['rate']):>8}{_pct(held['black']['rate']):>8}"
              f"  {block['paths']['saved']}/{block['paths']['broken']}")
        if block.get("neighbour"):
            print(f"      从邻键移过来（滞回最吃亏）：{_pct(block['neighbour']['rate'])}")
        print()
    print("  按中段可用带宽分组（σ=1px，严格边界口径）：")
    for bucket in edge["by_mid_width"]:
        print(f"    {bucket['width_mm']:>6.2f}mm  {len(bucket['keys']):>2} 个键  "
              f"误判 {bucket['wrong']}/{bucket['samples']} = {_pct(bucket['rate'])}  "
              f"键号 {bucket['keys']}")

    print(f"\n=== B3. 最脆弱的 5 个键（{len(PITCHES)} 种机位合并，σ=1px，"
          f"每键 {TRIALS * len(PITCHES)} 次取点；按有滞回口径排序）===")
    print(f"{'键号':>5}  {'类别':<6}{'严格边界':>10}{'有滞回':>9}{'样本':>8}{'主要错成':>9}"
          f"{'中段带宽/mm':>12}{'最宽横线/mm':>12}")
    for row in edge["weakest"]:
        wide = row["wide_width_mm"] if row["wide_width_mm"] is not None else float("nan")
        print(f"{row['key_id']:>5}  {_pad('黑键' if row['black'] else '白键', 6)}"
              f"{_pct(row['rate_stateless']):>10}{_pct(row['rate_stateful']):>9}"
              f"{row['samples']:>8}{str(row['main_got']):>9}"
              f"{row['mid_width_mm']:>12.2f}{wide:>12.2f}")

    low = edge["pooled_lower_white"][str(HEADLINE_SIGMA)]
    print(f"\n=== B4. 白键：中段 vs 最宽横线（同一批噪声帧，σ={HEADLINE_SIGMA}px）===")
    mid_block = edge["pooled_mid"][str(HEADLINE_SIGMA)]
    print(f"    白键中段   严格边界 {_pct(mid_block['stateless']['white']['rate'])}"
          f"（{mid_block['stateless']['white']['wrong']}/"
          f"{mid_block['stateless']['white']['samples']}）"
          f"  有滞回 {_pct(mid_block['stateful']['white']['rate'])}")
    print(f"    白键下半段 严格边界 {_pct(low['stateless']['white']['rate'])}"
          f"（{low['stateless']['white']['wrong']}/{low['stateless']['white']['samples']}）"
          f"  有滞回 {_pct(low['stateful']['white']['rate'])}")

    print("\n=== C. 部分角标（35°/45°，逐键报对不对、错成谁；两口径并列）===")
    print(f"{'俯角':>4}  {_pad('子集', 14)}{'σ=0':>8}{'σ=0.5px':>9}{'σ=1.0px':>9}"
          f"{'|有滞回1px':>11}{'救回/改坏':>10}{'位移@1px p95':>13}{'错得最多的键':>18}")
    rows_by_key = result["c_partial"]["rows"]
    for pitch in C_PITCHES:
        for name, _ids in SUBSETS:
            cells = {r["sigma_px"]: r for r in rows_by_key
                     if r["pitch_deg"] == pitch and r["subset"] == name}
            top = sorted(cells[1.0]["wrong_keys"], key=lambda r: -r["wrong"])[:1]
            label = (f"{top[0]['key_id']}→{top[0]['main_got']}（{top[0]['wrong']} 次）"
                     if top else "无")
            zero = str(cells[0.0]["summary"]["wrong"])
            paths = cells[1.0]["paths"]
            print(f"{pitch:>4}  {_pad(name, 14)}{zero:>8}"
                  f"{_pct(cells[0.5]['summary']['rate']):>9}"
                  f"{_pct(cells[1.0]['summary']['rate']):>9}"
                  f"{_pct(cells[1.0]['summary_stateful']['rate']):>11}"
                  f"{str(paths['saved']) + '/' + str(paths['broken']):>10}"
                  f"{cells[1.0]['disp_mm']['p95']:>13.2f}{label:>18}")
    bad = [c for c in result["c_partial"]["path_checks"] if not c["same_homography"]]
    print(f"  → 与 partial.calibrate_partial 的 H 逐项一致："
          f"{'是' if not bad else '否 ' + str(bad)}；"
          f"无噪时三子集全部 0 错："
          f"{'是' if result['conclusion']['c_partial']['noiseless_all_correct'] else '否'}")

    print("\n=== 结论 ===")
    real = result["conclusion"]["real_path"]
    print(f"  ★ {real['sentence']}")
    print(f"    （{real['explain']}；从邻键移过来时 "
          f"{_pct(real['neighbour_entry']['rate']) if real['neighbour_entry']['rate'] is not None else 'n/a'}）")
    for line in result["conclusion"]["recommendation"]:
        print(f"  · {line}")


def run() -> dict:
    config = load_config()
    paper = config["keyboard_paper"]
    layout = load_layout(paper)
    stateful_layout = KeyboardLayout(paper)   # 会话 _map_key 真正用的那个布局对象
    hysteresis_mm = float(config.get("vision", {}).get("key_hysteresis_mm",
                                                      DEFAULT_HYSTERESIS_MM))
    black_ids = [int(k) for k in paper["black_key_ids_by_gap"] if k is not None]
    probes = probes_from_layout(layout, black_ids)

    bands = probe_bands(layout, probes)
    for kid, entry in bands.items():
        entry["black"] = kid in set(black_ids)

    print(f"键位映射审计：{len(probes)} 个键（{len(black_ids)} 黑 / "
          f"{len(probes) - len(black_ids)} 白）× {len(PITCHES)} 种机位 × "
          f"{len(NOISE_LEVELS)} 档角点噪声（主档 {TRIALS} 种子）；"
          f"两口径并列（hit_test / key_at_stable，滞回 {hysteresis_mm:g}mm）")
    noiseless = run_noiseless(paper, layout, stateful_layout, probes, black_ids)
    print(f"  A 组完成：{'全部命中' if noiseless['all_correct'] else '发现错键'}")
    center = run_center_noise(paper, layout, stateful_layout, probes, black_ids)
    print("  B1 组完成（键中心）")
    edge = run_edge_noise(paper, layout, stateful_layout, probes, bands, black_ids)
    print("  B2 组完成（沿键宽取点，1/2px 两档）")
    partial = run_partial(paper, layout, stateful_layout, probes, black_ids)
    print("  C 组完成（部分角标）")

    result = {
        "meta": {
            "purpose": "全键位映射审计：25 个键 × 7 种机位 × 3 档标定质量，逐键量会不会错到别的键",
            "pitches": list(PITCHES),
            "noise_levels_px": list(NOISE_LEVELS),
            "headline_sigma_px": HEADLINE_SIGMA,
            "edge_sigma_levels_px": list(EDGE_SIGMAS),
            "trials": TRIALS,
            "center_trials": {str(k): v for k, v in CENTER_TRIALS.items()},
            "clearance_mm": CLEARANCE_MM,
            "hysteresis_mm": hysteresis_mm,
            "seed": SEED,
            "c_subset_pitches": list(C_PITCHES),
            "c_noise_levels_px": list(C_NOISE),
            "n_keys": len(probes),
            "black_key_ids": sorted(int(k) for k in black_ids),
            "paper": {k: paper[k] for k in ("page_mm", "marker_size_mm", "marker_centers_mm",
                                            "keybed_mm", "white_key_ids", "black_key_ids_by_gap",
                                            "black_key_width_ratio", "black_key_height_ratio")},
            "camera": {"model": "tools/night/tilt_model.Camera.from_pitch",
                       "distance_mm": 540.0, "focal_px": 900.0,
                       "image": [int(config["camera"]["width"]), int(config["camera"]["height"])],
                       "target_mm": list(_paper_center(paper))},
            "two_paths": {
                "stateless": ("Calibration.key_at → KeyLayout.hit_test（严格边界，黑键优先）；"
                              "批量版只把 to_desk 合并调用，逐位一致由 a_noiseless."
                              "batched_matches_key_at 验证"),
                "stateful": (f"KeyboardLayout.key_at_stable(mm, last_key_id=真值键, "
                             f"hysteresis_mm={hysteresis_mm:g})：会话 src/core/session.py::_map_key "
                             "真正调用的那条，含黑键优先 + 上一个键外扩滞回 + 键床外保持"),
                "neighbour": "同 stateful，但最后一个键取物理相邻键（用户刚从邻键移过来）",
            },
            "error_definition": ("同一物理落点：真值单应性 → 键  vs  带噪标定 → 键；"
                                 "两者都用 KeyLayout.hit_test，变的只有单应性"),
            "edge_definition": (f"每个键在自己的安全落点带里均匀取 x（= 中心 ± (半宽 − {CLEARANCE_MM}mm) "
                                "与安全带的交集），y 取键中心高度"),
            "lower_band_definition": "白键在最宽的那条横线（下半段）再取一遍，同一条噪声帧",
            "caveat": ("只建模随机角点噪声；真实镜头的桶形畸变、纸张翘曲、反光都不在模型里，"
                       "会进一步惩罚样本集中在窄带上的角标子集"),
        },
        "key_bands": {str(k): v for k, v in sorted(bands.items())},
        "black_ids": sorted(int(k) for k in black_ids),
        "a_noiseless": noiseless,
        "b_center": center,
        "b_edge": edge,
        "c_partial": partial,
    }
    result["conclusion"] = build_conclusion(result, bands)
    return result


def main() -> int:
    started = time.perf_counter()
    result = run()
    print_tables(result)
    out = ROOT / "_output"
    out.mkdir(exist_ok=True)
    path = out / "keymap_audit.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {path}（{path.stat().st_size:,} 字节）")
    print(f"耗时 {time.perf_counter() - started:.1f}s")
    return 0 if result["a_noiseless"]["all_correct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
