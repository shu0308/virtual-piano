"""ArUco 四角标定：marker 检测 → 单应性 H → 桌面毫米坐标 → 键位命中。

坐标系约定（整套系统只有这一处定义，别处照抄）

    纸面像素 (u, v)：图像坐标，原点左上，y 向下。
    桌面毫米 (x, y)：原点=纸的左上角，x 向右，y 向"使用者一侧"（远离显示器的一侧）。
                     12 键按 x 递增排列，所以 key_id 0 在最左边。

一次标定只对一次相机位置有效。相机被挪动后重投影误差会从 <1 px 跳到 3 px 以上，
把这个数显示在标定页上，比让用户自己猜"有没有歪"可靠得多。

纯 numpy 部分（单应性、误差、键位命中）不依赖 OpenCV，可以脱离摄像头单测；
只有 `detect_markers` / `calibrate_from_image` 需要 opencv-python。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_CV2_HINT = "需要 opencv-python：pip install opencv-python"

# 标定纸四角的 marker ID 约定：0=左上 1=右上 2=右下 3=左下（D 的 paper.py 按此生成）
DEFAULT_MARKER_IDS = (0, 1, 2, 3)


# --------------------------------------------------------------------------
# 纯 numpy 几何
# --------------------------------------------------------------------------


def _as_points(pts) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"点集必须是 (N,2)，收到 {arr.shape}")
    return arr


def apply_homography(H: np.ndarray, pts) -> np.ndarray:
    """把 (N,2) 点通过 3×3 单应性变换到目标平面。"""
    P = _as_points(pts)
    H = np.asarray(H, dtype=np.float64)
    homo = np.hstack([P, np.ones((len(P), 1))])
    out = homo @ H.T
    w = out[:, 2:3]
    if np.any(np.abs(w) < 1e-12):
        raise ValueError("单应性变换后出现 w≈0 的点，输入或 H 退化")
    return out[:, :2] / w


def _normalize_points(pts: np.ndarray):
    """Hartley 归一化：质心移到原点、平均距离缩放到 √2。提升 DLT 数值稳定性。"""
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = np.mean(np.linalg.norm(shifted, axis=1))
    scale = math.sqrt(2.0) / mean_dist if mean_dist > 1e-12 else 1.0
    T = np.array(
        [[scale, 0.0, -scale * centroid[0]], [0.0, scale, -scale * centroid[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return T, shifted * scale


def dlt_homography(src, dst) -> np.ndarray:
    """直接线性变换求 H（dst ≈ H·src），至少 4 组点，返回 (3,3)。"""
    S = _as_points(src)
    D = _as_points(dst)
    if len(S) != len(D):
        raise ValueError("src 与 dst 点数不一致")
    if len(S) < 4:
        raise ValueError("至少需要 4 组对应点")

    Ts, Sn = _normalize_points(S)
    Td, Dn = _normalize_points(D)

    rows = []
    for (x, y), (u, v) in zip(Sn, Dn):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(rows, dtype=np.float64)

    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1]
    Hn = h.reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def reprojection_error(H: np.ndarray, src, dst) -> tuple[float, np.ndarray]:
    """返回 (RMSE, 每个点的残差)。

    注意单位：残差是 `H·src` 与 `dst` 的差，而 `dst` 是**桌面毫米**，
    所以这里的 RMSE 是**毫米**，不是像素。字段名 `reproj_err_px` 是历史遗留。
    """
    D = _as_points(dst)
    proj = apply_homography(H, src)
    residual = np.linalg.norm(proj - D, axis=1)
    rmse = float(np.sqrt(np.mean(residual**2)))
    return rmse, residual


def order_quad(pts) -> np.ndarray:
    """把 4 个点整理成 左上、右上、右下、左下（图像坐标，y 向下）。"""
    P = _as_points(pts)
    if len(P) != 4:
        raise ValueError("order_quad 需要正好 4 个点")
    centroid = P.mean(axis=0)
    angles = np.arctan2(P[:, 1] - centroid[1], P[:, 0] - centroid[0])
    order = np.argsort(angles)
    Q = P[order]
    start = int(np.argmin(Q.sum(axis=1)))  # 最接近左上角的点
    Q = np.roll(Q, -start, axis=0)
    # 保证顺时针（图像坐标下 TL→TR→BR→BL 的叉积为正）
    edge1 = Q[1] - Q[0]
    edge2 = Q[2] - Q[1]
    if edge1[0] * edge2[1] - edge1[1] * edge2[0] < 0:
        Q = np.vstack([Q[0], Q[3], Q[2], Q[1]])
    return Q


def polygon_area(poly) -> float:
    P = _as_points(poly)
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _ensure_ccw(poly: np.ndarray) -> np.ndarray:
    x, y = poly[:, 0], poly[:, 1]
    signed = 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return poly if signed >= 0 else poly[::-1]


def polygon_signed_distance(poly, pt) -> float:
    """点到凸多边形的有符号距离：内部为正，外部为负。键位滞回就靠它。"""
    P = _ensure_ccw(_as_points(poly))
    p = np.asarray(pt, dtype=np.float64)
    best = float("inf")
    for i in range(len(P)):
        a = P[i]
        b = P[(i + 1) % len(P)]
        e = b - a
        length = np.linalg.norm(e)
        if length < 1e-12:
            continue
        cross = e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])
        best = min(best, cross / length)
    return float(best)


def polygon_contains(poly, pt) -> bool:
    return polygon_signed_distance(poly, pt) > 0.0


# --------------------------------------------------------------------------
# 键位
# --------------------------------------------------------------------------


@dataclass
class Key:
    key_id: int
    polygon: np.ndarray  # (4,2) 桌面毫米，顺时针或逆时针皆可

    @property
    def center(self) -> np.ndarray:
        return self.polygon.mean(axis=0)


@dataclass
class KeyLayout:
    """键位几何。真相源应当是 D 的 paper.py 生成的键盘纸参数，这里只是它的镜像。"""

    keys: list[Key]

    def __post_init__(self) -> None:
        self._by_id = {k.key_id: k for k in self.keys}
        if len(self._by_id) != len(self.keys):
            raise ValueError("key_id 重复")

    def __len__(self) -> int:
        return len(self.keys)

    @property
    def key_ids(self) -> list[int]:
        return sorted(self._by_id)

    def polygon(self, key_id: int) -> np.ndarray | None:
        key = self._by_id.get(key_id)
        return None if key is None else key.polygon

    def hit_test(
        self,
        pt_mm,
        last_key_id: int | None = None,
        hysteresis_mm: float = 2.0,
    ) -> int | None:
        """点 → key_id。

        滞回：如果这一点还在上一次命中键的"向外扩 hysteresis_mm"范围内，就保持原键，
        避免指尖压在两个键的边界上来回抖，一条线上刷出一串敲击。
        """
        if last_key_id is not None:
            poly = self.polygon(last_key_id)
            if poly is not None and polygon_signed_distance(poly, pt_mm) > -hysteresis_mm:
                return last_key_id
        for key in self.keys:
            if polygon_contains(key.polygon, pt_mm):
                return key.key_id
        return None

    @staticmethod
    def grid(
        n_keys: int,
        origin_mm=(0.0, 0.0),
        key_w_mm: float = 35.0,
        key_h_mm: float = 120.0,
        gap_mm: float = 0.0,
        key_ids: list[int] | None = None,
    ) -> "KeyLayout":
        """一排平行键（本项目就是这种布局）。x 从左到右递增。"""
        ids = list(range(n_keys)) if key_ids is None else list(key_ids)
        if len(ids) != n_keys:
            raise ValueError("key_ids 长度必须等于 n_keys")
        ox, oy = float(origin_mm[0]), float(origin_mm[1])
        keys = []
        for i, key_id in enumerate(ids):
            x0 = ox + i * (key_w_mm + gap_mm)
            x1 = x0 + key_w_mm
            poly = np.array(
                [[x0, oy], [x1, oy], [x1, oy + key_h_mm], [x0, oy + key_h_mm]],
                dtype=np.float64,
            )
            keys.append(Key(int(key_id), poly))
        return KeyLayout(keys)

    @classmethod
    def from_config(cls, cfg) -> "KeyLayout":
        """从 config/dev.json 的 keys 段构造。支持两种写法：

        显式多边形：
            {"keys": [{"key_id": 0, "polygon_mm": [[x,y], ...]}, ...]}
        栅格：
            {"keys": {"n": 12, "origin_mm": [0,0], "key_w_mm": 35,
                      "key_h_mm": 120, "gap_mm": 0}}
        """
        if isinstance(cfg, list):
            keys = [
                Key(int(item["key_id"]), np.asarray(item["polygon_mm"], dtype=np.float64))
                for item in cfg
            ]
            return cls(keys)
        if not isinstance(cfg, dict):
            raise TypeError("keys 配置必须是 dict 或 list")
        if isinstance(cfg.get("keys"), (dict, list)):
            return cls.from_config(cfg["keys"])
        n = cfg.get("n") or cfg.get("count")
        if not n:
            raise ValueError("keys 配置缺少 n/count，也没有显式的 keys 列表")
        return cls.grid(
            int(n),
            origin_mm=cfg.get("origin_mm", (0.0, 0.0)),
            key_w_mm=float(cfg.get("key_w_mm", 35.0)),
            key_h_mm=float(cfg.get("key_h_mm", 120.0)),
            gap_mm=float(cfg.get("gap_mm", 0.0)),
            key_ids=cfg.get("key_ids"),
        )

    def to_json(self) -> dict:
        return {
            "keys": [
                {"key_id": k.key_id, "polygon_mm": k.polygon.tolist()} for k in self.keys
            ]
        }


# --------------------------------------------------------------------------
# 标定结果
# --------------------------------------------------------------------------


@dataclass
class Calibration:
    homography: np.ndarray  # (3,3) 纸面像素 → 桌面毫米
    paper_size_mm: tuple[float, float] = (420.0, 297.0)  # A3 横向
    reproj_err_px: float = float("nan")
    layout: KeyLayout | None = None
    meta: dict = field(default_factory=dict)

    def to_desk(self, pts_px) -> np.ndarray:
        return apply_homography(self.homography, pts_px)

    def key_at(
        self,
        pt_px,
        last_key_id: int | None = None,
        hysteresis_mm: float = 2.0,
    ) -> int | None:
        if self.layout is None:
            raise RuntimeError("这份标定没有附带键位布局（layout is None）")
        pt_mm = self.to_desk([pt_px])[0]
        return self.layout.hit_test(pt_mm, last_key_id=last_key_id, hysteresis_mm=hysteresis_mm)

    def depth_scale_mm(self, pt_px, image_height: int) -> float:
        """指尖处“图像归一化 y 的 1 个单位”对应多少毫米。

        为什么需要它：
        - 敲击检测用的是归一化坐标的纵向深度（手指下压多少）。同一个 0.02 的深度，
          在画面近处可能是 3mm，在画面远处可能是 12mm，固定阈值必然一边太灵敏、
          一边太迟钝。
        - 相机斜放时，纸面上下两侧的“每像素多少毫米”也不同。
        这里直接问单应性：把指尖点往下挪 1 个像素，看它落在桌面上走了多少毫米，
        再乘画面高度，就得到“每归一化 y 单位对应的毫米数”。越靠近相机数值越大，
        检测器据此把深度换算成毫米，阈值就能全画面统一。
        """
        p = np.asarray(pt_px, dtype=np.float64).reshape(1, 2)
        q = p + np.array([[0.0, 1.0]], dtype=np.float64)
        desk = self.to_desk(np.vstack([p, q]))
        mm_per_px = float(np.linalg.norm(desk[1] - desk[0]))
        scale = mm_per_px * max(1.0, float(image_height))
        # 单应性在极端角度/异常点上可能给出离谱值，兜底到经验值 400mm/单位
        if not math.isfinite(scale) or scale <= 1.0:
            return 400.0
        return float(min(5000.0, max(50.0, scale)))

    @property
    def reproj_err_mm(self) -> float:
        """标定残差（毫米）。`reproj_err_px` 是历史字段名，单位其实是毫米。"""
        return float(self.reproj_err_px)

    def plane_elevation_deg(self, center_mm=None, span_mm: float = 6.0) -> float:
        """相机相对纸面的**仰角**（度）：90° = 正俯视，0° = 与纸面平行。

        为什么需要它：用“指尖在纸面上的投影位移”估计敲击深度时，这个位移正比于
        `cot(仰角)`——机位越斜放大越多（`tools/night/sensitivity.py` 实测 90°→15° 放大 13 倍）。
        乘回 `tan(仰角)` 就能还原成“真实的垂直下落”，这是不必依赖 3D 世界坐标的替代方案。

        估计方法：在纸面中心取一个小邻域，比较“沿纸面 x 走 1mm 在图像上走多少像素”与
        “沿纸面 y 走 1mm 走多少像素”。无翻滚时竖直方向的前缩短缩正好是 cos(仰角)，
        所以 `仰角 = arccos(竖直像素尺度 / 水平像素尺度)`。
        """
        if center_mm is None:
            center_mm = (self.paper_size_mm[0] / 2.0, self.paper_size_mm[1] / 2.0)
        inverse = np.linalg.inv(np.asarray(self.homography, dtype=np.float64))
        cx, cy = float(center_mm[0]), float(center_mm[1])
        origin = apply_homography(inverse, [[cx, cy]])[0]
        along_x = apply_homography(inverse, [[cx + span_mm, cy]])[0]
        along_y = apply_homography(inverse, [[cx, cy + span_mm]])[0]
        horizontal = float(np.linalg.norm(along_x - origin)) / span_mm
        vertical = float(np.linalg.norm(along_y - origin)) / span_mm
        if not (np.isfinite(horizontal) and np.isfinite(vertical)) or horizontal <= 1e-9:
            return 60.0
        ratio = float(np.clip(vertical / horizontal, 0.0, 1.0))
        return float(math.degrees(math.asin(ratio)))

    @property
    def is_healthy(self) -> bool:
        """残差 < 3mm（约 1/8 键宽）才算标定成功，超过就提示重摆纸/重标。"""
        return bool(np.isfinite(self.reproj_err_px) and self.reproj_err_px < 3.0)

    def save(self, path: str | Path) -> None:
        payload = {
            "homography": np.asarray(self.homography, dtype=float).tolist(),
            "paper_size_mm": list(map(float, self.paper_size_mm)),
            "reproj_err_px": float(self.reproj_err_px),
            "layout": None if self.layout is None else self.layout.to_json(),
            "meta": self.meta,
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        layout = None
        if payload.get("layout"):
            layout = KeyLayout.from_config(payload["layout"])
        return cls(
            homography=np.asarray(payload["homography"], dtype=np.float64),
            paper_size_mm=tuple(payload.get("paper_size_mm", (420.0, 297.0))),
            reproj_err_px=float(payload.get("reproj_err_px", float("nan"))),
            layout=layout,
            meta=payload.get("meta", {}),
        )


def calibration_from_marker_corners(
    markers: dict[int, np.ndarray],
    paper_size_mm=(420.0, 297.0),
    marker_inset_mm: float = 20.0,
    marker_size_mm: float = 40.0,
    layout: KeyLayout | None = None,
    marker_ids=DEFAULT_MARKER_IDS,
    extra_meta: dict | None = None,
    marker_centers_mm: dict[int, list[float]] | None = None,
) -> Calibration:
    """4 个 marker 的角点 → 标定结果。

    用 16 个角点做最小二乘，而不是 4 个中心点：4 点解 8 个自由度是恰好定解，
    重投影误差恒为 0，那个数没有意义。16 点有冗余，算出来的才是真的误差。
    """
    missing = [i for i in marker_ids if i not in markers]
    if missing:
        raise ValueError(f"缺少角标 {missing}（画面里只找到 {sorted(markers)}）")

    src = np.vstack(
        [np.asarray(markers[i], dtype=np.float64).reshape(4, 2) for i in marker_ids]
    )
    if marker_centers_mm is None:
        dst = marker_corners_mm(paper_size_mm, marker_inset_mm, marker_size_mm, marker_ids)
    else:
        centers = np.asarray([marker_centers_mm[i] for i in marker_ids], dtype=float)
        half = marker_size_mm / 2
        offsets = np.asarray([[-half, -half], [half, -half], [half, half], [-half, half]])
        dst = (centers[:, None, :] + offsets).reshape(-1, 2)

    H = dlt_homography(src, dst)
    rmse, residual = reprojection_error(H, src, dst)

    meta = {
        "marker_ids": list(marker_ids),
        "marker_inset_mm": float(marker_inset_mm),
        "marker_size_mm": float(marker_size_mm),
        "residual_px": [float(r) for r in residual],
        "n_points": int(len(src)),
    }
    if extra_meta:
        meta.update(extra_meta)

    return Calibration(
        homography=H,
        paper_size_mm=(float(paper_size_mm[0]), float(paper_size_mm[1])),
        reproj_err_px=rmse,
        layout=layout,
        meta=meta,
    )


# --------------------------------------------------------------------------
# OpenCV 相关（只在真正检测 marker 时才需要）
# --------------------------------------------------------------------------


def _load_cv2():
    try:
        import cv2  # noqa: PLC0415

        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(_CV2_HINT) from exc


def detect_markers(bgr, dictionary: str = "DICT_6X6_250") -> dict[int, np.ndarray]:
    """检测图中的 ArUco marker，返回 {id: (4,2) 图像像素角点}。"""
    cv2 = _load_cv2()
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("当前 opencv 没带 aruco 模块，请装 opencv-contrib-python")
    dict_id = getattr(cv2.aruco, dictionary, None)
    if dict_id is None:
        raise ValueError(f"未知字典 {dictionary}")
    params = cv2.aruco.DetectorParameters()
    # 标定精度的关键：默认角点只精确到整像素，映射到键位会差 1~2mm。
    # 打开亚像素角点细化 + 更细的自适应阈值步长，让单帧角点也足够稳。
    # （键宽只有约 23.5mm，1~2mm 已经接近 10% 键宽，是"落点不准"的直接来源之一。）
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 30
    params.cornerRefinementMinAccuracy = 0.01
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshWinSizeStep = 3
    params.minMarkerPerimeterRate = 0.02
    params.maxMarkerPerimeterRate = 4.0
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dict_id), params)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {
        int(i): np.asarray(c, dtype=np.float64).reshape(4, 2)
        for i, c in zip(ids.reshape(-1), corners)
    }


def marker_corners_mm(
    paper_size_mm=(420.0, 297.0),
    marker_inset_mm: float = 20.0,
    marker_size_mm: float = 40.0,
    ids=DEFAULT_MARKER_IDS,
) -> np.ndarray:
    """四个 marker 的 16 个角点在纸面毫米下的理论位置，顺序与 OpenCV 一致。

    OpenCV 返回的 marker 角点顺序，是以"marker 正着看"为参照的
    左上、右上、右下、左下（顺时针）。这里按同一约定生成理论坐标，
    一一对应之后，重投影误差才是真的误差（16 个点做最小二乘，有冗余），
    而不是 4 个点硬拟合出来的 0。
    """
    w, h = map(float, paper_size_mm)
    inset, s = float(marker_inset_mm), float(marker_size_mm)
    if inset + s > min(w, h) / 2:
        raise ValueError("marker 尺寸/内缩过大，纸放不下四个角标")

    # 每个角标的外接框 (x0, y0)，按 ID 顺序：左上、右上、右下、左下
    boxes = {
        ids[0]: (inset, inset),
        ids[1]: (w - inset - s, inset),
        ids[2]: (w - inset - s, h - inset - s),
        ids[3]: (inset, h - inset - s),
    }
    out = []
    for marker_id in ids:
        x0, y0 = boxes[marker_id]
        out.extend(
            [
                [x0, y0],
                [x0 + s, y0],
                [x0 + s, y0 + s],
                [x0, y0 + s],
            ]
        )
    return np.asarray(out, dtype=np.float64)


def merge_marker_corners(
    samples: list[dict[int, np.ndarray]],
    marker_ids=DEFAULT_MARKER_IDS,
) -> dict[int, np.ndarray]:
    """把多帧的 marker 角点逐点取中值，返回融合后的角点。

    单帧标定只要有一帧角点抖了 1~2px，整张纸的映射就跟着偏；连续采 8~12 帧取中值，
    可以同时压掉随机噪声和偶发的单帧误检（中值对离群值不敏感）。
    """
    merged: dict[int, np.ndarray] = {}
    for marker_id in marker_ids:
        stack = [
            np.asarray(sample[marker_id], dtype=np.float64).reshape(4, 2)
            for sample in samples
            if marker_id in sample
        ]
        if not stack:
            continue
        merged[int(marker_id)] = np.median(np.stack(stack, axis=0), axis=0)
    return merged


def marker_centers(markers: dict[int, np.ndarray], ids=DEFAULT_MARKER_IDS) -> np.ndarray:
    missing = [i for i in ids if i not in markers]
    if missing:
        raise ValueError(f"缺少角标 {missing}（画面里只找到 {sorted(markers)}）")
    return np.vstack([np.asarray(markers[i], dtype=np.float64).mean(axis=0) for i in ids])


def calibrate_from_image(
    image_path: str | Path,
    paper_size_mm=(420.0, 297.0),
    marker_inset_mm: float = 20.0,
    marker_size_mm: float = 40.0,
    layout: KeyLayout | None = None,
    dictionary: str = "DICT_6X6_250",
    marker_ids=DEFAULT_MARKER_IDS,
) -> Calibration:
    """用一张照片完成标定（不需要摄像头）。"""
    cv2 = _load_cv2()
    img = cv2.imread(str(image_path))
    if img is None:
        raise RuntimeError(f"读不到图片：{image_path}")
    markers = detect_markers(img, dictionary=dictionary)
    h, w = img.shape[:2]
    return calibration_from_marker_corners(
        markers,
        paper_size_mm=paper_size_mm,
        marker_inset_mm=marker_inset_mm,
        marker_size_mm=marker_size_mm,
        layout=layout,
        marker_ids=marker_ids,
        extra_meta={"image_size": [int(w), int(h)], "dictionary": dictionary},
    )
