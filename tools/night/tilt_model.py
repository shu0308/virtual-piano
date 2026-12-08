"""针孔相机 + 三段指骨手模型：量化"机位角度如何影响敲击深度估计"。

为什么需要这个文件
------------------
群里反馈"斜摄像头影响第一指关节幅度识别，所以要动作特别夸张"。这句话要变成可改的
代码，必须先回答两个问题：
1. 现有的下压深度口径，到底测的是什么？
2. 它随相机俯角怎么变？有没有对它不敏感的替代量？

真机数据本机没有（三份录屏都是 App 录屏/手绘示意，不含原始相机帧），所以这里用
一个**可复算的几何模型**：
- 世界坐标（毫米）：X 向右、Y 远离使用者、Z 向上，纸面在 Z=0；
- 相机：位置 + 俯角（pitch，90°=正俯视），针孔投影；
- 手：腕 + 四根 MCP + 食指三段指骨，用三个关节角描述姿态。

它不还原某个具体摄像头，只保证**几何关系是对的**：垂直下落经投影后的成像位移、
手指蜷曲造成的前缩短缩，都与真实成像一致。因此可以比较三种深度口径的**相对**
稳健性，但不能当真实设备上的精度结论。

用法::

    python -m tools.night.tilt_model          # 打印角度扫描表
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# 手的解剖比例（毫米，成年人量级）。只用于构造模型，绝对数值不影响结论方向。
SEGMENTS_MM = (45.0, 26.0, 21.0)   # 食指：近节 / 中节 / 远节
PALM_LENGTH_MM = 84.0              # 腕 → 食指 MCP
PALM_WIDTH_MM = 62.0               # 食指 MCP → 小指 MCP
KNUCKLE_HEIGHT_MM = 52.0           # 静止时食指 MCP 离纸面的高度

# 两个典型敲击风格（群里说的"动作特别夸张"就是 (b)）：
# (a) 直上直下：靠指关节蜷曲把指尖压到纸面，手背基本不动；
# (b) 整手前下方甩：手背整体下沉并前移，手指几乎不蜷曲。
STYLE_CURL = {"name": "蜷曲下压", "rest": (10.0, 15.0, 10.0), "press": (55.0, 50.0, 30.0),
              "drop_mm": 0.0, "forward_mm": 0.0}
STYLE_SWING = {"name": "整手甩", "rest": (12.0, 16.0, 12.0), "press": (14.0, 18.0, 14.0),
               "drop_mm": 34.0, "forward_mm": 26.0}


def _look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """世界→相机 的旋转矩阵（行为 right/down/forward）。"""
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    norm = np.linalg.norm(right)
    if norm < 1e-9:
        right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
        norm = np.linalg.norm(right)
    right /= norm
    down = np.cross(forward, right)
    return np.vstack([right, down, forward])


@dataclass(frozen=True)
class Camera:
    """针孔相机（世界坐标 → 像素）。"""

    eye: np.ndarray
    target: np.ndarray
    focal_px: float
    width: int = 1280
    height: int = 720

    def project(self, points_mm) -> np.ndarray:
        pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
        cam = (pts - np.asarray(self.eye, float)) @ self.rotation.T
        depth = np.where(np.abs(cam[:, 2]) < 1e-6, 1e-6, cam[:, 2])
        u = self.focal_px * cam[:, 0] / depth + self.width / 2.0
        v = self.focal_px * cam[:, 1] / depth + self.height / 2.0
        return np.column_stack([u, v])

    @property
    def rotation(self) -> np.ndarray:
        return _look_at(np.asarray(self.eye, float), np.asarray(self.target, float))

    def pitch_deg(self) -> float:
        """光轴的俯角：90° = 正俯视，0° = 水平平视。"""
        forward = np.asarray(self.target, float) - np.asarray(self.eye, float)
        forward = forward / np.linalg.norm(forward)
        return math.degrees(math.asin(max(-1.0, min(1.0, -forward[2]))))

    @classmethod
    def from_pitch(cls, pitch_deg: float, distance_mm: float = 540.0,
                   focal_px: float = 900.0, target=(0.0, 60.0, 0.0),
                   width: int = 1280, height: int = 720) -> "Camera":
        """按“俯角 + 距离”摆相机；俯角 90° 时相机在目标点正上方。"""
        pitch = math.radians(pitch_deg)
        target = np.asarray(target, dtype=np.float64)
        offset = np.array([0.0, -distance_mm * math.cos(pitch),
                           distance_mm * math.sin(pitch)])
        return cls(eye=target + offset, target=target, focal_px=focal_px,
                   width=width, height=height)


@dataclass(frozen=True)
class HandPose:
    """一次敲击姿态：三个关节角（度）+ 整手位移（毫米）。"""

    angles_deg: tuple[float, float, float] = STYLE_CURL["rest"]
    hand_drop_mm: float = 0.0
    hand_forward_mm: float = 0.0
    contact_xy: tuple[float, float] = (0.0, 0.0)
    thumb_deg: float = 42.0
    # 只有这根手指在动（单指敲击）。其他手指保持 rest_angles，否则一次敲击会
    # 让四根手指同时越阈，被“手掌下压”规则合并成一个事件，掩盖真实检测结果。
    active_finger: str = "index"
    rest_angles: tuple[float, float, float] = (10.0, 15.0, 10.0)
    # 指尖离纸面的高度（毫米）。悬停约 45mm；敲到底约 0~2mm。
    # 手在竖直方向怎么摆由它决定——否则“关节角变大”会把指尖压到纸面以下，
    # 单应性把负高度的点映射到隔壁键，测出来的键号就是错的。
    tip_height_mm: float = 45.0
    # True：把整只手在竖直方向平移，使指尖恰好到 tip_height（"摆一个悬停姿态"用）；
    # False：不平移，指节固定在 KNUCKLE_HEIGHT_MM（"手指在敲"用，位移全部来自关节角）。
    pin_tip: bool = True

    def points(self) -> dict[str, np.ndarray]:
        """返回腕、四根 MCP、食指 PIP/DIP/TIP 的世界坐标（毫米）。"""
        x, y = self.contact_xy
        base = np.array([x, y + self.hand_forward_mm,
                         KNUCKLE_HEIGHT_MM - self.hand_drop_mm])
        pos = base.copy()
        joints = []
        cumulative = 0.0
        for length, angle in zip(SEGMENTS_MM, self.angles_deg):
            cumulative += math.radians(angle)
            step = np.array([0.0, math.cos(cumulative), -math.sin(cumulative)]) * length
            pos = pos + step
            joints.append(pos.copy())
        pip, dip, tip = joints
        mcp_index = base
        wrist = mcp_index + np.array([0.0, -PALM_LENGTH_MM, 2.0])
        shift = (np.array([0.0, 0.0, self.tip_height_mm - tip[2]]) if self.pin_tip
                 else np.zeros(3))
        return {
            "wrist": wrist + shift,
            "mcp_index": mcp_index + shift,
            "pip_index": pip + shift,
            "dip_index": dip + shift,
            "tip_index": tip + shift,
            "mcp_middle": mcp_index + shift + np.array([-22.0, 12.0, 0.0]),
            "mcp_ring": mcp_index + shift + np.array([-43.0, 4.0, 0.0]),
            "mcp_pinky": mcp_index + shift + np.array([-PALM_WIDTH_MM, -6.0, 0.0]),
        }

    def world(self) -> np.ndarray:
        """完整 21 点世界坐标 (21,3)，顺序与 MediaPipe 一致（毫米）。"""
        base = self.points()
        wrist = base["wrist"]
        out = np.zeros((21, 3), dtype=np.float64)
        out[0] = wrist
        # 四根手指的 MCP 横向位置与指长比例（食指→小指）
        finger_specs = {
            "index": (5, 1.00, 1.00, 0.0, 0.0),
            "middle": (9, 1.10, 1.00, -22.0, 12.0),
            "ring": (13, 1.00, 0.95, -43.0, 4.0),
            "pinky": (17, 0.80, 0.80, -PALM_WIDTH_MM, -6.0),
        }
        for name, (mcp_index, length_scale, curl_scale, dx, dy) in finger_specs.items():
            mcp = base["mcp_index"] + np.array([dx, dy, 0.0])
            out[mcp_index] = mcp
            cumulative = 0.0
            pos = mcp.copy()
            angles = self.angles_deg if name == self.active_finger else self.rest_angles
            for offset, (length, angle) in enumerate(
                    zip(SEGMENTS_MM, angles), start=1):
                cumulative += math.radians(angle * curl_scale)
                step = np.array([0.0, math.cos(cumulative), -math.sin(cumulative)])
                pos = pos + step * length * length_scale
                out[mcp_index + offset] = pos
        # 拇指：从腕侧伸向前下方，4 个点（腕掌关节 → 指尖）
        thumb = math.radians(self.thumb_deg)
        start = wrist + np.array([18.0, 12.0, -2.0])
        direction = np.array([math.sin(thumb) * 0.4, math.cos(thumb), -math.sin(thumb) * 0.8])
        direction /= np.linalg.norm(direction)
        for offset, length in enumerate((26.0, 24.0, 20.0, 18.0), start=1):
            start = start + direction * length
            out[offset] = start
        return out


def to_image(hand_world_mm: np.ndarray, camera: Camera) -> np.ndarray:
    """世界坐标 (21,3) → MediaPipe 风格的归一化图像关键点 (21,3)。

    x/y 归一到 [0,1]，z 用“手部尺度归一化的相对深度”近似（与 MediaPipe 同量级）。
    """
    px = camera.project(hand_world_mm)
    depth = np.linalg.norm(hand_world_mm - camera.eye[None, :], axis=1)
    scale = max(1e-6, float(np.linalg.norm(
        hand_world_mm[5] - hand_world_mm[0]))) * 4.0
    return np.column_stack([
        px[:, 0] / camera.width,
        px[:, 1] / camera.height,
        depth / scale,
    ])


def to_hand_local(hand_world_mm: np.ndarray) -> np.ndarray:
    """世界坐标 → 以手为中心的米制 3D（模拟 MediaPipe 的 hand_world_landmarks）。

    关键点：这一步**不含相机投影**，所以相机怎么摆都不影响它——这正是
    `src/core/vision/depth.py` 能不受机位角度影响的前提。
    """
    pts = np.asarray(hand_world_mm, dtype=np.float64)
    origin = pts[0]
    x_axis = pts[5] - pts[0]
    x_axis /= np.linalg.norm(x_axis)
    z_axis = np.cross(pts[5] - pts[0], pts[17] - pts[0])
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    basis = np.vstack([x_axis, y_axis, z_axis])
    return ((pts - origin) @ basis.T) / 1000.0


def finger_chain_depth(world_mm: np.ndarray, finger: str = "index") -> float:
    """(21,3) 世界坐标下“指尖沿掌面法向低于 MCP”的距离（毫米），用作真值。"""
    idx = {"thumb": 2, "index": 5, "middle": 9, "ring": 13, "pinky": 17}[finger]
    tip = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}[finger]
    a = world_mm[5] - world_mm[0]
    b = world_mm[17] - world_mm[0]
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    return float(abs(np.dot(world_mm[tip] - world_mm[idx], normal)))


def _key_center_mm(paper: dict) -> np.ndarray:
    """键 12 的纸面中心（毫米），作为合成敲击的接触点。"""
    from src.app.keyboard import KeyboardLayout

    layout = KeyboardLayout(paper)
    key = next(k for k in layout.white_keys if k.key_id == 12)
    return np.array([(key.left + key.right) / 2.0,
                     layout.top + (layout.bottom - layout.top) * 0.62])


def _pinned(paper: dict, angles, target: np.ndarray, *, tip_height: float,
            drop: float = 0.0, forward: float = 0.0) -> HandPose:
    """摆一只手，使**这一姿态**的指尖落在 target 上（只有高度随姿态变化）。"""
    pose = HandPose(angles_deg=angles, contact_xy=(float(target[0]), float(target[1])),
                    tip_height_mm=tip_height, hand_drop_mm=drop, hand_forward_mm=forward)
    tip = pose.world()[8]
    shift = tip[:2] - target
    return HandPose(angles_deg=angles,
                    contact_xy=(float(target[0] - shift[0]), float(target[1] - shift[1])),
                    tip_height_mm=tip_height, hand_drop_mm=drop,
                    hand_forward_mm=forward)


def _paper_center(paper: dict) -> tuple[float, float, float]:
    """纸面中心（毫米）：合成相机对准它，避免纸偏在画面一角导致透视被极端放大。"""
    width, height = paper["page_mm"]
    return (float(width) / 2.0, float(height) / 2.0, 0.0)


def palm_normal(points: dict[str, np.ndarray]) -> np.ndarray:
    """掌面法向（世界坐标，统一朝上）。"""
    a = points["mcp_index"] - points["wrist"]
    b = points["mcp_pinky"] - points["wrist"]
    normal = np.cross(a, b)
    normal /= max(1e-9, np.linalg.norm(normal))
    return normal if normal[2] >= 0 else -normal


def world_depth_mm(points: dict[str, np.ndarray]) -> float:
    """3D 口径：指尖沿掌面法向“低于掌面”多少毫米。

    对应 MediaPipe 的 `hand_world_landmarks`（以手为中心的米制 3D）。它不含相机
    投影，因此**不随相机角度变化**；敲击时指尖沿掌面法向下沉，这个量随之增大。
    """
    # 取负号：掌心朝上时指尖在掌面下方，而"下压深度"应当在蜷曲时变大
    return float(-np.dot(points["tip_index"] - points["mcp_index"], palm_normal(points)))


def paper_calibration(camera: Camera, paper: dict):
    """相机像素 → 纸面毫米：把四个角标投影后做 DLT（与 App 里同一条链路）。"""
    from src.core.vision.aruco import calibration_from_marker_corners

    centers = {int(k): np.asarray(v, float) for k, v in paper["marker_centers_mm"].items()}
    half = paper["marker_size_mm"] / 2.0
    offsets = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    markers_px = {}
    for marker_id, center in centers.items():
        corners_mm = np.column_stack([
            center[0] + offsets[:, 0], center[1] + offsets[:, 1], np.zeros(4)])
        markers_px[marker_id] = camera.project(corners_mm)
    return calibration_from_marker_corners(
        markers_px,
        paper_size_mm=paper["page_mm"],
        marker_size_mm=paper["marker_size_mm"],
        marker_ids=tuple(centers),
        marker_centers_mm={k: list(v) for k, v in centers.items()},
    )


def legacy_depth_mm(camera: Camera, paper: dict, rest: HandPose, pressed: HandPose) -> float:
    """复刻现在 tap_detector 的口径：Δv（归一化） × depth_scale_mm。

    与 `src/core/session.py` 完全一致：先把指尖像素经单应性换算成“每归一化 y 多少
    毫米”，再乘图像纵坐标差。注意它实际测的是**指尖在纸面上的投影位移**，
    不是垂直下压深度——这是本次问题的根。
    """
    calibration = paper_calibration(camera, paper)
    px_rest = camera.project(rest.points()["tip_index"][None, :])[0]
    px_press = camera.project(pressed.points()["tip_index"][None, :])[0]
    dv_norm = (px_press[1] - px_rest[1]) / camera.height
    return float(dv_norm * calibration.depth_scale_mm(px_rest, camera.height))


def sweep(paper: dict, pitches=(90, 75, 60, 45, 35, 25, 15), verbose: bool = True):
    """按相机俯角扫描三种口径 × 两种敲击风格。"""
    rows = []
    # 只扫“蜷曲下压”：整手甩（STYLE_SWING）的位移在 3D 口径里本来就看不见
    # （手相对自己没动），它的结论是一条独立的几何事实，不适合与蜷曲放同一张表比。
    for style in (STYLE_CURL,):
        # 指尖始终落在同一个键中心：真实敲击里指尖不会横向扫过键床，
        # 早先的写法让指尖从 85mm 前伸扫到 8mm，测出来的是"划音"而不是"下压"。
        target = _key_center_mm(paper)
        rest = _pinned(paper, tuple(style["rest"]), target, tip_height=45.0)
        pressed = _pinned(paper, tuple(style["press"]), target, tip_height=2.0,
                          drop=style["drop_mm"], forward=style["forward_mm"])
        rest_pts, press_pts = rest.points(), pressed.points()
        depth_rest = world_depth_mm(rest_pts)
        depth_press = world_depth_mm(press_pts)
        truth = (KNUCKLE_HEIGHT_MM - rest_pts["tip_index"][2])  # 指尖实际下落的高度
        truth = float(rest_pts["tip_index"][2] - press_pts["tip_index"][2])
        for pitch in pitches:
            camera = Camera.from_pitch(float(pitch), target=_paper_center(paper))
            legacy = legacy_depth_mm(camera, paper, rest, pressed)
            world = depth_press - depth_rest
            rows.append({
                "style": style["name"],
                "pitch_deg": pitch,
                "legacy_mm": round(legacy, 1),
                "world_mm": round(world, 1),
                "fused_mm": round(max(legacy, world), 1),
                "truth_mm": round(truth, 1),
                "legacy_hit": bool(legacy >= 6.0),
                "world_hit": bool(world >= 6.0),
                "fused_hit": bool(max(legacy, world) >= 6.0),
            })
    if verbose:
        print(f"{'风格':<6}{'俯角':>5}{'旧口径mm':>10}{'旧命中':>7}"
              f"{'3D口径mm':>10}{'3D命中':>7}{'融合mm':>9}{'实际下落mm':>10}")
        for row in rows:
            print(f"{row['style']:<6}{row['pitch_deg']:>5}{row['legacy_mm']:>10.1f}"
                  f"{'命中' if row['legacy_hit'] else '漏检':>7}"
                  f"{row['world_mm']:>10.1f}{'命中' if row['world_hit'] else '漏检':>7}"
                  f"{row['fused_mm']:>9.1f}{row['truth_mm']:>10.1f}")
    return rows


def main() -> int:
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    rows = sweep(config["keyboard_paper"])
    out = ROOT / "_output"
    out.mkdir(exist_ok=True)
    (out / "tilt_sweep.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out / 'tilt_sweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
