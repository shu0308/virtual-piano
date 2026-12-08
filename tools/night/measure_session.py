"""对照实验：同一批合成敲击，旧口径（图像纵坐标） vs 新口径（3D 世界坐标）。

输出一张表，直接进晨报：

    俯角 | 悬停2秒的误触发次数 | 真敲击是否命中 | 悬停时深度估计的标准差
         | 旧 / 新            | 旧 / 新        | 旧 / 新

用法::

    python -m tools.night.measure_session
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.app.keyboard import KeyboardLayout
from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.depth import PalmDepthEstimator
from src.core.vision.smooth import VisionSmoother
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame
from tools.night.tilt_model import (
    STYLE_CURL, Camera, HandPose, paper_calibration, to_hand_local, to_image,
)

ROOT = Path(__file__).resolve().parents[2]
PITCHES = (90, 75, 60, 45, 35, 25, 15)
KEY_ID = 12
IMAGE_NOISE_PX = 1.5
WORLD_NOISE_MM = 1.0
SEED = 20261208


class _Clock:
    started = True

    def now(self) -> float:
        return 0.0


class _Synth:
    def __init__(self) -> None:
        self.clock = _Clock()
        self.played: list[tuple[int, float]] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.played.append((key_id, velocity))


def _key_center(paper: dict) -> np.ndarray:
    layout = KeyboardLayout(paper)
    key = next(k for k in layout.white_keys if k.key_id == KEY_ID)
    return np.array([(key.left + key.right) / 2.0,
                     layout.top + (layout.bottom - layout.top) * 0.62])


def _hand_at(paper: dict, angles, contact: np.ndarray) -> HandPose:
    """摆一只手，让**这一姿态**的食指指尖正好落在 contact（手会随姿态微调）。

    只用于建立"悬停姿态"与"触底姿态"的对应关系；真实敲击时手是固定的，
    位移全部来自手指屈曲，见 _frames。
    """
    pose = HandPose(angles_deg=angles, contact_xy=(float(contact[0]), float(contact[1])),
                    pin_tip=False)
    tip = pose.world()[8]
    shift = tip[:2] - contact
    return HandPose(angles_deg=angles,
                    contact_xy=(float(contact[0] - shift[0]), float(contact[1] - shift[1])),
                    pin_tip=False)


def _press_angles(paper: dict, travel_mm: float = 20.0):
    """在 rest→press 之间插值，使指尖相对静止位置正好下落 travel_mm。"""
    rest = np.asarray(STYLE_CURL["rest"], dtype=float)
    press = np.asarray(STYLE_CURL["press"], dtype=float)
    contact = _key_center(paper)
    base_z = _hand_at(paper, tuple(rest), contact).world()[8][2]
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2.0
        z = _hand_at(paper, tuple(rest + middle * (press - rest)), contact).world()[8][2]
        if base_z - z < travel_mm:
            low = middle
        else:
            high = middle
    fraction = (low + high) / 2.0
    return tuple(rest + fraction * (press - rest))


def _frames(paper, camera, *, hover: int, tap: bool, with_world: bool, seed: int,
            down: int = 4, hold: int = 3, up: int = 4):
    """生成一段真实的敲击轨迹：悬停 → 多帧下压 → 保持 → 回弹 → 悬停。

    关键点：**手只摆一次**（触底姿态的指尖落在键中心），之后位移全部来自手指屈曲。
    早先的实现为了让每一帧的指尖都停在键上，把整只手跟着平移——那会让另外四根
    手指一起动，凭空刷出一串假敲击，结论会被污染。
    """
    rng = np.random.default_rng(seed)
    rest_angles = tuple(STYLE_CURL["rest"])
    press_angles = _press_angles(paper)
    contact = _key_center(paper)
    # 以触底姿态定手的位置：接触点才是"真实落键"，悬停时指尖在它上方略靠前。
    hand = _hand_at(paper, press_angles, contact)

    def pose_at(fraction: float) -> HandPose:
        angles = tuple(r + fraction * (p - r) for r, p in zip(rest_angles, press_angles))
        return HandPose(angles_deg=angles, contact_xy=hand.contact_xy, pin_tip=False)

    plan: list[HandPose] = [pose_at(0.0)] * hover
    if tap:
        plan += [pose_at(f / down) for f in range(1, down + 1)]
        plan += [pose_at(1.0)] * hold
        plan += [pose_at(1 - f / up) for f in range(1, up + 1)]
        plan += [pose_at(0.0)] * 4
    dt, t = 1.0 / 30.0, 0.05
    frames = []
    for pose in plan:
        world_mm = pose.world()
        image = to_image(world_mm, camera)
        image[:, 0] += rng.normal(0.0, IMAGE_NOISE_PX / camera.width, size=21)
        image[:, 1] += rng.normal(0.0, IMAGE_NOISE_PX / camera.height, size=21)
        world = None
        if with_world:
            world = to_hand_local(world_mm) + rng.normal(
                0.0, WORLD_NOISE_MM / 1000.0, size=(21, 3))
        frames.append(VisionHandFrame(ts=t, hands=[
            VisionHand(image.astype(np.float32), "Right", score=0.95, world=world)]))
        t += dt
    return frames


def _paper_center(paper: dict) -> tuple[float, float, float]:
    """纸面中心（毫米）。合成相机必须对准它，否则纸会偏在画面一角、
    透视被极端放大，测出来的误差全是模型伪影（真实用户会把纸放在画面中间）。"""
    width, height = paper["page_mm"]
    return (float(width) / 2.0, float(height) / 2.0, 0.0)


def _run(paper, config, camera, *, hover, tap, with_world, seed=SEED, depth_source=None):
    if depth_source is not None:
        config = dict(config, detector=dict(config.get("detector") or {},
                                           depth_source=depth_source))
    synth = _Synth()
    session = PianoSession(config, synth, NoteTrack(), paper_calibration(camera, paper))
    # 真实链路里 landmark 会先过 One-Euro 平滑（camera_play 里同一套参数），
    # 不接平滑器会把抖动放大成“误触”，结论会失真。
    vcfg = config.get("vision", {})
    smoother = VisionSmoother(
        min_cutoff=float(vcfg.get("x_min_cutoff", 2.5)), beta=float(vcfg.get("x_beta", 8.0)),
        d_cutoff=float(vcfg.get("d_cutoff", 1.0)),
        y_min_cutoff=float(vcfg.get("y_min_cutoff", 10.0)), y_beta=float(vcfg.get("y_beta", 20.0)),
        median_window=int(vcfg.get("median_window", 3)),
        max_step=float(vcfg.get("max_step", 0.18)),
        reset_after_s=float(vcfg.get("reset_after_s", 0.5)),
        hold_s=float(vcfg.get("hold_s", 0.5)))
    for frame in _frames(paper, camera, hover=hover, tap=tap, with_world=with_world, seed=seed):
        session.process(smoother.process(list(frame.hands), frame.ts), camera.width, camera.height)
    return synth.played


def _hover_depth_std(paper, camera, with_world: bool, frames: int = 60) -> float:
    """悬停时“下压深度估计”的标准差（毫米），衡量噪声水平。"""
    rng = np.random.default_rng(SEED + 7)
    rest = _pose(paper, STYLE_CURL["rest"], tip_height=45.0)
    estimator = PalmDepthEstimator(smoothing=0.55)
    values = []
    for index in range(frames):
        world_mm = rest.world()
        image = to_image(world_mm, camera)
        image[:, 0] += rng.normal(0.0, IMAGE_NOISE_PX / camera.width, size=21)
        image[:, 1] += rng.normal(0.0, IMAGE_NOISE_PX / camera.height, size=21)
        world = None
        if with_world:
            world = to_hand_local(world_mm) + rng.normal(
                0.0, WORLD_NOISE_MM / 1000.0, size=(21, 3))
        ts = index / 30.0
        if with_world:
            depths = estimator.depths(world, "Right", ts)
            values.append(depths.get("index", np.nan))
        else:
            calibration = paper_calibration(camera, paper)
            px = image[8, :2] * np.array([camera.width, camera.height])
            values.append(float(px[1]) * 5.0)  # 仅用于给"图像口径"一个同量纲参照
    return float(np.nanstd(values))


def main() -> int:
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    paper = config["keyboard_paper"]
    rows = []
    print(f"{'俯角':>4} | {'悬停误触 旧/校正/3D':>20} | {'敲击命中 旧/校正/3D':>22}")
    for pitch in PITCHES:
        camera = Camera.from_pitch(float(pitch), target=_paper_center(paper))
        legacy_hover = _run(paper, config, camera, hover=60, tap=False, with_world=False,
                            depth_source="image")
        # “几何校正”默认是关的（实测在俯视机位放大抖动），关着的时候它与旧口径完全一致，
        # 不再重复跑一遍，免得表格里出现两列一样的数字。
        correction = bool((config.get("detector") or {}).get("image_depth_correction", False))
        fixed_hover = (_run(paper, config, camera, hover=60, tap=False, with_world=False)
                       if correction else legacy_hover)
        world_hover = _run(paper, config, camera, hover=60, tap=False, with_world=True)
        legacy_tap = _run(paper, config, camera, hover=60, tap=True, with_world=False,
                          depth_source="image")
        fixed_tap = (_run(paper, config, camera, hover=60, tap=True, with_world=False)
                     if correction else legacy_tap)
        world_tap = _run(paper, config, camera, hover=60, tap=True, with_world=True)
        rows.append({
            "pitch_deg": pitch,
            "legacy_hover_taps": len(legacy_hover),
            "fixed_hover_taps": len(fixed_hover),
            "world_hover_taps": len(world_hover),
            "legacy_tap_ok": [k for k, _ in legacy_tap] == [KEY_ID],
            "fixed_tap_ok": [k for k, _ in fixed_tap] == [KEY_ID],
            "world_tap_ok": [k for k, _ in world_tap] == [KEY_ID],
            "legacy_tap_events": len(legacy_tap),
            "fixed_tap_events": len(fixed_tap),
            "world_tap_events": len(world_tap),
        })
        print(f"{pitch:>4} | {len(legacy_hover):>6}/{len(fixed_hover):>6}/{len(world_hover):>6} "
              f"| {str([k for k, _ in legacy_tap] == [KEY_ID]):>6}/"
              f"{str([k for k, _ in fixed_tap] == [KEY_ID]):>7}/"
              f"{str([k for k, _ in world_tap] == [KEY_ID]):>6}")
    out = ROOT / "_output"
    out.mkdir(exist_ok=True)
    (out / "session_compare.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out / 'session_compare.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
