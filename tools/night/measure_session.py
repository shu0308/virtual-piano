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


def _pose(paper: dict, angles, *, tip_height: float) -> HandPose:
    layout = KeyboardLayout(paper)
    key = next(k for k in layout.white_keys if k.key_id == KEY_ID)
    target = np.array([(key.left + key.right) / 2.0,
                       layout.top + (layout.bottom - layout.top) * 0.62])
    pose = HandPose(angles_deg=angles, contact_xy=(float(target[0]), float(target[1])),
                    tip_height_mm=tip_height)
    tip = pose.world()[8]
    shift = tip[:2] - target
    return HandPose(angles_deg=angles,
                    contact_xy=(float(target[0] - shift[0]), float(target[1] - shift[1])),
                    tip_height_mm=tip_height)


def _frames(paper, camera, *, hover: int, tap: bool, with_world: bool, seed: int):
    rng = np.random.default_rng(seed)
    rest = _pose(paper, STYLE_CURL["rest"], tip_height=45.0)
    press = _pose(paper, STYLE_CURL["press"], tip_height=1.0)
    dt, t = 1.0 / 30.0, 0.05
    out = []
    for _ in range(hover):
        out.append((rest, t))
        t += dt
    if tap:
        for _ in range(2):
            out.append((press, t))
            t += dt
        out.append((rest, t))
        t += dt
    frames = []
    for pose, ts in out:
        world_mm = pose.world()
        image = to_image(world_mm, camera)
        image[:, 0] += rng.normal(0.0, IMAGE_NOISE_PX / camera.width, size=21)
        image[:, 1] += rng.normal(0.0, IMAGE_NOISE_PX / camera.height, size=21)
        world = None
        if with_world:
            world = to_hand_local(world_mm) + rng.normal(
                0.0, WORLD_NOISE_MM / 1000.0, size=(21, 3))
        frames.append(VisionHandFrame(ts=ts, hands=[
            VisionHand(image.astype(np.float32), "Right", score=0.95, world=world)]))
    return frames


def _run(paper, config, camera, *, hover, tap, with_world, seed=SEED):
    synth = _Synth()
    session = PianoSession(config, synth, NoteTrack(), paper_calibration(camera, paper))
    for frame in _frames(paper, camera, hover=hover, tap=tap, with_world=with_world, seed=seed):
        session.process(frame, camera.width, camera.height)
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
    print(f"{'俯角':>4} {'旧:悬停误触':>10} {'新:悬停误触':>10} "
          f"{'旧:敲击命中':>10} {'新:敲击命中':>10}")
    for pitch in PITCHES:
        camera = Camera.from_pitch(float(pitch))
        legacy_hover = _run(paper, config, camera, hover=60, tap=False, with_world=False)
        world_hover = _run(paper, config, camera, hover=60, tap=False, with_world=True)
        legacy_tap = _run(paper, config, camera, hover=60, tap=True, with_world=False)
        world_tap = _run(paper, config, camera, hover=60, tap=True, with_world=True)
        rows.append({
            "pitch_deg": pitch,
            "legacy_hover_taps": len(legacy_hover),
            "world_hover_taps": len(world_hover),
            "legacy_tap_ok": [k for k, _ in legacy_tap] == [KEY_ID],
            "world_tap_ok": [k for k, _ in world_tap] == [KEY_ID],
            "legacy_tap_events": len(legacy_tap),
            "world_tap_events": len(world_tap),
        })
        print(f"{pitch:>4} {len(legacy_hover):>10} {len(world_hover):>10} "
              f"{str([k for k, _ in legacy_tap] == [KEY_ID]):>10} "
              f"{str([k for k, _ in world_tap] == [KEY_ID]):>10}")
    out = ROOT / "_output"
    out.mkdir(exist_ok=True)
    (out / "session_compare.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out / 'session_compare.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
