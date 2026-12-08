"""灵敏度对照：同一个"指尖下落 X 毫米"的敲击，两种深度口径各报多少。

和 `tilt_model.py` 的区别：这里**指节固定**（`pin_tip=False`），位移全部来自关节屈曲，
也就是真实敲击的样子；然后按"实际下落多少毫米"分档（6 / 12 / 20mm），看两种口径的读数
是否随档位单调、是否随俯角漂移。

用法::

    python -m tools.night.sensitivity      # → _output/sensitivity.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools.night.tilt_model import (
    STYLE_CURL, Camera, HandPose, legacy_depth_mm, world_depth_mm,
)

ROOT = Path(__file__).resolve().parents[2]
PITCHES = (90, 75, 60, 45, 35, 25, 15)
TRAVELS = (4.0, 8.0, 12.0, 20.0)   # 指尖相对静止位置实际下落多少毫米
THRESHOLD_MM = 6.0                  # tap_detector 的 press_depth_enter


def _paper_center(paper: dict) -> tuple[float, float, float]:
    """纸面中心（毫米）。合成相机必须对准它，否则纸会偏在画面一角、
    透视被极端放大，测出来的误差全是模型伪影（真实用户会把纸放在画面中间）。"""
    width, height = paper["page_mm"]
    return (float(width) / 2.0, float(height) / 2.0, 0.0)


def _pose(paper: dict, angles, *, pin_tip: bool) -> HandPose:
    from src.app.keyboard import KeyboardLayout

    layout = KeyboardLayout(paper)
    key = next(k for k in layout.white_keys if k.key_id == 12)
    layout_key = ((key.left + key.right) / 2.0,
                  layout.top + (layout.bottom - layout.top) * 0.62)
    pose = HandPose(angles_deg=angles, contact_xy=layout_key, pin_tip=pin_tip,
                    tip_height_mm=45.0)
    tip = pose.world()[8]
    shift = tip[:2] - np.asarray(layout_key)
    return HandPose(angles_deg=angles,
                    contact_xy=(layout_key[0] - shift[0], layout_key[1] - shift[1]),
                    pin_tip=pin_tip, tip_height_mm=45.0)


def _angles_for_travel(paper: dict, travel_mm: float) -> tuple[float, float, float]:
    """在 rest→press 之间二分插值，使指尖相对静止位置正好下落 travel_mm。"""
    rest = np.asarray(STYLE_CURL["rest"], dtype=float)
    press = np.asarray(STYLE_CURL["press"], dtype=float)
    base = _pose(paper, tuple(rest), pin_tip=False)
    base_z = base.world()[8][2]

    def tip_z(fraction: float) -> float:
        angles = tuple(rest + fraction * (press - rest))
        return _pose(paper, angles, pin_tip=False).world()[8][2]

    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2.0
        if base_z - tip_z(middle) < travel_mm:
            low = middle
        else:
            high = middle
    fraction = (low + high) / 2.0
    return tuple(rest + fraction * (press - rest))


def main() -> int:
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    paper = config["keyboard_paper"]
    rest = _pose(paper, tuple(STYLE_CURL["rest"]), pin_tip=False)
    rows = []
    print(f"{'下落mm':>6} {'俯角':>4} {'旧口径mm':>10} {'旧/阈值':>8} "
          f"{'3D口径mm':>10} {'3D/阈值':>8}")
    for travel in TRAVELS:
        angles = _angles_for_travel(paper, travel)
        pressed = _pose(paper, angles, pin_tip=False)
        world = world_depth_mm(pressed.points()) - world_depth_mm(rest.points())
        for pitch in PITCHES:
            camera = Camera.from_pitch(float(pitch), target=_paper_center(paper))
            legacy = legacy_depth_mm(camera, paper, rest, pressed)
            rows.append({
                "travel_mm": travel,
                "pitch_deg": pitch,
                "legacy_mm": round(legacy, 1),
                "world_mm": round(world, 1),
                "legacy_over": bool(legacy >= THRESHOLD_MM),
                "world_over": bool(world >= THRESHOLD_MM),
            })
            print(f"{travel:>6.0f} {pitch:>4} {legacy:>10.1f} "
                  f"{legacy / THRESHOLD_MM:>8.1f} {world:>10.1f} {world / THRESHOLD_MM:>8.1f}")
    out = ROOT / "_output"
    out.mkdir(exist_ok=True)
    (out / "sensitivity.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n阈值 {THRESHOLD_MM}mm；已写入 {out / 'sensitivity.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
