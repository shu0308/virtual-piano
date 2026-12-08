"""纯几何复核：不依赖手模型，单独验证"投影位移 ∝ cot(俯角)"这条结论。

为什么还要它
------------
晨报的核心结论（旧口径把"垂直下落"测成了"纸面投影位移"，且灵敏度随俯角按 cot 漂移）
是从手模型推出来的。模型难免有建模假设，所以这里用**一个点**重算一遍：

1. 在纸上某点 (x0, y0) 正上方放一个高度 h 的点（就是"指尖"）；
2. 用已知相机把它投影成像素；
3. 用标定单应性把这个像素映射回"桌面毫米"（这正是 `depth_scale_mm` 做的事）；
4. 量出台面偏移 |desk − (x0,y0)|，看它是否等于 h·cot(俯角)。

如果这条关系成立，那么"同一段垂直下落在不同机位被读成不同毫米数"就与手模型无关，
是单目相机 + 平面单应性的几何必然。

用法::

    python -m tools.night.geometry_check
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from tools.night.tilt_model import Camera, paper_calibration

ROOT = Path(__file__).resolve().parents[2]
PITCHES = (90, 75, 60, 45, 35, 25, 15)
HEIGHTS_MM = (2.0, 5.0, 10.0, 20.0, 40.0)


def _key_center(paper: dict) -> tuple[float, float]:
    from src.app.keyboard import KeyboardLayout

    layout = KeyboardLayout(paper)
    key = next(k for k in layout.white_keys if k.key_id == 12)
    return ((key.left + key.right) / 2.0,
            layout.top + (layout.bottom - layout.top) * 0.62)


def main() -> int:
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    paper = config["keyboard_paper"]
    width, height = paper["page_mm"]
    center = (float(width) / 2.0, float(height) / 2.0, 0.0)
    x0, y0 = _key_center(paper)
    rows = []
    print(f"{'俯角':>4} {'高度mm':>7} {'台面偏移mm':>10} {'偏移/高度':>9} {'cot(俯角)':>9} {'比值':>6}")
    for pitch in PITCHES:
        camera = Camera.from_pitch(float(pitch), target=center)
        calibration = paper_calibration(camera, paper)
        cotangent = 1.0 / math.tan(math.radians(pitch)) if pitch < 90 else 0.0
        for h in HEIGHTS_MM:
            pixel = camera.project(np.array([[x0, y0, h]]))[0]
            desk = calibration.to_desk([pixel])[0]
            offset = float(np.hypot(desk[0] - x0, desk[1] - y0))
            ratio = offset / h
            rows.append({
                "pitch_deg": pitch, "height_mm": h,
                "offset_mm": round(offset, 3), "offset_per_mm": round(ratio, 3),
                "cot": round(cotangent, 3),
                "match": round(ratio / cotangent, 3) if cotangent > 1e-9 else None,
            })
            print(f"{pitch:>4} {h:>7.0f} {offset:>10.2f} {ratio:>9.3f} {cotangent:>9.3f} "
                  f"{(ratio / cotangent if cotangent > 1e-9 else float('nan')):>6.2f}")
    out = ROOT / "_output" / "geometry_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
