"""一键复跑夜间所有验证，并把关键数字打印成一张摘要。

给"想自己核对一遍"的人（老师/队友/明早的自己）用：

    python -m tools.night.run_all

它会依次跑：单元测试 → 机位扫描 → 灵敏度分档 → 纯几何复核 → 新旧口径端到端对照
→ 角标子集实验 → 7 页无头渲染，最后打印摘要。全程不开窗口、不接摄像头、不出声。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "_output"


def _run(title: str, args: list[str]) -> tuple[bool, float]:
    started = time.perf_counter()
    print(f"\n=== {title} ===", flush=True)
    result = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=str(ROOT),
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace")
    elapsed = time.perf_counter() - started
    tail = (result.stdout or "").strip().splitlines()[-3:]
    for line in tail:
        print("   ", line)
    if result.returncode != 0:
        print("   [stderr]", (result.stderr or "").strip().splitlines()[-3:])
    return result.returncode == 0, elapsed


def _tests() -> tuple[int, int]:
    passed = failed = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        ok, _ = _run(f"测试 {path.name}", [str(path)])
        if ok:
            passed += 1
        else:
            failed += 1
    return passed, failed


def _summary() -> None:
    print("\n" + "=" * 66)
    print("摘要（数字来自 _output/ 下的 JSON，可直接核对）")
    print("=" * 66)
    sweeps = json.loads((OUT / "tilt_sweep.json").read_text(encoding="utf-8"))
    legacy = {row["pitch_deg"]: row["legacy_mm"] for row in sweeps}
    world = {row["pitch_deg"]: row["world_mm"] for row in sweeps}
    print(f"机位扫描（同一次 43mm 下落）：旧口径 90°={legacy[90]}mm / 15°={legacy[15]}mm；"
          f"3D 口径 各角度={world[90]}mm")
    sens = json.loads((OUT / "sensitivity.json").read_text(encoding="utf-8"))
    heavy = [row for row in sens if abs(row["travel_mm"] - 20.0) < 1e-6]
    print("灵敏度（20mm 下落）：" + "  ".join(
        f"{row['pitch_deg']}°旧={row['legacy_mm']}mm" for row in heavy))
    geo = json.loads((OUT / "geometry_check.json").read_text(encoding="utf-8"))
    picks = [row for row in geo if abs(row["height_mm"] - 5.0) < 1e-6]
    print("几何复核（h=5mm 的偏移/高度 vs cot）：" + "  ".join(
        f"{row['pitch_deg']}°={row['offset_per_mm']:.2f}/{row['cot']:.2f}" for row in picks))
    partial = json.loads((OUT / "partial_calib.json").read_text(encoding="utf-8"))
    usable = partial["conclusion"]["usable_by_subset"]
    at45 = {name: info["mm_mean_by_pitch"]["45"] for name, info in usable.items()}
    print("角标子集（45° 键中心误差 mm）：" + "  ".join(
        f"{name}={value:.2f}" for name, value in at45.items()))
    real = json.loads((OUT / "real_hand_check.json").read_text(encoding="utf-8"))
    with_world = sum(1 for row in real if row.get("has_world"))
    palms = [row["palm_mm"] for row in real
             if isinstance(row.get("palm_mm"), (int, float))
             and row["palm_mm"] == row["palm_mm"]]
    if palms:
        print(f"真实画面：{with_world}/{len(real)} 帧有世界坐标，掌长 "
              f"{min(palms):.1f}–{max(palms):.1f}mm")
    pages = sorted((OUT / "pages").glob("*.png"))
    print(f"渲染图：{len(pages)} 张 → {OUT / 'pages'}")


def main() -> int:
    print("一键复跑：单元测试 → 四组实验 → 渲染")
    started = time.perf_counter()
    passed, failed = _tests()
    ok_steps = 0
    for title, args in (
        ("机位扫描", ["-m", "tools.night.tilt_model"]),
        ("灵敏度分档", ["-m", "tools.night.sensitivity"]),
        ("纯几何复核", ["-m", "tools.night.geometry_check"]),
        ("新旧口径对照", ["-m", "tools.night.measure_session"]),
        ("角标子集实验", ["-m", "tools.night.partial_calib_study"]),
        ("无头渲染", ["-m", "tools.night.render_pages"]),
    ):
        ok, _ = _run(title, args)
        ok_steps += 1 if ok else 0
    try:
        _summary()
    except Exception as exc:  # noqa: BLE001 - 摘要失败不影响前面的结论
        print(f"\n[摘要] 读不到某些产物：{exc}")
    elapsed = time.perf_counter() - started
    print("\n" + "=" * 66)
    print(f"测试文件 {passed} 通过 / {failed} 失败；实验 {ok_steps}/6 通过；"
          f"总耗时 {elapsed:.1f}s")
    print("=" * 66)
    return 0 if failed == 0 and ok_steps == 6 else 1


if __name__ == "__main__":
    raise SystemExit(main())
