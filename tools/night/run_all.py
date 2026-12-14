"""一键复跑夜间所有验证，并把关键数字打印成一张可核对的摘要。

给"想自己核对一遍"的人（老师/队友/明早的自己）用：

    python -m tools.night.run_all

依次跑：全部单元测试 → 机位扫描 → 灵敏度分档 → 纯几何复核 → 新旧口径端到端对照
→ 角标子集实验 → 全键位映射审计 → 真实画面体检（有录屏才跑）→ 15 页无头渲染
→ 发布物组装 → 按清单校验发布物 → 录屏端到端评测（有录屏才跑），最后打印摘要。
全程不开窗口、不接摄像头、不出声。完整 390MB 的组装不在这里跑（`--no-runtime` 足够验证流程）。

为什么每个实验都在子进程里跑：
    这些工具各自 import cv2/mediapipe、各自建 MediaPipe graph，同进程连跑会互相
    污染（图对象没释放、全局日志句柄被改）。子进程也保证"某一个实验炸了"不会把
    后面的实验和摘要一起带走——失败的实验单独红，其余数字照样能看。

为什么摘要要单独"从 JSON 读回来"：
    摘要里每个数字都能指回 `_output/` 下的某个文件，别人（或换台机器）跑完之后
    可以直接打开那个 JSON 对账。所以摘要不缓存中间值，一律现读现算。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # `python tools/night/run_all.py` 时也要能 import src
    sys.path.insert(0, str(ROOT))

from src.core.build_info import VERSION  # noqa: E402
from tools.night.make_release import PLATFORM_TAG  # noqa: E402

OUT = ROOT / "_output"
RELEASE_CHECK = OUT / "release_check"
# 与 `make_release` 组装出来的目录名一致：校验那一步要指着上一步刚组出来的目录。
RELEASE_DIR = RELEASE_CHECK / f"VirtualPiano-{VERSION}-{PLATFORM_TAG}"

# `Ran 12 tests in 0.34s` —— unittest 把统计写进 stderr，两个流都要看。
RAN_RE = re.compile(r"^Ran (\d+) tests?", re.MULTILINE)


def _run(title: str, args: list[str]) -> tuple[bool, str, float]:
    """跑一个子进程步骤，返回 (是否成功, 合并后的输出, 耗时秒数)。"""
    started = time.perf_counter()
    print(f"\n=== {title} ===", flush=True)
    done = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=str(ROOT),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    elapsed = time.perf_counter() - started
    combined = (done.stdout or "") + (done.stderr or "")
    tail = combined.strip().splitlines()[-4:]
    for line in tail:
        print("   ", line)
    return done.returncode == 0, combined, elapsed


def _tests() -> tuple[int, int, int]:
    """逐文件跑测试，返回 (文件数通过, 文件数失败, 断言总数)。

    `unittest discover` 在 tests/ 没有 `__init__.py` 时根本发现不了用例，
    所以这里按 `test_*.py` 逐文件跑。
    """
    passed = failed = total = 0
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        ok, output, _ = _run(f"测试 {path.name}", [str(path)])
        match = RAN_RE.search(output)
        count = int(match.group(1)) if match else 0
        total += count
        if ok:
            passed += 1
        else:
            failed += 1
            print(f"   [失败] {path.name}（{count} 项）")
    return passed, failed, total


def _video_for_replay() -> Path | None:
    """找一段录屏给 live_check 用。

    夜间没有真人配合，真实画面只能来自之前录下的文件。约定放 `_output/taps_*.mp4`
    （`collect_taps --save-video` 的产物）；有多份时取最大的一份——文件越大覆盖的
    帧越多，统计越有意义。找不到就跳过这一步，而不是硬失败：没录屏不代表代码坏了。
    """
    videos = sorted(OUT.glob("taps_*.mp4"), key=lambda p: p.stat().st_size, reverse=True)
    return videos[0] if videos else None


def _release_build_info() -> tuple[Path, dict] | None:
    """找 `--no-runtime` 组装出来的 `build_info.json`。

    `make_release` 会在 `--out` 下面再套一层 `VirtualPiano-<version>-<platform>/`，
    所以不能直接读 `RELEASE_CHECK / "build_info.json"`。多份时取最新的那份，
    免得比对到上一次组装的旧数字。
    """
    found = sorted(RELEASE_CHECK.glob("*/build_info.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for path in found:
        try:
            return path, json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return None


def _summary(test_total: int, video: Path | None) -> None:
    """从 `_output/` 的 JSON 现读现算，打印一张能逐项对账的摘要。"""
    print("\n" + "=" * 70)
    print("摘要（每个数字都能在 _output/ 下找到对应文件）")
    print("=" * 70)
    print(f"单元测试：{test_total} 项")

    sweeps = json.loads((OUT / "tilt_sweep.json").read_text(encoding="utf-8"))
    legacy = {row["pitch_deg"]: row["legacy_mm"] for row in sweeps}
    world = {row["pitch_deg"]: row["world_mm"] for row in sweeps}
    print(f"机位扫描（同一次 43mm 下落）：旧口径 90°={legacy[90]}mm / 15°={legacy[15]}mm；"
          f"3D 口径 15°/90° 都={world[15]}mm")

    sens = json.loads((OUT / "sensitivity.json").read_text(encoding="utf-8"))
    heavy = [row for row in sens if abs(row["travel_mm"] - 20.0) < 1e-6]
    print("灵敏度（20mm 下落，旧口径读数）：" + "  ".join(
        f"{row['pitch_deg']}°={row['legacy_mm']}mm" for row in heavy))

    geo = json.loads((OUT / "geometry_check.json").read_text(encoding="utf-8"))
    picks = [row for row in geo if abs(row["height_mm"] - 5.0) < 1e-6]
    print("几何复核（h=5mm 的投影偏移 vs cot）：" + "  ".join(
        f"{row['pitch_deg']}°={row['offset_per_mm']:.2f}/{row['cot']:.2f}" for row in picks))

    compare = json.loads((OUT / "session_compare.json").read_text(encoding="utf-8"))
    world_ok = sum(1 for row in compare if row["world_tap_ok"])
    legacy_ok = sum(1 for row in compare if row["legacy_tap_ok"])
    hover = sum(row["world_hover_taps"] for row in compare)
    print(f"端到端对照（{len(compare)} 个机位）：3D 口径敲响 {world_ok}/{len(compare)}、"
          f"旧口径 {legacy_ok}/{len(compare)}；悬停误触发 3D 口径共 {hover} 次")

    partial = json.loads((OUT / "partial_calib.json").read_text(encoding="utf-8"))
    usable = partial["conclusion"]["usable_by_subset"]
    at45 = {name: info["mm_mean_by_pitch"]["45"] for name, info in usable.items()}
    print("角标子集（45° 键中心误差 mm）：" + "  ".join(
        f"{name}={value:.2f}" for name, value in at45.items()))

    keymap_path = OUT / "keymap_audit.json"
    if keymap_path.is_file():
        audit = json.loads(keymap_path.read_text(encoding="utf-8"))
        rows = audit["a_noiseless"]["rows"]
        pooled = audit["b_edge"]["pooled_mid"]["1.0"]
        flat, held = pooled["stateless"], pooled["stateful"]
        part = audit["conclusion"]["c_partial"]
        real = audit["conclusion"]["real_path"]
        worst = " / ".join(str(row["key_id"]) for row in audit["b_edge"]["weakest"][:3])
        print(f"键位映射：四角无噪声 {rows[0]['correct']}/{rows[0]['n_keys']}"
              f"（{len(rows)} 种机位、两口径都是 {audit['a_noiseless']['all_correct']}）；"
              f"1px 噪声沿键宽取点 严格边界 {flat['rate'] * 100:.2f}% → 有滞回 "
              f"{held['rate'] * 100:.2f}%，最脆弱 {worst} 号键")
        print(f"   ★ {real['sentence']}；黑键 {held['black']['rate'] * 100:.2f}% / 白键 "
              f"{held['white']['rate'] * 100:.2f}%；从邻键移过来时 "
              f"{(real['neighbour_entry']['rate'] or 0) * 100:.2f}%；部分角标 1px 最坏 同侧 "
              f"{part['same_side']['rate'] * 100:.2f}% / 对角 {part['diagonal']['rate'] * 100:.2f}%"
              f" / 三角 {part['triangle']['rate'] * 100:.2f}%")

    latency = OUT / "latency_study.json"
    if latency.is_file():
        study = json.loads(latency.read_text(encoding="utf-8"))
        recovery = study["recovery"]
        worst_bias = max(abs(row["bias_ms"]) for row in recovery)
        worst_p95 = max(row["p95_ms"] for row in recovery)
        spikes = {row["false_ratio"]: row for row in study["outliers"]}
        dirty = spikes[0.4]
        few = study["few_samples"]
        print(f"时延标定（注入 0~120ms，各 {study['trials']} 次）：偏差最大 {worst_bias:.2f}ms、"
              f"p95 最大 {worst_p95:.2f}ms；40% 误触时 均值 mae="
              f"{dirty['mean']['mae_ms']:.2f}ms vs 中位数+MAD {dirty['median_mad']['mae_ms']:.2f}ms；"
              f"只敲 3~5 下时给数字 {sum(row['gave_number'] for row in few)}/{sum(row['trials'] for row in few)} 次")

    offline = OUT / "offline_eval.json"
    if video is not None and offline.is_file():
        run = json.loads(offline.read_text(encoding="utf-8"))
        slots = run.get("slot_stability") or {}
        events = (run.get("session") or {}).get("events") or {}
        veto = (run.get("session") or {}).get("shadow_veto") or {}
        gaps = events.get("interval_ms") or {}
        timing = run.get("timing") or {}
        frame = timing.get("frame") or {}
        over = timing.get("over_budget") or {}
        geo = (run.get("session") or {}).get("geometry") or {}
        # 事件数依赖平滑器的中值窗口（第 16 轮把它从 3 改成 1，事件数 17 → 19），
        # 所以这一行必须带上"当时用的是哪个窗口"，否则下一个人拿这个数字比不了。
        window = json.loads((ROOT / "config" / "dev.json").read_text(
            encoding="utf-8"))["vision"]["median_window"]
        print(f"录屏端到端评测（{run['video']['name']}）：{run['decode']['frames']} 帧；"
              f"槽位抖动 {slots.get('churn')} 次（{slots.get('churn_per_s')}/s）、"
              f"手别翻转 {slots.get('handedness_flips')} 次"
              f"（{slots.get('handedness_flips_per_s')}/s）；"
              f"事件 {events.get('total')} 个（间隔中位数 {gaps.get('p50')}ms；"
              f"当前默认 median_window={window}）"
              # P2：事件数是**否决层过滤之后**的数字。带上是开了关、吃掉了多少，
              # 否则下一个人拿这个数字和 §12 的 19 直接比会以为检测退化了。
              + (f"；阴影否决{'开' if veto.get('enabled') else '关'}，"
                 f"另丢掉 {veto.get('vetoed', 0)} 个" if veto else ""))
        print(f"   帧耗时 p50 {frame.get('p50')}ms / p99 {frame.get('p99')}ms，"
              f"超 {(timing.get('budget_ms') or 0):.1f}ms 的帧占 "
              f"{(over.get('ratio') or 0) * 100:.1f}%（{over.get('frames')} 帧）；"
              f"指尖在键床上 {(geo.get('on_keybed_rate') or 0) * 100:.1f}%")
    else:
        print("录屏端到端评测：跳过（_output/ 下没有 taps_*.mp4 录屏）")

    pages = OUT / "pages" / "summary.json"
    if pages.is_file():
        page = json.loads(pages.read_text(encoding="utf-8"))
        checks = page["checks"]
        print(f"无头渲染：{checks['images']} 张，尺寸全部 {page['viewport']['width']}×"
              f"{page['viewport']['height']}={checks['all_viewport_sized']}，"
              f"最暗一张 std={checks['min_std']:.2f}，重投影 {checks['reproj_err_px']}px")

    profile_path = OUT / "frame_profile.json"
    if video is not None and profile_path.is_file():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        rounds = profile.get("rounds") or {}
        stages = rounds.get("stages") or {}
        frame = rounds.get("frame") or {}
        labels = profile.get("stage_labels") or {}
        top = " / ".join(
            f"{labels.get(item['stage'], item['stage']).split('（')[0]} "
            f"{(item['share'] or 0) * 100:.1f}%"
            for item in (rounds.get("hotspots") or []))
        print(f"每帧开销剖析（背靠背 {profile.get('rounds_count')} 次的中位数）："
              f"整帧 p50 {frame.get('p50')}ms / p99 {frame.get('p99')}ms；热点 {top}")
        print(f"  ★ 推理 {(stages.get('infer') or {}).get('share', 0) * 100:.1f}% 是唯一的量级项，"
              f"其余全部加起来 {100 - (stages.get('infer') or {}).get('share', 0) * 100:.1f}%"
              f"（本表只在这台机器这个负载下成立，跨机只引用占比）")

    mic_path = OUT / "mic_study.json"
    if mic_path.is_file():
        study = json.loads(mic_path.read_text(encoding="utf-8"))
        detect = study["detection"]["rows"]
        clean = [row for row in detect if row["snr_db"] >= study["detection"]["min_snr_db"]]
        noisy = [row for row in detect if row["snr_db"] < study["detection"]["min_snr_db"]]
        off = [row for row in study["noise"]["rows"] if row["disabled"]]
        back = [row["recovery_s"] for row in off if row["recovery_s"] is not None]
        sep = study["separation"]
        tone = study["self_tone"]
        print(f"麦克风离线实验（合成音频块 {study['meta']['block']}@{study['meta']['samplerate']}Hz，"
              f"块长 {study['meta']['block_ms']}ms）：SNR ≥ "
              f"{study['detection']['min_snr_db']:.0f}dB 时检出 "
              f"{min(row['rate'] for row in clean) * 100:.0f}%~"
              f"{max(row['rate'] for row in clean) * 100:.0f}%、"
              f"低于它 {max(row['rate'] for row in noisy) * 100:.0f}%；"
              f"底噪 -30/-20dB 自动停用 {len(off)} 档、降回后 {min(back) if back else '-'}s 恢复；"
              f"两下最近可分 {sep['min_gap_ms_all_detected']}ms（refractory "
              f"{sep['refractory_ms']:.0f}ms）；自己琴声只接分析器 {tone['analyzer_onsets_in_attack']} 个起音、"
              f"加融合层补音 {tone['accepted_with_gate']} 个（对照 {tone['accepted_control']} 个）")

    release = _release_build_info()
    if release is not None:
        info_path, info = release
        folder = info_path.parent
        total = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
        count = sum(1 for path in folder.rglob("*") if path.is_file())
        # `file_count`/`bytes` 的口径是"目录合计减 build_info.json 自己"（含清单与说明），
        # 所以两边不等是正常的——把它们分开写，别让下一个人去对一遍还以为是 bug。
        manifest = folder / "MANIFEST.sha256"
        lines = (sum(1 for line in manifest.read_text(encoding="utf-8").splitlines() if line)
                 if manifest.is_file() else 0)
        notes = "有" if (folder / "RELEASE_NOTES.md").is_file() else "缺"
        print(f"发布物组装（--no-runtime）：build_info 记 {info['file_count']} 个文件 / "
              f"{info['bytes']:,} 字节（口径：目录合计减 build_info.json）；"
              f"目录实算 {count} 个 / {total:,} 字节；清单 {lines} 条、说明{notes}")


def main() -> int:
    print("一键复跑：单元测试 → 六组实验 → 渲染 → 发布物组装与校验 → 录屏端到端评测 → 每帧开销剖析")
    started = time.perf_counter()
    passed, failed, test_total = _tests()

    video = _video_for_replay()
    steps: list[tuple[str, list[str]]] = [
        ("机位扫描", ["-m", "tools.night.tilt_model"]),
        ("灵敏度分档", ["-m", "tools.night.sensitivity"]),
        ("纯几何复核", ["-m", "tools.night.geometry_check"]),
        ("新旧口径对照", ["-m", "tools.night.measure_session"]),
        ("角标子集实验", ["-m", "tools.night.partial_calib_study"]),
        ("键位映射审计", ["-m", "tools.night.keymap_audit"]),
        ("时延标定实验", ["-m", "tools.night.latency_study"]),
        # 麦克风辅助敲击（第 30 轮）：纯 numpy 的合成音频块，不开麦克风、不出声。
        ("麦克风离线实验", ["-m", "tools.night.mic_study"]),
        ("无头渲染", ["-m", "tools.night.render_pages"]),
        ("发布物组装", ["-m", "tools.night.make_release", "--no-runtime",
                        "--out", str(RELEASE_CHECK), "--force"]),
        # 组装完立刻按用户会走的那条路复核一遍（只读，3MB 量级，实测 0.68s）：
        # 清单与磁盘对不上时这一步会红，而"组装成功"本身不会红——两者是不同的问题。
        # 完整 390MB 的组装**不放进这里**（--no-runtime 就够验证流程）。
        ("发布物校验", ["-m", "tools.night.make_release", "--verify", str(RELEASE_DIR)]),
    ]
    if video is not None:
        # 录屏只跑 `offline_eval`，**不再跑 `live_check --video`**：后者按墙钟停，
        # 同一段录屏每次覆盖的帧数不同（实测 537~915 帧），检出率因此能漂 14 个百分点，
        # 放进"一键复跑"会让每次的数字都不一样。`offline_eval` 跑全片、给了帧数，
        # 而且帧级指标与它同口径（实测 0.0pp 差），事件级指标只有它有。
        # `live_check` 仍然保留给真机：`live_check --camera 0`。
        steps.append(("录屏端到端评测", ["-m", "tools.night.offline_eval",
                                        "--video", str(video)]))
        # 每帧开销剖析排在对账之后：它跑的是 App 的帧循环（多出绘制/预览两段），
        # 和 offline_eval 的"会话管线"数字不能互相替代，两行并排才看得清各占多少。
        # 这里只取 200 帧的**样片**（第 300~499 帧：这段录屏前 300 帧只有 12.3% 有手，
        # 从第 0 帧截会得到一个比实际便宜的样片），2 轮取中位，机器空闲时整步约 19s
        # （满载时会到 30s 上下，它自己也要跑标定那一遍）——回答"谁占大头"不需要整片；
        # 要正式数字就跑 `--rounds 3` 跑全片（见 §11）。
        steps.append(("每帧开销剖析", ["-m", "tools.night.frame_profile",
                                      "--video", str(video),
                                      "--start-frame", "300",
                                      "--max-frames", "200",
                                      "--rounds", "2"]))

    ok_steps = 0
    for title, args in steps:
        ok, _, _ = _run(title, args)
        ok_steps += 1 if ok else 0

    try:
        _summary(test_total, video)
    except Exception as exc:  # noqa: BLE001 - 摘要读不到产物不该盖掉前面的结论
        print(f"\n[摘要] 读不到某些产物：{type(exc).__name__}: {exc}")

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 70)
    print(f"测试文件 {passed} 通过 / {failed} 失败（共 {test_total} 项）；"
          f"步骤 {ok_steps}/{len(steps)} 通过；总耗时 {elapsed:.1f}s")
    print("=" * 70)
    return 0 if failed == 0 and ok_steps == len(steps) else 1


if __name__ == "__main__":
    raise SystemExit(main())
