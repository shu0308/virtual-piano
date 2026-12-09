"""第 24 轮：入阈阈值的代价曲线（`press_depth_enter` × `min_down_velocity`）。

要回答的问题
------------
真机用户报"没碰到就响 / 碰到却不响"。第 23 轮已经排除了两件事：

- **纯抖动造不出触发**：越阈要"本帧 ≥ enter 而上一帧 < enter"且速度 ≥ `min_down_velocity`，
  而速度要过两道低通（`depth.py` 的 0.55 平滑 + 检测器的 0.45 低通），一次敲击至少需要
  约 12mm/0.13s 的真实行程（`docs/NIGHT_SHIFT_20261208.md` §20.1）；
- **慢漂导致全哑**是零点层的账，已单独修（`depth_baseline`，默认关）。

剩下最可疑的一条是**阈值的量纲**：我们量的是"指尖相对掌心"的深度，不是"指尖相对纸面"的距离。
手指伸向纸面途中，"相对掌心"就已经在下降了——入阈 6mm 完全可能在**真正接触之前**就满足。
这一轮不去猜哪一帧算"接触"（那要阴影/CNN 那层证据），只把**代价曲线**量出来：enter 从 6 扫到 14，
看事件数在哪个阈值上开始掉、掉的是哪些条目、掉的那些有多"浅"。

为什么必须同时动 exit
---------------------
`press_depth_enter` / `press_depth_exit` 是一对迟滞阈值：enter 决定"按下开始"，exit 决定
"回弹结束"。只抬 enter 会顺带改三件事，其中前两件不是我们想量的：

1. **迟滞带被拉宽**（enter 10 / exit 2.5 = 7.5mm 宽）。一次敲击要回落到 exit 以下才算闭合，
   而 `_handle_idle` 要求 `prev_depth < enter` 才能启动下一次。连击之间手指没完全抬起来
   （停在上一次行程半路）时，第二次按下会被**吞掉**——表现为"越快的连击越容易少音"。
   这是**新的**损伤，会把"阈值代价"和"迟滞代价"混在一起。
2. **基线跟随的死区跟着变宽**。`_handle_idle` 只在 `depth < enter * 0.5` 时用 `baseline_alpha`
   （0.02）慢跟 `rest_y`；enter 从 6 抬到 14，死区从 3mm 变成 7mm，慢漂更容易把读数冻在死区里
   （§20 那个病会被放大）。
3. `_finish_press` 里的 `depth_score = min(1, peak / (enter*2))` 也随 enter 变：同一个物理动作
   在更高的 enter 下拿到更低的置信度，可能撞上 `confidence_threshold`。

所以本工具让 exit 跟着 enter 走：`exit = max(2.5, round(enter*0.42, 1))`。这条规则把迟滞
**比例**钉在默认值的样子（2.5/6.0 ≈ 0.417），只让"门槛高低"这一个变量变；它在 enter=6 时
正好落回出厂默认的 2.5mm（`exit_for_enter` 用测试钉住），所以基线那一格就是**发货时的配置**。

口径与红线
----------
- **不改任何默认值**：`config/dev.json` 一行不动、`tap_detector.py` / `depth.py` 的判定逻辑不碰。
  不同阈值只从**外部传参**构造检测器——走 `PianoSession` 已有的 `config["detector"]` 覆盖路径；
- **跑完整会话管线**：`HandFrame → PianoSession（标定/单应性/键位滞回/3D 深度/敲击状态机/判定）
  → synth.play`。事件从检测器 `_finish_press` 的返回值里取，因为会话输出的
  `src/core/types.py::TapEvent` 不带 `peak_depth`，而这一轮问的正是"峰值深度多深"；
- **只解码一遍**：MediaPipe 侦测 + 平滑那一遍（915 帧）只做一次，把 `HandFrame` 缓存下来，
  21 个格子各用一份**全新的** `PianoSession` 重放同一串帧。检测器是确定性的，所以这与
  "每格重跑整条管线"逐位等价，而耗时从 21 段降到 1 段；
- 不接摄像头、不开窗口、不出声（合成器用 `offline_eval.FrameSink` 的替身）。

用法::

    python -m tools.night.threshold_curve                  # 自动选 _output 里最大的录屏
    python -m tools.night.threshold_curve --video _output/taps_xxx.mp4
    python -m tools.night.threshold_curve --max-frames 300 # 冒烟/快速回归
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 直接 `python tools/night/threshold_curve.py` 时 sys.path[0] 是 tools/night，import src 会失败。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.audio.midi import NoteTrack  # noqa: E402
from src.core.session import PianoSession  # noqa: E402
from src.core.vision.capture import VideoFileCapture  # noqa: E402
from src.core.vision.hands import HandTracker  # noqa: E402
# 分位数、间隔、假时钟、合成器替身、摘要表宽度都与 offline_eval 共用同一份实现：
# 两边的数字要能并排对账，口径就只能有一份。
from tools.night.live_check import _ljust, _num, _smoother_from_config, percentile  # noqa: E402
from tools.night.offline_eval import (  # noqa: E402
    FrameClock, FrameSink, calibrate_from_video, gaps_ms, probe_video,
)

MODEL = ROOT / "models" / "hand_landmarker.task"
OUT = ROOT / "_output"
DEFAULT_JSON = OUT / "threshold_curve.json"
ROUND = 24

# 扫描网格：enter 7 档 × 速度 3 档 = 21 格。6/60 是发货默认，90 是上一版的旧默认
# （§20 提到"门槛从 8mm/90mm/s 放宽"之前的值），40 是"再放宽一档"的对照。
ENTER_GRID = (6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 14.0)
VELOCITY_GRID = (40.0, 60.0, 90.0)
# exit 跟随规则：保持默认迟滞比例（2.5/6.0 ≈ 0.417），并留一条 2.5mm 的下限——
# 再低就会把"手指停在纸面上方 2mm"当成抬起了。
EXIT_RATIO = 0.42
EXIT_FLOOR_MM = 2.5
# 事件"深浅"的分界（毫米）。8mm 是"刚好过 6mm 门槛 + 两帧噪声"的量级：峰值停在这里的
# 事件很可能在接触之前就触发了；12mm 是 §20.1 算出来的"一次真敲击的最小行程"。
SHALLOW_MM = 8.0
DEEP_MM = 12.0
# 事件配对容差（秒）：抬 enter 只会让越阈时刻往后挪，同一次敲击的偏移在一到几帧之内；
# 状态机重切段时偶尔会把相邻两拍并成一次，偏移能到两三百毫秒。0.35s 容忍后者，
# 又不至于把相距 0.5s 的两次独立敲击错配成同一拍。
MATCH_TOL_S = 0.35
DETAIL_DIGITS = 2


# ---------------------------------------------------------------------------
# 一、纯计算层（不碰 cv2 / MediaPipe，单测直接喂人造数据）
# ---------------------------------------------------------------------------

def exit_for_enter(enter: float) -> float:
    """enter → exit：保持默认迟滞比例，并落在 2.5mm 下限上。

    enter=6.0 必须**正好**回到默认的 2.5（`0.42*6=2.52` 四舍五入到 2.52，取一位小数
    才是 2.5），否则基线那一格就不是发货配置，"19 条"这个锚点会对不上。
    """
    return max(EXIT_FLOOR_MM, round(float(enter) * EXIT_RATIO, 1))


def grid_cells(enters=ENTER_GRID, velocities=VELOCITY_GRID) -> list[dict]:
    """生成参数网格（enter 为外层，速度内层）。每格是一份可直接喂给会话的检测参数。"""
    return [
        {
            "press_depth_enter": float(enter),
            "press_depth_exit": exit_for_enter(enter),
            "min_down_velocity": float(velocity),
        }
        for enter in enters
        for velocity in velocities
    ]


def depth_quantiles(depths) -> dict:
    """峰值深度的 p10/p50/p90/min/max。空输入全部 None（"没测到" ≠ "0mm"）。"""
    values = sorted(float(value) for value in depths)
    if not values:
        return {"p10": None, "p50": None, "p90": None, "min": None, "max": None, "n": 0}
    return {
        "p10": round(float(percentile(values, 10)), DETAIL_DIGITS),
        "p50": round(float(percentile(values, 50)), DETAIL_DIGITS),
        "p90": round(float(percentile(values, 90)), DETAIL_DIGITS),
        "min": round(values[0], DETAIL_DIGITS),
        "max": round(values[-1], DETAIL_DIGITS),
        "n": len(values),
    }


def depth_bins(depths) -> dict:
    """按"有多浅"分三档。分界写进 `rule`，报告里的数字必须能指着这一行读。

    浅（<8mm）：刚过 6mm 门槛一丁点，很可能在**接触纸面之前**就越阈了；
    深（>12mm）：§20.1 算出来的"一次真敲击的最小行程"，这些基本是实按。
    """
    values = [float(value) for value in depths]
    shallow = sum(1 for value in values if value < SHALLOW_MM)
    deep = sum(1 for value in values if value > DEEP_MM)
    return {
        "n": len(values),
        "shallow_lt8": shallow,
        "mid_8_12": len(values) - shallow - deep,
        "deep_gt12": deep,
        "rule": f"峰值 <{SHALLOW_MM:.0f}mm 记浅 / {SHALLOW_MM:.0f}~{DEEP_MM:.0f}mm 记中 / "
                f">{DEEP_MM:.0f}mm 记深",
    }


def interval_stats(times_s) -> dict:
    """相邻事件间隔（毫秒）的中位数与 p90。

    只保留正间隔（与 `offline_eval.gaps_ms` 同一实现）：同一时刻的两条记录不是
    "间隔 0ms"，而是同一次动作被拆成几个事件，混进来会把中位数拉向 0。
    """
    gaps = gaps_ms(times_s)
    if not gaps:
        return {"median": None, "p90": None, "n": 0}
    return {
        "median": round(float(percentile(gaps, 50)), 1),
        "p90": round(float(percentile(gaps, 90)), 1),
        "n": len(gaps),
    }


def summarize_cell(events, cell: dict) -> dict:
    """一个格子的全部数字：事件数 / 峰值深度分位数 / 间隔 / 深浅分档。

    `events` 只要求是"带 t 与 peak_mm 两个键的字典"的序列，因此可以脱离视频单测。
    """
    events = list(events)
    depths = [row["peak_mm"] for row in events]
    times = [row["t"] for row in events]
    return {
        "press_depth_enter": float(cell["press_depth_enter"]),
        "press_depth_exit": float(cell["press_depth_exit"]),
        "min_down_velocity": float(cell["min_down_velocity"]),
        "events": len(events),
        "peak_mm": depth_quantiles(depths),
        "interval_ms": interval_stats(times),
        "bins": depth_bins(depths),
    }


def _slim(row: dict) -> dict:
    """事件字典去掉内部标记，只留能进 JSON 的字段（顺序固定，结构才稳定）。"""
    out = {
        "t": round(float(row["t"]), 3),
        "key_id": int(row["key_id"]),
        "finger": str(row["finger"]),
        "peak_mm": round(float(row["peak_mm"]), DETAIL_DIGITS),
    }
    if row.get("key_name") is not None:
        out["key_name"] = str(row["key_name"])
    return out


def match_events(base_events, alt_events, tol: float = MATCH_TOL_S) -> dict:
    """把一组事件按时刻配到基线事件上，回报"哪几条不见了 / 多出哪几条"。

    配对规则：
    - **两边都先按时刻排序**再贪心。不排序的贪心会配歪：事件是按"产生顺序"记的，
      而同一帧里多根手指可以出好几条，顺序不等于时刻顺序，一条早到的事件会抢走
      本该配给另一条的候选（实测导致一条 39mm 深按压被误报成"丢失"）；
    - 半径 `tol` 秒内的候选才算同一拍；**同键且同指**最优，其次同键，最后才是不管键；
    - 每条基线事件最多配一条、每条候选最多被用一次。

    样本只有十几条，不值得上最优匹配；排序后贪心在这个量级上与最优一致
    （真实敲击的间隔远大于 tol）。
    """
    unused = [dict(row, _used=False) for row in alt_events]
    unused.sort(key=lambda row: float(row["t"]))
    lost: list = []
    matched = 0
    key_changed = 0
    finger_changed = 0
    for base in sorted(base_events, key=lambda row: float(row["t"])):
        best = None
        best_score = None
        for candidate in unused:
            if candidate["_used"]:
                continue
            delta = abs(float(candidate["t"]) - float(base["t"]))
            if delta > float(tol):
                continue
            same_key = int(candidate["key_id"]) == int(base["key_id"])
            same_finger = str(candidate["finger"]) == str(base["finger"])
            score = (0 if same_key else 1, 0 if same_finger else 1, delta)
            if best_score is None or score < best_score:
                best, best_score = candidate, score
        if best is None:
            lost.append(_slim(base))
            continue
        best["_used"] = True
        matched += 1
        if int(best["key_id"]) != int(base["key_id"]):
            key_changed += 1
        if str(best["finger"]) != str(base["finger"]):
            finger_changed += 1
    new = [_slim(row) for row in unused if not row["_used"]]
    return {
        "tol_s": float(tol),
        "matched": matched,
        "matched_key_changed": key_changed,
        "matched_finger_changed": finger_changed,
        "lost": lost,
        "new": new,
    }


def build_report(video: dict, calibration: dict, cells: list, baseline: dict,
                 analysis: dict, extra: dict | None = None) -> dict:
    """拼出 `_output/threshold_curve.json`。

    纯函数：给什么写什么，不读文件、不看视频。JSON 的键顺序固定（Python dict 有序），
    所以"同一份输入 → 同一个文件"，测试可以逐键钉住结构。
    """
    report = {
        "tool": "threshold_curve",
        "round": ROUND,
        "topic": "入阈阈值的代价曲线（press_depth_enter × min_down_velocity）",
        "deterministic": True,
        "deterministic_note": "事件数/峰值深度分位数/间隔逐位可复现；本报告不含耗时字段",
        "video": dict(video),
        "calibration": dict(calibration),
        "grid": {
            "press_depth_enter": list(ENTER_GRID),
            "press_depth_exit_rule": f"max({EXIT_FLOOR_MM}, round(enter*{EXIT_RATIO}, 1))",
            "min_down_velocity": list(VELOCITY_GRID),
            "cells": len(cells),
        },
        "baseline": dict(baseline),
        "cells": list(cells),
        "analysis": dict(analysis),
    }
    if extra:
        report.update(dict(extra))
    return report


# ---------------------------------------------------------------------------
# 二、终端表格
# ---------------------------------------------------------------------------

def _cell_lookup(cells: list) -> dict:
    return {(float(row["press_depth_enter"]), float(row["min_down_velocity"])): row
            for row in cells}


def _grid_table(cells: list, accessor, title: str) -> list[str]:
    """一张"阈值（行）× 速度（列）"的表。`accessor(row) -> str` 决定格子里的内容。"""
    lookup = _cell_lookup(cells)
    lines = [title,
             _ljust("enter/exit", 14) + "".join(f"{f'{v:.0f}mm/s':>12}" for v in VELOCITY_GRID),
             "-" * (14 + 12 * len(VELOCITY_GRID))]
    for enter in ENTER_GRID:
        label = f"{enter:.1f} / {exit_for_enter(enter):.1f}"
        row = [_ljust(label, 14)]
        for velocity in VELOCITY_GRID:
            cell = lookup.get((float(enter), float(velocity)))
            row.append(f"{accessor(cell) if cell else '—':>12}")
        lines.append("".join(row))
    return lines


def render_table(report: dict) -> str:
    """把报告排成终端可直接贴的文字：事件数、深度、间隔三张网格 + 基线逐条 + 代价。

    空报告（`{}`）也必须能打印——缺的字段显示"—"，不抛异常：这个函数会被用在
    "标定失败、一格都没跑"的场景里，那时更需要一句话说清为什么。
    """
    video = report.get("video") or {}
    cells = report.get("cells") or []
    analysis = report.get("analysis") or {}
    calib = report.get("calibration") or {}
    baseline = report.get("baseline") or {}
    lines = ["入阈阈值的代价曲线（threshold_curve）", "─" * 74,
             f"{_ljust('录屏', 14)}{video.get('name') or '—'} · "
             f"{int(video.get('width') or 0)}×{int(video.get('height') or 0)} · "
             f"{int(video.get('frames') or 0)} 帧 / {_num(video.get('duration_s'), 2)}s",
             f"{_ljust('标定', 14)}{calib.get('status') or '—'} / {calib.get('path') or '—'}"
             f"（重投影 {_num(calib.get('reproj_mm'), 2)}mm · 仰角 "
             f"{_num(calib.get('elevation_deg'), 2)}°）",
             f"{_ljust('基线', 14)}enter {_num(baseline.get('press_depth_enter'))} / "
             f"exit {_num(baseline.get('press_depth_exit'))} / "
             f"{_num(baseline.get('min_down_velocity'), 0)}mm/s"
             f" → {int(baseline.get('events') or 0)} 条事件",
             "─" * 74]
    if not cells:
        lines.append("没有任何格子跑成（标定失败或没有录屏）：先看上面的标定状态。")
        return "\n".join(lines)
    lines.extend(_grid_table(cells, lambda row: str(int(row["events"])),
                             "① 事件数（格子 = 这条录屏震出多少条敲击）"))
    lines.append("")
    lines.extend(_grid_table(
        cells, lambda row: _num((row.get("peak_mm") or {}).get("p50"), 1),
        "② 峰值深度 p50（mm）：峰值越浅越像“接触之前就触发”"))
    lines.append("")
    lines.extend(_grid_table(
        cells, lambda row: _num((row.get("interval_ms") or {}).get("median"), 0),
        "③ 事件间隔中位数（ms）"))

    rows = analysis.get("baseline_events") or []
    lines.append("")
    lines.append(f"④ 基线逐条（{len(rows)} 条，按峰值深度从浅到深）")
    lines.append(_ljust("  #  时刻(s)", 22) + _ljust("键", 6) + _ljust("手指", 9) + "峰值(mm)")
    for index, row in enumerate(rows, start=1):
        lines.append(_ljust(f"  {index:>2}  {row['t']:>7.2f}", 22)
                     + _ljust(str(row.get("key_name") or row["key_id"]), 6)
                     + _ljust(str(row["finger"]), 9)
                     + _num(row["peak_mm"], 2))
    bins = analysis.get("bins") or {}
    lines.append(f"  浅(<{SHALLOW_MM:.0f}mm) {int(bins.get('shallow_lt8') or 0)} 条 · "
                 f"中 {int(bins.get('mid_8_12') or 0)} 条 · "
                 f"深(>{DEEP_MM:.0f}mm) {int(bins.get('deep_gt12') or 0)} 条"
                 f"（{bins.get('rule') or '—'}）")

    trace = analysis.get("cost_trace") or []
    if trace:
        lines.append("")
        lines.append("⑤ 相对基线的代价（同一条录屏，只改参数）")
        lines.append(_ljust("  enter/vel", 16) + _ljust("事件数", 8)
                     + _ljust("配对", 6) + _ljust("换键", 6) + _ljust("换指", 6)
                     + _ljust("丢失", 6) + "新增")
        for row in trace:
            lines.append(_ljust(f"  {row['press_depth_enter']:.1f}/"
                                f"{row['min_down_velocity']:.0f}", 16)
                         + _ljust(str(int(row["events"])), 8)
                         + _ljust(str(int(row["matched"])), 6)
                         + _ljust(str(int(row.get("matched_key_changed") or 0)), 6)
                         + _ljust(str(int(row.get("matched_finger_changed") or 0)), 6)
                         + _ljust(str(len(row["lost"])), 6)
                         + str(len(row["new"])))
    losses = analysis.get("focus_loss") or {}
    if losses:
        lines.append("")
        lines.append(f"⑥ 把 enter 提到 {_num(losses.get('press_depth_enter'), 1)}mm"
                     f"（exit {_num(losses.get('press_depth_exit'), 1)}，"
                     f"{_num(losses.get('min_down_velocity'), 0)}mm/s）"
                     f"会摸掉 {len(losses.get('lost') or [])} 条：")
        for row in losses.get("lost") or []:
            lines.append(f"    t={row['t']:.2f}s  键 {row.get('key_name') or row['key_id']}"
                         f"  手指 {row['finger']}  峰值 {row['peak_mm']:.2f}mm")
        lines.append(f"  同时新增 {len(losses.get('new') or [])} 条")
    lines.append("─" * 74)
    lines.append("读法")
    lines.append("  · 事件数**不是阈值的单调函数**：抬 enter 会让越阈变晚、每次按压变短，从而少被"
                 "放弃、多被拆开（见 ⑤ 的『新增』列）。所以『事件数变少』并不等于『空响变少』，"
                 "唯一可信的是 ⑤ 的『丢失』列——它掉了哪几条、那几条的峰值多深。")
    lines.append("  · 丢掉的第一条要是浅的（峰值贴近新门槛），说明抬阈值确实在切『刚好过阈』的动作；"
                 "一旦掉出的条目里出现 >12mm 的峰值，说明它已经开始切真正的实按，这档就不能要。")
    lines.append("  · ② 的 p50 若一直很深（>12mm）而事件数不降，结论就是『空响不归阈值管』，"
                 "该去找接触证据（阴影/CNN）或手型，而不是继续抬门槛。")
    lines.append("  · 本表只在这段素材上成立（分辨率/机位/纸面亮度都写在上面的表头），换设备要重跑。")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 三、视频层：解码一遍 → 每格重放
# ---------------------------------------------------------------------------

def cell_config(config: dict, cell: dict) -> dict:
    """把一格的三个阈值覆盖进 `config["detector"]`（拷贝，不改调用方那份）。

    走的是 `PianoSession` 本来就支持的覆盖路径（`config["detector"]` 只在 DetectorConfig
    有同名字段时生效），所以**不需要**改 `tap_detector.py` 或 `config/dev.json`。
    """
    overridden = json.loads(json.dumps(config))
    detector = dict(overridden.get("detector") or {})
    detector["press_depth_enter"] = float(cell["press_depth_enter"])
    detector["press_depth_exit"] = float(cell["press_depth_exit"])
    detector["min_down_velocity"] = float(cell["min_down_velocity"])
    overridden["detector"] = detector
    overridden["debug_taps"] = False   # 逐帧日志会把表格冲掉
    return overridden


def tap_logger(detector, log: list) -> None:
    """把检测器的结算出口接出来，记下每条事件的峰值深度。**只观察，不改判定。**

    为什么拦 `_finish_press` 而不读 `session.process()` 的返回值：会话输出的
    `src/core/types.py::TapEvent` 只有 (ts, finger, key_id, velocity, confidence)，
    没有 `peak_depth`——而这一轮要问的正是"这批事件的峰值深度有多深"。
    包装只记录、原样返回，所以任何一格的判定结果都不受影响（`offline_eval.instrument`
    用的是同一个手法）。
    """
    original = detector._finish_press

    def wrapped(tracker, t_end, now):
        event = original(tracker, t_end, now)
        if event is not None:
            log.append({
                "t": float(event.t_down),
                "key_id": int(event.key),
                "finger": str(event.finger),
                "peak_mm": float(event.peak_depth),
                "velocity_mm_s": float(event.peak_velocity),
                "confidence": float(event.confidence),
                "hand": str(event.hand),
            })
        return event

    detector._finish_press = wrapped


def load_frames(video: Path, config: dict, model: Path, *, max_frames: int = 0) -> dict:
    """解码一遍并缓存"平滑后的 HandFrame"，供 21 个格子重放。

    缓存的是 `VisionSmoother.process()` 的输出（含 21 点图像坐标、visibility、world
    世界坐标、slot），`PianoSession` 只读不改，所以同一份帧喂给多个会话是安全的——
    这是"只解码一遍"能成立的前提。MediaPipe 那一步占了整轮耗时的 90%（§11 剖析：
    推理是唯一的量级项），不缓存的话 21 格要跑 21 遍。
    """
    camera_cfg = dict(config.get("camera") or {})
    vision_cfg = dict(config.get("vision") or {})
    frames: list = []
    bad = 0
    truncated = False
    meta = probe_video(video)
    source = VideoFileCapture(str(video), mirror=False).start()
    tracker = HandTracker(
        model_path=str(model),
        mirror=False,
        swap_handedness=bool(camera_cfg.get("swap_handedness", False)),
        num_hands=int(camera_cfg.get("num_hands", 2)),
        min_hand_detection_confidence=float(
            camera_cfg.get("min_hand_detection_confidence", 0.4)),
        min_hand_presence_confidence=float(
            camera_cfg.get("min_hand_presence_confidence", 0.4)),
        min_tracking_confidence=float(camera_cfg.get("min_tracking_confidence", 0.55)),
    )
    try:
        with tracker:
            smoother = _smoother_from_config(vision_cfg)
            while True:
                if max_frames and len(frames) >= int(max_frames):
                    truncated = True
                    break
                item = source.read()
                if item is None:
                    break
                frame, ts = item
                ts = float(ts)
                height, width = frame.shape[:2]
                try:
                    hands = tracker.detect(frame, ts)
                except Exception as exc:  # noqa: BLE001 - 单帧失败不该毁掉整轮
                    bad += 1
                    print(f"[warn] 第 {len(frames)} 帧检测失败，已跳过："
                          f"{type(exc).__name__}: {exc}", flush=True)
                    continue
                frames.append((smoother.process(hands, ts), int(width), int(height)))
    finally:
        source.close()
    return {"meta": meta, "frames": frames, "bad_frames": bad, "truncated": truncated}


def run_cell(frames: list, config: dict, calibration, cell: dict) -> list[dict]:
    """用一个全新的会话把缓存帧重放一遍，返回事件（含峰值深度）。

    每个格子都有自己的 `FrameClock`/`FrameSink`/`PianoSession`：深度估计器、跟踪器、
    键位滞回、冷却都从零开始，所以格子之间不可能互相污染，重跑结果也可复现。
    """
    clock = FrameClock()
    sink = FrameSink(clock)
    session = PianoSession(cell_config(config, cell), sink, NoteTrack(), calibration)
    log: list = []
    tap_logger(session.detector, log)
    for hand_frame, width, height in frames:
        clock.advance_to(hand_frame.ts)   # 会话之前先把时钟推到这一帧
        session.process(hand_frame, width, height)
    return log


def _named(events: list, key_names: list) -> list:
    """给事件补上键名（报告里"键 C4"比"键 0"好认）。"""
    rows = []
    for row in events:
        name = key_names[row["key_id"]] if 0 <= row["key_id"] < len(key_names) else None
        rows.append({
            **_slim(row),
            "key_name": name,
            "velocity_mm_s": round(float(row["velocity_mm_s"]), 1),
        })
    return rows


def analyze(cells: list, logs: list, key_names: list) -> tuple[dict, dict]:
    """基线逐条 + 相对基线的代价曲线 → (analysis, baseline)。

    基线 = **enter 最低、速度最接近 60mm/s** 的那一格。默认网格下它就是发货配置
    （6.0 / 2.5 / 60）；换成自定义网格时也不会 KeyError，取到的仍是"最松的那一格"当参照。
    """
    baseline_index = min(
        range(len(cells)),
        key=lambda index: (float(cells[index]["press_depth_enter"]),
                           abs(float(cells[index]["min_down_velocity"]) - 60.0)))
    baseline_events = _named(logs[baseline_index], key_names)
    ordered = sorted(baseline_events, key=lambda row: (row["peak_mm"], row["t"]))
    trace = []
    for index, row in enumerate(cells):
        if index == baseline_index:
            continue
        matched = match_events(baseline_events, _named(logs[index], key_names))
        trace.append({
            "press_depth_enter": float(row["press_depth_enter"]),
            "press_depth_exit": float(row["press_depth_exit"]),
            "min_down_velocity": float(row["min_down_velocity"]),
            "events": int(row["events"]),
            "matched": matched["matched"],
            "matched_key_changed": matched["matched_key_changed"],
            "matched_finger_changed": matched["matched_finger_changed"],
            "lost": matched["lost"],
            "new": matched["new"],
        })
    baseline = {
        "press_depth_enter": float(cells[baseline_index]["press_depth_enter"]),
        "press_depth_exit": float(cells[baseline_index]["press_depth_exit"]),
        "min_down_velocity": float(cells[baseline_index]["min_down_velocity"]),
        "events": int(cells[baseline_index]["events"]),
    }
    # "若抬到 10mm 会摸掉哪几条"这一格：enter 最接近 10、速度最接近 60 的那格。
    # 网格里没有 10mm 时退化成"最高的那一档"，报告里不会因此空着。
    focus = min(trace, key=lambda row: (abs(row["press_depth_enter"] - 10.0),
                                        abs(row["min_down_velocity"] - 60.0)))
    analysis = {
        "baseline_index": baseline_index,
        "baseline_events": ordered,
        "bins": depth_bins([row["peak_mm"] for row in baseline_events]),
        "cost_trace": trace,
        "focus_loss": focus,
    }
    return analysis, baseline


def evaluate(video: Path, config: dict, model: Path, *, max_frames: int = 0,
             calib_frames: int = 240, enters=ENTER_GRID, velocities=VELOCITY_GRID) -> dict:
    """跑完整一轮：解码一遍 → 21 格重放 → 报告字典。"""
    started = time.perf_counter()
    config = json.loads(json.dumps(config))
    config["debug_taps"] = False
    key_names = list(config.get("key_names") or [])
    replay = load_frames(video, config, model, max_frames=max_frames)
    calibration, calib_info = calibrate_from_video(video, config, frames=calib_frames)
    if calibration is not None:
        calib_info = dict(calib_info)
        calib_info["elevation_deg"] = round(float(calibration.meta.get("elevation_deg", 0.0)), 2)
    else:
        calib_info = dict(calib_info or {"status": "no_calibration"})
    grid = grid_cells(enters, velocities)
    cells: list = []
    logs: list = []
    for cell in grid:
        if calibration is None:
            log: list = []
        else:
            log = run_cell(replay["frames"], config, calibration, cell)
        logs.append(log)
        record = summarize_cell(log, cell)
        record["event_list"] = _named(log, key_names)
        cells.append(record)
    analysis, baseline = analyze(cells, logs, key_names)
    video_meta = {
        "name": video.name,
        "width": int(replay["meta"]["width"]),
        "height": int(replay["meta"]["height"]),
        "fps": float(replay["meta"]["fps"]),
        "declared_frames": int(replay["meta"]["declared_frames"]),
        "frames": len(replay["frames"]),
        "duration_s": round(len(replay["frames"]) / float(replay["meta"]["fps"]), 3)
        if replay["meta"]["fps"] > 0 else 0.0,
        "truncated": bool(replay["truncated"]),
        "bad_frames": int(replay["bad_frames"]),
    }
    return build_report(video_meta, calib_info, cells, baseline, analysis,
                        extra={"wall_seconds": round(time.perf_counter() - started, 2)})


def _pick_video(explicit: Path | None) -> Path | None:
    """没指定就用 `_output` 里最大的那份录屏（`collect_taps --save-video` 的产物）。"""
    if explicit is not None:
        return explicit
    videos = sorted(OUT.glob("taps_*.mp4"), key=lambda path: path.stat().st_size, reverse=True)
    return videos[0] if videos else None


def main() -> int:
    parser = argparse.ArgumentParser(description="入阈阈值的代价曲线")
    parser.add_argument("--video", type=Path, default=None, help="录屏文件（默认取最大的 taps_*.mp4）")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "dev.json")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--max-frames", type=int, default=0, help="只跑前 N 帧（冒烟）")
    parser.add_argument("--calib-frames", type=int, default=240)
    parser.add_argument("--out", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()

    video = _pick_video(args.video)
    if video is None:
        print("找不到录屏：把一段 `collect_taps --save-video` 的 mp4 放到 _output/ 下，"
              "或用 --video 指定。", flush=True)
        return 2
    if not video.is_file():
        print(f"录屏不存在：{video}", flush=True)
        return 2
    config = json.loads(args.config.read_text(encoding="utf-8"))
    report = evaluate(video, config, args.model, max_frames=args.max_frames,
                      calib_frames=args.calib_frames)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render_table(report), flush=True)
    print(f"\n已写入 {args.out}（{report.get('wall_seconds')}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
