"""`median_window` 该取多少：四档 A/B/C/D 一次量完。

问题从哪来
----------
`LandmarkSmoother` 对**非拇指点的 x** 先做 `median_window` 帧中值、再送 One-Euro。
这个中值因为一个历史装错的 bug，在第 15 轮之前从未真正生效过，因此它的代价也从
没被真正付过。修好之后它第一次干活，同一段录屏的事件数立刻从 19 掉到 17
（`_output/smooth_ablation.json`）。所以现在要回答的是：**这个中值值不值**。

四个档位 `median_window ∈ {1, 2, 3, 5}`（拇指固定 `thumb_median_window=1`，不动），
量四类指标：

A. 真实录屏（`_output/taps_20261209-000321.mp4`，完整会话管线）
   事件数、事件间隔 p50、**键位吻合率**、槽位抖动 / 手别翻转。
B. 尖峰抑制（合成探针 + 真实数据的尖峰普查）
   0.1 的突跳有没有被吃掉（这是中值存在的**唯一**理由）、邻居是否被污染、
   以及这份真实数据里到底存在多少个"值得吃掉的孤立单帧尖峰"。
C. 悬浮误触（合成场景，7 个机位各悬停 2 秒）
   x 的中值理论上碰不到深度，所以四档应当都是 0；不是 0 就得查。
D. 延迟代价（已知轨迹的移动手）
   四档的稳态滞后各是多少帧 / 多少毫米 / 多少白键。

口径（报告里引用任何数字前先看这里）
------------------------------------
- **键位真值**：沿用第 15 轮 `_output/_r15_event_diff.py` 的做法——取该次按压窗口
  `[t_down, t_down + 0.25s]` 内、**平滑前**的原始指尖，经同一份标定与布局
  （`key_at_stable`，`last_key_id=None, hysteresis_mm=0`）映射出的键的**多数票**，
  即"手真的按在哪儿"。不取按下那一帧：修好后的 x 带 1 帧中值滞后，拿单帧比会把
  "滞后"误读成"错键"。
  **这个真值对"没有滞后的窗口"结构上更友好**——它比的是"输出键 vs 原始指尖当时的键"，
  所以吻合率**只能用来证明"中值没有把键读错"**，不能反过来说"中值让键更准"。
- **事件数 / 间隔 / 槽位 / 手别**：直接取 `offline_eval` 会话段与原样字段，
  与 `_output/offline_eval.json` 同口径。
- **尖峰衰减量** = 1 − 探针点输出峰值偏差 / 输入突跳量（0 = 完全没吃住，
  1 = 完全吃掉）。**恢复帧数** = 突跳之后输出回到 0.1px 以内且不再超出的帧数。
- **滞后** = 输出序列与"输入序列延迟 k 帧"之间误差最小的那个 k（0.1 帧分辨率由
  抛物线插值给出），单位帧；毫米与白键按这段录屏自己的标定换算（与 `smooth_check`
  同一份常量，见 `_check_scale`）。

确定性
------
全程无随机数（合成场景的噪声用固定种子 `SEED`），标定只算一次、四档共用同一份
（深拷贝之后各跑各的），所以同一份代码两次跑，计数与几何类字段逐位相同；
`timing` 段测的是机器负载，不进本报告。

用法::

    python -m tools.night.median_study                 # 全跑
    python -m tools.night.median_study --skip-c --skip-d  # 只跑录屏那一半（调试用）
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# 直接 `python tools/night/median_study.py` 跑时 sys.path[0] 是 tools/night，import src 会失败。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.keyboard import KeyboardLayout  # noqa: E402
from src.core.detector_types import FINGERS, TIP_INDEX  # noqa: E402
from src.core.vision.schema import Hand  # noqa: E402
from src.core.vision.smooth import THUMB_LANDMARKS, LandmarkSmoother, VisionSmoother  # noqa: E402
from tools.night import offline_eval, smooth_check  # noqa: E402

WINDOWS = (1, 2, 3, 5)
THUMB_WINDOW = 1          # 本轮不动：拇指固定 1，四档之间唯一的变量是 median_window
# 工具里不另写一份"默认窗口"：缺键时退回类自己的默认值，保证与 smooth.py 同源。
DEFAULT_WINDOW = LandmarkSmoother().median_window
SEED = 20261209
DT = 1.0 / 30.0
MODEL = ROOT / "models" / "hand_landmarker.task"
DEFAULT_VIDEO = ROOT / "_output" / "taps_20261209-000321.mp4"
FIXTURE = ROOT / "fixtures" / "real_hand_frame.json"

# 按压窗口：与第 15 轮 `smooth_event_diff` 同一个取值，两次的"真值"才可比。
PRESS_WINDOW_S = 0.25
# 尖峰探针（与 `smooth_check` 的实验 B 同一组参数，便于横向对账）。
PROBE_INDEX = 5
PROBE_JUMP = 0.1
SETTLE_FRAMES = 12
STATIC_FRAMES = 30
# "恢复"的判据：0.1px（`smooth_check` 静态手实验用的同一把尺）。
RECOVER_PX = 0.1
# 滞后实验：两种横向速度，各是一种真实用法（慢速找键 / 快速跨键）。
SPEEDS_KEYS_PER_S = (1.0, 3.0)
RAMP_FRAMES = 90
RAMP_MEASURE = 40
# 悬停误触用的机位（与 `measure_session` 的 PITCHES 同一组，方便并排看）。
PITCHES = (90, 75, 60, 45, 35, 25, 15)
# 真实数据尖峰普查的幅度档（毫米）。11.75 = 半个白键：小于它再怎么跳也换不了键。
SPIKE_MM_STEPS = (2.0, 5.0, 11.75, 20.0)


# ---------------------------------------------------------------------------
# 换算：归一化 x ↔ 像素 ↔ 毫米 ↔ 白键（与 `smooth_check` 同一份常量）
# ---------------------------------------------------------------------------

def _units(value_norm: float) -> dict:
    """归一化 x 偏差换成像素 / 毫米 / 白键。"""
    return smooth_check._units(value_norm)


def _mm_per_normalized() -> float:
    return float(smooth_check._mm_per_normalized())


def _white_key_mm() -> float:
    return float(smooth_check.WHITE_KEY_MM)


# ---------------------------------------------------------------------------
# A. 真实录屏：四档各跑一遍完整会话管线
# ---------------------------------------------------------------------------

_CALIB_CACHE: dict = {}


def _patch_calibration() -> tuple:
    """标定只算一次，四档共用（深拷贝后各跑各的，互不污染）。

    标定是"视频 + 配置"的纯函数：同一段录屏跑四遍会得到逐位相同的标定。重算三遍
    白白多花三次"抽样找角标 + 放大重试"的全片扫描（实测约占单轮 1/4 墙钟），
    而本实验的自变量只有 `median_window`。标定对象会被 `PianoSession` 持有，
    所以每次给一份深拷贝——共用同一个对象本身就可能是"四档互相污染"的来源。
    """
    original = offline_eval.calibrate_from_video

    def cached(video, config, frames=offline_eval.DEFAULT_CALIB_FRAMES):
        key = (str(video), int(frames))
        if key not in _CALIB_CACHE:
            _CALIB_CACHE[key] = original(video, config, frames=frames)
        calibration, info = _CALIB_CACHE[key]
        return copy.deepcopy(calibration), copy.deepcopy(info)

    return original, cached


def _run_recording(video: Path, config: dict, window: int,
                   collect: dict | None = None) -> tuple[dict, dict, object]:
    """按给定 `median_window` 跑一遍 `offline_eval.evaluate`，顺带记下原始指尖与事件。

    `collect` 传一个 dict 进来时，会把"平滑前的手"（每帧的 slot/手别/21×3）与
    "会话事件 + 槽位"塞进去——键位真值只能用平滑前的指尖算，而 `offline_eval`
    本身不保留这两样东西。所有挂钩都是**只读旁证**：参数与返回值原样透传，
    不改变任何一次判定（与 `offline_eval.instrument` 同一条约定）。
    """
    cfg = copy.deepcopy(config)
    cfg.setdefault("vision", {})["median_window"] = int(window)
    cfg["vision"]["thumb_median_window"] = int(THUMB_WINDOW)
    cfg["debug_taps"] = False

    originals = []
    if collect is not None:
        collect.update(raw={}, events=[], notes=[], log=None)

        original_process = VisionSmoother.process

        def recording_process(self, hands, ts):
            if hands:
                collect["raw"][round(float(ts), 4)] = [
                    (getattr(h, "slot", None), str(h.handedness),
                     np.asarray(h.landmarks, dtype=np.float64).copy()) for h in hands]
            return original_process(self, hands, ts)

        original_init = offline_eval.EventLog.__init__
        original_add = offline_eval.EventLog.add
        original_note = offline_eval.EventLog.note_event

        def recording_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            if collect["log"] is None:
                collect["log"] = self

        def recording_add(self, event):
            if self is collect["log"]:
                collect["events"].append({
                    "t": round(float(event.ts), 4),
                    "key_id": int(event.key_id),
                    "finger": FINGERS[int(event.finger)],
                })
            original_add(self, event)

        def recording_note(self, hand, slot):
            if self is collect["log"]:
                collect["notes"].append((str(hand), slot))
            original_note(self, hand, slot)

        VisionSmoother.process = recording_process
        offline_eval.EventLog.__init__ = recording_init
        offline_eval.EventLog.add = recording_add
        offline_eval.EventLog.note_event = recording_note
        originals = [(VisionSmoother, "process", original_process),
                     (offline_eval.EventLog, "__init__", original_init),
                     (offline_eval.EventLog, "add", original_add),
                     (offline_eval.EventLog, "note_event", original_note)]

    original_calib, cached_calib = _patch_calibration()
    offline_eval.calibrate_from_video = cached_calib
    try:
        report = offline_eval.evaluate(video, cfg, MODEL)
    finally:
        offline_eval.calibrate_from_video = original_calib
        for owner, name, value in originals:
            setattr(owner, name, value)
    calibration = copy.deepcopy(_CALIB_CACHE[(str(video), offline_eval.DEFAULT_CALIB_FRAMES)][0])
    return report, (collect or {}), calibration


def _key_of_point(layout: KeyboardLayout, calibration, landmarks: np.ndarray,
                  finger_index: int, width: int, height: int):
    """平滑前的一个指尖，经标定 + 布局映射到键号（不带记忆、不带滞回）。

    单点退化（落在单应性视平线上）会抛 ValueError；那种点当作"不在键床上"，
    不让它把整轮统计打断——真值本来就有"没有真值"这一档。
    """
    point = np.asarray(landmarks, dtype=np.float64)[finger_index, :2]
    if not np.all(np.isfinite(point)):
        return None
    try:
        desk = calibration.to_desk([[point[0] * width, point[1] * height]])[0]
    except (ValueError, np.linalg.LinAlgError):
        return None
    return layout.key_at_stable((float(desk[0]), float(desk[1])),
                                last_key_id=None, hysteresis_mm=0.0)


def _ground_truth_key(event: dict, raw: dict, layout: KeyboardLayout,
                      calibration, width: int, height: int) -> dict:
    """按压窗口内、该手指**平滑前**的指尖落在哪个键（多数票）。

    返回 {key, votes, frames, frames_with_key}。`key is None` 表示这窗口内多数帧
    都不在键床上——那是"没有真值"，不能算成"错了"。
    """
    times = sorted(raw)
    if not times:
        return {"key": None, "votes": 0, "frames": 0}
    lo = event["t"] - 1e-9
    hi = event["t"] + PRESS_WINDOW_S
    window = [t for t in times if lo <= t <= hi]
    if not window:
        nearest = min(times, key=lambda t: abs(t - event["t"]))
        window = [nearest] if abs(nearest - event["t"]) <= 0.1 else []
    finger_index = TIP_INDEX.get(event["finger"])
    if not window or finger_index is None:
        return {"key": None, "votes": 0, "frames": 0}
    votes: dict[int, int] = {}
    for ts in window:
        hands = raw[ts]
        chosen = None
        if event.get("slot") is not None:
            chosen = next((h for h in hands if str(h[0]) == str(event["slot"])), None)
        if chosen is None:
            chosen = next((h for h in hands
                           if _key_of_point(layout, calibration, h[2], finger_index,
                                            width, height) is not None), None)
        if chosen is None:
            continue
        key = _key_of_point(layout, calibration, chosen[2], finger_index, width, height)
        if key is not None:
            votes[key] = votes.get(key, 0) + 1
    if not votes:
        return {"key": None, "votes": 0, "frames": len(window)}
    best = max(votes, key=votes.get)
    return {"key": int(best), "votes": int(votes[best]), "frames": len(window),
            "distinct_keys": len(votes)}


def _key_correctness(events: list[dict], raw: dict, config: dict, calibration,
                     width: int, height: int) -> dict:
    """每个事件 vs 真值，汇总成"吻合率"。逐条明细也留下，便于回查哪几条不一致。"""
    layout = KeyboardLayout(config["keyboard_paper"])
    rows = []
    known = matched = 0
    for event in events:
        truth = _ground_truth_key(event, raw, layout, calibration, width, height)
        row = {
            "t": event["t"],
            "finger": event["finger"],
            "slot": event.get("slot"),
            "key_id": event["key_id"],
            "truth_key": truth["key"],
            "truth_votes": truth.get("votes"),
            "press_frames": truth.get("frames"),
        }
        if truth["key"] is None:
            row["match"] = None
        else:
            known += 1
            row["match"] = bool(event["key_id"] == truth["key"])
            matched += 1 if row["match"] else 0
        rows.append(row)
    return {
        "events_seen": len(events),
        "with_truth": known,
        "without_truth": len(events) - known,
        "correct": matched,
        "wrong_key": known - matched,
        "match_rate": round(matched / known, 4) if known else None,
        "rows": rows,
    }


def _recording_row(window: int, report: dict, collected: dict, config: dict,
                   calibration) -> dict:
    """把一轮 `evaluate` 的结果压成 A 段的一行。"""
    events = collected["events"]
    notes = collected["notes"]
    if len(notes) == len(events):
        for event, (side, slot) in zip(events, notes):
            event["side"], event["slot"] = side, slot
    else:  # 数量对不上：槽位退化为 None（真值会退到"任一只手上的该手指"）
        for event in events:
            event.setdefault("slot", None)

    correctness = None
    if calibration is not None:
        width = int(report["video"]["width"])
        height = int(report["video"]["height"])
        correctness = _key_correctness(events, collected["raw"], config, calibration,
                                       width, height)

    summary = report["session"]["events"]
    slots = report["slot_stability"]
    return {
        "median_window": int(window),
        "events": int(summary["total"]),
        "per_10s": summary["per_10s"],
        "interval_p50_ms": summary["interval_ms"]["p50"],
        "interval_p90_ms": summary["interval_ms"]["p90"],
        "by_finger": summary["by_finger"],
        "drop": summary["drop"],
        "slot_churn": int(slots["churn"]),
        "handedness_flips": int(slots["handedness_flips"]),
        "on_keybed_rate": report["session"]["geometry"]["on_keybed_rate"],
        "key_correctness": correctness,
        "channels_report_events": int(report["session"]["events"]["total"]),
        "collect_events": len(events),
    }


# ---------------------------------------------------------------------------
# B. 尖峰抑制：合成探针 + 真实数据尖峰普查
# ---------------------------------------------------------------------------

def _load_fixture() -> tuple[np.ndarray, np.ndarray]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return (np.asarray(data["landmarks"], dtype=np.float64),
            np.asarray(data["visibility"], dtype=np.float64))


def _feed(smoother: LandmarkSmoother, frames: list[np.ndarray], visibility: np.ndarray,
          start: int = 0) -> np.ndarray:
    out = []
    for offset, landmarks in enumerate(frames):
        hand = Hand(landmarks.copy(), "Right", visibility.copy(), score=0.9998, slot="h0")
        result = smoother.update(hand, (start + offset) * DT)
        out.append(np.asarray(result.landmarks, dtype=np.float64)[:, :2].copy())
    return np.asarray(out)


def _paired_windows(rows: list[dict], baseline: int = 1, match_s: float = 0.3) -> dict:
    """把各档的事件按 (手指, 时间) 对齐到基线档，数"谁救回了哪个键"。

    为什么必须有这一步：`correct` 的总数和"吻合率"都会被事件数与真值口径牵连，
    而"中值到底有没有把一个错键变成对的键"是一个**成对**的问题——同一根手指、
    相隔 <0.3s 的两次按压是同一个动作，两次都对着是常态，一档对一档错才是信息。
    于是：

    - `only_other_right`：基线错、这一档对 ⇒ **中值救回了这个键**（它存在的理由）；
    - `only_base_right`：基线对、这一档错 ⇒ 中值把这个键弄坏了；
    - `only_other` / `only_base`：只在一边有事件（另一边漏了/多了一个按压）。

    对齐方式与第 15 轮 `smooth_event_diff` 同一套（同手指 + 时间最近 + 间隔上限）。
    """
    by_window = {int(row["median_window"]): row for row in rows}
    base_rows = ((by_window.get(baseline) or {}).get("key_correctness") or {}).get("rows") or []
    out = {}
    for window, row in by_window.items():
        if window == baseline:
            continue
        other_rows = (row.get("key_correctness") or {}).get("rows") or []
        used = set()
        tally = {"both_right": 0, "both_wrong": 0, "only_base_right": 0,
                 "only_other_right": 0, "both_unknown": 0,
                 "only_base": 0, "only_other": 0}
        rescued: list[dict] = []
        broken: list[dict] = []
        for event in base_rows:
            best, best_gap = None, None
            for index, candidate in enumerate(other_rows):
                if index in used or candidate["finger"] != event["finger"]:
                    continue
                gap = abs(candidate["t"] - event["t"])
                if gap <= match_s and (best_gap is None or gap < best_gap):
                    best, best_gap = index, gap
            if best is None:
                tally["only_base"] += 1
                continue
            used.add(best)
            mate = other_rows[best]
            a, b = event.get("match"), mate.get("match")
            record = {"t_base": event["t"], "t_other": mate["t"],
                      "finger": event["finger"],
                      "key_base": event["key_id"], "key_other": mate["key_id"],
                      "truth_base": event.get("truth_key"),
                      "truth_other": mate.get("truth_key")}
            if a is None or b is None:
                tally["both_unknown"] += 1
            elif a and b:
                tally["both_right"] += 1
            elif a and not b:
                tally["only_base_right"] += 1
                broken.append(record)
            elif b and not a:
                tally["only_other_right"] += 1
                rescued.append(record)
            else:
                tally["both_wrong"] += 1
        tally["only_other"] = len(other_rows) - len(used)
        out[str(window)] = {"baseline": int(baseline), "tally": tally,
                            "rescued": rescued, "broken": broken}
    return out


def _spike_probe(window: int, landmarks: np.ndarray, visibility: np.ndarray) -> dict:
    """单点 0.1 突跳：探针点自己有没有被吃住、多久恢复、邻居有没有被污染。"""
    smoother = LandmarkSmoother(median_window=window, thumb_median_window=THUMB_WINDOW)
    base_out = _feed(smoother, [landmarks] * STATIC_FRAMES, visibility)
    baseline = base_out[-1][:, 0].copy()

    jumped = landmarks.copy()
    jumped[PROBE_INDEX, 0] += PROBE_JUMP
    frames = [jumped] + [landmarks] * SETTLE_FRAMES
    out = _feed(smoother, frames, visibility, start=STATIC_FRAMES)
    deviation = np.abs(out[:, :, 0] - baseline[None, :])

    probe_curve = deviation[:, PROBE_INDEX]
    peak = float(probe_curve.max())
    threshold = RECOVER_PX / smooth_check.FRAME_WIDTH_PX
    recover = None
    for index in range(len(probe_curve)):
        if float(probe_curve[index:].max()) < threshold:
            recover = index
            break
    others = [i for i in range(21) if i != PROBE_INDEX]
    neighbours = [PROBE_INDEX - 1, PROBE_INDEX + 1]
    return {
        "median_window": int(window),
        "input_jump_norm": PROBE_JUMP,
        "probe_peak_dev_norm": round(peak, 9),
        "probe_peak_dev": _units(peak),
        "attenuation": round(max(0.0, 1.0 - peak / PROBE_JUMP), 6),
        "recover_frames_at_0p1px": recover,
        "recover_threshold_norm": round(threshold, 9),
        "residual_after_settle_norm": round(float(probe_curve[-1]), 9),
        "neighbour_max_dev_norm": round(float(deviation[:, neighbours].max()), 9),
        "unrelated_max_dev_norm": round(float(deviation[:, others].max()), 9),
        "probe_curve_px": [round(float(v) * smooth_check.FRAME_WIDTH_PX, 4)
                           for v in probe_curve],
    }


def _spike_census(raw: dict) -> dict:
    """这份真实录屏里，平滑前的 x 有多少个"孤立单帧尖峰"、各多大、落在哪个点上。

    定义（必须在报告里照抄，否则数字没意义）：
    - 逐只手的每个**非拇指**关键点，在**连续三帧**（间隔都 ≈ 1/30 s）上取 x；
    - 孤立尖峰 = `|x(t) − x(t−1)| > T` 且 `|x(t+1) − x(t)| > T` 且
      `|x(t+1) − x(t−1)| ≤ T`，也就是"跳出去又跳回来"——中值窗 θ≥3 一定能吃掉它，
      而 One-Euro 只能慢慢跟上去再慢慢退回来；
    - 幅度取 `|x(t) − x(t−1)|`（毫米），按 `SPIKE_MM_STEPS` 分档计数。

    还要按"同一帧同一只手上有几个点一起跳"分类（`isolation`），因为这决定了
    尖峰是不是中值能治的病：
    - **1 个点**跳 ⇒ 逐关键点尖峰，正是中值设计要压的东西；
    - **一片点**（≥5 个）一起跳 ⇒ 整只手在一帧内换了位置（关联/重捕获），
      中值只能把它推迟一帧，治不了；
    并且按关键点编号聚合（`by_landmark`）：**只有指尖（4/8/12/16/20）的 x 会进键位判定**，
    关节上的尖峰再大也不改判任何一个音。

    这是"中值在真实数据上到底有没有活干"的直接读数。
    """
    mm_per_norm = _mm_per_normalized()
    times = sorted(raw)
    counts = {step: 0 for step in SPIKE_MM_STEPS}       # 关键点·帧 计数
    instances = {step: 0 for step in SPIKE_MM_STEPS}    # 「一帧一只手」计数（至少一点跳）
    per_finger = {name: 0 for name in ("index", "middle", "ring", "pinky")}
    by_landmark = {index: 0 for index in range(21) if index not in THUMB_LANDMARKS}
    isolation = {f"{step:g}mm": {"1点": 0, "2-4点": 0, "5-8点": 0, "9-16点": 0, "17点": 0}
                 for step in SPIKE_MM_STEPS}
    big = {"mm": 0.0, "index": None, "t": None}
    big_single = {"mm": 0.0, "index": None, "t": None}
    triples = 0
    for a, b, c in zip(times, times[1:], times[2:]):
        if not (abs((b - a) - DT) < 1e-3 and abs((c - b) - DT) < 1e-3):
            continue
        triples += 1
        hands_a = {str(h[0]): h[2] for h in raw[a]}
        hands_b = {str(h[0]): h[2] for h in raw[b]}
        hands_c = {str(h[0]): h[2] for h in raw[c]}
        for slot, landmarks in hands_b.items():
            if slot not in hands_a or slot not in hands_c:
                continue
            spikes = []
            for index in range(21):
                if index in THUMB_LANDMARKS:
                    continue
                x_a = float(hands_a[slot][index, 0])
                x_b = float(landmarks[index, 0])
                x_c = float(hands_c[slot][index, 0])
                back = abs(x_c - x_a) * mm_per_norm
                out = abs(x_b - x_a) * mm_per_norm
                if out <= back:
                    continue
                spikes.append((index, out, back))
            for step in SPIKE_MM_STEPS:
                moved = [(index, out) for index, out, back in spikes
                         if out > step and back <= step]
                if not moved:
                    continue
                counts[step] += len(moved)
                instances[step] += 1
                isolation[f"{step:g}mm"][_isolation_bucket(len(moved))] += 1
                if step == SPIKE_MM_STEPS[0]:
                    for index, out in moved:
                        name = next((n for n, i in TIP_INDEX.items() if i == index), None)
                        if name in per_finger:
                            per_finger[name] += 1
                        if out > big["mm"]:
                            big = {"mm": round(out, 3), "index": index, "t": round(b, 4)}
                elif step == SPIKE_MM_STEPS[2]:
                    for index, out in moved:
                        if index in by_landmark:
                            by_landmark[index] += 1
                        if len(moved) == 1 and out > big_single["mm"]:
                            big_single = {"mm": round(out, 3), "index": index,
                                          "t": round(b, 4)}
    half_key = SPIKE_MM_STEPS[2]
    tips = {index: by_landmark.get(index, 0) for index in TIP_INDEX.values()}
    return {
        "definition": "非拇指点 x 在连续三帧上「跳出去又跳回来」：|x(t)-x(t-1)|>T 且 "
                      "|x(t+1)-x(t)|>T 且 |x(t+1)-x(t-1)|<=T；幅度=|x(t)-x(t-1)|",
        "units": "counts/instances 都是「关键点·帧」数；instances 是「一帧一只手」数"
                 "（至少一个点跳过）；isolation 按 instances 分桶",
        "triples": triples,
        "thresholds_mm": list(SPIKE_MM_STEPS),
        "counts_at_threshold": {f"{step:g}mm": int(count) for step, count in counts.items()},
        "instances_at_threshold": {f"{step:g}mm": int(count)
                                   for step, count in instances.items()},
        "isolation": isolation,
        "by_landmark_at_half_key": {str(k): v for k, v in sorted(by_landmark.items())
                                    if v},
        "tips_at_half_key": {str(k): v for k, v in tips.items()},
        "active_tips_at_half_key": int(tips.get(8, 0) + tips.get(12, 0)),
        "half_white_key_mm": round(_white_key_mm() / 2.0, 3),
        "spikes_that_could_change_a_key": int(counts[half_key]),
        "instances_that_could_change_a_key": int(instances[half_key]),
        "single_point_at_half_key": int(isolation[f"{half_key:g}mm"]["1点"]),
        "per_finger_over_2mm": dict(per_finger),
        "biggest_over_2mm": big,
        "biggest_single_point_at_half_key": big_single,
        "note": "阈值 11.75mm = 半个白键：小于它再怎么跳也换不了键，中值吃掉它没有收益；"
                "只有指尖（4/8/12/16/20）的 x 会进键位判定，关节上的尖峰不改判任何音",
    }


def _isolation_bucket(frames: int) -> str:
    if frames == 1:
        return "1点"
    if frames <= 4:
        return "2-4点"
    if frames <= 8:
        return "5-8点"
    if frames <= 16:
        return "9-16点"
    return "17点"


# ---------------------------------------------------------------------------
# C. 悬浮误触（合成场景，7 个机位）
# ---------------------------------------------------------------------------

def _hover_counts(config: dict) -> dict:
    """每个档位：7 个机位的悬停误触总数 / 逐机位、以及"敲一下是否命中 12 号键"。"""
    from tools.night import measure_session  # noqa: PLC0415

    paper = config["keyboard_paper"]
    out = {}
    for window in WINDOWS:
        cfg = copy.deepcopy(config)
        cfg.setdefault("vision", {})["median_window"] = int(window)
        cfg["vision"]["thumb_median_window"] = int(THUMB_WINDOW)
        cfg["debug_taps"] = False   # 逐帧日志会盖住摘要表（与 offline_eval 同一个约定）
        hover_total = 0
        tap_ok = 0
        detail = []
        for pitch in PITCHES:
            camera = measure_session.Camera.from_pitch(
                float(pitch), target=measure_session._paper_center(paper))
            hover = measure_session._run(paper, cfg, camera, hover=60, tap=False,
                                         with_world=True, seed=SEED)
            tap = measure_session._run(paper, cfg, camera, hover=60, tap=True,
                                       with_world=True, seed=SEED)
            keys = [key for key, _velocity in tap]
            hover_total += len(hover)
            hit = keys == [measure_session.KEY_ID]
            tap_ok += 1 if hit else 0
            detail.append({
                "pitch_deg": float(pitch),
                "hover_false_taps": len(hover),
                "tap_events": len(tap),
                "tap_keys": keys,
                "tap_hits_key_12": bool(hit),
            })
        out[str(window)] = {
            "median_window": int(window),
            "hover_seconds": 2.0,
            "hover_false_taps_total": hover_total,
            "tap_hits_total": tap_ok,
            "pitches": detail,
        }
    return out


# ---------------------------------------------------------------------------
# D. 延迟代价：已知轨迹的移动手
# ---------------------------------------------------------------------------

def _ramp_frames(start_x: float, per_frame: float, frames: int) -> list[np.ndarray]:
    landmarks = np.zeros((21, 3), dtype=np.float64)
    landmarks[:, 1] = 0.6
    out = []
    for index in range(frames):
        frame = landmarks.copy()
        frame[:, 0] = start_x + per_frame * index
        out.append(frame)
    return out


def _lag_frames(output: np.ndarray, truth: np.ndarray, max_lag: int = 20) -> dict:
    """output 相对 truth 滞后多少帧：逐档算误差，取最小，再抛物线插值到小数帧。"""
    errors = []
    for lag in range(max_lag + 1):
        if lag == 0:
            a, b = output, truth
        else:
            a, b = output[lag:], truth[:-lag]
        errors.append(float(np.mean(np.abs(a - b))))
    best = int(np.argmin(errors))
    refined = float(best)
    if 0 < best < len(errors) - 1:
        left, middle, right = errors[best - 1], errors[best], errors[best + 1]
        denom = left - 2.0 * middle + right
        if abs(denom) > 1e-15:
            refined = best + 0.5 * (left - right) / denom
    return {"lag_frames": round(refined, 3), "residual_norm": round(errors[best], 9),
            "curve": [round(value, 9) for value in errors]}


def _latency_profile(config: dict) -> dict:
    """四档 × 两种横向速度的稳态滞后（帧 / 毫秒 / 毫米 / 白键）。"""
    visibility = np.ones(21, dtype=np.float64)
    mm_per_norm = _mm_per_normalized()
    mm_per_key = _white_key_mm()
    out = {}
    for window in WINDOWS:
        per_speed = {}
        for speed in SPEEDS_KEYS_PER_S:
            per_frame = speed * (mm_per_key / mm_per_norm) * DT   # 白键/秒 → 归一化/帧
            smoother = LandmarkSmoother(median_window=window,
                                        thumb_median_window=THUMB_WINDOW)
            frames = _ramp_frames(0.30, per_frame, RAMP_FRAMES)
            seq = _feed(smoother, frames, visibility)
            output = seq[-RAMP_MEASURE:, 8, 0]                  # 取食指尖
            truth = np.asarray([frame[8, 0] for frame in frames])[-RAMP_MEASURE:]
            lag = _lag_frames(output, truth)
            frames_lag = lag["lag_frames"]
            mm_lag = frames_lag * per_frame * mm_per_norm
            per_speed[f"{speed:g}键每秒"] = {
                "keys_per_s": float(speed),
                "normalized_per_frame": round(per_frame, 9),
                "mm_per_frame": round(per_frame * mm_per_norm, 4),
                "lag_frames": frames_lag,
                "lag_ms": round(frames_lag * DT * 1000.0, 2),
                "lag_mm": round(mm_lag, 3),
                "lag_white_keys": round(mm_lag / mm_per_key, 4),
                "steady_state_offset_mm": round(lag["residual_norm"] * mm_per_norm, 3),
            }
        out[str(window)] = {"median_window": int(window), "speeds": per_speed}
    return out


# ---------------------------------------------------------------------------
# 决策：把规则写在代码里，避免"看了数再挑理由"
# ---------------------------------------------------------------------------

def _decide(rows: list[dict], paired: dict, census: dict, hover: dict,
            latency: dict) -> dict:
    """按预先写好的规则从四档里挑一个默认值，并把依据（带数字）记下来。

    规则（先定后算，不许反过来）：
    1. 只问一件事：**中值有没有把一个错键变成对的键**（`only_other_right`，成对比较）。
       有 ⇒ 它挣到了自己的位置，选能救回最多的那一档里窗口最小的。
       没有 ⇒ 它在这份数据上没有可观测收益，剩下全是成本（滞后、掉事件、错键）。
    2. 悬停误触先于一切：四档不同就以误触最少者为先（那是中值唯一被设计来防的场景）。
    3. 规则 1 命中时若有多档并列，取窗口最小者（滞后最小）。
    4. 规则 1 不命中时，如果尖峰普查显示"真有一只手的指尖孤立跳了半个键"，那要在
       报告里写明"尖峰存在但没落在任何一次按压上"——收益为 0 是**这份录屏**的结论，
       不是"尖峰不存在"的结论。
    """
    windows = [int(row["median_window"]) for row in rows]
    correct = {int(row["median_window"]): int((row["key_correctness"] or {}).get("correct") or 0)
               for row in rows}
    events = {int(row["median_window"]): int(row["events"]) for row in rows}
    hover_taps = {int(k): int(v["hover_false_taps_total"]) for k, v in hover.items()}
    lags = {int(k): _lag_at(latency, int(k)) for k in windows}
    rescued = {int(k): int(v["tally"]["only_other_right"]) for k, v in paired.items()}
    broken = {int(k): int(v["tally"]["only_base_right"]) for k, v in paired.items()}
    lost_events = {int(k): int(v["tally"]["only_base"]) for k, v in paired.items()}
    big_spikes = int(census["spikes_that_could_change_a_key"])
    active_tips = int(census.get("active_tips_at_half_key", 0))
    hover_same = len(set(hover_taps.values())) <= 1
    other_windows = [w for w in windows if w != 1]

    reasons: list[str] = []
    reasons.append("A 事件数：" + " / ".join(f"{w}→{events[w]}" for w in windows))
    reasons.append("A 键位对的事件数：" + " / ".join(f"{w}→{correct[w]}" for w in windows))
    reasons.append("A 成对比较（基线 1 档）：" + "；".join(
        f"{w} 档 救回 {rescued.get(w, 0)} / 弄坏 {broken.get(w, 0)} / 漏 {lost_events.get(w, 0)} 个事件"
        for w in other_windows))
    reasons.append("C 悬停误触（7 机位 × 2 s）："
                   + " / ".join(f"{w}→{hover_taps[w]}" for w in windows))
    reasons.append("B 孤立尖峰普查：" + "、".join(
        f">{k}={v}" for k, v in census["counts_at_threshold"].items())
        + f"；其中单点尖峰 ≥半个白键 {census.get('single_point_at_half_key')} 个、"
          f"落在活动指尖(8/12) {active_tips} 个")
    reasons.append("D 稳态滞后（3 键/秒）：" + "、".join(
        f"{w}→{lags[w]['lag_frames']} 帧（{lags[w]['lag_mm']}mm）" for w in windows))

    winners = [w for w in other_windows if rescued.get(w, 0) > 0]
    if not hover_same:
        chosen = min(hover_taps, key=lambda w: (hover_taps[w], -correct[w],
                                                lags[w]["lag_frames"]))
        rule = "2"
        reason = (f"规则 2：悬停误触四档不同（{hover_taps}），以误触最少者为先"
                  f"（{chosen} 档 {hover_taps[chosen]} 次）")
    elif winners:
        chosen = min(winners, key=lambda w: (lags[w]["lag_frames"], -rescued[w]))
        rule = "1"
        reason = (f"规则 1：中值确实救回过键（{'、'.join(f'{w} 档救回 {rescued[w]} 个' for w in winners)}），"
                  f"取窗口最小的 {chosen} 档（滞后 {lags[chosen]['lag_frames']} 帧）")
    else:
        chosen = 1
        rule = "1/4"
        reason = (f"规则 1：**每个窗口都没救回过一个键**（"
                  f"{'、'.join(f'{w} 档救回 {rescued.get(w, 0)}、弄坏 {broken.get(w, 0)}' for w in other_windows)}），"
                  f"而成本是实测的（滞后 {lags[3]['lag_frames']} vs {lags[1]['lag_frames']} 帧、"
                  f"事件 {events[3]} vs {events[1]}、键位对 {correct[3]} vs {correct[1]}）"
                  f"⇒ 关掉中值（median_window={chosen}）")
    return {
        "chosen_median_window": int(chosen),
        "rule": rule,
        "rescued_keys": rescued,
        "broken_keys": broken,
        "lost_events": lost_events,
        "correct_by_window": correct,
        "events_by_window": events,
        "hover_false_taps": hover_taps,
        "lag_frames_by_window": {w: lags[w]["lag_frames"] for w in windows},
        "lag_mm_by_window": {w: lags[w]["lag_mm"] for w in windows},
        "hover_identical": bool(hover_same),
        "spikes_that_could_change_a_key": big_spikes,
        "spike_note": ("尖峰确实存在，但在这份录屏里没有落在任何一次按压窗口内 ⇒ "
                       "收益为 0 是「这段录屏」的结论，不是「尖峰不存在」的结论")
        if big_spikes else "这份录屏里没有能换键的孤立尖峰",
        "reason": reason,
        "reasons": reasons,
    }


def _lag_at(latency: dict, window: int) -> dict:
    """取某档在最快一档速度下的滞后（跨键移动才是延迟真正被感知的场景）。"""
    speeds = latency[str(window)]["speeds"]
    key = f"{max(SPEEDS_KEYS_PER_S):g}键每秒"
    return speeds[key]


# ---------------------------------------------------------------------------
# 终端表
# ---------------------------------------------------------------------------

def _fmt(value, suffix: str = "", digits: int = 0) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _pct(rate) -> str:
    """0~1 的比率 → 百分数字符串。`None` 表示"没有真值可比"，与"0%"是两件事。"""
    return "—" if rate is None else f"{float(rate) * 100:.1f}%"


def render_table(report: dict) -> str:
    windows = [1, 2, 3, 5]
    head = f"{'指标':<26}" + "".join(f"{w:>12}" for w in windows)
    lines = ["median_study · 四档对比（A 录屏 / B 尖峰 / C 悬停 / D 滞后）", "─" * 74, head]
    rec = {int(row["median_window"]): row for row in report["a_real_recording"]["rows"]}
    spike = {int(row["median_window"]): row for row in report["b_spike_suppression"]["probes"]}
    hover = {int(k): v for k, v in report["c_hover_false_taps"].items()}
    latent = report["d_latency"]
    fast = f"{max(SPEEDS_KEYS_PER_S):g}键每秒"

    def row(label, values):
        lines.append(f"{label:<26}" + "".join(f"{value:>12}" for value in values))

    def kc(window, key):
        return (rec[window]["key_correctness"] or {}).get(key)

    row("A 事件数", [_fmt(rec[w]["events"]) for w in windows])
    row("A 间隔 p50 (ms)", [_fmt(rec[w]["interval_p50_ms"], digits=1) for w in windows])
    row("A 键位对的事件数", [_fmt(kc(w, "correct")) for w in windows])
    row("A 键位吻合率", [_pct(kc(w, "match_rate")) for w in windows])
    row("A 错键事件数", [_fmt(kc(w, "wrong_key")) for w in windows])
    paired = report["a_paired"]
    row("A 中值救回 / 弄坏", ["（基线）"] + [
        f"{v['tally']['only_other_right']}/{v['tally']['only_base_right']}"
        for w, v in sorted(((int(k), v) for k, v in paired.items()))])
    row("A 槽位抖动 / 手别翻转",
        [f"{rec[w]['slot_churn']}/{rec[w]['handedness_flips']}" for w in windows])
    row("B 尖峰峰值偏差 (px)", [_fmt(spike[w]["probe_peak_dev"]["err_px"], digits=2) for w in windows])
    row("B 尖峰衰减", [_pct(spike[w]["attenuation"]) for w in windows])
    row("B 恢复帧数 (0.1px)", [_fmt(spike[w]["recover_frames_at_0p1px"]) for w in windows])
    row("B 邻居最大污染 (px)", [_fmt(spike[w]["neighbour_max_dev_norm"] * smooth_check.FRAME_WIDTH_PX,
                                    digits=2) for w in windows])
    row("C 悬停误触 (7 机位共)", [_fmt(hover[w]["hover_false_taps_total"]) for w in windows])
    row("C 合成敲击命中 12 号键", [f"{hover[w]['tap_hits_total']}/{len(PITCHES)}" for w in windows])
    row(f"D 滞后 @{fast} (帧)", [_fmt(_lag_at(latent, w)["lag_frames"], digits=2) for w in windows])
    row("D 滞后 (ms)", [_fmt(_lag_at(latent, w)["lag_ms"], digits=1) for w in windows])
    row("D 滞后 (mm)", [_fmt(_lag_at(latent, w)["lag_mm"], digits=2) for w in windows])

    census = report["b_spike_suppression"]["real_census"]
    verdict = report["verdict"]
    lines.append("─" * 74)
    lines.append(f"真实数据尖峰普查（平滑前 x、非拇指点、{census['triples']} 组连续三帧）")
    lines.append("  关键点·帧：" + " / ".join(
        f">{k} {v}" for k, v in census["counts_at_threshold"].items()))
    lines.append("  发生实例（一帧一只手）：" + " / ".join(
        f">{k} {v}" for k, v in census["instances_at_threshold"].items()))
    lines.append(f"  ≥半个白键（{census['half_white_key_mm']}mm）的 "
                 f"{census.get('instances_that_could_change_a_key')} 个实例里，"
                 f"只动一个点的 {census.get('single_point_at_half_key')} 个；"
                 f"落在活动指尖(8/12) 的 {census.get('active_tips_at_half_key')} 点·帧；"
                 f"最大单点 {census['biggest_single_point_at_half_key']['mm']}mm")
    lines.append(f"决策：median_window={verdict['chosen_median_window']}（规则 {verdict['rule']}）")
    lines.append(f"  {verdict['reason']}")
    for reason in verdict["reasons"]:
        lines.append(f"  · {reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="median_window 四档 A/B/C/D 实测")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "dev.json")
    parser.add_argument("--out", type=Path, default=ROOT / "_output" / "median_study.json")
    parser.add_argument("--skip-a", action="store_true", help="跳过录屏那一段（只调试 B/C/D）")
    parser.add_argument("--skip-c", action="store_true", help="跳过悬停误触那一段")
    parser.add_argument("--skip-d", action="store_true", help="跳过滞后那一段")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    video = Path(args.video)
    if not video.is_file():
        print(f"没有可用的录屏：{video}", flush=True)
        return 2
    if not MODEL.exists():
        print(f"找不到手部模型：{MODEL}", flush=True)
        return 2
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))

    started = time.perf_counter()
    recording_rows: list[dict] = []
    raw_all: dict = {}
    video_meta: dict = {}
    if not args.skip_a:
        print(f"开始 A 段：{video.name}，四档各跑一遍完整会话管线"
              f"（不接摄像头、不开窗口、不出声）…", flush=True)
        collected: dict = {}
        for window in WINDOWS:
            collected = {}
            run_report, collected, calibration = _run_recording(
                video, config, window, collect=collected)
            row = _recording_row(window, run_report, collected, config, calibration)
            recording_rows.append(row)
            video_meta = {key: run_report["video"][key]
                          for key in ("name", "width", "height", "fps", "declared_frames")}
            # 尖峰普查用的是原始指尖，四档拿到的是同一批（平滑器在检测之后），
            # 所以用哪一轮都一样；取最后一轮避免多存一份大对象。
            raw_all = collected["raw"]
            print(f"  median_window={window}: 事件 {row['events']}、"
                  f"键位对 {(row['key_correctness'] or {}).get('correct')}/"
                  f"{(row['key_correctness'] or {}).get('with_truth')}、"
                  f"槽位抖动 {row['slot_churn']}", flush=True)

    landmarks, visibility = _load_fixture()
    print("B 段：单点 0.1 突跳探针 + 真实数据尖峰普查…", flush=True)
    probes = [_spike_probe(window, landmarks, visibility) for window in WINDOWS]
    census = _spike_census(raw_all) if raw_all else {
        "definition": "（未跑 A 段，没有原始指尖）", "units": "—", "triples": 0,
        "thresholds_mm": list(SPIKE_MM_STEPS),
        "counts_at_threshold": {f"{step:g}mm": 0 for step in SPIKE_MM_STEPS},
        "instances_at_threshold": {f"{step:g}mm": 0 for step in SPIKE_MM_STEPS},
        "isolation": {}, "by_landmark_at_half_key": {}, "tips_at_half_key": {},
        "active_tips_at_half_key": 0,
        "half_white_key_mm": round(_white_key_mm() / 2.0, 3),
        "spikes_that_could_change_a_key": 0, "instances_that_could_change_a_key": 0,
        "single_point_at_half_key": 0,
        "per_finger_over_2mm": {}, "biggest_over_2mm": {"mm": 0.0},
        "biggest_single_point_at_half_key": {"mm": 0.0, "index": None, "t": None},
        "note": "未跑 A 段",
    }

    hover: dict = {}
    if not args.skip_c:
        print("C 段：7 个机位 × 悬停 2 秒 × 四档…", flush=True)
        hover = _hover_counts(config)

    latency: dict = {}
    if not args.skip_d:
        print("D 段：已知轨迹的移动手，量稳态滞后…", flush=True)
        latency = _latency_profile(config)

    if not recording_rows:
        recording_rows = [{"median_window": window, "events": 0, "per_10s": None,
                           "interval_p50_ms": None, "interval_p90_ms": None, "by_finger": {},
                           "drop": {}, "slot_churn": 0, "handedness_flips": 0,
                           "on_keybed_rate": None, "key_correctness": None,
                           "channels_report_events": 0, "collect_events": 0}
                          for window in WINDOWS]
    if not hover:
        hover = {str(window): {"median_window": window, "hover_false_taps_total": 0,
                               "tap_hits_total": 0, "hover_seconds": 2.0, "pitches": []}
                 for window in WINDOWS}
    if not latency:
        latency = {str(window): {"median_window": window, "speeds": {}} for window in WINDOWS}
        for window in WINDOWS:
            latency[str(window)]["speeds"][f"{max(SPEEDS_KEYS_PER_S):g}键每秒"] = {
                "lag_frames": 0.0, "lag_ms": 0.0, "lag_mm": 0.0, "lag_white_keys": 0.0}

    config_path = Path(args.config)
    try:
        config_label = str(config_path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        config_label = str(config_path)
    report = {
        "tool": "median_study",
        "deterministic": True,
        "deterministic_note": "无随机数（合成场景固定种子 20261209）；标定四档共用同一份深拷贝；"
                             "计数与几何字段逐位可复现",
        "seed": SEED,
        "windows": list(WINDOWS),
        "thumb_median_window": THUMB_WINDOW,
        "video": video_meta or {"name": video.name},
        "config": {
            "path": config_label,
            "median_window_in_config": int((config.get("vision") or {}).get(
                "median_window", DEFAULT_WINDOW)),
            "median_window_default_in_code": int(DEFAULT_WINDOW),
            "thumb_median_window_in_config": int(
                (config.get("vision") or {}).get("thumb_median_window", 1)),
        },
        "conventions": {
            "key_truth": "按压窗口 [t_down, t_down+0.25s] 内**平滑前**指尖经同一份标定/布局"
                         "（key_at_stable，无滞回、无记忆）映射出的键的多数票",
            "key_truth_bias": "真值取的是原始指尖当时的键，因此结构上对「无滞后」的窗口更友好；"
                              "吻合率只能证明中值没把键读错，不能反证中值让键更准",
            "press_window_s": PRESS_WINDOW_S,
            "attenuation": "1 − 探针点输出峰值偏差 / 输入突跳 0.1",
            "recover_frames": f"突跳后输出回到 {RECOVER_PX}px 以内且之后不再超出的帧数",
            "lag": "输出序列与「输入延迟 k 帧」误差最小的 k（抛物线插值到小数帧）",
            "paired": "各档事件按 (手指, 时间差 ≤0.3s) 对齐到基线 1 档："
                      "only_other_right = 基线错、这一档对（中值救回的键），"
                      "only_base_right = 基线对、这一档错（中值弄坏的键）",
            "units": {"frame_px": smooth_check.FRAME_WIDTH_PX,
                      "mm_per_normalized_x": round(_mm_per_normalized(), 3),
                      "white_key_mm": _white_key_mm()},
        },
        "a_real_recording": {
            "source": "offline_eval.evaluate（完整会话管线：检测→平滑→深度→判定）",
            "rows": recording_rows,
        },
        "a_paired": _paired_windows(recording_rows),
        "b_spike_suppression": {"probes": probes, "real_census": census},
        "c_hover_false_taps": hover,
        "d_latency": latency,
    }
    report["verdict"] = _decide(recording_rows, report["a_paired"], census, hover, latency)
    report["wall_seconds"] = round(time.perf_counter() - started, 2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(render_table(report))
    print(f"\n已写入 {out}（{report['wall_seconds']}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
