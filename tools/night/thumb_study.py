"""拇指专项：在同一段录屏上逐根手指对账，回答“拇指为什么更难敲响”。

为什么单独为拇指写一个脚本
--------------------------
队友的两条现场反馈（“拇指敲响还是有问题”“训练那个模型的时候没训练拇指”）把拇指
变成了最后一个硬问题。我们这条线与他们的不同（CNN 默认关、判定走 3D 深度），所以
不能照搬结论，只能逐条验假设。这里把三条假设都变成可实算的数字：

- **A｜拇指的下压方向与掌面法向不共面** → `depth.py` 里
  `dot(tip − MCP_thumb, normal)` 会系统性偏小 → *同一个动作，拇指要比别的指头更深才越阈*。
  度量：逐指**峰值深度**与**逐帧深度**分布，拇指单独一组与其他指头比；再用
  `tools/night/tilt_model.py` 的几何模型算“同样的真实下落，各指测得多少深度”
  （这条才是机制证据——真实数据里的差距也可能是“拇指本来就按得轻”）。
- **B｜Do 在键床最左端，拇指够左时落在 `keybed_mm` 外** → `key_at_stable` 返回 None
  → *整次按压都没落在键上，直接丢掉*。度量：逐指指尖的桌面毫米坐标落在键床外的
  比例、到键床边缘的最近距离分布，以及“落在键 0 / 键 12（两组八度的 Do）”的比例。
- **C｜CNN 未训拇指** → 启用 `paper_contact_ai` 后拇指会被误否决。这一条**本机无法实测**
  （没有 `.h5` 权重），只能在 `tests/test_thumb.py` 里用替身模型钉住行为；本脚本只把
  配置现状写进 JSON。

口径（与 `offline_eval.py` 对齐，不另起一套）
-------------------------------------------
- 标定：复用 `offline_eval.calibrate_from_video`（四角标 + 残差合格，否则部分标定）；
- 手部：`HandTracker` → `VisionSmoother` → `PianoSession`（完整会话管线，
  含单应性、键位滞回、3D 深度、敲击状态机、判定、发声调用）；
- 事件：取 `PianoSession.process()` 的返回值（真的会走到发声的那一份）；
- 按压尝试：拦检测器的 `_finish_press` / `_abort`（与被拦对象签名相同、返回值原样
  透传，只观察不改判定），因此“动了但没成事件”的那部分也进统计——这正是拇指的
  典型症状（动了，但不响），只看事件数会把它漏掉。

用法::

    python -m tools.night.thumb_study                       # 自动挑 _output 里最大的录屏
    python -m tools.night.thumb_study --video _output/taps_xxx.mp4
    python -m tools.night.thumb_study --max-frames 200       # 只跑前 200 帧（快点看形状）
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from dataclasses import dataclass, field
from math import hypot
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # 直接 `python tools/night/thumb_study.py` 时 import src 会失败
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.core.audio.midi import NoteTrack  # noqa: E402
from src.core.session import PianoSession  # noqa: E402
from src.core.vision.capture import VideoFileCapture  # noqa: E402
from src.core.vision.depth import PalmDepthEstimator  # noqa: E402
from src.core.vision.hands import HandTracker  # noqa: E402
from src.core.vision.schema import Hand as VisionHand  # noqa: E402
from src.core.vision.schema import HandFrame as VisionHandFrame  # noqa: E402
from tools.night.live_check import _smoother_from_config, percentile  # noqa: E402
from tools.night.offline_eval import calibrate_from_video, probe_video  # noqa: E402
from tools.night.tilt_model import STYLE_CURL, HandPose  # noqa: E402

MODEL = ROOT / "models" / "hand_landmarker.task"
# MediaPipe 21 点里的五个指尖下标（与 `core.vision.depth.TIPS` 同一张表，这里不 import
# 是为了让脚本在 depth 模块改动时分不清口径——指尖下标是解剖学常量，不会变）。
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
# 拇指的样本下限：少于这么多次**按压尝试**就说“样本不足”，改用合成场景补证据。
# 5 这个数是本仓库的既有约定（`test_live_check_stats.py` 里统计类字段的最小样本），
# 再少的话 p50 就是“一两个数字”，写进报告会误导。
MIN_THUMB_SAMPLES = 5
# 行程代理的窗口：60 帧 @30fps ≈ 2 秒。检测器的静止基线是“平时慢跟、抬起快跟”，
# 这里用固定窗口里的“最抬起值”当基线，是同一套约定的离线近似（只作诊断，不参与判定）。
EXCURSION_WINDOW = 60


# ---------------------------------------------------------------------------
# 一、采集：一次遍历同时拿事件、按压尝试与指尖几何
# ---------------------------------------------------------------------------

@dataclass
class PressRecorder:
    """按压尝试的原始记录（每行一次按压）。

    `attempts` 是**结算过**的按压（`_finish_press`，含被拒收的）；
    `aborted` 是被放弃的按压（按住超时 / 横向漂移 / 连续丢失），
    两者合起来才是“手真的做过几次下压动作”。
    """

    attempts: list = field(default_factory=list)
    aborted: list = field(default_factory=list)
    events: list = field(default_factory=list)

    def record_event(self, event) -> None:
        self.events.append({
            "t": round(float(event.ts), 4),
            "key_id": int(event.key_id),
            "finger": FINGERS[int(event.finger)] if 0 <= int(event.finger) < len(FINGERS)
            else str(event.finger),
        })


def _press_row(tracker, press) -> dict:
    """一次按压的可对账字段。`press` 为 None 时也返回一行（只有手指名），便于计数。"""
    row = {
        "finger": str(getattr(tracker, "finger", "?")),
        "hand": str(getattr(tracker, "hand", "?")),
        "peak_mm": None,
        "frames": None,
        "duration_s": None,
        "key": None,
    }
    if press is None:
        return row
    row["peak_mm"] = round(float(press.depth_peak), 3)
    row["frames"] = int(press.frames)
    key_votes = getattr(press, "key_votes", None) or {}
    if key_votes:
        row["key"] = int(max(key_votes, key=key_votes.get))
    return row


def instrument(detector, rec: PressRecorder, edge_snap: dict | None = None) -> None:
    """拦 `_finish_press` / `_abort`，只观察不改判定（参数与返回值原样透传）。

    顺带接管 `_log` 收集**丢弃原因**：检测器把每条“为什么不要这一次按压”写成一句中文
    日志（`_finish_press` 里那串 `self._log(f"丢弃 …")`），但那句日志受 `verbose` 控制。
    只看“采纳/不采纳”两个数字，分不清拇指是死在深度、键位还是去抖上，而这三处的修法
    完全不同——所以原因必须进账。`_log` 的默认实现只在 verbose 时打印，这里换成
    “记进缓冲、不打印”，对判定没有任何影响。

    `edge_snap` 是**这一帧**每个指尖到键床的距离（调用方在 `session.process` 之前填好），
    用来回答“这次落空的按压，当时离键床有多远”——即“边缘容忍开 2mm 能不能救回来”。
    """
    original_finish = detector._finish_press
    original_abort = detector._abort
    sink: list = []

    def collecting_log(message: str) -> None:
        sink.append(str(message))

    detector._log = collecting_log

    def _edge_of(tracker) -> float | None:
        if not edge_snap:
            return None
        key = (str(tracker.slot) if getattr(tracker, "slot", None)
               else str(getattr(tracker, "hand", "")).lower(), str(tracker.finger))
        value = edge_snap.get(key)
        return None if value is None else round(float(value), 3)

    def counting_finish(tracker, t_end, now):
        row = _press_row(tracker, tracker.press)
        row["duration_s"] = round(float(max(0.0, t_end - tracker.press.t_start)), 4) \
            if tracker.press is not None else None
        row["edge_mm"] = _edge_of(tracker)
        sink.clear()
        event = original_finish(tracker, t_end, now)
        row["accepted"] = event is not None
        row["reason"] = "accepted" if event is not None else classify(sink)
        rec.attempts.append(row)
        return event

    def counting_abort(tracker, now):
        row = _press_row(tracker, tracker.press)
        row["edge_mm"] = _edge_of(tracker)
        sink.clear()
        result = original_abort(tracker, now)
        row["accepted"] = False
        row["reason"] = classify(sink, default="aborted")
        rec.aborted.append(row)
        return result

    detector._finish_press = counting_finish
    detector._abort = counting_abort


# 丢弃原因的分类表：(标签, 日志里的关键字)。顺序即优先级——一句日志只归一类。
DROP_REASONS = (
    ("no_key", "整次按压都没落在键上"),
    ("stability", "键稳定性"),
    ("cooldown", "同键冷却"),
    ("duration", "时长"),
    ("frames", "帧数"),
    ("confidence", "可信度"),
    ("slide", "横向漂移"),
    ("timeout", "按住超时"),
    ("lost", "连续丢失"),
)
REASON_LABELS = {
    "accepted": "成事件",
    "no_key": "没落在键上",
    "stability": "键稳定性",
    "cooldown": "同键冷却",
    "duration": "时长不合",
    "frames": "帧数不足",
    "confidence": "可信度低",
    "slide": "横向漂移",
    "timeout": "按住超时",
    "lost": "连续丢失",
    "aborted": "放弃(未记原因)",
    "unknown": "未知",
}


def classify(messages, default: str = "unknown") -> str:
    """把一次按压期间的日志归到一个原因标签上（读不到就给 `default`）。"""
    if not messages:
        return default
    for line in messages:
        for label, keyword in DROP_REASONS:
            if keyword in line:
                return label
    return default


@dataclass
class TipGeometry:
    """指尖落在键床上的几何账（按手指分组）。

    只关心两件事：**在不在键床上**（不在 → 这次按压无论多深都白费），以及
    **离键床边缘多远**（决定“边缘容忍”该开多大）。
    """

    keybed: tuple
    frames: dict = field(default_factory=lambda: {f: 0 for f in FINGERS})
    outside: dict = field(default_factory=lambda: {f: 0 for f in FINGERS})
    out_left: dict = field(default_factory=lambda: {f: 0 for f in FINGERS})
    out_right: dict = field(default_factory=lambda: {f: 0 for f in FINGERS})
    out_top: dict = field(default_factory=lambda: {f: 0 for f in FINGERS})
    out_bottom: dict = field(default_factory=lambda: {f: 0 for f in FINGERS})
    dist_mm: dict = field(default_factory=lambda: {f: [] for f in FINGERS})
    # 键床外的距离分档：这是“边缘容忍该开多大”的直接读数。分档刻意在 0.5~5mm 之间
    # 切细——2mm 级的容忍只对“差一点点”有用，对“差 80mm”是灾难。
    dist_buckets: dict = field(default_factory=lambda: {f: {} for f in FINGERS})
    keys: dict = field(default_factory=lambda: {f: {} for f in FINGERS})
    # 拇指单独再看一层：落在“键床外但夹进最近边缘能归到哪个键”，
    # 这是“边缘容忍”开关打开后会多救回多少帧的直接读数。
    thumb_snap_keys: dict = field(default_factory=dict)

    def observe(self, x: float, y: float, finger: str, key_id, snap_key) -> None:
        left, top, right, bottom = (float(v) for v in self.keybed)
        self.frames[finger] += 1
        dx = max(left - x, 0.0, x - right)
        dy = max(top - y, 0.0, y - bottom)
        distance = hypot(dx, dy)
        if dx > 0.0 or dy > 0.0:
            self.outside[finger] += 1
            self.out_left[finger] += 1 if x < left else 0
            self.out_right[finger] += 1 if x > right else 0
            self.out_top[finger] += 1 if y < top else 0
            self.out_bottom[finger] += 1 if y > bottom else 0
            self.dist_mm[finger].append(round(float(distance), 3))
            bucket = _bucket_of(distance)
            self.dist_buckets[finger][bucket] = self.dist_buckets[finger].get(bucket, 0) + 1
            if finger == "thumb":
                label = "无键" if snap_key is None else str(int(snap_key))
                self.thumb_snap_keys[label] = self.thumb_snap_keys.get(label, 0) + 1
        label = "无键" if key_id is None else str(int(key_id))
        self.keys[finger][label] = self.keys[finger].get(label, 0) + 1

    def summary(self) -> dict:
        out = {}
        for finger in FINGERS:
            total = self.frames[finger]
            dist = self.dist_mm[finger]
            out[finger] = {
                "frames": total,
                "outside": self.outside[finger],
                "outside_share": round(self.outside[finger] / total, 4) if total else None,
                "outside_by_side": {
                    "left": self.out_left[finger],
                    "right": self.out_right[finger],
                    "top": self.out_top[finger],
                    "bottom": self.out_bottom[finger],
                },
                "edge_distance_mm": _quantiles(dist, (50, 90, 95)),
                "edge_distance_buckets": self.dist_buckets[finger],
                "keys": dict(sorted(self.keys[finger].items())),
            }
        out["thumb_snap_keys"] = dict(sorted(self.thumb_snap_keys.items()))
        return out


# ---------------------------------------------------------------------------
# 二、统计小工具
# ---------------------------------------------------------------------------

def _bucket_of(distance_mm: float) -> str:
    """键床外距离分档（毫米）。2mm 级容忍只对“差一点点”有用，所以 0~5mm 切得细。"""
    if distance_mm <= 0.5:
        return "0-0.5"
    if distance_mm <= 1.0:
        return "0.5-1"
    if distance_mm <= 2.0:
        return "1-2"
    if distance_mm <= 5.0:
        return "2-5"
    if distance_mm <= 10.0:
        return "5-10"
    if distance_mm <= 30.0:
        return "10-30"
    return "30+"


def _quantiles(values, qs=(50, 90, 95)) -> dict:
    """分位数（空列表时全部 None，不返回假 0）。"""
    clean = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    out = {"n": len(clean)}
    for q in qs:
        out[f"p{int(q)}"] = (round(float(percentile(clean, q)), 3) if clean else None)
    out["max"] = round(max(clean), 3) if clean else None
    return out


def _reason_counts(attempts, aborted, finger: str) -> dict:
    """这一根手指的丢弃原因计数（含成事件那一类）。"""
    counts: dict = {}
    for row in attempts:
        if row["finger"] != finger:
            continue
        label = row.get("reason") or "unknown"
        counts[label] = counts.get(label, 0) + 1
    for row in aborted:
        if row["finger"] != finger:
            continue
        label = row.get("reason") or "aborted"
        counts[label] = counts.get(label, 0) + 1
    return {REASON_LABELS.get(key, key): counts[key]
            for key in sorted(counts, key=counts.get, reverse=True)}


def _by_finger(rec: PressRecorder, frame_depths: dict, excursions: dict,
               keys_mm: dict) -> dict:
    """逐指的 5 组数字：事件数 / 按压尝试数 / 峰值深度 / 解剖位 / 相对自身静止的行程。"""
    attempts = rec.attempts
    out = {}
    for finger in FINGERS:
        mine = [row for row in attempts if row["finger"] == finger]
        accepted = [row for row in mine if row.get("accepted")]
        peaks_all = [row["peak_mm"] for row in mine if row["peak_mm"] is not None]
        peaks_ok = [row["peak_mm"] for row in accepted if row["peak_mm"] is not None]
        out[finger] = {
            "events": sum(1 for row in rec.events if row["finger"] == finger),
            "attempts": len(mine),
            "attempts_accepted": len(accepted),
            "aborted": sum(1 for row in rec.aborted if row["finger"] == finger),
            # 每一次“动了但没成事件”死在哪一步：这张表决定该改哪一处。
            "drop_reasons": _reason_counts(mine, rec.aborted, finger),
            "peak_mm_all": _quantiles(peaks_all),
            "peak_mm_accepted": _quantiles(peaks_ok),
            # 解剖位：`dot(tip−MCP, 掌面法向)` 的绝对值，主要反映“这根手指平时就蜷多少”，
            # **不是**行程，不能拿来直接比“谁按得更深”。
            "anatomical_mm": _quantiles(frame_depths.get(finger, [])),
            # 行程代理：解剖位减去它自己最近 2 秒的“最抬起值”，与检测器的静止基线
            # 同一套约定（抬起=基线，下压=行程）。没有事件的手指也能看这一组。
            "excursion_mm": _quantiles(excursions.get(finger, [])),
            "keys_mm": keys_mm.get(finger),
        }
    return out


# ---------------------------------------------------------------------------
# 三、真实录屏：一遍遍历
# ---------------------------------------------------------------------------

def study_video(video: Path, config: dict, *, max_frames: int = 0) -> dict:
    """跑一遍完整会话管线，返回逐指对账。`max_frames=0` 表示跑完整段。"""
    config = dict(config)
    config["debug_taps"] = False  # 逐帧日志会盖住摘要
    camera_cfg = dict(config.get("camera") or {})
    vision_cfg = dict(config.get("vision") or {})
    paper = config["keyboard_paper"]
    keybed = tuple(float(v) for v in paper["keybed_mm"])
    meta = probe_video(video)
    calibration, calib_info = calibrate_from_video(video, config)
    report = {
        "video": video.name,
        "probe": meta,
        "calibration": {k: calib_info.get(k) for k in
                        ("status", "path", "reproj_mm", "elevation_deg", "quality",
                         "used_ids", "missing_ids")},
        "keybed_mm": list(keybed),
        "active_fingers": list((config.get("detector") or {}).get(
            "active_fingers", ["thumb", "index", "middle"])),
    }
    if calibration is None:
        report["status"] = "uncalibrated"
        report["note"] = "这段录屏标定不出来（角标太少或残差过大），逐指几何无法对账"
        return report

    rec = PressRecorder()
    geometry = TipGeometry(keybed=keybed)
    frame_depths: dict = {f: [] for f in FINGERS}
    excursions: dict = {f: [] for f in FINGERS}
    excursion_arm: dict = {f: deque(maxlen=EXCURSION_WINDOW) for f in FINGERS}
    edge_snap: dict = {}  # 每帧刷新：(手 key, 手指) → 指尖到键床的距离 mm
    clock = _IdleClock()
    session = PianoSession(config, _CountingSink(clock), NoteTrack(), calibration)
    instrument(session.detector, rec, edge_snap)
    # 与会话判定用的是同一套键床（`src.app.keyboard`），不另算一份：
    # 探针说“在键床上”、会话说“不在”，这种自相矛盾会把排查带偏。
    layout = session.layout
    hysteresis = float(getattr(session, "hysteresis_mm", 3.0))
    trust_band = getattr(session, "trusted_band", None)

    tracker = HandTracker(
        model_path=str(MODEL), mirror=False,
        swap_handedness=bool(camera_cfg.get("swap_handedness", False)),
        num_hands=int(camera_cfg.get("num_hands", 2)),
        min_hand_detection_confidence=float(
            camera_cfg.get("min_hand_detection_confidence", 0.4)),
        min_hand_presence_confidence=float(
            camera_cfg.get("min_hand_presence_confidence", 0.4)),
        min_tracking_confidence=float(camera_cfg.get("min_tracking_confidence", 0.55)),
    )
    smoother = _smoother_from_config(vision_cfg)
    source = VideoFileCapture(str(video), mirror=False).start()
    frames = hands_total = bad_frames = 0
    try:
        with tracker:
            while True:
                if max_frames and frames >= int(max_frames):
                    break
                item = source.read()
                if item is None:
                    break
                frame, ts = item
                ts = float(ts)
                height, width = frame.shape[:2]
                clock.advance_to(ts)
                try:
                    hands = tracker.detect(frame, ts)
                except Exception:  # noqa: BLE001 - 单帧失败不该毁掉整轮
                    bad_frames += 1
                    frames += 1
                    continue
                hand_frame = smoother.process(hands, ts)
                hands_total += len(hands)
                edge_snap.clear()
                # 几何账用**平滑后**的手：会话看到的就是这一份坐标。
                for hand in hand_frame.hands:
                    pixels = np.column_stack([hand.landmarks[:, 0] * width,
                                              hand.landmarks[:, 1] * height])
                    desk = calibration.to_desk(pixels)
                    # 与会话同一把钥匙（槽位优先，否则手别小写），`_finish_press` 靠它回查。
                    state_key = str(hand.slot) if getattr(hand, "slot", None) \
                        else str(hand.handedness).lower()
                    for finger in FINGERS:
                        index = TIPS[finger]
                        x, y = float(desk[index][0]), float(desk[index][1])
                        if trust_band is not None and not (trust_band[0] <= y <= trust_band[1]):
                            continue
                        key_id = layout.key_at_stable((x, y), last_key_id=None,
                                                      hysteresis_mm=0.0)
                        # 边缘容忍会归到哪个键：把点夹进键床内再看一次。
                        snap_x = min(max(x, keybed[0]), keybed[2] - 1e-6)
                        snap_y = min(max(y, keybed[1]), keybed[3] - 1e-6)
                        snap_key = layout.key_at_stable((snap_x, snap_y), last_key_id=None,
                                                        hysteresis_mm=0.0)
                        geometry.observe(x, y, finger, key_id, snap_key)
                        dx = max(keybed[0] - x, 0.0, x - keybed[2])
                        dy = max(keybed[1] - y, 0.0, y - keybed[3])
                        edge_snap[(state_key, finger)] = hypot(dx, dy)
                try:
                    results = session.process(hand_frame, width, height)
                except Exception:  # noqa: BLE001
                    bad_frames += 1
                    results = []
                for event, _judgement in results:
                    rec.record_event(event)
                for (state_key, finger), value in session.last_depths.items():
                    if finger in frame_depths:
                        frame_depths[finger].append(float(value))
                        arm = excursion_arm[finger]
                        arm.append(float(value))
                        # 行程代理：减去自己最近 `EXCURSION_WINDOW` 帧里的“最抬起值”
                        # （深度越小 = 越抬起）。与检测器“抬起当基线”的约定一致。
                        excursions[finger].append(float(value) - min(arm))
                frames += 1
    finally:
        source.close()

    gate_mm = float((config.get("detector") or {}).get("press_depth_enter", 6.0))
    geo_summary = geometry.summary()
    per_finger = _by_finger(rec, frame_depths, excursions,
                            {finger: geo_summary[finger]["keys"] for finger in FINGERS})
    thumb_events = per_finger["thumb"]["events"]
    thumb_attempts = per_finger["thumb"]["attempts"]
    report.update({
        "status": "ok",
        "frames": frames,
        "hands": hands_total,
        "bad_frames": bad_frames,
        "press_depth_enter_mm": gate_mm,
        "per_finger": per_finger,
        "geometry": geo_summary,
        "attempts": [row for row in rec.attempts if row["finger"] == "thumb"],
        "aborted": [row for row in rec.aborted if row["finger"] == "thumb"],
        "events": sorted(rec.events, key=lambda row: row["t"]),
        "thumb_samples": thumb_attempts,
        "thumb_events": thumb_events,
        # 样本够不够，必须写在结果里而不是留在脑子里：拇指的“描述性对比”在这段录屏上
        # 只有 5 条事件，刚够做分布描述，远不够谈漏检率/误触率。
        "thumb_sample_note": (
            f"拇指事件 {thumb_events} 条 / 按压尝试 {thumb_attempts} 次："
            + ("样本不足（<%d 条），逐指差异请以合成场景 + 真机复验为准" % MIN_THUMB_SAMPLES
               if thumb_events < MIN_THUMB_SAMPLES else
               "可做描述性对比（仍然没有标注，不能说漏检率/误触率）")
        ),
        "hysteresis_mm": hysteresis,
    })
    return report


# ---------------------------------------------------------------------------
# 四、合成场景：拇指敲 Do
# ---------------------------------------------------------------------------
# 为什么要造一段合成的：录屏里拇指只有 5 条事件，靠它验“改完之后会不会好”样本不够；
# 而且真机录屏里**没有**“拇指差一点点出界”的帧（见 §28 的分档），
# “边缘容忍到底救谁”只能在合成场景里把自变量钉成唯一的一根。
#
# 合成场景不是“真机结论”，只是**机制证据**：唯一变量是拇指的真实下落距离/落点。
SYNTH_PITCH_DEG = 51.87   # 与这段录屏标定出来的仰角一致（不是随手编的机位）
# 按压到底时拇指指尖离纸面的高度（毫米）。必须接近 0：单应性假设点在纸面（z=0）上，
# 指尖悬空 10mm 时被投到纸面的位置会偏出 8mm 上下——那样“落点”就不是键中心了，
# 合成的自变量会被透视污染。实测这一条是修合成场景时踩到的坑（见 §28）。
SYNTH_PRESS_Z_MM = 1.5
SYNTH_TRAVEL_MM = 13.0    # 拇指真实下落：13mm × 0.44 ≈ 5.7mm 测得深度，刚好在 6mm 之下
SYNTH_FRAME_DT = 1.0 / 30.0
# 两组八度的第一个音（键盘 0 与 12 都是 C）。队友说的“拇指放在 Do 上”就是这两个键。
DO_KEYS = (0, 12)
# 合成场景里“拇指落在键床左侧之外”要偏出去多少毫米：1.75mm 刚好卡在
# “2mm 容忍能救、1mm 容忍救不了”之间，用来钉住容忍的边界。
EDGE_OUTSIDE_MM = 1.75
# 拇指增益的候选值。来源（两条独立证据落在同一个数上）：
# - 真机录屏峰值深度 p50：拇指 16.40mm，食指 36.34mm / 中指 38.05mm
#   → 36.34/16.40 = 2.22、38.05/16.40 = 2.32（`_output/thumb_study.json`）；
# - 几何模型“同样的真实下落、测得多少深度”：食指 1.03、拇指 0.445
#   → 1.03/0.445 = 2.31（`tools/night/tilt_model.py` + `src/core/vision/depth.py`）。
# 取两者均值附近 2.3，理由与“为什么默认不启用”见 §28。
THUMB_GAIN_CANDIDATE = 2.3


def _degree_for_height(z_mm: float) -> float:
    """求出使拇指指尖停在纸面上方 `z_mm` 的 `thumb_deg`（单调，二分 40 次足够）。"""
    def tip_z(deg: float) -> float:
        pose = HandPose(angles_deg=tuple(STYLE_CURL["rest"]), thumb_deg=float(deg),
                        contact_xy=(0.0, 0.0), pin_tip=False)
        return float(pose.world()[4][2])

    low, high = 0.0, 89.0
    if tip_z(low) <= z_mm:
        return low
    if tip_z(high) >= z_mm:
        return high
    for _ in range(40):
        middle = (low + high) / 2.0
        if tip_z(middle) > z_mm:   # 角度越大指尖越低
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _thumb_press_pose(press_deg: float, target_xy, rest_angles=None) -> HandPose:
    """摆一只手，使**按压姿态**下拇指指尖正好落在 `target_xy`（刚性平移，一步到位）。

    `HandPose` 的 `contact_xy` 定位的是食指 MCP 那一侧的基准点，拇指指尖相对它是固定
    偏移，所以先量出偏移再反解：`contact = target − offset`。
    """
    angles = tuple(rest_angles or STYLE_CURL["rest"])
    probe = HandPose(angles_deg=angles, thumb_deg=float(press_deg),
                     contact_xy=(0.0, 0.0), pin_tip=False)
    offset = probe.world()[4][:2]
    target = np.asarray(target_xy, dtype=float)
    return HandPose(angles_deg=angles, thumb_deg=float(press_deg),
                    contact_xy=(float(target[0] - offset[0]),
                                float(target[1] - offset[1])), pin_tip=False)


def _key_center_mm(paper: dict, key_id: int) -> np.ndarray:
    """某个键在纸面上的落点（白键中心偏下 62% 处，与 `measure_session` 同一口径）。"""
    from src.app.keyboard import KeyboardLayout as AppLayout  # noqa: PLC0415 - 只在合成场景用

    layout = AppLayout(paper)
    left, top, right, bottom = (float(v) for v in paper["keybed_mm"])
    for key in (*layout.black_keys, *layout.white_keys):
        if key.key_id == int(key_id):
            return np.array([(key.left + key.right) / 2.0, top + (bottom - top) * 0.62])
    raise KeyError(f"纸面上没有这个键：{key_id}")


def _paper_center(paper: dict) -> tuple[float, float, float]:
    width, height = paper["page_mm"]
    return (float(width) / 2.0, float(height) / 2.0, 0.0)


def thumb_tap_frames(paper: dict, *, key_id: int = 0, travel_mm: float = SYNTH_TRAVEL_MM,
                     x_mm: float | None = None, press_z_mm: float = SYNTH_PRESS_Z_MM,
                     hover: int = 8, down: int = 3, hold: int = 3, up: int = 4,
                     pitch_deg: float = SYNTH_PITCH_DEG):
    """造一段“拇指敲一下某个键”的手部帧序列 → (frames, calibration, camera)。

    - 手只摆一次：落点由**按压姿态**（指尖贴到 `press_z_mm`）的拇指指尖决定，之后的
      位移全部来自 `thumb_deg`（整手平移在 3D 口径里看不见——`depth.py` 量的是指尖
      相对自己 MCP 的投影，手整体平移时这个量不变）；
    - 静止高度 = `press_z_mm + travel_mm`，所以“真实下落”就是 `travel_mm`；
    - `x_mm` 为 None 时落在键中心，给了就用它（用来造“差一点点出界”的场景）；
    - 图像/世界两路坐标都由 `tilt_model` 生成，与 `measure_session` 同一套几何。
    """
    from tools.night.tilt_model import (  # noqa: PLC0415 - 只有合成场景需要
        Camera, to_hand_local, to_image, paper_calibration,
    )

    camera = Camera.from_pitch(float(pitch_deg), target=_paper_center(paper))
    calibration = paper_calibration(camera, paper)
    target = _key_center_mm(paper, key_id)
    if x_mm is not None:
        target = np.array([float(x_mm), float(target[1])])
    press_deg = _degree_for_height(float(press_z_mm))
    rest_deg = _degree_for_height(float(press_z_mm) + float(travel_mm))

    def desk_of_tip(pose: HandPose) -> np.ndarray:
        image = to_image(pose.world(), camera)
        pixels = np.column_stack([image[:, 0] * camera.width, image[:, 1] * camera.height])
        return np.asarray(calibration.to_desk(pixels)[4], dtype=np.float64)[:2]

    # 落点对齐的是**桌面毫米坐标**（会话真正看到的那个），不是世界坐标：
    # 单应性假设点在纸面上，指腹停 1.5mm 高时投影仍会偏零点几毫米，
    # 而“差 1.75mm 算容忍边界内”这种场景对零点几毫米是敏感的。迭代两三次即收敛。
    world_target = np.asarray(target, dtype=np.float64)
    for _ in range(4):
        pose = _thumb_press_pose(press_deg, world_target)
        delta = np.asarray(target, dtype=np.float64) - desk_of_tip(pose)
        if float(np.max(np.abs(delta))) < 0.02:
            break
        world_target = world_target + delta
    contact = pose.contact_xy
    angles = tuple(STYLE_CURL["rest"])

    def pose_at(deg: float) -> HandPose:
        return HandPose(angles_deg=angles, thumb_deg=float(deg), contact_xy=contact,
                        pin_tip=False)

    plan = [rest_deg] * max(1, int(hover))
    if down > 0:
        plan += [rest_deg + (press_deg - rest_deg) * f / down for f in range(1, down + 1)]
    plan += [press_deg] * max(1, int(hold))
    plan += [press_deg - (press_deg - rest_deg) * f / max(1, up) for f in range(1, up + 1)]
    plan += [rest_deg] * 4

    frames = []
    ts = 0.05
    for deg in plan:
        world_mm = pose_at(deg).world()
        image = to_image(world_mm, camera)
        world = to_hand_local(world_mm)
        frames.append(VisionHandFrame(ts=ts, hands=[
            VisionHand(image.astype(np.float32), "Right", score=0.95, world=world)]))
        ts += SYNTH_FRAME_DT
    return frames, calibration, camera


def run_thumb_tap(paper: dict, config: dict, *, key_id: int = 0,
                  travel_mm: float = SYNTH_TRAVEL_MM, x_mm: float | None = None,
                  gain: float = 1.0, edge_mm: float = 0.0,
                  down: int = 3, hold: int = 3) -> dict:
    """把合成序列喂进**完整会话管线**，返回事件与“这一帧看到的最大拇指深度”。

    `down` 是下压用几帧。它必须和“真实下落”一起看：检测器要求**越阈那一帧**的下压
    速度 ≥ `min_down_velocity`（60mm/s），而拇指的测得深度只有真实落下的 ~0.44 倍，
    落得慢一点就会在阈值附近“停住”（速度掉到 0 而深度刚好压线），结果一帧都不出——
    这是修本场景时实测到的第二个坑（见 §28），所以下面每组的 `down` 是显式给的。
    """
    cfg = dict(config)
    detector_cfg = dict(cfg.get("detector") or {})
    detector_cfg["finger_gain"] = ({"thumb": float(gain)} if float(gain) != 1.0 else {})
    cfg["detector"] = detector_cfg
    vision_cfg = dict(cfg.get("vision") or {})
    vision_cfg["key_edge_mm"] = float(edge_mm)
    cfg["vision"] = vision_cfg
    cfg["debug_taps"] = False

    frames, calibration, camera = thumb_tap_frames(paper, key_id=key_id,
                                                   travel_mm=travel_mm, x_mm=x_mm,
                                                   down=down, hold=hold)
    clock = _IdleClock()
    session = PianoSession(cfg, _CountingSink(clock), NoteTrack(), calibration)
    # 另起一个同参估计器复算“管道里真正看到的拇指深度”（不动会话自己的那份状态）。
    probe = PalmDepthEstimator(
        smoothing=float(vision_cfg.get("world_depth_smoothing", 0.55)),
        gap_reset_s=float(vision_cfg.get("world_depth_gap_s", 0.35)))
    depths: list = []
    keys: list = []
    for frame in frames:
        clock.advance_to(frame.ts)
        for hand in frame.hands:
            world = getattr(hand, "world", None)
            if world is not None:
                value = probe.depths(world, hand.handedness, frame.ts).get("thumb")
                if value is not None:
                    depths.append(float(value))
        for event, _judgement in session.process(frame, camera.width, camera.height):
            keys.append({
                "key_id": int(event.key_id),
                "finger": FINGERS[int(event.finger)],
                "t": round(float(event.ts), 4),
            })
    excursion = (max(depths) - min(depths)) if depths else None
    return {
        "key_id": key_id,
        "travel_mm": travel_mm,
        "x_mm": x_mm,
        "gain": float(gain),
        "edge_mm": float(edge_mm),
        "measured_peak_mm": None if excursion is None else round(excursion, 2),
        "events": keys,
        "event_count": len(keys),
        "keys": sorted({row["key_id"] for row in keys}),
    }


def synthetic_matrix(paper: dict, config: dict) -> list[dict]:
    """合成场景矩阵：落点（键中心 / 差 1.75mm 出界）× 增益 × 边缘容忍。

    设计要点：**一次只动一个自变量**（同一个 tap 形状里只改增益或只改容忍）。
    - 落在键中心、真实下落 13mm → 测得约 5.4mm（阈值 6mm），只在增益这一维上成败；
    - 落在键床左侧 1.75mm、真实下落 22mm（测得约 9mm，深度够；下压 2 帧保证越阈那一帧
      还有速度）→ 只在边缘容忍这一维上成败。
    """
    rows = [run_thumb_tap(paper, config, key_id=key, travel_mm=SYNTH_TRAVEL_MM)
            for key in DO_KEYS]
    rows.append(run_thumb_tap(paper, config, key_id=0, travel_mm=SYNTH_TRAVEL_MM,
                              gain=THUMB_GAIN_CANDIDATE))
    left = float(paper["keybed_mm"][0])
    for edge in (0.0, 1.0, 2.0):
        rows.append(run_thumb_tap(paper, config, key_id=0, travel_mm=22.0,
                                  x_mm=left - EDGE_OUTSIDE_MM, edge_mm=edge, down=2))
    return rows


class _IdleClock:
    """会话只要求 `clock.started` 与 `clock.now()`；回放里时间由帧驱动。"""
    started = True

    def __init__(self) -> None:
        self.t = 0.0

    def advance_to(self, ts: float) -> None:
        self.t = float(ts)

    def now(self) -> float:
        return self.t


class _CountingSink:
    """离线不发声：只记调用（`PianoSession` 会调 `synth.play`）。"""

    def __init__(self, clock: _IdleClock) -> None:
        self.clock = clock
        self.played: list = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.played.append((int(key_id), float(velocity)))


def main() -> int:
    args = _parse_args()
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    config = apply_overrides(config, thumb_gain=args.thumb_gain, edge_mm=args.edge_mm)
    report = study_video(args.video, config, max_frames=args.max_frames)
    report["overrides"] = {"thumb_gain": args.thumb_gain, "edge_mm": args.edge_mm}
    print(render(report))
    if not args.no_synthetic:
        paper = config["keyboard_paper"]
        report["synthetic"] = synthetic_matrix(paper, config)
        print()
        print(render_synthetic(report["synthetic"]))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "thumb_study.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out / 'thumb_study.json'}")
    return 0


def apply_overrides(config: dict, *, thumb_gain: float | None = None,
                    edge_mm: float | None = None) -> dict:
    """A/B 用：把拇指增益 / 边缘容忍临时写进配置（不改 `config/dev.json`）。"""
    out = dict(config)
    detector = dict(out.get("detector") or {})
    if thumb_gain is not None:
        detector["finger_gain"] = ({"thumb": float(thumb_gain)}
                                   if float(thumb_gain) != 1.0 else {})
    out["detector"] = detector
    vision = dict(out.get("vision") or {})
    if edge_mm is not None:
        vision["key_edge_mm"] = float(edge_mm)
    out["vision"] = vision
    return out


def render_synthetic(rows) -> str:
    """合成场景的 stdout 表：落点 / 真实下落 / 增益 / 容忍 → 事件。"""
    lines = ["合成场景（拇指敲 Do，唯一自变量是落点或增益；不是真机结论）：",
             f"{'落点':<22}{'真实下落':>9}{'增益':>6}{'容忍':>6}{'测得峰值':>9}"
             f"{'事件':>5}  键号"]
    for row in rows:
        where = ("键中心" if row["x_mm"] is None else f"x={row['x_mm']:.2f}mm")
        lines.append(
            f"{'键 ' + str(row['key_id']) + ' ' + where:<22}"
            f"{row['travel_mm']:>8.1f}mm{row['gain']:>6.1f}{row['edge_mm']:>6.1f}"
            f"{_num(row['measured_peak_mm']):>9}{row['event_count']:>5}  {row['keys']}")
    return "\n".join(lines)


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="拇指专项测量（每指事件数/深度/键床外比例）")
    parser.add_argument("--video", type=Path, default=None,
                        help="录屏路径（默认 _output 里最大的 mp4）")
    parser.add_argument("--max-frames", type=int, default=0, help="只跑前 N 帧（0 = 全部）")
    parser.add_argument("--thumb-gain", type=float, default=None,
                        help="A/B 用：把拇指的深度增益设成这个值（缺省按 config，即 1.0）")
    parser.add_argument("--edge-mm", type=float, default=None,
                        help="A/B 用：键床边缘容忍（毫米，缺省按 config，即 0 = 关）")
    parser.add_argument("--no-synthetic", action="store_true", help="跳过合成场景（快一点）")
    parser.add_argument("--out", type=Path, default=ROOT / "_output")
    args = parser.parse_args(argv)
    if args.video is None:
        args.video = _latest_video()
    return args


def _latest_video() -> Path:
    candidates = sorted((ROOT / "_output").glob("taps_*.mp4"),
                        key=lambda path: path.stat().st_size)
    if not candidates:
        raise SystemExit("_output 里没有 taps_*.mp4，请用 --video 指定录屏")
    return candidates[-1]


def render(report: dict) -> str:
    """stdout 表：三块——逐指总账、峰值深度对比、键床几何。"""
    lines = [f"录屏 {report['video']}  "
             f"{report.get('frames', 0)} 帧 / {report.get('hands', 0)} 只手  "
             f"标定 {report.get('calibration', {}).get('path')} "
             f"残差 {report.get('calibration', {}).get('reproj_mm')}mm"]
    if report.get("status") != "ok":
        lines.append(f"状态：{report.get('status')}  {report.get('note', '')}")
        return "\n".join(lines)
    lines.append(f"越阈阈值 press_depth_enter = {report['press_depth_enter_mm']}mm")
    lines.append(report.get("thumb_sample_note", ""))
    lines.append("")
    lines.append(f"{'手指':<7}{'事件':>5}{'尝试':>5}{'采纳':>5}{'放弃':>5}"
                 f"{'峰值p50':>9}{'峰值p90':>9}{'峰值max':>9}"
                 f"{'行程p95':>9}{'行程max':>9}{'解剖p50':>9}")
    for finger in FINGERS:
        row = report["per_finger"][finger]
        peak = row["peak_mm_all"]
        travel = row["excursion_mm"]
        anat = row["anatomical_mm"]
        lines.append(
            f"{finger:<7}{row['events']:>5}{row['attempts']:>5}"
            f"{row['attempts_accepted']:>5}{row['aborted']:>5}"
            f"{_num(peak.get('p50')):>9}{_num(peak.get('p90')):>9}{_num(peak.get('max')):>9}"
            f"{_num(travel.get('p95')):>9}{_num(travel.get('max')):>9}"
            f"{_num(anat.get('p50')):>9}")
    lines.append("")
    lines.append(f"{'手指':<7}{'帧数':>6}{'键床外':>7}{'占比':>8}{'左':>4}{'右':>4}{'上':>4}{'下':>4}"
                 f"{'最近边缘p50':>12}{'p95':>7}")
    for finger in FINGERS:
        geo = report["geometry"][finger]
        side = geo["outside_by_side"]
        lines.append(
            f"{finger:<7}{geo['frames']:>6}{geo['outside']:>7}"
            f"{_num(geo['outside_share']):>8}{side['left']:>4}{side['right']:>4}"
            f"{side['top']:>4}{side['bottom']:>4}"
            f"{_num(geo['edge_distance_mm'].get('p50')):>12}"
            f"{_num(geo['edge_distance_mm'].get('p95')):>7}")
    thumb_keys = report["geometry"]["thumb"]["keys"]
    lines.append(f"拇指落键直方图（键号: 帧数）：{thumb_keys}")
    lines.append(f"拇指键床外时“夹到最近边缘”会归到：{report['geometry']['thumb_snap_keys']}")
    lines.append(f"拇指键床外距离分档（mm: 帧数）："
                 f"{report['geometry']['thumb']['edge_distance_buckets']}")
    lines.append("")
    lines.append("丢弃原因（每根手指“动了但没成事件”死在哪一步）：")
    for finger in FINGERS:
        row = report["per_finger"][finger]
        lines.append(f"  {finger:<7}{row['drop_reasons']}")
    return "\n".join(lines)


def _num(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


if __name__ == "__main__":
    raise SystemExit(main())
