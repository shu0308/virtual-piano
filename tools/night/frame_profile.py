"""每帧开销剖析：把单帧拆成阶段分别计时，回答"该改哪一段"。

这是什么
--------
输入一段已有录屏，按 `src/app/camera_play.py` 里**每帧真正做的那几件事**逐帧跑一遍，
把一帧切成若干阶段分别计时，输出 `_output/frame_profile.json`：每阶段的
p50 / p95 / p99、占总时间的比例，以及按比例排序的前 3 个热点。

为什么需要它（`offline_eval` 已经给了帧耗时，为什么还要单独一份）
------------------------------------------------------------------
`offline_eval.py` 只切到四段（检测 / 平滑 / 深度 / 会话），而它跑的是**会话管线**、
不是 App 的帧循环：绘制与预览重投影那两段根本不在里面，检测阶段内部也没有拆开。
于是"p50 ≈ 19ms"这个数字回答不了任何决策问题：
- 是 MediaPipe 推理慢，还是我们喂给它的那两行转换慢？
- 预览重投影（`warpPerspective`）值不值得为它做缓存/跳过的分支？
- 平滑那个纯 Python 循环算不算一把开销？

所以这里做三件 offline_eval 不做的事：
1. **按 App 的真实帧循环跑**（含 `frame.copy()` + `draw_overlay` + `rectify_preview`
   + 状态条），而不是只跑到会话为止；
2. **把 `detect` 内部再拆成 `pre` / `infer` / `post`**（靠 `HandTracker` 的
   `StageMarks` 旁路，默认路径一次时钟都不读，不开剖析时开销为零）；
3. **报"占总时间"的比例**，并且**重复多次取中位数**——绝对毫秒随机器负载漂，
   比例才稳定可引用（见下面"口径"）。

口径（引用数字前必须先读这段）
------------------------------
- **绝对毫秒不可跨机、不可跨负载引用。** 同一份代码在同一台机器上背靠背跑三次，
  p50 也能差 5~10%（风扇、别的进程、睿频都会掺进来）。所以报告里只写
  "同一台机器、同一份录屏、背靠背 N 次的中位数"，不写"提升 x 倍"。
- **比例比分位数稳。** 每阶段占比 = 该阶段总耗时 / 整帧总耗时（对整段录屏求和，
  不是"p50 除 p50"），三次之间的差通常在 1 个百分点内。
- **不跳帧、不改分辨率、不动模型。** 这里量的是"现在这条路径每帧花在哪"，
  任何会改变检出/延迟的做法都不在剖析范围内（那属于行为变更，得单独立项）。
- 计时段本身有成本（每帧 4 次 `perf_counter`，约 0.3µs/次），它落在 `pre`/`infer`/
  `post` 里；前后两次对比都带着同一份成本，所以对比是公平的。

用法::

    python -m tools.night.frame_profile                # 3 次，取中位数
    python -m tools.night.frame_profile --rounds 1     # 只跑一次（快速看趋势）
    python -m tools.night.frame_profile --max-frames 120
    python -m tools.night.frame_profile --start-frame 300 --max-frames 200 --rounds 2
    python -m tools.night.frame_profile --tradeoff     # 另跑时延-质量权衡实验
    python -m tools.night.frame_profile --fingerprint _output/a.json _output/b.json

`--tradeoff`（默认不开）
------------------------
剖析只回答"时间花在哪"，回答不了"能不能用别的方式把它省掉"。所以另有一条**可选**的
实验路径：在同一份录屏上把"每帧全分辨率推理"（现状）与"缩小后再推理""隔帧推理"
各跑一遍，把 **耗时 / 手部检出率 / 事件数** 三列并排出表，写 `_output/frame_tradeoff.json`。

它存在的意义是给"不能白拿的速度"留下数字：这两条替代路线都能显著降耗时，但都要拿
检出率或事件数去换。本文件不动默认行为——不加 `--tradeoff` 时根本不会构造那些策略，
默认路径仍是"每帧全分辨率推理"（所以这组实验是证据，不是功能）。

一处需要说明的坐标系细节：缩小推理**不需要**把关键点除回原尺度。MediaPipe 吐的是
归一化坐标（x/w、y/h），缩小整幅图不改变它的含义，下游仍按原始 `width/height`
还原像素——这条臂只改"喂多大的图"。（第 12 轮"放大 2× 找角标"是同一个思路的反向：
那边放大是为了提高角点精度，这边缩小是为了省钱。）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 直接 `python tools/night/frame_profile.py` 时 sys.path[0] 是 tools/night，import src 会失败。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.audio.midi import NoteTrack  # noqa: E402
from src.core.session import PianoSession  # noqa: E402
from src.core.vision.capture import VideoFileCapture  # noqa: E402
from src.core.vision.depth import palm_size_mm  # noqa: E402
from src.core.vision.hands import HandTracker, StageMarks  # noqa: E402
from src.core.vision.schema import hand_key  # noqa: E402
from src.app.keyboard import KeyboardLayout  # noqa: E402
from scripts.vision_demo import FingertipFocus, draw_overlay, load_layout  # noqa: E402
from src.app.camera_play import rectify_preview  # noqa: E402
from tools.night.live_check import (  # noqa: E402
    _display_width, _ljust, _num, _smoother_from_config, percentile,
)
from tools.night.offline_eval import (  # noqa: E402
    BUDGET_MS, CLOCK_RATE, DEFAULT_CALIB_FRAMES, FrameClock, SlotStability,
    calibrate_from_video, ms_stats, over_budget, probe_video,
)

MODEL = ROOT / "models" / "hand_landmarker.task"
DEFAULT_ROUNDS = 3
# 权衡实验默认每条臂跑两轮：那一组比的是"省了多少毫秒 + 代价多大"，
# 差异是几十个百分点量级，两轮足够；多跑只是把机器烤得更热。
TRADEOFF_ROUNDS = 2
TRADEOFF_SCALES = (0.75, 0.5)
DETAIL_DIGITS = 3
# 阶段顺序固定：报告表、终端表的行序都按它来，两次运行的 JSON 才能直接对账。
STAGES = ("read", "pre", "infer", "post", "smooth", "depth", "other", "overlay", "preview")
# 几个"合并项"：只进表格，不参与热点排名，否则一个 80% 的合并项会把
# 它内部真正的头号热点（infer）挤掉，报告就退化成"检测很慢"这一句废话。
ROLLUPS = {
    "detect": ("pre", "infer", "post"),
    "draw": ("overlay", "preview"),
}
STAGE_LABELS = {
    "read": "capture/read（回放解码）",
    "pre": "cvtColor/预处理（+mp.Image）",
    "infer": "hands.detect（MediaPipe 推理）",
    "post": "hand 搬运（21 点→Hand）",
    "detect": "detect 合计",
    "smooth": "smooth（One-Euro）",
    "depth": "depth/判定（session.process）",
    "other": "其余（focus/snapshot/fps）",
    "overlay": "overlay/绘制（copy+draw）",
    "preview": "preview（重投影+状态条）",
    "draw": "绘制合计",
}


# ---------------------------------------------------------------------------
# 纯计算：占比、热点排名、多次取中位数
# ---------------------------------------------------------------------------

def stage_shares(totals: dict, stages=STAGES) -> dict:
    """把"各阶段累计毫秒"折成占比（对整段录屏求和，再除以整帧总耗时）。

    用累计值而不是分位数：p50 与 p50 相除没有意义（两段的中位数不落在同一帧上），
    而"这一段一共吃掉了整段的百分之几"正是优化决策要看的东西。
    空输入返回空字典；某一阶段缺失按 0 处理（缺就是没测到，不能凭空补一个数）。

    `stages` 可换一套阶段名：权衡实验的每条臂多一个 `throttle`（策略自身开销，
    例如每帧一次 `cv2.resize`），它也必须进分母，否则那条臂的占比会虚高。
    """
    whole = sum(float(totals.get(name) or 0.0) for name in stages)
    if whole <= 0:
        return {}
    return {name: float(totals.get(name) or 0.0) / whole for name in stages}


def rank_hotspots(shares: dict, limit: int = 3) -> list:
    """占比降序的前几个**叶子阶段**（合并项不参与，见 `ROLLUPS` 的说明）。

    同占比时按 `STAGES` 的顺序排，保证两次运行的名次不会因为字典序抖动。
    """
    order = {name: index for index, name in enumerate(STAGES)}
    items = [(name, float(value)) for name, value in (shares or {}).items()
             if name in order and value is not None]
    items.sort(key=lambda item: (-item[1], order[item[0]]))
    return [{"stage": name, "share": value} for name, value in items[:max(0, int(limit))]]


def median_of_runs(values) -> float | None:
    """跨次取中位数；忽略 None（某次没测到的阶段不该把中位数拖成 0）。"""
    data = sorted(float(v) for v in values if v is not None)
    if not data:
        return None
    middle = len(data) // 2
    if len(data) % 2:
        return data[middle]
    return (data[middle - 1] + data[middle]) / 2.0


def stage_table(runs: list) -> dict:
    """把 N 次的逐阶段结果并成一张表：每阶段的 p50/p95/p99 与占比都取中位数。

    `runs` 里每项是 `{"ms": {阶段: [逐帧毫秒]}, ...}`。输出：
    `{"stages": {名: {"p50","p95","p99","share","n"}}, "frame": {...}}`。
    缺某个阶段就给 None（"没测到" ≠ "0 毫秒"）。
    """
    table: dict = {}
    for name in STAGES:
        p50s, p95s, p99s, shares, counts = [], [], [], [], []
        for run in runs:
            values = (run.get("ms") or {}).get(name)
            if values is None:
                continue
            stats = ms_stats(values, DETAIL_DIGITS)
            p50s.append(stats["p50"])
            p95s.append(stats["p95"])
            p99s.append(stats["p99"])
            counts.append(int(stats["n"]))
            shares.append(float(((run.get("shares") or {}).get(name)) or 0.0))
        table[name] = {
            "p50": median_of_runs(p50s),
            "p95": median_of_runs(p95s),
            "p99": median_of_runs(p99s),
            "share": median_of_runs(shares),
            "n": median_of_runs(counts),
        }
    return table


def render_table(report: dict, json_path: Path | None = None) -> str:
    """把 `profile()` 的结果排成中文摘要表（终端直接贴）。"""
    rounds = report.get("rounds") or {}
    stages = rounds.get("stages") or {}
    frame = rounds.get("frame") or {}
    video = report.get("video") or {}
    hotspots = rounds.get("hotspots") or []

    rows = []
    for name in ("read", "pre", "infer", "post", "detect", "smooth", "depth", "other",
                 "overlay", "preview", "draw"):
        stats = stages.get(name) or {}
        if name in ROLLUPS:
            members = ROLLUPS[name]
            p50 = sum(float((stages.get(m) or {}).get("p50") or 0.0) for m in members)
            p95 = sum(float((stages.get(m) or {}).get("p95") or 0.0) for m in members)
            p99 = sum(float((stages.get(m) or {}).get("p99") or 0.0) for m in members)
            share = sum(float((stages.get(m) or {}).get("share") or 0.0) for m in members)
            stats = {"p50": p50, "p95": p95, "p99": p99, "share": share}
        rows.append((STAGE_LABELS.get(name, name), _num(stats.get("p50"), 2),
                     _num(stats.get("p95"), 2), _num(stats.get("p99"), 2),
                     _num((stats.get("share") or 0.0) * 100.0, 1) + " %"))

    # 列宽按最长的那一行算（中文占两列，写死宽度会在某些标签上歪掉）。
    label_width = max(_display_width(row[0]) for row in rows) + 2
    over = ((report.get("rounds") or {}).get("over_budget") or {})
    lines = [
        "每帧开销剖析（frame_profile）",
        f"录屏 {video.get('name') or '—'} · {int(video.get('width') or 0)}×"
        f"{int(video.get('height') or 0)} @ {_num(video.get('fps'), 2)}fps · "
        f"{int(video.get('frames') or 0)} 帧"
        f"{f'（从第 {int(video["start_frame"])} 帧起）' if video.get('start_frame') else ''}"
        f" · 背靠背 {int(report.get('rounds_count') or 0)} 次取中位数",
        "─" * 78,
        f"{_ljust('阶段', label_width)}{_ljust('p50', 9)}{_ljust('p95', 9)}"
        f"{_ljust('p99', 9)}占总时间",
    ]
    for name, p50, p95, p99, share in rows:
        lines.append(f"{_ljust(name, label_width)}{_ljust(p50, 9)}{_ljust(p95, 9)}"
                     f"{_ljust(p99, 9)}{share}")
    lines.append("─" * 78)
    lines.append(f"整帧合计 p50 {_num(frame.get('p50'), 2)} / p95 {_num(frame.get('p95'), 2)}"
                 f" / p99 {_num(frame.get('p99'), 2)} ms"
                 f"（n={int(frame.get('n') or 0)}；预算 {_num(report.get('budget_ms'), 2)}ms，"
                 f"超预算 {int(over.get('frames') or 0)} 帧 / "
                 f"{_num((over.get('ratio') or 0.0) * 100.0, 1)}%）")
    lines.append("热点（按占总时间排序，合并项不参与）")
    for index, item in enumerate(hotspots, start=1):
        stats = stages.get(item.get("stage")) or {}
        lines.append(f"  {index}. {STAGE_LABELS.get(item.get('stage'), item.get('stage'))}："
                     f"{_num(stats.get('p50'), 2)} ms（占 "
                     f"{_num((item.get('share') or 0.0) * 100.0, 1)}%）")
    lines.append("读法")
    lines.append("  · 绝对毫秒只在这台机器、这个负载下成立；跨机/跨时段只引用『占比』。")
    lines.append("  · 一次一帧的噪声很大，本表是背靠背多次的中位数，不是单次值。")
    lines.append("  · 计时段自带约 1µs/帧 的时钟开销，落在 pre/infer/post 里（对比时两边都有）。")
    if json_path is not None:
        lines.append(f"只写了这一份 JSON：{json_path}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 单帧循环：与 camera_play._frames 同一串动作
# ---------------------------------------------------------------------------

class _NullSink:
    """会话要的最小合成器接口：不发声、只计数（离线剖析的硬约束是不出声）。"""

    def __init__(self, clock) -> None:
        self.clock = clock
        self.sent = 0

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.sent += 1

    def stop_all(self) -> None:
        """无长音。"""


# ---------------------------------------------------------------------------
# 检测策略：决定"这一帧怎么得到手"（权衡实验用，默认就是现状）
# ---------------------------------------------------------------------------

class _BaselineStrategy:
    """现状：每帧、全分辨率推理。默认路径走的就是它，行为与没有策略这层完全相同。"""

    key = "baseline"
    label = "baseline（每帧全分辨率）"
    throttle = False

    def hands(self, tracker, cv2, frame, ts, marks):
        return tracker.detect(frame, ts, marks=marks), 0.0


class _DownscaleStrategy:
    """缩小后再推理：`pre`/`infer` 都变便宜，代价是手的像素尺寸变小。

    为什么不需要把关键点"除回原尺度"：MediaPipe 吐的是**归一化坐标**（x/w, y/h），
    缩小整幅图不改变归一化坐标的含义——下游仍然按原始 `width/height` 还原像素，
    所以这条臂只改"喂多大的图"，不改任何坐标系。（这与第 12 轮"放大 2× 找角标"
    是同一个思路的反向：那边是放大提高角点精度，这边是缩小省钱。）
    """

    throttle = True

    def __init__(self, scale: float) -> None:
        self.scale = float(scale)
        self.key = f"scale_{int(round(self.scale * 100)):03d}"
        self.label = f"降分辨率推理 {self.scale:g}×"

    def hands(self, tracker, cv2, frame, ts, marks):
        t0 = time.perf_counter()
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale,
                           interpolation=cv2.INTER_AREA)
        cost = (time.perf_counter() - t0) * 1000.0
        return tracker.detect(small, ts, marks=marks), cost


class _EveryOtherStrategy:
    """隔帧推理：不推理的那一帧把空列表交给平滑器。

    为什么不复用上一帧的 `Hand` 对象：那样平滑器会把同一批点当成"手完全没动"的新观测，
    速度恒为 0，与 App 丢帧时的真实行为不符。喂空列表走的才是 App 自己的路径——
    `DropoutHandler` 原样保持上一帧的点、`interpolated=True`，超过 `hold_s` 才清空。
    """

    throttle = False

    def __init__(self, every: int = 2) -> None:
        self.every = max(2, int(every))
        self.key = f"skip_{self.every}"
        self.label = f"隔帧推理（每 {self.every} 帧推 1 帧）"
        self._index = 0

    def hands(self, tracker, cv2, frame, ts, marks):
        index = self._index
        self._index += 1
        if index % self.every:
            return [], 0.0
        return tracker.detect(frame, ts, marks=marks), 0.0


class _Quality:
    """一条臂上的"质量"累加器：检出率 / 世界坐标 / 掌长 / 事件 / 槽位稳定性。

    口径与 `offline_eval` 逐项对齐（`hand_rate`、`world_rate`、`palm_mm`、`churn`、
    `handedness_flips` 用的是同一套定义、同一个 `SlotStability`、同一个
    `palm_size_mm(world * 1000)`），否则"降分辨率让检出率掉了多少"这句话就没法
    和 §9/§11.3④ 的基线数字并排看。
    """

    def __init__(self) -> None:
        self.slots = SlotStability()
        self.frames = 0
        self.frames_with_hand = 0
        self.hands = 0
        self.hands_with_world = 0
        self.palms: list = []
        self.events = 0

    def observe(self, hands, results) -> None:
        self.frames += 1
        if hands:
            self.frames_with_hand += 1
        self.hands += len(hands)
        for hand in hands:
            if hand.world is None:
                continue
            self.hands_with_world += 1
            self.palms.append(palm_size_mm(hand.world * 1000.0))
        self.slots.observe({hand_key(hand): str(hand.handedness) for hand in hands})
        self.events += len(results or ())

    def summary(self, span_s: float) -> dict:
        slots = self.slots.summary(max(1e-9, float(span_s)))
        return {
            "frames": self.frames,
            "frames_with_hand": self.frames_with_hand,
            "hand_rate": round(self.frames_with_hand / self.frames, 4) if self.frames else None,
            "hands": self.hands,
            "hands_with_world": self.hands_with_world,
            "world_rate": round(self.hands_with_world / self.hands, 4) if self.hands else None,
            "palm_mm_p50": percentile(self.palms, 50),
            "events": self.events,
            "churn": slots["churn"],
            "handedness_flips": slots["handedness_flips"],
        }


def profile_round(video: Path, config: dict, tracker, calibration, layout,
                  *, max_frames: int = 0, start_frame: int = 0,
                  strategy=None, quality=None) -> dict:
    """跑一整遍录屏，返回这一轮的逐帧逐阶段毫秒数。

    循环体逐行对着 `camera_play._frames`：读帧 → 检测（含 pre/infer/post）→ 平滑 →
    会话（深度门 + 判定）→ 悬停指尖/记账 → `frame.copy()`+`draw_overlay` →
    `rectify_preview`+状态条。少掉的是 UI 的队列/快照/日志（它们不在视觉线程的
    帧预算里，落在"其余"也只会把这块放大，不会影响热点结论）。

    每轮都新建平滑器与会话（滤波/判定的内部状态不跨轮累积，否则第二轮的耗时
    混进了第一轮的轨迹，没有可比性）；tracker 由调用方给——模型加载是秒级的，
    这里量的是帧循环，不是启动。

    `strategy`（默认 `_BaselineStrategy`）只决定"这一帧怎么得到手"：现状是每帧全分辨率
    推理，权衡实验里换成"缩小推理"或"隔帧推理"。`quality` 非空时把每条臂的检出率/
    世界坐标/掌长/事件/槽位稳定性累加起来。两者都不影响基线的任何行为。

    `start_frame` 先空读若干帧再开始计时：这份录屏前 300 帧只有 12.3% 有手（手还没进
    画面），从第 0 帧截一段来量"平滑/深度/绘制"会得到一个比实际便宜的样片。空读的
    耗时不计入任何阶段——它不属于被测帧。
    """
    import cv2  # noqa: PLC0415 - 只有真跑录屏时才需要

    strategy = strategy if strategy is not None else _BaselineStrategy()
    paper = config["keyboard_paper"]
    vision_cfg = dict(config.get("vision") or {})
    clock = FrameClock(CLOCK_RATE)
    sink = _NullSink(clock)
    smoother = _smoother_from_config(vision_cfg)
    # 高亮跟随用的是一套**有状态**的键位判定（黑键优先 + 滞回），与 `draw_overlay`
    # 画轮廓用的 `KeyLayout` 不是同一个类——两个都要，`camera_play` 里也是两个。
    focus = FingertipFocus(config.get("detector", {}).get("active_fingers"),
                           layout=KeyboardLayout(paper))
    session = PianoSession(dict(config, debug_taps=False), sink, NoteTrack(), calibration)

    stages = tuple(STAGES) + (("throttle",) if strategy.throttle else ())
    ms: dict = {name: [] for name in stages}
    marks = StageMarks()
    frames = 0
    source = VideoFileCapture(str(video), mirror=False).start()
    try:
        skipped = 0
        while skipped < int(start_frame):
            if source.read() is None:
                break
            skipped += 1
        while True:
            if max_frames and frames >= int(max_frames):
                break
            parts: dict = {}
            t0 = time.perf_counter()
            item = source.read()
            t1 = time.perf_counter()
            if item is None:
                break
            frame, ts = item
            ts = float(ts)
            height, width = frame.shape[:2]
            clock.advance_to(ts)

            marks.sink = parts
            hands, throttle_ms = strategy.hands(tracker, cv2, frame, ts, marks)
            t2 = time.perf_counter()
            detect_ms = (t2 - t1) * 1000.0
            pre_ms = float(parts.get("pre") or 0.0)
            infer_ms = float(parts.get("infer") or 0.0)
            # post 用残差算（detect 总时长 − pre − infer − 策略自身开销）：三段必须
            # 闭合到 detect，否则"detect 里还有一段没归类"这件事会从表里悄悄消失。
            ms["read"].append((t1 - t0) * 1000.0)
            ms["pre"].append(pre_ms)
            ms["infer"].append(infer_ms)
            ms["post"].append(max(0.0, detect_ms - pre_ms - infer_ms - throttle_ms))
            if "throttle" in ms:
                ms["throttle"].append(throttle_ms)

            hand_frame = smoother.process(hands, ts)
            t3 = time.perf_counter()
            results = session.process(hand_frame, width, height)
            t4 = time.perf_counter()
            if quality is not None:
                quality.observe(hands, results)

            hover = None
            focus_tip = None
            picked = focus.pick(hand_frame, calibration, width, height, None)
            if picked is not None:
                hover = picked[2]
                focus_tip = picked[3]
            t5 = time.perf_counter()

            overlay = draw_overlay(
                cv2, frame.copy(), hand_frame, calibration, layout, hover, 30.0,
                {"dropped": 0.0}, hud=False, focus_tip=focus_tip, banner=None,
                keybed_outline=True,
            )
            t6 = time.perf_counter()
            preview = rectify_preview(cv2, overlay, calibration, paper)
            label = (f"key {hover if hover is not None else '-'} · "
                     f"hand {len(hand_frame.hands)} · "
                     f"{'HOLD' if hand_frame.interpolated else 'live'} · notes {sink.sent}")
            cv2.rectangle(preview, (0, preview.shape[0] - 26),
                          (280, preview.shape[0]), (24, 24, 25), cv2.FILLED)
            cv2.putText(preview, label, (8, preview.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
            t7 = time.perf_counter()

            ms["smooth"].append((t3 - t2) * 1000.0)
            ms["depth"].append((t4 - t3) * 1000.0)
            ms["other"].append((t5 - t4) * 1000.0)
            ms["overlay"].append((t6 - t5) * 1000.0)
            ms["preview"].append((t7 - t6) * 1000.0)
            frames += 1
    finally:
        source.close()

    totals = {name: float(sum(values)) for name, values in ms.items()}
    return {"frames": frames, "ms": ms, "totals": totals,
            "shares": stage_shares(totals, stages), "stages": stages}


def _tracker_for(config: dict, model: Path) -> HandTracker:
    """按配置造一个 tracker（与 `camera_play` / `offline_eval` 同一套键）。"""
    camera_cfg = dict(config.get("camera") or {})
    return HandTracker(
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


def profile(video: Path, config: dict, model: Path, *, rounds: int = DEFAULT_ROUNDS,
            max_frames: int = 0, start_frame: int = 0,
            calib_frames: int = DEFAULT_CALIB_FRAMES,
            budget_ms: float = BUDGET_MS) -> dict:
    """跑 `rounds` 次，返回要写进 `_output/frame_profile.json` 的内容。

    标定只做一次（它不在帧预算里）：标定跑在每个计时窗口之外，否则角标检测的
    开销会混进第一轮的 p50。每一轮都逐帧记毫秒，最后按"跨次中位数"出表——
    单次结果受负载影响可达 ±10%，不能当基线。
    """
    started_at = time.perf_counter()
    config = dict(config)
    config["debug_taps"] = False
    meta = probe_video(video)
    calibration, calib_info = calibrate_from_video(video, config, frames=calib_frames)
    if calibration is None:
        raise RuntimeError("这段录屏标定不出纸面单应性，无法剖析绘制路径")
    layout = load_layout(config["keyboard_paper"])

    runs = []
    all_frame_ms: list = []
    with _tracker_for(config, model) as tracker:
        for index in range(max(1, int(rounds))):
            run = profile_round(video, config, tracker, calibration, layout,
                                max_frames=max_frames, start_frame=start_frame)
            frame_ms = [sum(run["ms"][name][i] for name in STAGES)
                        for i in range(run["frames"])]
            run["frame_ms"] = frame_ms
            runs.append(run)
            all_frame_ms.extend(frame_ms)
            top = rank_hotspots(run["shares"], 1)
            top_text = (f"{STAGE_LABELS.get(top[0]['stage'])}"
                        f"（{top[0]['share'] * 100:.1f}%）") if top else "—"
            print(f"  第 {index + 1}/{rounds} 次：{run['frames']} 帧，"
                  f"整帧 p50 {_num((ms_stats(frame_ms) or {}).get('p50'), 2)} ms，"
                  f"最大热点 {top_text}", flush=True)

    table = stage_table(runs)
    # 占比取"每轮占比"的中位数，而不是用中位毫秒重算一遍——后者会把两次不同
    # 负载的分子分母混在一起（见文件头"口径"）。
    median_shares = {}
    for name in STAGES:
        value = median_of_runs([(run["shares"] or {}).get(name) for run in runs])
        median_shares[name] = value
        if table.get(name) is not None:
            table[name]["share"] = value
    hotspot_input = {name: value for name, value in median_shares.items()
                     if value is not None}
    frame_stats = ms_stats(all_frame_ms, DETAIL_DIGITS)
    over_count, over_ratio = over_budget(all_frame_ms, budget_ms)
    return {
        "tool": "frame_profile",
        "deterministic": False,
        "deterministic_note": "整份报告都是耗时：同机背靠背逐次不同，只能引用中位数与占比",
        "video": {
            "name": Path(video).name,
            "width": int(meta["width"]),
            "height": int(meta["height"]),
            "fps": float(meta["fps"]),
            "frames": int(runs[0]["frames"]),
            "start_frame": int(start_frame),
            "truncated": bool(max_frames or start_frame),
        },
        "rounds_count": len(runs),
        "load_note": "同一台机器、同一份录屏、背靠背 %d 次；绝对值随负载漂，占比才稳定"
                     % len(runs),
        "budget_ms": round(float(budget_ms), 4),
        "rounds": {
            "stages": table,
            "hotspots": rank_hotspots(hotspot_input, 3),
            "frame": frame_stats,
            "over_budget": {"frames": over_count, "ratio": round(over_ratio, 4)},
            "per_run": [
                {
                    "frames": run["frames"],
                    "frame": ms_stats(run["frame_ms"], DETAIL_DIGITS),
                    "shares": {name: round(value, 5)
                               for name, value in (run["shares"] or {}).items()},
                }
                for run in runs
            ],
        },
        "calibration": calib_info,
        "stages_order": list(STAGES),
        "stage_labels": STAGE_LABELS,
        "wall_seconds": round(time.perf_counter() - started_at, 2),
    }


# ---------------------------------------------------------------------------
# 时延–质量权衡实验（`--tradeoff`，默认不开）
# ---------------------------------------------------------------------------

def tradeoff_arms(scales=(0.75, 0.5)) -> list:
    """要对比的几条臂：现状 / 各种缩小倍数 / 隔帧。返回"造策略的工厂"列表。"""
    arms = [("baseline", "baseline（每帧全分辨率）", _BaselineStrategy)]
    for scale in scales:
        arms.append((f"scale_{int(round(float(scale) * 100)):03d}",
                     f"降分辨率推理 {float(scale):g}×",
                     lambda scale=scale: _DownscaleStrategy(scale)))
    arms.append(("skip_2", "隔帧推理（每 2 帧推 1 帧）", lambda: _EveryOtherStrategy(2)))
    return arms


def tradeoff_summary(records: dict, baseline_key: str = "baseline") -> list:
    """把每条臂的多轮记录折成一行（数值取中位数），并算相对 baseline 的差。

    纯函数，只吃 `{key: [{"frame": {...}, "quality": {...}, "stages": {...}}, ...]}`。
    `delta` 里"越负越好"的字段（帧耗时）与"越正越好"的字段（检出率/事件数）混在一起，
    所以不做符号归一，只在报告表里按列摆清楚——数字本身不做任何"打分"，
    取舍留给读表的人（以及文档里的那一句结论）。
    """
    rows = []
    for key, runs in records.items():
        if not runs:
            continue
        frame = {name: median_of_runs([(run.get("frame") or {}).get(name) for run in runs])
                 for name in ("p50", "p95", "p99", "mean")}
        quality = {}
        for name in ("hand_rate", "world_rate", "palm_mm_p50", "events", "churn",
                     "handedness_flips", "frames_with_hand", "hands", "frames"):
            quality[name] = median_of_runs([(run.get("quality") or {}).get(name)
                                            for run in runs])
        stages = {}
        for name in (runs[0].get("stages") or {}):
            stages[name] = {
                field: median_of_runs([((run.get("stages") or {}).get(name) or {}).get(field)
                                        for run in runs])
                for field in ("p50", "p95", "p99", "mean")
            }
        rows.append({"key": key, "label": runs[0].get("label", key),
                     "frame": frame, "quality": quality, "stages": stages,
                     "rounds": len(runs)})
    base = next((row for row in rows if row["key"] == baseline_key), None)
    for row in rows:
        if base is None or row is base:
            row["delta"] = {}
            continue
        row["delta"] = {
            "frame_p50": (row["frame"]["p50"] - base["frame"]["p50"]
                          if None not in (row["frame"]["p50"], base["frame"]["p50"]) else None),
            "frame_p99": (row["frame"]["p99"] - base["frame"]["p99"]
                          if None not in (row["frame"]["p99"], base["frame"]["p99"]) else None),
            "hand_rate": (row["quality"]["hand_rate"] - base["quality"]["hand_rate"]
                          if None not in (row["quality"]["hand_rate"],
                                          base["quality"]["hand_rate"]) else None),
            "world_rate": (row["quality"]["world_rate"] - base["quality"]["world_rate"]
                           if None not in (row["quality"]["world_rate"],
                                           base["quality"]["world_rate"]) else None),
            "palm_mm_p50": (row["quality"]["palm_mm_p50"] - base["quality"]["palm_mm_p50"]
                            if None not in (row["quality"]["palm_mm_p50"],
                                            base["quality"]["palm_mm_p50"]) else None),
            "events": (row["quality"]["events"] - base["quality"]["events"]
                       if None not in (row["quality"]["events"],
                                       base["quality"]["events"]) else None),
            "churn": (row["quality"]["churn"] - base["quality"]["churn"]
                      if None not in (row["quality"]["churn"],
                                      base["quality"]["churn"]) else None),
            "handedness_flips": (row["quality"]["handedness_flips"]
                                 - base["quality"]["handedness_flips"]
                                 if None not in (row["quality"]["handedness_flips"],
                                                 base["quality"]["handedness_flips"]) else None),
        }
    return rows


def render_tradeoff(report: dict, json_path: Path | None = None) -> str:
    """权衡实验的终端表：**耗时 / 检出率 / 事件数** 三列必须并排看。"""
    video = report.get("video") or {}
    rows = report.get("arms") or []
    label_width = max([_display_width(row.get("label") or "") for row in rows] or [12]) + 2
    lines = [
        "时延–质量权衡实验（frame_profile --tradeoff）",
        f"录屏 {video.get('name') or '—'} · {int(video.get('width') or 0)}×"
        f"{int(video.get('height') or 0)} · {int(video.get('frames') or 0)} 帧 · "
        f"每条臂背靠背 {int(report.get('rounds_count') or 0)} 次取中位数",
        "─" * 96,
        f"{_ljust('方案', label_width)}{_ljust('帧 p50', 9)}{_ljust('帧 p99', 9)}"
        f"{_ljust('手部检出率', 12)}{_ljust('世界坐标', 10)}{_ljust('掌长 p50', 10)}"
        f"{_ljust('事件数', 8)}{_ljust('槽位抖动', 10)}手别翻转",
    ]
    for row in rows:
        frame = row.get("frame") or {}
        quality = row.get("quality") or {}
        rate = quality.get("hand_rate")
        lines.append(
            f"{_ljust(row.get('label') or row.get('key') or '—', label_width)}"
            f"{_ljust(_num(frame.get('p50'), 2), 9)}{_ljust(_num(frame.get('p99'), 2), 9)}"
            f"{_ljust(_num((rate or 0.0) * 100.0, 1) + ' %', 12)}"
            f"{_ljust(_num((quality.get('world_rate') or 0.0) * 100.0, 1) + ' %', 10)}"
            f"{_ljust(_num(quality.get('palm_mm_p50'), 1) + ' mm', 10)}"
            f"{_ljust(_num(quality.get('events'), 0), 8)}"
            f"{_ljust(_num(quality.get('churn'), 0), 10)}"
            f"{_num(quality.get('handedness_flips'), 0)}")
    lines.append("─" * 96)
    lines.append("相对 baseline 的差（帧耗时越负越好；检出率/事件数越正越好）")
    for row in rows:
        delta = row.get("delta") or {}
        if not delta:
            continue
        lines.append(
            f"  {_ljust(row.get('label') or row.get('key') or '—', label_width)}"
            f"帧 p50 {_num(delta.get('frame_p50'), 2)} ms · "
            f"p99 {_num(delta.get('frame_p99'), 2)} ms · "
            f"手部检出率 {_num((delta.get('hand_rate') or 0.0) * 100.0, 1)} pp · "
            f"世界坐标 {_num((delta.get('world_rate') or 0.0) * 100.0, 1)} pp · "
            f"掌长 p50 {_num(delta.get('palm_mm_p50'), 1)} mm · "
            f"事件 {_num(delta.get('events'), 0)} 个 · "
            f"槽位抖动 {_num(delta.get('churn'), 0)} · "
            f"手别翻转 {_num(delta.get('handedness_flips'), 0)}")
    lines.append("读法")
    lines.append("  · 这三列必须并排看：省下的毫秒如果换来检出率/事件数的下降，那不是优化是换方案。")
    lines.append("  · '隔帧'臂的手部检出率天然≈一半（不推理的帧没有检出），但它的事件数才是代价的真实体现。")
    lines.append("  · 本实验默认不跑、也不影响默认路径：不加 --tradeoff 时跑出来的东西与此无关。")
    if json_path is not None:
        lines.append(f"只写了这一份 JSON：{json_path}")
    return "\n".join(lines)


def profile_tradeoff(video: Path, config: dict, model: Path, *,
                     rounds: int = TRADEOFF_ROUNDS, max_frames: int = 0,
                     start_frame: int = 0, calib_frames: int = DEFAULT_CALIB_FRAMES,
                     budget_ms: float = BUDGET_MS, scales=(0.75, 0.5)) -> dict:
    """在同一份录屏上量"耗时 / 检出率 / 事件数"三列，返回 `frame_tradeoff.json` 的内容。

    每条臂都新建一个 tracker：`RunningMode.VIDEO` 内部有跨帧跟踪状态（roi/landmark
    的连续性），复用会把上一条臂的跟踪带进下一条臂，臂间差分就不干净了。

    每条臂按 "臂 1 → 臂 N → 臂 1 → …" 的顺序整轮交替，而不是"臂 1 跑完两轮再跑臂 2"：
    这台机器的负载在几分钟里就会变（同一份代码同一段录屏实测整帧 p50 能在 17.6~37.4ms
    两档之间跳），把两条臂放到相邻的时间窗里，比值才稳。
    """
    started_at = time.perf_counter()
    config = dict(config)
    config["debug_taps"] = False
    meta = probe_video(video)
    fps = float(meta["fps"]) or 30.0
    calibration, calib_info = calibrate_from_video(video, config, frames=calib_frames)
    if calibration is None:
        raise RuntimeError("这段录屏标定不出纸面单应性，无法做权衡实验")
    layout = load_layout(config["keyboard_paper"])
    arms = tradeoff_arms(scales)

    records: dict = {key: [] for key, _label, _factory in arms}
    labels = {key: label for key, label, _factory in arms}
    for index in range(max(1, int(rounds))):
        for key, label, factory in arms:
            quality = _Quality()
            with _tracker_for(config, model) as tracker:
                run = profile_round(video, config, tracker, calibration, layout,
                                    max_frames=max_frames, start_frame=start_frame,
                                    strategy=factory(), quality=quality)
            frame_ms = [sum(run["ms"][name][i] for name in run["stages"])
                        for i in range(run["frames"])]
            records[key].append({
                "label": label,
                "frame": ms_stats(frame_ms, DETAIL_DIGITS),
                "stages": {name: ms_stats(values, DETAIL_DIGITS)
                           for name, values in run["ms"].items()},
                "quality": quality.summary(run["frames"] / fps),
                "shares": {name: round(value, 5) for name, value in run["shares"].items()},
            })
            over_count, over_ratio = over_budget(frame_ms, budget_ms)
            records[key][-1]["over_budget"] = {"frames": over_count,
                                               "ratio": round(over_ratio, 4)}
            print(f"  第 {index + 1}/{rounds} 轮 · {label}：{run['frames']} 帧，"
                  f"p50 {_num((ms_stats(frame_ms) or {}).get('p50'), 2)} ms，"
                  f"检出率 {_num((quality.summary(run['frames'] / fps).get('hand_rate')
                                  or 0.0) * 100.0, 1)} %，"
                  f"事件 {quality.summary(run['frames'] / fps).get('events')}", flush=True)

    rows = tradeoff_summary(records)
    return {
        "tool": "frame_tradeoff",
        "deterministic": False,
        "deterministic_note": "耗时随负载变；检出率/事件数是计数，同一条臂同参数可复现",
        "purpose": "量'白拿的速度'的代价：缩小推理与隔帧推理各自省多少毫秒、"
                   "换来检出率与事件数怎样变化。默认路径与本实验无关。",
        "video": {
            "name": Path(video).name,
            "width": int(meta["width"]),
            "height": int(meta["height"]),
            "fps": fps,
            "frames": int(rows[0]["quality"]["frames"]) if rows else 0,
            "start_frame": int(start_frame),
            "truncated": bool(max_frames or start_frame),
        },
        "rounds_count": max(1, int(rounds)),
        "budget_ms": round(float(budget_ms), 4),
        "arms": rows,
        "raw": {key: value for key, value in records.items()},
        "calibration": calib_info,
        "stages_order": list(STAGES),
        "stage_labels": STAGE_LABELS,
        "note": "缩小推理不改坐标系（关键点本就是归一化坐标）；隔帧走 DropoutHandler 的保持路径",
        "wall_seconds": round(time.perf_counter() - started_at, 2),
    }


# ---------------------------------------------------------------------------
# 两次评测的对账：行为指纹必须逐位相同
# ---------------------------------------------------------------------------

# 这些字段是"这段录屏震出了什么"的实测结果，优化前后必须逐位相同。
# 取的是 `offline_eval.json` 里的原始路径，顺序固定（报告里按它逐项报差异）。
FINGERPRINT_FIELDS = (
    ("session.events.total", ("session", "events", "total")),
    ("slot_stability.churn", ("slot_stability", "churn")),
    ("slot_stability.handedness_flips", ("slot_stability", "handedness_flips")),
    ("slot_stability.keyed_by_handedness.churn",
     ("slot_stability", "keyed_by_handedness", "churn")),
    ("frame_layer.hand_rate", ("frame_layer", "hand_rate")),
    ("frame_layer.world_rate", ("frame_layer", "world_rate")),
    ("frame_layer.depth_rate", ("frame_layer", "depth_rate")),
    ("frame_layer.palm_mm.p5", ("frame_layer", "palm_mm", "p5")),
    ("frame_layer.palm_mm.p50", ("frame_layer", "palm_mm", "p50")),
    ("frame_layer.palm_mm.p95", ("frame_layer", "palm_mm", "p95")),
    ("frame_layer.palm_jump.p99", ("frame_layer", "palm_jump", "p99")),
    ("frame_layer.counts.hands", ("frame_layer", "counts", "hands")),
    ("frame_layer.counts.hands_with_world", ("frame_layer", "counts", "hands_with_world")),
    ("frame_layer.counts.hands_with_depth", ("frame_layer", "counts", "hands_with_depth")),
    ("session.geometry.hands", ("session", "geometry", "hands")),
    ("session.geometry.hands_on_keybed", ("session", "geometry", "hands_on_keybed")),
    ("session.notes_played", ("session", "notes_played")),
    ("session.events.drop.aborted", ("session", "events", "drop", "aborted")),
    ("session.events.drop.rejected", ("session", "events", "drop", "rejected")),
    ("decode.frames", ("decode", "frames")),
)


def _dig(report: dict, path) -> object:
    node = report
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return "<缺失>"
        node = node[key]
    return node


def compare_fingerprints(before: dict, after: dict) -> dict:
    """两遍 `offline_eval` 的行为指纹对账。

    为什么要单独一个函数：本轮的核心论点就两句——"便宜了"和"没变"。
    后者不能靠"我没印象改过判定"来担保，只能靠同一份录屏再跑一遍、
    把事件数/槽位抖动/手别翻转/检出率/掌长分位逐个对一遍。
    任何一项不等就返回差异清单（并保留 `equal is False`），不做"差不多"的宽容。
    """
    rows = []
    for label, path in FINGERPRINT_FIELDS:
        old, new = _dig(before, path), _dig(after, path)
        rows.append({"field": label, "before": old, "after": new, "equal": old == new})
    diff = [row for row in rows if not row["equal"]]
    return {"equal": not diff, "fields": rows, "diff": diff,
            "checked": len(rows), "differing": len(diff)}


def render_fingerprints(result: dict) -> str:
    """把对账结果排成两列（前 → 后），只把不等的项标出来。"""
    lines = [f"行为指纹对账：{result['checked']} 项中 {result['differing']} 项不同"
             + ("" if result["equal"] else "  ← 这就是行为变更，必须查清或回退"),
             "─" * 74,
             f"{_ljust('字段', 42)}{_ljust('优化前', 16)}优化后"]
    for row in result["fields"]:
        mark = "" if row["equal"] else "   ← 不同"
        lines.append(f"{_ljust(row['field'], 42)}{_ljust(str(row['before']), 16)}"
                     f"{row['after']}{mark}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="每帧开销剖析：按 App 的帧循环拆阶段计时，多次取中位数。")
    parser.add_argument("--video", type=Path, default=None,
                        help="录屏文件；默认自动选 _output/taps_*.mp4 里最大的一份")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "dev.json")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "_output")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS,
                        help=f"背靠背跑几次取中位数（默认 {DEFAULT_ROUNDS}；"
                             "单次不可信，见文件头的口径说明）")
    parser.add_argument("--max-frames", type=int, default=0, help="每轮只跑前 N 帧（0 = 整段）")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="先空读 N 帧再开始计时（这份录屏前 300 帧只有 12.3%% 有手，"
                             "截前 N 帧会得到便宜样片；空读不计入任何阶段）")
    parser.add_argument("--calib-frames", type=int, default=DEFAULT_CALIB_FRAMES)
    parser.add_argument("--budget-ms", type=float, default=BUDGET_MS)
    parser.add_argument("--fingerprint", nargs=2, type=Path, default=None,
                        metavar=("BEFORE", "AFTER"),
                        help="只做对账：比较两份 offline_eval.json 的行为指纹，不跑录屏")
    parser.add_argument("--json-name", type=str, default="frame_profile.json",
                        help="输出文件名（优化前后各留一份时用它区分）")
    parser.add_argument("--tradeoff", action="store_true",
                        help="改跑'时延–质量'权衡实验（缩小推理 / 隔帧推理 vs 现状），"
                             "写 _output/frame_tradeoff.json；**默认不开，且不影响默认路径**")
    parser.add_argument("--tradeoff-rounds", type=int, default=TRADEOFF_ROUNDS,
                        help=f"权衡实验每条臂跑几轮（默认 {TRADEOFF_ROUNDS}）")
    parser.add_argument("--tradeoff-scales", type=str, default=",".join(
                        f"{value:g}" for value in TRADEOFF_SCALES),
                        help=f"缩小推理的几个倍数，逗号分隔（默认 "
                             f"{','.join(f'{value:g}' for value in TRADEOFF_SCALES)}）")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    if args.fingerprint:
        before_path, after_path = args.fingerprint
        try:
            before = json.loads(Path(before_path).read_text(encoding="utf-8"))
            after = json.loads(Path(after_path).read_text(encoding="utf-8"))
        except OSError as exc:
            print(f"读不到对账用的报告：{exc}", flush=True)
            return 2
        result = compare_fingerprints(before, after)
        print(render_fingerprints(result), flush=True)
        return 0 if result["equal"] else 1

    from tools.night.run_all import _video_for_replay  # noqa: PLC0415 - 与 run_all 同一选法

    video = Path(args.video) if args.video is not None else _video_for_replay()
    if video is None or not Path(video).is_file():
        print("没有可用的录屏（_output/taps_*.mp4），本次无法剖析。", flush=True)
        return 2
    model = Path(args.model)
    if not model.is_absolute():
        model = ROOT / model
    if not model.exists():
        print(f"找不到手部模型：{model}\n先跑一次 python scripts/fetch_models.py", flush=True)
        return 2
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.tradeoff:
        scales = tuple(float(part) for part in str(args.tradeoff_scales).split(",")
                       if part.strip())
        print(f"开始做时延–质量权衡实验：{video.name}"
              f"（{len(tradeoff_arms(scales))} 条臂 × 每条 {args.tradeoff_rounds} 轮；"
              f"不接摄像头、不开窗口、不出声）…", flush=True)
        try:
            report = profile_tradeoff(video, config, model,
                                      rounds=max(1, int(args.tradeoff_rounds)),
                                      max_frames=max(0, int(args.max_frames)),
                                      start_frame=max(0, int(args.start_frame)),
                                      calib_frames=max(1, int(args.calib_frames)),
                                      budget_ms=float(args.budget_ms), scales=scales)
        except RuntimeError as exc:
            print(f"权衡实验失败：{exc}", flush=True)
            return 2
        json_path = out_dir / "frame_tradeoff.json"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        print(render_tradeoff(report, json_path), flush=True)
        return 0

    print(f"开始剖析 {video.name}（背靠背 {args.rounds} 次、每次取中位；不接摄像头、"
          f"不开窗口、不出声）…", flush=True)
    try:
        report = profile(video, config, model, rounds=max(1, int(args.rounds)),
                         max_frames=max(0, int(args.max_frames)),
                         start_frame=max(0, int(args.start_frame)),
                         calib_frames=max(1, int(args.calib_frames)),
                         budget_ms=float(args.budget_ms))
    except RuntimeError as exc:
        print(f"剖析失败：{exc}", flush=True)
        return 2

    json_path = out_dir / args.json_name
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render_table(report, json_path), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
