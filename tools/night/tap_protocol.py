"""悬停/敲击分段采集协议：**按秒自动分段**的真机采集，以及同一套分段的离线重放。

为什么要它（第 26 轮）
----------------------
真机用户报的两句话是"**手指没碰到就响**"和"**真碰到却不响**"。这两句话在数据上对应
两个完全不同的量：

- 前者是**误触 FP**：手悬在纸上方（没接触）却出了事件；
- 后者是**漏检 FN**：真的敲了却没出事件。

前几轮已经把两个猜想排掉了：入阈阈值不是元凶（`_output/threshold_curve.json` 的
19 条事件峰值中位数 13.62mm，抬阈值反而净增事件）；纯抖动也造不出触发（需约
12mm/0.13s 的行程）。剩下必须用**带标签的真机数据**才能分清是 FP 还是 FN。

旧的 `collect_taps.py` 靠人手动按空格标点：敲的那一刻手上正在动，键又难按、时间也对不准，
录完自己都记不清第几段是悬停、第几段是敲击。**这个脚本把"标注"换成"按秒自动分段"**：
你只要照着屏幕上的提示做动作（悬停 5 秒 / 敲 10 下 / 再悬停 5 秒 / 再敲 10 下），
分段标签由程序按时间生成，不需要你按任何键。

协议怎么跑（默认 4 段，共 50 秒）
--------------------------------
===========  =======  ==========================================
段           时长     你要做的动作
===========  =======  ==========================================
1 `hover`     5s       手放进画面、悬在键**上方**，尽量别碰纸；可以轻微浮动（模拟真实悬停）
2 `tap`       20s      敲 10 下，间隔随意，每下都真碰到纸
3 `hover`     5s       再悬停，别碰纸
4 `tap`       20s      再敲 10 下
===========  =======  ==========================================

屏幕上（有窗口时）与控制台都会显示"现在是第几段、还剩几秒"。**不存帧、不落视频、
不出声**——这一点和 `collect_taps --save-video` 不同，后者会写 mp4。

它输出什么（`_output/tap_protocol.json`）
----------------------------------------
- 每段的**事件数**与**单位时间事件率**（分母是"这一段真的被观测了多久"，见下）；
- **FP 估计** = hover 段内的事件数（每段都报，另给累计）——**这是本工具能证明的那一半**；
- **命中估计** = tap 段事件数 vs 预期敲击次数（"最多能命中几成"）——**这不是 TPR**，
  因为人可能少敲、也可能多敲，而协议没有逐次真值（见下面"能证明什么"）；
- 每段事件的**峰值深度**分位数（p10/p50/p90）与**速度**分位数；
- 时间对齐误差：只能粗估，JSON 里 `alignment` 段落**明确写"无逐次真值"**。

能证明什么 / 不能证明什么（引用数字前必读）
------------------------------------------
**能证明**：
- FP 上界。hover 段里"手没碰纸"是协议保证的（前提是你照做了），所以 hover 段的事件
  就是误触，不需要任何逐次真值。`hover.events_total / hover.duration_s` 直接给出
  "每秒几次悬空误响"。
- 漏检的**下界**。tap 段里你至少敲了 `expected` 次（协议要求），事件数少于它就是漏了：
  `miss_at_least = expected - events` 是"至少漏这么多下"，不需要真值。

**不能证明**：
- **TPR / 召回率**。TPR 的分母是"真的敲了几下"，而协议只知道"让你敲 10 下"，不知道你
  实际敲了几下、哪几下碰实了。所以本工具只报 `hit_at_most`（最多能命中几成），
  并**不对任何单次事件下"这是命中还是误触"的判决**。要 TPR 得用 ÷250ms 配对的老路径
  （`collect_taps.py` + `tap_metrics.py`），那条路有人工标点，代价是标不准。
- tap 段里**多出来的事件**（`surplus`）的性质。它可能是多敲的、也可能是误触，
  协议分不开。
- 阈值/参数的"最优值"。本工具**不改任何判定参数**，它只量当前配置。

分段与时间基（两条实现约束）
----------------------------
1. **分段的归属是半开区间 `[start, end)`**：正好落在边界那一帧属于**后一段**。
   这条必须钉死，否则同一份数据两个人算出来的段事件数会差 1。
2. **时间基是帧时间**，不是墙钟：摄像头走 `CameraCapture` 给的 monotonic 戳、视频走
   pts，两者都减去"第一帧"的戳。这样倒计时和判定器看到的是**同一条时间轴**——
   丢帧时倒计时跟着停，不会出现"提示说该敲了，判定器却还在上一段"。
   视频离线重放时这条尤其重要：915 帧解完只要二十几秒，用墙钟切段会全切错。

观测长度：为什么每段都带 `fully_observed`
------------------------------------------
分段是按时间切的，素材却可能不够长（本仓库唯一的录屏只有 30.5 秒，装不下 50 秒的
协议），人也可能提前按 q 退出。没观测满的段如果照算，就会把"视频到头了"读成
"这一下漏了"。所以每段都带：

- `observed_s`：真正落在画面里的长度 = `min(end, 观测到哪) - start`；
- `fully_observed`：`observed_s` 是否 ≥ 该段时长。

**累计 FP / 命中只累加 `fully_observed` 为真的段**，其余单列在 `partial` 里，只作参考。

用法::

    # 真机（用户自己跑；开摄像头前会打印一行中文提示）
    python -m tools.night.tap_protocol --camera 0

    # 离线重放（同一套分段，事件来自视频）
    python -m tools.night.tap_protocol --video _output/taps_20261209-000321.mp4

    # 只写 JSON、不开窗口（批量/测试用）
    python -m tools.night.tap_protocol --video <mp4> --json-only --no-window

    # 自定义分段：hover:秒[,tap:秒x次数]...
    python -m tools.night.tap_protocol --plan "hover:5,tap:20x10"

纯函数 / 外壳的分界
-------------------
**纯的部分**（不 import cv2、不 import mediapipe、不碰摄像头，单测全覆盖）：
`build_segments` / `Protocol`（时钟注入）/ `attribute_events` / `summarize_segment` /
`fp_estimate` / `hit_estimate` / `quantiles` / `build_report` / `render_table`。

**外壳**只有两个：`_run_camera`（真摄像头）与 `_replay_from_video`（解码视频 → 事件）。
两者都只做"把事件流 + 观测到哪一秒交给 `evaluate_events`"这一件事，
所以 `--video` 与真机走的是**同一份指标代码**，不存在"离线一套、真机一套"。
`--video` 的外壳还是可以注入的（`evaluate_video(..., replay=...)`），测试用假事件流
就能验完整条 CLI，不需要任何真视频。

不接否决层
----------
本工具**不套阴影否决层 / AI 接触层**：那两层是"事件产生之后"的额外判决，
它们自己的账在 `offline_eval` 里单独记（同一段录屏 `shadow_vetoed = 0`）。
这里要量的是判定器本身，加一层就多一个变量。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 直接 `python tools/night/tap_protocol.py` 时 sys.path[0] 是 tools/night，import src 会失败。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 分位数只认一份实现（live_check 的线性插值，与 numpy linear 同口径）。
from tools.night.live_check import _ljust, _num, percentile  # noqa: E402

ROUND = 26
TOOL = "tap_protocol"
DEFAULT_JSON = ROOT / "_output" / "tap_protocol.json"
MODEL = ROOT / "models" / "hand_landmarker.task"

# 默认分段：悬停 5s → 敲 10 下 20s → 悬停 5s → 敲 10 下 20s。
# 为什么悬停 5s 而不是 2s：`measure_session` 的合成实验里悬停 2s 已经够抖出事件，
# 但真机上"把手悬住"本身需要 1 秒左右才稳定，太短的悬停会把"手还在移动"算进误触。
# 为什么敲击段给 20s（而不是 10s）：10 下敲 20 秒是每下 2 秒，节奏宽松到不用看屏幕。
DEFAULT_PLAN: tuple = (
    ("hover", 5.0, 0),
    ("tap", 20.0, 10),
    ("hover", 5.0, 0),
    ("tap", 20.0, 10),
)

# 边界保护区：离段边界这么近的事件单独计数（"这一段算哪边"会改变结论）。
GUARD_S = 0.25
# 浮点比较的容差。帧时间是 k/fps 的浮点累加，边界上必然差最后几位。
EPS = 1e-6
# 分位数报这几个。
QUANTILES = (10.0, 50.0, 90.0)

KIND_LABEL = {
    "hover": "悬停（手悬在键上方，别碰纸）",
    "tap": "敲击（敲一下，间隔随意）",
}
KINDS = tuple(KIND_LABEL)


# ---------------------------------------------------------------------------
# 分段定义（纯）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Segment:
    """一段协议。时间是**帧时间**秒数，区间半开 `[start_s, end_s)`。"""

    index: int
    kind: str
    start_s: float
    end_s: float
    expected_taps: int = 0

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    @property
    def label(self) -> str:
        return KIND_LABEL.get(self.kind, self.kind)

    def contains(self, t: float, eps: float = EPS) -> bool:
        """半开区间判定：`t == start` 算本段，`t == end` 算**下一段**。

        `eps` 只吸收浮点噪声（帧时间是 k/fps 累加出来的），不改变"边界归后一段"这条规则。
        """
        return self.start_s - eps <= float(t) < self.end_s

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "kind": self.kind,
            "label": self.label,
            "start_s": round(self.start_s, 4),
            "end_s": round(self.end_s, 4),
            "duration_s": round(self.duration_s, 4),
            "expected_taps": int(self.expected_taps),
        }


def parse_plan(text: str) -> tuple:
    """`"hover:5,tap:20x10"` → `(("hover", 5.0, 0), ("tap", 20.0, 10))`。

    写法只有两种：`kind:秒`（悬停）与 `kind:秒x次数`（敲击）。次数对悬停无意义，
    写了就报错（而不是悄悄忽略）——协议里"悬停要敲几次"是个自相矛盾的说法。
    """
    specs: list = []
    for chunk in str(text or "").split(","):
        item = chunk.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"分段写法不对（缺冒号）：{item}")
        kind, _, rest = item.partition(":")
        kind = kind.strip().lower()
        if kind not in KINDS:
            raise ValueError(f"不认识的分段类型 {kind!r}，只支持 {KINDS}")
        rest = rest.strip()
        count = 0
        if "x" in rest.lower():
            if kind != "tap":
                raise ValueError(f"只有敲击段能写次数：{item}")
            rest, _, count_text = rest.lower().partition("x")
            try:
                count = int(count_text)
            except ValueError as exc:
                raise ValueError(f"次数不是整数：{item}") from exc
            if count <= 0:
                raise ValueError(f"敲击次数必须 > 0：{item}")
        elif kind == "tap":
            # 敲击段没有次数就没法算命中（"最多能命中几成"的分母就是它）。
            raise ValueError(f"敲击段必须写次数，例如 tap:20x10：{item}")
        try:
            seconds = float(rest)
        except ValueError as exc:
            raise ValueError(f"时长不是数字：{item}") from exc
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"时长必须是正的有限数：{item}")
        specs.append((kind, seconds, count))
    if not specs:
        raise ValueError("分段为空：至少给一段，例如 hover:5")
    return tuple(specs)


def build_segments(plan=DEFAULT_PLAN) -> list[Segment]:
    """把协议计划铺成绝对时间轴上的段列表。段与段首尾相接、不留缝。"""
    segments: list = []
    cursor = 0.0
    for index, entry in enumerate(plan):
        kind, seconds, expected = entry
        if kind not in KINDS:
            raise ValueError(f"不认识的分段类型 {kind!r}，只支持 {KINDS}")
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"第 {index + 1} 段时长必须是正的有限数：{seconds}")
        expected = int(expected or 0)
        if kind == "hover":
            expected = 0
        elif expected <= 0:
            raise ValueError(f"第 {index + 1} 段是敲击段，必须给预期次数（> 0）")
        segments.append(Segment(index=index, kind=kind, start_s=cursor,
                                end_s=cursor + seconds, expected_taps=expected))
        cursor += seconds
    return segments


def total_duration(segments) -> float:
    """整段协议的总时长（最后一段的 `end_s`）。"""
    return float(segments[-1].end_s) if segments else 0.0


# ---------------------------------------------------------------------------
# 分段调度 + 倒计时（纯，时钟可注入）
# ---------------------------------------------------------------------------

def countdown_text(progress: dict) -> str:
    """把 `Protocol.progress()` 的结果排成一行中文提示。纯函数，便于测。"""
    if not progress.get("started"):
        return "等待标定（把手放进画面，让纸的四个角标都露出来）"
    if progress.get("done"):
        return "协议已结束，正在汇总"
    return (f"[{progress['index'] + 1}/{progress['segments_total']}] {progress['label']}"
            f"  剩余 {progress['remaining_s']:.1f}s / 本段 {progress['segment_duration_s']:.1f}s"
            f"  （总剩 {progress['total_remaining_s']:.1f}s）")


# 窗口顶部横幅用的中文字体（按顺序找第一个存在的）。
# 为什么不用 cv2.putText：它的 Hershey 字体只认 ASCII，中文会画成一串问号——
# 窗口上原本那行 `countdown_text` 就是这么"看不见"的。
_CJK_FONT_PATHS = (
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
)


def banner_text(progress: dict, expected_taps: int | None = None) -> str:
    """窗口顶部大字横幅的文案（纯函数，便于测）：只留"现在做什么 + 还剩几秒"。"""
    if not progress.get("started"):
        return "等待标定：四个角标都要入镜"
    if progress.get("done"):
        return "协议完成"
    index = progress["index"] + 1
    total = progress["segments_total"]
    remain = progress["remaining_s"]
    if progress.get("kind") == "tap":
        how_many = f" {expected_taps} 下" if expected_taps else ""
        return f"[{index}/{total}] 敲{how_many} · 还剩 {remain:.1f} 秒"
    return f"[{index}/{total}] 悬停 · 手别碰纸 · 还剩 {remain:.1f} 秒"


def banner_color(progress: dict) -> tuple[int, int, int]:
    """横幅文字颜色（RGB）：敲击=橙黄、悬停=绿、等待/完成=灰白。"""
    if not progress.get("started") or progress.get("done"):
        return (225, 225, 225)
    return (255, 175, 40) if progress.get("kind") == "tap" else (120, 255, 140)


def draw_banner(image, text: str, color: tuple[int, int, int] = (225, 225, 225)) -> None:
    """在 BGR 画面的顶部画一条黑底中文大字横幅（原地修改，只影响显示）。

    用 PIL 的中文字体而不是 cv2.putText。没有中文字体时**什么也不画**
    （保持原画面），而不是画出一排问号。
    """
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    height, width = image.shape[:2]
    bar_h = max(52, int(round(height * 0.11)))
    font = None
    for candidate in _CJK_FONT_PATHS:
        if Path(candidate).is_file():
            try:
                font = ImageFont.truetype(candidate, int(bar_h * 0.62))
                break
            except OSError:
                font = None
    if font is None:
        return
    strip = Image.fromarray(np.ascontiguousarray(image[:bar_h, :, ::-1])).copy()
    draw = ImageDraw.Draw(strip)
    draw.rectangle([0, 0, width, bar_h], fill=(10, 10, 10))
    # 长句（比如"缺少角标 [3]（画面里只找到 [0, 1, 2]）"）按宽度自动缩字号，不裁字。
    fits = width - 36
    text_w = draw.textlength(text, font=font)
    if text_w > fits > 0:
        ratio = fits / text_w
        for candidate in _CJK_FONT_PATHS:
            if Path(candidate).is_file():
                try:
                    font = ImageFont.truetype(candidate, max(14, int(bar_h * 0.62 * ratio)))
                    break
                except OSError:
                    font = None
    draw.text((18, bar_h // 2), text, font=font, fill=color, anchor="lm")
    image[:bar_h] = np.asarray(strip)[:, :, ::-1]


def _draw_wait_banner(frame, reason: str) -> None:
    """标定还没成立时的横幅：把"为什么还在等"（缺哪颗角标 / 残差多大）用中文画出来。"""
    draw_banner(frame, f"等待标定：{reason}", (255, 210, 120))


class Protocol:
    """分段调度器：只回答"现在第几段、还剩几秒"，**不碰任何帧**。

    时钟是可注入的：`clock` 是一个无参可调用。真机传 `time.monotonic`，
    但外壳实际用**帧时间**驱动（传 `t=` 进去），这样倒计时与判定器同一条时间轴；
    单测直接塞假时钟或假 `t`，不需要 sleep。

    为什么把调度独立成类而不是在采集循环里 if/else：分段边界与倒计时的语义
    （半开区间、告一段落的判定）是本工具唯一"能改变结论"的纯逻辑，
    必须能被单独钉住。摄像头只是驱动它的一只手。
    """

    def __init__(self, plan=DEFAULT_PLAN, clock=time.monotonic) -> None:
        self.segments = build_segments(plan)
        self._clock = clock if callable(clock) else time.monotonic
        self._t0: float | None = None
        self._t: float = 0.0

    @property
    def total_s(self) -> float:
        return total_duration(self.segments)

    @property
    def started(self) -> bool:
        return self._t0 is not None

    def start(self, t0: float | None = None) -> float:
        """开始计时（外壳在**标定成功那一帧**调它）。返回起始时刻。"""
        self._t0 = float(self._clock() if t0 is None else t0)
        self._t = 0.0
        return self._t0

    def elapsed(self, t: float | None = None) -> float:
        """协议开始到现在过了多少秒。

        `t` 给了就按它算（外壳传帧时间）；没给就读注入的时钟。
        没 `start()` 之前恒为 0——没开始就没有"第几段"。
        """
        if self._t0 is None:
            return 0.0
        value = float(self._clock() if t is None else t)
        return max(0.0, value - self._t0)

    def segment_at(self, t: float | None = None) -> Segment | None:
        """这一时刻属于哪一段；超出最后一段（协议跑完）返回 None。"""
        elapsed = self.elapsed(t)
        if self._t0 is None:
            return None
        for segment in self.segments:
            if segment.contains(elapsed):
                return segment
        return None

    def done(self, t: float | None = None) -> bool:
        return self._t0 is not None and self.elapsed(t) >= self.total_s - EPS

    def progress(self, t: float | None = None) -> dict:
        """给界面/控制台用的一份快照（纯数据，可直接进 JSON）。"""
        if self._t0 is None:
            return {"started": False, "done": False, "t": 0.0,
                    "index": None, "kind": None, "label": "",
                    "segment_duration_s": 0.0, "elapsed_in_s": 0.0, "remaining_s": 0.0,
                    "total_remaining_s": round(self.total_s, 4),
                    "segments_total": len(self.segments)}
        elapsed = self.elapsed(t)
        current = self.segment_at(t)
        if current is None:
            last = self.segments[-1]
            return {"started": True, "done": True, "t": round(elapsed, 4),
                    "index": last.index, "kind": last.kind, "label": last.label,
                    "segment_duration_s": round(last.duration_s, 4),
                    "elapsed_in_s": round(last.duration_s, 4), "remaining_s": 0.0,
                    "total_remaining_s": 0.0, "segments_total": len(self.segments)}
        return {"started": True, "done": False, "t": round(elapsed, 4),
                "index": current.index, "kind": current.kind, "label": current.label,
                "segment_duration_s": round(current.duration_s, 4),
                "elapsed_in_s": round(elapsed - current.start_s, 4),
                "remaining_s": round(current.end_s - elapsed, 4),
                "total_remaining_s": round(self.total_s - elapsed, 4),
                "segments_total": len(self.segments)}


# ---------------------------------------------------------------------------
# 事件归段（纯）
# ---------------------------------------------------------------------------

def _as_event(raw) -> dict:
    """把各种来源的事件摊成统一形状：`t` 必须有，其余能缺。

    缺的字段一律 `None`，**不补 0**：深度缺了就是"没量到"，补 0 会让分位数把
    "没数据"读成"深度 0mm"（与 `ms_stats` 空集返回 None 同一个理由）。
    """
    if isinstance(raw, (int, float)):
        return {"t": float(raw), "peak_mm": None, "velocity_mm_s": None,
                "key_id": None, "finger": None, "span_s": 0.0}
    if not isinstance(raw, dict):
        raise TypeError(f"事件必须是 dict 或数字：{type(raw).__name__}")
    for key in ("t", "ts", "t_down"):
        if key in raw and raw[key] is not None:
            t = float(raw[key])
            break
    else:
        raise ValueError("事件缺少时间字段（t / ts / t_down）")
    return {
        "t": t,
        "peak_mm": (None if raw.get("peak_mm") is None else float(raw["peak_mm"])),
        "velocity_mm_s": (None if raw.get("velocity_mm_s") is None
                          else float(raw["velocity_mm_s"])),
        "key_id": (None if raw.get("key_id") is None else int(raw["key_id"])),
        "finger": (None if raw.get("finger") is None else str(raw["finger"])),
        "span_s": float(raw.get("span_s") or 0.0),
    }


def attribute_events(events, segments, *, observed_until_s: float | None = None,
                     guard_s: float = GUARD_S) -> dict:
    """按 `t` 把事件分到各段，返回每段的事件列表 + 边界/未归段/截断的账。

    - **边界归后一段**：`t` 正好等于边界时进后一段（半开区间，与 `Segment.contains` 同一把尺）；
    - **跨段事件**（带了 `span_s` 且 `t + span_s` 越过本段 `end`）单独计数：一次按压
      横跨两次分段时，"它算哪一段"本身就是个约定，不能装作不存在；
    - **边界保护带**：离边界 `< guard_s` 的事件单独计数（结论对这些事件的归属敏感）；
    - **未归段**：早于第一段起点、或晚于最后一段终点的事件进 `unassigned`，不静默丢掉；
    - **观测长度**：`observed_until_s` 之前没到过的地方算"没观测"，据此算 `observed_s`
      与 `fully_observed`（见模块头"观测长度"）。
    """
    segments = list(segments)
    rows = []
    observation = (total_duration(segments) if observed_until_s is None
                   else float(observed_until_s))
    for segment in segments:
        observed = min(segment.end_s, observation) - segment.start_s
        observed = max(0.0, observed)
        rows.append({
            "index": segment.index,
            "kind": segment.kind,
            "start_s": round(segment.start_s, 4),
            "end_s": round(segment.end_s, 4),
            "duration_s": round(segment.duration_s, 4),
            "expected_taps": int(segment.expected_taps),
            "observed_s": round(observed, 4),
            "fully_observed": observed >= segment.duration_s - EPS,
            "events": [],
            "straddling": 0,
            "near_boundary": 0,
        })
    unassigned: list = []
    boundaries: list = []
    for raw in events:
        event = _as_event(raw)
        owner = None
        for segment in segments:
            if segment.contains(event["t"]):
                owner = segment
                break
        if owner is None:
            unassigned.append({**event, "t": round(event["t"], 4)})
            continue
        row = rows[owner.index]
        straddling = bool(event["span_s"] > 0.0
                          and event["t"] + event["span_s"] > owner.end_s + EPS)
        distance_in = event["t"] - owner.start_s
        distance_out = owner.end_s - event["t"]
        near = min(distance_in, distance_out) < guard_s - EPS
        if straddling:
            row["straddling"] += 1
        if near:
            row["near_boundary"] += 1
            boundaries.append({
                "t": round(event["t"], 4),
                "segment": owner.index,
                "side": "in" if distance_in <= distance_out else "out",
                "distance_s": round(min(distance_in, distance_out), 4),
                "straddling": straddling,
            })
        row["events"].append({**event, "t": round(event["t"], 4),
                              "straddling": straddling,
                              "near_boundary": near})
    return {
        "segments": rows,
        "unassigned": unassigned,
        "boundary": {
            "guard_s": round(float(guard_s), 4),
            "near_boundary": len(boundaries),
            "events": boundaries,
        },
        "observed_until_s": round(observation, 4),
        "events_total": sum(len(row["events"]) for row in rows),
    }


def protocol_relative(events) -> list:
    """把检测器/会话给出的事件搬到**协议时间基**上。

    `TapEvent.ts`（以及检测器的 `t_down`）是**相对会话起点**的秒数（见
    `src/core/session.py` 里 `TapEvent(tap.t_down, …)` 与 `last_tap_ts` 那两行注释），
    而本工具的会话是在"标定成功那一帧"建的，那一刻正是协议起点 —— 所以两者同一条基，
    **不需要任何换算**。

    这个函数存在的唯一理由是把这条约定写成一个可以单测的名字：离线重放的会话 epoch
    恒为 0，所以"再减一次起点"在离线看不出差别，**真机上却会把所有事件推成负数**。
    """
    return [dict(event) for event in events]


def quantiles(values, qs=QUANTILES) -> dict:
    """一组数的分位数。**空集全部是 None**（不是 0），另报 `n` 与 min/max。"""
    data = [float(v) for v in values if v is not None]
    result = {"n": len(data)}
    for q in qs:
        key = f"p{int(q)}"
        result[key] = None if not data else round(float(percentile(data, q)), 3)
    result["min"] = None if not data else round(min(data), 3)
    result["max"] = None if not data else round(max(data), 3)
    return result


def _rate(count: int, duration_s: float) -> float | None:
    """事件率 = 事件数 / 观测秒数。**分母为 0 时是 None，不是 0**。

    这一段时长 0（或被完全截断）时，我们并没有测到任何东西；写 0 会被读成
    "量到了 0 次/秒"，那是个假数字。
    """
    if duration_s is None or float(duration_s) <= 0.0:
        return None
    return round(float(count) / float(duration_s), 4)


def summarize_segment(row: dict) -> dict:
    """把一段的原始事件摊成报表行：事件率 + 深度/速度分位数。纯函数。"""
    events = row["events"]
    peaks = [event["peak_mm"] for event in events if event["peak_mm"] is not None]
    speeds = [event["velocity_mm_s"] for event in events
              if event["velocity_mm_s"] is not None]
    return {
        "index": row["index"],
        "kind": row["kind"],
        "label": KIND_LABEL.get(row["kind"], row["kind"]),
        "start_s": row["start_s"],
        "end_s": row["end_s"],
        "duration_s": row["duration_s"],
        "observed_s": row["observed_s"],
        "fully_observed": bool(row["fully_observed"]),
        "expected_taps": int(row["expected_taps"]),
        "events": len(events),
        "events_per_s": _rate(len(events), row["observed_s"]),
        "straddling": int(row["straddling"]),
        "near_boundary": int(row["near_boundary"]),
        "peak_mm": quantiles(peaks),
        "velocity_mm_s": quantiles(speeds),
        "event_list": [
            {"t": event["t"], "key_id": event["key_id"], "finger": event["finger"],
             "peak_mm": (None if event["peak_mm"] is None else round(event["peak_mm"], 3)),
             "velocity_mm_s": (None if event["velocity_mm_s"] is None
                               else round(event["velocity_mm_s"], 2)),
             "straddling": bool(event["straddling"])}
            for event in events
        ],
    }


def fp_estimate(rows) -> dict:
    """FP（误触）估计 = hover 段内的事件数。

    只有 `fully_observed` 的段进累计：没观测满的段照算，会把"视频到头了"读成"没误触"。
    这是本工具**能直接证明**的那一半——hover 段里手没碰纸是协议保证的。
    """
    hover = [row for row in rows if row["kind"] == "hover"]
    full = [row for row in hover if row["fully_observed"]]
    partial = [row for row in hover if not row["fully_observed"]]
    events = sum(row["events"] for row in full)
    duration = sum(row["observed_s"] for row in full)
    return {
        "segments": [_slim_segment(row) for row in hover],
        "events_total": int(events),
        "duration_s": round(float(duration), 4),
        "events_per_s": _rate(events, duration),
        "events_per_min": (None if duration <= 0 else round(events / duration * 60.0, 3)),
        "partial": [_slim_segment(row) for row in partial],
        "meaning": "hover 段内的事件数（协议保证这期间手没碰纸）",
    }


def hit_estimate(rows) -> dict:
    """命中估计 = tap 段事件数 vs 预期敲击次数。**这不是 TPR**（见模块头）。

    三个派生量各有边界，写进报告时别混：
    - `hit_at_most` = min(事件, 预期) / 预期 —— "最多能命中几成"（能超过的就是假的）；
    - `shortfall` = max(0, 预期 − 事件) —— "至少漏了这么多下"（协议要求你敲满）；
    - `surplus`   = max(0, 事件 − 预期) —— 多出来的那些**性质未知**（多敲 or 误触）。
    """
    tap = [row for row in rows if row["kind"] == "tap"]
    full = [row for row in tap if row["fully_observed"]]
    partial = [row for row in tap if not row["fully_observed"]]
    entries: list = []
    for row in full:
        expected = int(row["expected_taps"])
        entries.append(_hit_entry(row, expected, _count_events(row)))
    expected_total = sum(int(row["expected_taps"]) for row in full)
    events_total = sum(int(entry["events"]) for entry in entries)
    hit_at_most = (None if expected_total <= 0
                   else round(min(events_total, expected_total) / expected_total, 4))
    return {
        "segments": entries,
        "expected_total": int(expected_total),
        "events_total": int(events_total),
        "hit_at_most": hit_at_most,
        "shortfall": int(max(0, expected_total - events_total)),
        "surplus": int(max(0, events_total - expected_total)),
        "partial": [_hit_entry(row, int(row["expected_taps"]), _count_events(row))
                    for row in partial],
        "not_tpr": ("hit_at_most 不是 TPR：协议只知道让你敲几下，不知道你实际敲了几下、"
                    "哪几下碰实了。多出来的事件（surplus）既可能是多敲也可能是误触，"
                    "本工具分不开，因此不对任何单次事件下命中/误触判决。"),
    }


def _count_events(row: dict) -> int:
    events = row.get("events")
    return len(events) if isinstance(events, list) else int(events or 0)


def _hit_entry(row: dict, expected: int, events: int) -> dict:
    return {
        "index": row["index"],
        "expected_taps": int(expected),
        "events": int(events),
        "observed_s": round(float(row["observed_s"]), 4),
        "fully_observed": bool(row["fully_observed"]),
        "hit_at_most": (None if expected <= 0
                        else round(min(events, expected) / expected, 4)),
        "shortfall": int(max(0, expected - events)),
        "surplus": int(max(0, events - expected)),
        "events_per_s": _rate(events, row["observed_s"]),
    }


def _slim_segment(row: dict) -> dict:
    """报表里的段摘要：去掉逐条事件（明细在 `segments` 里已经有一份）。"""
    return {
        "index": row["index"],
        "kind": row["kind"],
        "duration_s": round(float(row["duration_s"]), 4),
        "observed_s": round(float(row["observed_s"]), 4),
        "fully_observed": bool(row["fully_observed"]),
        "events": _count_events(row),
        "events_per_s": _rate(_count_events(row), row["observed_s"]),
        "straddling": int(row.get("straddling", 0)),
        "near_boundary": int(row.get("near_boundary", 0)),
    }


# ---------------------------------------------------------------------------
# 报告（纯）：build_report / render_table
# ---------------------------------------------------------------------------

# 这两条进 JSON，是为了让"引用这份 JSON 的人"不必读源码就知道边界在哪。
# 报告里的每个数字都只支持左边那几条，多一句都不行。
CLAIMS_CAN_PROVE = (
    "FP 上界：hover 段内的事件数（协议保证这段手没碰纸），见 hover.events_total / events_per_s",
    "漏检下界：tap 段事件数少于 expected 的部分（至少漏了这么多下），见 tap.shortfall",
    "每段事件率、峰值深度与速度的分布（p10/p50/p90），用来判断误触事件的深度签名",
)
CLAIMS_CANNOT_PROVE = (
    "TPR / 召回率：没有逐次真值（不知道你实际敲了几下），只能给 hit_at_most",
    "tap 段里 surplus 那些事件是'多敲'还是'误触'——协议分不开",
    "任何单次事件该不该响；也不回答阈值/参数该怎么改（本工具不改判定）",
    "FP 是本段素材上的数，不是「这个人」的误触率；同一人换个机位要重量",
)

ALIGNMENT_NOTE = (
    "无逐次真值：协议只给'这一段是悬停 / 这一段让你敲 10 下'的粗标签，"
    "不给'你第几次敲在几秒'的真值。事件与动作的对应只能靠段边界粗估，"
    "误差量级 = 一帧（约 33ms）+ 人对提示的反应滞后（几百毫秒），"
    "所以本工具**不**报逐次配对率，也不把没有真值的配对写成分数。"
)


def build_report(events, plan=DEFAULT_PLAN, meta: dict | None = None, *,
                 observed_until_s: float | None = None, guard_s: float = GUARD_S,
                 calibration: dict | None = None,
                 conformance: str = "assumed",
                 extra: dict | None = None) -> dict:
    """事件流 + 分段计划 → 完整报告字典（可直接 `json.dumps`）。

    纯函数：不读盘、不碰摄像头、不看时钟（`created` 由外壳传进来，或这里给一个默认）。
    """
    segments = build_segments(plan)
    attributed = attribute_events(events, segments, observed_until_s=observed_until_s,
                                  guard_s=guard_s)
    rows = [summarize_segment(row) for row in attributed["segments"]]
    hover = fp_estimate(rows)
    tap = hit_estimate(rows)
    warnings: list = []
    partial = [row["index"] for row in rows if not row["fully_observed"]]
    if partial:
        warnings.append(
            "第 " + "、".join(str(index + 1) for index in partial) + " 段没有观测满"
            "（素材到头 / 提前退出），这些段不计入累计 FP 与命中率，只在 partial 里列出")
    if attributed["unassigned"]:
        warnings.append(f"{len(attributed['unassigned'])} 个事件落在协议区间之外，"
                        "未计入任何段（见 unassigned）")
    if conformance != "assumed":
        warnings.append(
            "这段素材不是按本协议拍的：hover 段里未必在悬停、tap 段里未必在敲，"
            "所以下面的 FP / 命中数字**没有物理含义**，只用于验证链路与归段逻辑")
    report = {
        "tool": TOOL,
        "round": ROUND,
        "created": (extra or {}).get("created", time.strftime("%Y%m%d-%H%M%S")),
        "source": dict(meta or {}),
        "plan": {
            "spec": plan_spec(plan),
            "total_s": round(total_duration(segments), 4),
            "segments": [segment.to_dict() for segment in segments],
        },
        "plan_conformance": conformance,
        "segments": rows,
        "hover": hover,
        "tap": tap,
        "boundary": attributed["boundary"],
        "unassigned": attributed["unassigned"],
        "alignment": {
            "method": "段边界（协议给的粗标签）",
            "per_tap_truth": None,
            "note": ALIGNMENT_NOTE,
            "guard_s": round(float(guard_s), 4),
            "near_boundary_events": attributed["boundary"]["near_boundary"],
        },
        "claims": {"can_prove": list(CLAIMS_CAN_PROVE),
                   "cannot_prove": list(CLAIMS_CANNOT_PROVE)},
        "calibration": calibration,
        "veto_layer": "不套用（阴影/AI 否决层各自的账在 offline_eval 里单独记）",
        "deterministic": True,
        "deterministic_note": "计数/段归属类字段逐帧可复现；wall_seconds 是机器负载，逐次不同",
        "warnings": warnings,
    }
    report.update(extra or {})
    return report


def plan_spec(plan) -> str:
    """把计划还原成 `--plan` 那串字面量（报告里要能原样重跑）。"""
    parts = []
    for kind, seconds, expected in plan:
        spec = f"{kind}:{float(seconds):g}"
        if kind == "tap":
            spec += f"x{int(expected)}"
        parts.append(spec)
    return ",".join(parts)


def render_table(report: dict) -> str:
    """终端摘要表。空报告也不能炸（缺的数字写 `—`，绝不写 0）。"""
    source = report.get("source") or {}
    plan = report.get("plan") or {}
    hover = report.get("hover") or {}
    tap = report.get("tap") or {}
    boundary = report.get("boundary") or {}
    lines: list = []
    origin = source.get("label") or source.get("video") or (
        f"摄像头 {source.get('camera')}" if source.get("camera") is not None else "—")
    lines.append(f"来源：{origin}    分段：{plan.get('spec', '—')}    "
                 f"总时长：{_num(plan.get('total_s'), 1, 's')}")
    observed = (report.get("alignment") or {}).get("observed_until_s")
    lines.append(f"观测到：{_num(observed, 1, 's')}    "
                 f"协议是否被照做：{report.get('plan_conformance', '—')}")
    lines.append("-" * 78)
    head = (_ljust("段", 4) + _ljust("类型", 6) + _ljust("时长", 7) + _ljust("观测", 7)
            + _ljust("事件", 6) + _ljust("事件/秒", 9) + _ljust("深p50", 8)
            + _ljust("速p50", 9) + "备注")
    lines.append(head)
    for row in report.get("segments") or []:
        peak = (row.get("peak_mm") or {})
        speed = (row.get("velocity_mm_s") or {})
        note = []
        if not row.get("fully_observed", True):
            note.append("未观测满")
        if row.get("straddling"):
            note.append(f"跨段 {row['straddling']}")
        if row.get("near_boundary"):
            note.append(f"近边界 {row['near_boundary']}")
        lines.append(
            _ljust(str(int(row.get("index", 0)) + 1), 4)
            + _ljust(str(row.get("kind", "—")), 6)
            + _ljust(_num(row.get("duration_s"), 1, "s"), 7)
            + _ljust(_num(row.get("observed_s"), 1, "s"), 7)
            + _ljust(str(row.get("events", 0)), 6)
            + _ljust(_num(row.get("events_per_s"), 3, ""), 9)
            + _ljust(_num(peak.get("p50"), 1, "mm"), 8)
            + _ljust(_num(speed.get("p50"), 0, "mm/s"), 9)
            + ("、".join(note) if note else ""))
    lines.append("-" * 78)
    lines.append("FP 估计（hover 段内的事件 = 悬空误响）")
    lines.append(f"  累计 {hover.get('events_total', 0)} 个 / "
                 f"{_num(hover.get('duration_s'), 1, 's')} = "
                 f"{_num(hover.get('events_per_s'), 3, ' 次/秒')}"
                 f"（{_num(hover.get('events_per_min'), 1, ' 次/分')}）")
    for entry in hover.get("segments") or []:
        lines.append(f"    第 {int(entry.get('index', 0)) + 1} 段：{entry.get('events', 0)} 个 / "
                     f"{_num(entry.get('observed_s'), 1, 's')}"
                     f"{'' if entry.get('fully_observed') else '（未观测满，未计入累计）'}")
    lines.append("命中估计（tap 段事件 vs 预期敲击；**不是 TPR**）")
    lines.append(f"  事件 {tap.get('events_total', 0)} 个 / 预期 {tap.get('expected_total', 0)} 下"
                 f" → 最多能命中 {_num(None if tap.get('hit_at_most') is None
                                        else tap['hit_at_most'] * 100.0, 1, '%')}"
                 f"    至少漏 {tap.get('shortfall', 0)} 下    多出 {tap.get('surplus', 0)} 个")
    for entry in tap.get("segments") or []:
        lines.append(f"    第 {int(entry.get('index', 0)) + 1} 段：{entry.get('events', 0)} 个 / "
                     f"预期 {entry.get('expected_taps', 0)} 下"
                     f"（最多 {_num(None if entry.get('hit_at_most') is None
                                    else entry['hit_at_most'] * 100.0, 1, '%')}）")
    lines.append(f"边界：离段边界 <{boundary.get('guard_s', GUARD_S)}s 的事件 "
                 f"{boundary.get('near_boundary', 0)} 个（归属敏感）")
    for warning in report.get("warnings") or []:
        lines.append(f"[注意] {warning}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 指标入口（纯）：事件流 + 计划 → 报告
# ---------------------------------------------------------------------------

def evaluate_events(events, plan=DEFAULT_PLAN, meta: dict | None = None, *,
                    observed_until_s: float | None = None,
                    guard_s: float = GUARD_S,
                    calibration: dict | None = None,
                    conformance: str = "assumed",
                    extra: dict | None = None) -> dict:
    """`build_report` 的薄包装：把"观测到哪一秒"塞进 `alignment`，供表格用。

    存两个外壳共用这一条路径——`--video` 与真机不会有第二份指标代码。
    """
    segments = build_segments(plan)
    observation = (total_duration(segments) if observed_until_s is None
                   else float(observed_until_s))
    merged = dict(extra or {})
    report = build_report(events, plan, meta, observed_until_s=observation,
                          guard_s=guard_s, calibration=calibration,
                          conformance=conformance, extra=merged)
    report["alignment"]["observed_until_s"] = round(observation, 4)
    return report


# ---------------------------------------------------------------------------
# 外壳 1：视频离线重放（复用 offline_eval 的会话管线）
# ---------------------------------------------------------------------------

def _replay_from_video(video, config: dict, model, *, max_frames: int = 0,
                       calib_frames: int = 240) -> dict:
    """解码一遍视频 → (事件流, 观测到哪一秒, 元数据, 标定信息)。

    **复用 `offline_eval` 的会话管线**，不是另写一条：
    - `probe_video` / `calibrate_from_video`：同一份视频元数据与标定（含放大找角标、
      四角失败退部分标定的顺序）；
    - `FrameClock` / `FrameSink`：同一个"按视频 pts 推进的假时钟"与"不发声的合成器"；
    - `PianoSession`：真会话（深度门、键位滞回、判定状态机一个都不少）。

    唯一借来的旁路是 `threshold_curve.tap_logger`：它挂在检测器的结算出口上，
    只记录、不改判定，作用是**把峰值深度与峰值速度带出来**——会话返回的 `TapEvent`
    里没有这两个字段，而"误触事件有多深"正是这一轮要看的东西。

    不套否决层：见模块头"不接否决层"。
    """
    from src.core.audio.midi import NoteTrack  # noqa: PLC0415 - 只有真跑视频时才需要
    from src.core.session import PianoSession  # noqa: PLC0415
    from tools.night.offline_eval import (  # noqa: PLC0415
        FrameClock, FrameSink, calibrate_from_video, probe_video,
    )
    from tools.night.threshold_curve import load_frames, tap_logger  # noqa: PLC0415

    path = Path(video)
    if not path.is_file():
        raise SystemExit(f"录屏不存在：{path}")

    started_at = time.perf_counter()
    config = json.loads(json.dumps(config))
    config["debug_taps"] = False
    meta = probe_video(path)
    calibration, calib_info = calibrate_from_video(path, config, frames=calib_frames)
    replay = load_frames(path, config, model, max_frames=max_frames)
    events: list = []
    last_ts = 0.0
    frames = replay["frames"]
    if calibration is not None and frames:
        clock = FrameClock()
        sink = FrameSink(clock)
        session = PianoSession(config, sink, NoteTrack(), calibration)
        log: list = []
        tap_logger(session.detector, log)
        for hand_frame, width, height in frames:
            clock.advance_to(hand_frame.ts)
            session.process(hand_frame, width, height)
            last_ts = float(hand_frame.ts)
        events = log
    source_meta = {
        "kind": "video",
        "video": path.name,
        "path": str(path),
        "label": path.name,
        "width": int(meta["width"]),
        "height": int(meta["height"]),
        "fps": float(meta["fps"]),
        "declared_frames": int(meta["declared_frames"]),
        "frames": len(frames),
        "bad_frames": int(replay["bad_frames"]),
        "truncated": bool(replay["truncated"]),
    }
    return {"events": events, "observed_until_s": last_ts,
            "meta": source_meta, "calibration": calib_info or {"status": "no_calibration"},
            "wall_seconds": round(time.perf_counter() - started_at, 2)}


def evaluate_video(video, config: dict, model=None, *, plan=DEFAULT_PLAN,
                   max_frames: int = 0, calib_frames: int = 240,
                   guard_s: float = GUARD_S, replay=None) -> dict:
    """视频离线跑一轮。`replay` 可注入：测试用假事件流就能验完整条链路。

    注入点刻意放在这里（而不是"mock 掉 cv2"）：外壳的契约就是
    "给定视频 → (事件流, 观测到哪一秒, 元数据, 标定)"，其余全是纯计算。
    """
    runner = replay if replay is not None else _replay_from_video
    bundle = runner(video, config, model, max_frames=max_frames,
                    calib_frames=calib_frames)
    return evaluate_events(
        bundle.get("events") or [], plan, bundle.get("meta") or {},
        observed_until_s=bundle.get("observed_until_s"),
        guard_s=guard_s,
        calibration=bundle.get("calibration"),
        # 视频不是按协议拍的：FP/命中数字没有物理含义，这个标记会进警告。
        conformance="unknown",
        extra={"wall_seconds": bundle.get("wall_seconds")},
    )


# ---------------------------------------------------------------------------
# 外壳 2：真摄像头（用户自己跑；不存帧、不落视频、不出声）
# ---------------------------------------------------------------------------

CAMERA_NOTICE = (
    "[提示] 即将打开摄像头（摄像头的指示灯会点亮）。本工具只算事件、**不存帧、不录像、"
    "不出声**；按 q 或 ESC 可随时结束。"
)


def _calibrate_from_samples(samples, paper: dict, layout, image_size):
    """多帧角标样本 → (calibration | None, 一句中文说明)。

    与 App「标定琴键」同一条路（`src/app/camera_play.py` 的 `_frames`）：
    1) 四角齐全的帧够 3 帧 → `calibrate_paper_samples`（逐角点取中值再解单应，
       压掉角点随机抖动），残差 < 3mm（`is_healthy`）才认；
    2) 四角凑不齐、或残差不过 → 用 2~3 颗角标的帧做 `calibrate_partial` 兜底
       （三角标定 = risky 但可用；同侧两角 = 只认半边键盘）。
    都不行就返回 None，调用方继续采下一轮。

    为什么不能只做单帧：单帧要求"四角同时齐 + 残差<3mm"，而真机上远角那颗
    容易一时认得到一时认不到、纸稍一翘残差就过线；App 靠多帧中值和部分角标
    兜底才显得"自然能认出来"。
    """
    from src.core.vision.aruco import merge_marker_corners  # noqa: PLC0415
    from src.core.vision.partial import calibrate_partial  # noqa: PLC0415
    from scripts.vision_demo import calibrate_paper_samples  # noqa: PLC0415

    centers = {int(k): v for k, v in paper["marker_centers_mm"].items()}
    needed = tuple(centers)
    full = [s for s in samples if all(k in s for k in needed)]
    reason = "还没看到四个角标"
    if len(full) >= 3:
        try:
            candidate = calibrate_paper_samples(full, paper, layout, image_size)
        except Exception as exc:  # noqa: BLE001 - 原因要能读给用户
            reason = str(exc)
        else:
            if candidate.is_healthy:
                candidate.meta["calibration_route"] = "full"
                candidate.meta["calibration_frames"] = len(full)
                return candidate, (f"四角 · {len(full)} 帧中值 · "
                                   f"残差 {candidate.reproj_err_mm:.2f}mm")
            reason = f"四角残差 {candidate.reproj_err_mm:.2f}mm 超过 3mm"

    partial = [s for s in samples if 2 <= len(s) < len(needed)]
    if partial:
        ids = tuple(sorted({i for s in partial for i in s}))
        merged = merge_marker_corners(partial, ids)
        try:
            result = calibrate_partial(merged, paper, layout)
        except Exception as exc:  # noqa: BLE001
            return None, f"{reason}；兜底也失败：{exc}"
        if result.quality == "unusable":
            detail = getattr(result, "detail", "") or "角标太少或分布太差"
            return None, f"{reason}；{detail}"
        candidate = result.calibration
        candidate.layout = layout
        candidate.meta.setdefault("image_size", [int(image_size[0]), int(image_size[1])])
        candidate.meta["paper"] = paper
        candidate.meta["mirrored"] = False
        candidate.meta["calibration_route"] = "partial"
        candidate.meta["partial"] = {
            "used_ids": list(result.used_ids),
            "missing_ids": list(result.missing_ids),
            "quality": result.quality,
        }
        missing = "、".join(str(i) for i in result.missing_ids) or "无"
        return candidate, (f"{len(result.used_ids)} 颗角标兜底（缺 {missing}，"
                           f"估计键位误差 {result.keybed_error_mm:.1f}mm）")
    return None, reason


def _run_camera(args, config: dict, plan=DEFAULT_PLAN, *, guard_s: float = GUARD_S) -> dict:
    """真摄像头采集。分段由 `Protocol` 调度，时间基是**帧时间**（见模块头）。

    流程与 `collect_taps.py` 的采集循环同一形状（同一份 `CameraCapture` /
    `HandTracker` / `VisionSmoother` / `PianoSession`），区别只有两处：
    1. 不接收任何按键标注——标签由分段自动生成；
    2. **时间基换成帧时间**：`Protocol.start()` 在标定成功那一帧被调用，
       之后所有事件按"帧时间 − 起点"归段，与判定器同一条轴。
    """
    import cv2  # noqa: PLC0415

    from scripts.vision_demo import draw_overlay, load_layout  # noqa: PLC0415
    from src.core.audio.midi import NoteTrack  # noqa: PLC0415
    from src.core.session import PianoSession  # noqa: PLC0415
    from src.core.vision.aruco import detect_markers  # noqa: PLC0415
    from src.core.vision.capture import CameraCapture  # noqa: PLC0415
    from src.core.vision.hands import HandTracker  # noqa: PLC0415
    from tools.night.live_check import _smoother_from_config  # noqa: PLC0415
    from tools.night.offline_eval import FrameClock, FrameSink  # noqa: PLC0415
    from tools.night.threshold_curve import tap_logger  # noqa: PLC0415

    paper = config["keyboard_paper"]
    layout = load_layout(paper)
    camera = config["camera"]
    protocol = Protocol(plan)
    print(CAMERA_NOTICE, flush=True)
    print(f"协议共 {len(protocol.segments)} 段 / {protocol.total_s:.0f}s："
          + " → ".join(f"第{segment.index + 1}段 {segment.label} {segment.duration_s:.0f}s"
                       for segment in protocol.segments), flush=True)
    source = CameraCapture(
        index=int(args.camera if args.camera is not None else camera["index"]),
        width=int(camera["width"]), height=int(camera["height"]),
        fps=int(camera["target_fps"]), mirror=False, now=time.monotonic,
        fallback_width=camera.get("fallback_width"),
        fallback_height=camera.get("fallback_height"),
    ).start()
    clock = FrameClock()
    sink = FrameSink(clock)
    tracker = HandTracker(
        model_path=str(args.model), num_hands=int(camera.get("num_hands", 2)),
        mirror=False, swap_handedness=bool(camera.get("swap_handedness", False)),
        min_hand_detection_confidence=float(camera.get("min_hand_detection_confidence", 0.4)),
        min_hand_presence_confidence=float(camera.get("min_hand_presence_confidence", 0.4)),
        min_tracking_confidence=float(camera.get("min_tracking_confidence", 0.55)))
    smoother = _smoother_from_config(dict(config.get("vision") or {}))
    vision_cfg = dict(config.get("vision") or {})
    # 标定采样窗口：与 App「标定琴键」同一套默认（10 帧 / 2 秒，见 camera_play._frames）。
    calib_frames_needed = int(vision_cfg.get("calibrate_frames", 10))
    calib_timeout_s = float(vision_cfg.get("calibrate_timeout_s", 2.0))
    needed_ids = {int(k) for k in paper["marker_centers_mm"]}
    calib_samples: list = []
    calib_started = None
    calib_note = "还没看到角标"
    session = None
    calibration = None
    calib_info = {"status": "no_calibration"}
    log: list = []
    base_ts = None
    last_rel = 0.0
    announced = None
    next_tick = 0.0
    stopped = False
    try:
        with tracker:
            while not stopped:
                item = source.read(timeout=0.05)
                if item is None:
                    continue
                frame, ts = item
                if base_ts is None:
                    base_ts = float(ts)
                rel = float(ts) - base_ts
                last_rel = rel
                clock.advance_to(rel)
                height, width = frame.shape[:2]
                if session is None:
                    # 标定：与 App「标定琴键」同一条路（多帧中值 + 缺角标兜底），
                    # 见 `_calibrate_from_samples`。这一段只看角标、不计入协议时间。
                    if calib_started is None:
                        calib_started = rel
                    try:
                        found = detect_markers(frame, dictionary=paper["marker_dictionary"])
                        known = {int(k): v for k, v in found.items() if int(k) in needed_ids}
                    except Exception as exc:  # noqa: BLE001 - 原因要能读给用户
                        known = {}
                        calib_note = str(exc)
                    if len(known) >= 2:
                        calib_samples.append(known)
                    n_full = sum(1 for s in calib_samples if len(s) == len(needed_ids))
                    due = (n_full >= calib_frames_needed
                           or (rel - calib_started) >= calib_timeout_s)
                    if due:
                        candidate, note = _calibrate_from_samples(
                            list(calib_samples), paper, layout, (width, height))
                        calib_samples, calib_started = [], None
                        calib_note = note
                        if candidate is not None:
                            calibration = candidate
                            session = PianoSession(dict(config), sink, NoteTrack(), calibration)
                            tap_logger(session.detector, log)
                            protocol.start(rel)   # 会话 epoch 与协议起点是同一帧、同一个 rel
                            calib_info = {"status": "ok",
                                          "reproj_mm": round(float(calibration.reproj_err_mm), 3),
                                          "route": calibration.meta.get("calibration_route", "full"),
                                          "note": note}
                            print(f"[标定] {note} —— 协议开始，请照提示做动作", flush=True)
                            continue
                    if not args.no_window:
                        text = (calib_note if calib_started is None
                                else f"正在标定：四角齐全 {n_full}/{calib_frames_needed} 帧")
                        _draw_wait_banner(frame, text)
                        cv2.imshow("tap protocol", frame)
                        cv2.waitKey(1)
                    continue
                hands = smoother.process(tracker.detect(frame, rel), rel)
                session.process(hands, width, height)
                progress = protocol.progress(rel)
                if progress["index"] != announced:
                    announced = progress["index"]
                    print(countdown_text(progress), flush=True)
                    next_tick = rel + 1.0
                elif rel >= next_tick:
                    next_tick = rel + 1.0
                    print(f"    剩余 {progress['remaining_s']:.1f}s", flush=True)
                if protocol.done(rel):
                    break
                if args.no_window:
                    continue
                preview = draw_overlay(cv2, frame.copy(), None, calibration, layout, None,
                                       0.0, {}, hud=False)
                current = progress.get("index")
                expected = (protocol.segments[current].expected_taps
                            if current is not None and current < len(protocol.segments) else None)
                draw_banner(preview, banner_text(progress, expected), banner_color(progress))
                cv2.imshow("tap protocol", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    stopped = True
    finally:
        source.close()
        if not args.no_window:
            cv2.destroyAllWindows()

    # 事件时刻已经是"相对会话起点"的秒数，而会话起点就是协议起点 ⇒ 原样用（见
    # `protocol_relative` 的说明：这里再减一次起点会把真机上的事件推成负数）。
    events = protocol_relative(log)
    observed = protocol.elapsed(last_rel) if protocol.started else 0.0
    meta = {
        "kind": "camera",
        "camera": int(args.camera if args.camera is not None else camera["index"]),
        "label": f"摄像头 {args.camera if args.camera is not None else camera['index']}",
        "width": int((source.frame_size or (0, 0))[0]),
        "height": int((source.frame_size or (0, 0))[1]),
        "backend": getattr(source, "backend", ""),
        "dropped": int(source.dropped),
        "errors": int(source.errors),
    }
    return {"events": events, "observed_until_s": observed,
            "meta": meta, "calibration": calib_info}


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="悬停/敲击分段采集协议（FP 可证、TPR 不可证）")
    parser.add_argument("--camera", type=int, default=None, help="摄像头序号（默认按配置）")
    parser.add_argument("--video", type=Path, default=None, help="用视频文件离线重放")
    parser.add_argument("--plan", default=plan_spec(DEFAULT_PLAN),
                        help="分段计划，例如 hover:5,tap:20x10,hover:5,tap:20x10")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "dev.json")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--max-frames", type=int, default=0, help="视频模式只跑前 N 帧（冒烟）")
    parser.add_argument("--calib-frames", type=int, default=240, help="视频模式找角标的帧数")
    parser.add_argument("--json-only", action="store_true", help="只写 JSON，不打印摘要表")
    parser.add_argument("--no-window", action="store_true",
                        help="不开窗口（只有控制台倒计时；真机模式下 Ctrl+C 结束）")
    args = parser.parse_args(argv)

    try:
        plan = parse_plan(args.plan)
    except ValueError as exc:
        print(f"分段计划有问题：{exc}", flush=True)
        return 2
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config["debug_taps"] = False

    if args.video is not None:
        report = evaluate_video(args.video, config, args.model, plan=plan,
                                max_frames=args.max_frames,
                                calib_frames=args.calib_frames)
    else:
        bundle = _run_camera(args, config, plan)
        report = evaluate_events(bundle["events"], plan, bundle["meta"],
                                 observed_until_s=bundle["observed_until_s"],
                                 calibration=bundle["calibration"],
                                 conformance="assumed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.json_only:
        print(render_table(report), flush=True)
    print(f"\n已写入 {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


