"""真机可用性体检：打开方式、跟手率、3D 深度可用性、各段耗时。

为什么需要它
------------
`tools/night/` 里其它脚本都是**离线**的（合成相机 / 录屏 / 手模型），回答不了
“这台机器上现在到底跑得动吗、手能不能跟上”。这个脚本接真实摄像头，把整条视觉
链路（采集 → MediaPipe 手部 → 平滑 → 五指 3D 下压深度）连跑 N 秒，只留下聚合数字。

隐私（硬约束，别改）
--------------------
- 不开窗口、不显示任何画面；
- **不把任何帧写到磁盘**：本文件里没有任何图片/视频落盘调用，也不写临时文件；
  这条由 `tests/test_live_check_stats.py` 静态守着（它直接读本文件文本，发现落盘
  调用就红）；
- 写进 `_output/live_check.json` 的只有计数、毫秒数、毫米数——没有一帧画面内容。

口径（报告里引用这些数字前先看这里）
------------------------------------
- `fps`：整条链路的**处理帧率** = 帧数 / 墙钟时长。采集线程只保留最新帧、旧帧会被
  覆盖，所以它明显低于 `camera.target_fps` 就说明瓶颈在“检测 → 平滑”这一段。
- `hand_rate`：真的检出至少一只手的帧 / 总帧数。掉点“保持”出来的帧**不算**检出。
- `world_rate`：检出手里带 MediaPipe 世界坐标（`Hand.world`）的占比。
- `depth_rate`：世界坐标能算出五指下压深度的手占比（掌长须落在 MIN_PALM_MM~MAX_PALM_MM
  内、深度不过界）。区间本身在 `src/core/vision/depth.py`，这里不重复写死数字。
- `palm_jump`：**同一只手**（按 `Hand.slot` 分，没有槽位时退回 `handedness`）相邻两帧的
  掌长变化率 `|palm_t − palm_{t−1}| / palm_{t−1}` 的分布，只在两帧**都有世界坐标**且间隔
  ≤ `vision.world_depth_gap_s` 时计。单位是**百分比**（p99=34.8 表示 34.8%）。
  它是 `PalmDepthEstimator` 那道“帧间掌长跳变门”（`vision.world_depth_max_jump`）
  的**输入分布**：门就该开在这条分布的 p99 之上，而不是凭感觉挑一个数。
  与门同一把钥匙（同样按槽位分），所以“换手”也会体现成一次大跳变——这正是要看到的。
- `ms_detect / ms_smooth`：每帧均值；`ms_depth`：**只统计有手的帧**的均值。

两种数据源
----------
1. 摄像头（默认）：参数全取 `config/dev.json` 的 `camera`；
2. `--video <mp4>`：用已有录屏帧跑同样的测量。摄像头打不开时脚本会打印 “no camera”，
   并**自己**退到 `_output/` 里最新的一段录屏继续测（不会死磕摄像头）。

用法::

    python -m tools.night.live_check --seconds 12
    python -m tools.night.live_check --seconds 12 --video _output/taps_xxx.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 直接 `python tools/night/live_check.py` 时 sys.path[0] 是 tools/night，import src 会失败。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.vision.capture import (  # noqa: E402
    CameraCapture, CameraOpenError, VideoFileCapture,
)
from src.core.vision.depth import (  # noqa: E402
    MAX_PALM_JUMP, MAX_PALM_MM, MIN_PALM_MM, STALE_AFTER_S, PalmDepthEstimator,
    palm_size_mm,
)
from src.core.vision.hands import HandTracker  # noqa: E402
from src.core.vision.smooth import VisionSmoother  # noqa: E402

MODEL = ROOT / "models" / "hand_landmarker.task"
DEFAULT_SECONDS = 12.0
MIN_SECONDS = 1.0
# 上界是**隐私预算**：单次真机测量不超过 20 秒（见文件头“隐私”）。
MAX_SECONDS = 20.0
READ_TIMEOUT_S = 0.05
# 视频文件读到尾会一直返回 None；连续空等这么多次就认为放完了。
VIDEO_IDLE_LIMIT = 10
NO_CAMERA_TEXT = "no camera"
# 掌长跳变的配对窗口：与 `vision.world_depth_gap_s` 同口径（断流之后没有“相邻两帧”可比）。
DEFAULT_JUMP_GAP_S = 0.35


# ---------------------------------------------------------------------------
# 纯计算：分位数 / 秒数钳制
# ---------------------------------------------------------------------------

def percentile(values, q: float) -> float | None:
    """线性插值分位数，与 `numpy.percentile(..., method="linear")` 同口径。

    空列表返回 None（报告里写 null，表格里写“—”）——绝不返回 0，
    否则“没有数据”会被读成“掌长 0mm”。
    """
    data = sorted(float(v) for v in values)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * (float(q) / 100.0)
    low = int(math.floor(position))
    high = min(low + 1, len(data) - 1)
    fraction = position - low
    return data[low] + (data[high] - data[low]) * fraction


def clamp_seconds(requested) -> float:
    """把 `--seconds` 夹到 [MIN_SECONDS, MAX_SECONDS]；坏值退回默认 12 秒。"""
    try:
        value = float(requested)
    except (TypeError, ValueError):
        return DEFAULT_SECONDS
    if not math.isfinite(value):
        return DEFAULT_SECONDS
    return max(MIN_SECONDS, min(MAX_SECONDS, value))


# ---------------------------------------------------------------------------
# 聚合统计
# ---------------------------------------------------------------------------

@dataclass
class LiveStats:
    """逐帧累积的聚合量。**只存计数 / 毫秒 / 毫米 / 百分比，不存任何帧。**"""

    frames: int = 0
    frames_with_hand: int = 0
    hands: int = 0
    hands_with_world: int = 0
    hands_with_depth: int = 0
    idle: int = 0          # 等不到新帧的次数
    bad_frames: int = 0    # 单帧处理抛异常的次数（已跳过，不中断整轮）
    palms_mm: list[float] = field(default_factory=list)
    # 掌长帧间变化率（**分数**，报告里 ×100 变成百分比）
    palm_jumps: list[float] = field(default_factory=list)
    # 每只手上一帧的 (ts, 掌长mm)，只用来算跳变
    _last_palm: dict[str, tuple[float, float]] = field(default_factory=dict, repr=False)
    jump_gap_s: float = DEFAULT_JUMP_GAP_S
    ms_detect: list[float] = field(default_factory=list)
    ms_smooth: list[float] = field(default_factory=list)
    ms_depth: list[float] = field(default_factory=list)

    def note_palms(self, palms_by_side, ts: float) -> None:
        """按“同一只手”（槽位优先，无槽位时手别）配对相邻两帧的掌长，记一次变化率。

        只收**两次都有世界坐标**、间隔 ≤ `jump_gap_s`、且两次掌长都为正的配对：
        断流/换手之后的前一帧没有“上一帧”可比，硬算会把换手当成崩坏。
        非有限值（3D 崩掉时的 inf/nan）直接跳过，且不更新基准。
        """
        for side, value in palms_by_side:
            palm = float(value)
            if not math.isfinite(palm) or palm <= 0.0:
                continue
            key = str(side)
            previous = self._last_palm.get(key)
            self._last_palm[key] = (float(ts), palm)
            if previous is None:
                continue
            previous_ts, previous_palm = previous
            if previous_palm <= 0.0 or float(ts) - previous_ts > self.jump_gap_s:
                continue
            self.palm_jumps.append(abs(palm - previous_palm) / previous_palm)

    def observe(
        self,
        *,
        hands: int,
        with_world: int,
        with_depth: int,
        palms_mm=(),
        palms_by_side=(),
        ts: float | None = None,
        ms_detect: float = 0.0,
        ms_smooth: float = 0.0,
        ms_depth: float | None = None,
    ) -> None:
        """记一帧。`ms_depth=None` 表示这一帧没有手，不计入深度耗时均值。"""
        self.frames += 1
        self.hands += int(hands)
        if hands > 0:
            self.frames_with_hand += 1
        self.hands_with_world += int(with_world)
        self.hands_with_depth += int(with_depth)
        for value in palms_mm:
            value = float(value)
            if math.isfinite(value):  # 3D 估计崩掉时会出现 inf/nan，不能污染分位数
                self.palms_mm.append(value)
        if palms_by_side and ts is not None:
            self.note_palms(palms_by_side, float(ts))
        self.ms_detect.append(float(ms_detect))
        self.ms_smooth.append(float(ms_smooth))
        if ms_depth is not None:
            self.ms_depth.append(float(ms_depth))

    # ---------------- 汇总 ----------------

    @staticmethod
    def _rate(part: int, whole: int) -> float:
        """占比；分母为 0 时返回 0.0（手不在画面里也必须能跑完）。"""
        return round(float(part) / float(whole), 4) if whole else 0.0

    @staticmethod
    def _mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 3) if values else None

    def summary(self, info: dict, *, elapsed: float, frame_size,
                open_ms: float, requested: float) -> dict:
        """拼成 `_output/live_check.json` 的内容。不碰摄像头、不碰文件，可单测。

        `palm_jump` 的四个分位数单位是百分比（p99=34.8 即 34.8%），`n` 是计入的相邻帧对数。
        """
        elapsed = float(max(elapsed, 0.0))
        palms = self.palms_mm
        jumps = self.palm_jumps
        return {
            "source": str(info.get("source", "camera")),
            "camera_index": info.get("camera_index"),
            "video": info.get("video"),
            "no_camera": bool(info.get("no_camera", False)),
            "backend": str(info.get("backend") or ""),
            "frame_size": [int(frame_size[0]), int(frame_size[1])] if frame_size else None,
            "requested_size": info.get("requested_size"),
            "open_ms": round(float(open_ms), 1),
            "seconds": round(elapsed, 2),
            "seconds_requested": round(float(requested), 2),
            "frames": self.frames,
            "fps": round(self.frames / elapsed, 2) if elapsed > 0 else 0.0,
            "hand_rate": self._rate(self.frames_with_hand, self.frames),
            "hands_per_frame": (round(self.hands / self.frames, 3) if self.frames else 0.0),
            "world_rate": self._rate(self.hands_with_world, self.hands),
            "depth_rate": self._rate(self.hands_with_depth, self.hands),
            "palm_mm": {
                "p5": _round(percentile(palms, 5), 1),
                "p50": _round(percentile(palms, 50), 1),
                "p95": _round(percentile(palms, 95), 1),
                "n": len(palms),
            },
            "palm_jump": {
                "p50": _pct(jumps, 50),
                "p90": _pct(jumps, 90),
                "p95": _pct(jumps, 95),
                "p99": _pct(jumps, 99),
                "max": _round(max(jumps) * 100.0, 1) if jumps else None,
                "n": len(jumps),
            },
            "max_palm_jump": _round(info.get("max_palm_jump"), 3),
            "ms_detect": self._mean(self.ms_detect),
            "ms_smooth": self._mean(self.ms_smooth),
            "ms_depth": self._mean(self.ms_depth),
            "counts": {
                "frames_with_hand": self.frames_with_hand,
                "hands": self.hands,
                "hands_with_world": self.hands_with_world,
                "hands_with_depth": self.hands_with_depth,
                "idle": self.idle,
                "bad_frames": self.bad_frames,
                "dropped": int(info.get("dropped") or 0),
                "errors": int(info.get("errors") or 0),
            },
        }


def _round(value, digits: int = 1):
    return None if value is None else round(float(value), digits)


def _pct(values, q: float):
    """分位数从分数换成百分比；没有数据时保持 None（不能变成 0%）。"""
    value = percentile(values, q)
    return None if value is None else round(float(value) * 100.0, 1)


# ---------------------------------------------------------------------------
# 终端摘要表
# ---------------------------------------------------------------------------

def _display_width(text: str) -> int:
    """显示宽度：中日韩全角字符占 2 列，否则表格在终端里会歪。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _ljust(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _num(value, digits: int = 1, unit: str = "") -> str:
    """没有数据时输出破折号，而不是 0 或 nan。"""
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}{unit}"


def _share(rate, part, whole, noun: str) -> str:
    whole = int(whole or 0)
    if not whole:
        return f"—（0 {noun}）"
    return f"{float(rate or 0.0) * 100:.1f} %（{int(part or 0)}/{whole} {noun}）"


def render_table(report: dict, json_path: Path | None = None) -> str:
    """把 `LiveStats.summary()` 的结果排成中文摘要表（终端直接贴）。"""
    counts = report.get("counts") or {}
    if report.get("source") == "video":
        source = f"录屏 {report.get('video') or '—'}"
        if report.get("no_camera"):
            source += f"（{NO_CAMERA_TEXT}：摄像头没打开）"
    else:
        source = f"摄像头 {report.get('camera_index')}"

    frame_size = report.get("frame_size")
    size_text = (f"{int(frame_size[0])}×{int(frame_size[1])}" if frame_size else "—")
    requested = report.get("requested_size")
    if requested and len(requested) == 2:
        size_text += f"（请求 {int(requested[0])}×{int(requested[1])}）"

    palms = report.get("palm_mm") or {}
    palm_text = (f"{_num(palms.get('p5'))} / {_num(palms.get('p50'))} / "
                 f"{_num(palms.get('p95'))} mm（n={int(palms.get('n') or 0)}）")
    jumps = report.get("palm_jump") or {}
    jump_n = int(jumps.get("n") or 0)
    if jump_n:
        jump_text = (f"{_num(jumps.get('p95'))} / {_num(jumps.get('p99'))} %"
                     f"（门 {_num((report.get('max_palm_jump') or 0.0) * 100.0)}%"
                     f" · max {_num(jumps.get('max'))}% · n={jump_n}）")
    else:
        jump_text = "—（没有可配对的相邻帧）"
    fps_text = (f"{_num(report.get('seconds'), 2)} s · {int(report.get('frames') or 0)} 帧 · "
                f"处理帧率 {_num(report.get('fps'), 2)} fps")
    detect_text = (f"检测 {_num(report.get('ms_detect'), 2)} ms · "
                   f"平滑 {_num(report.get('ms_smooth'), 2)} ms · "
                   f"深度 {_num(report.get('ms_depth'), 2)} ms")

    rows = [
        ("数据来源", source),
        ("后端 / 画面", f"{report.get('backend') or '—'} · 实际 {size_text}"),
        ("打开耗时", _num(report.get("open_ms"), 0, " ms")),
        ("运行时长", fps_text),
        ("采集质量", f"丢帧 {int(counts.get('dropped') or 0)} · "
                     f"读帧错误 {int(counts.get('errors') or 0)} · "
                     f"空等 {int(counts.get('idle') or 0)} 次 · "
                     f"异常帧 {int(counts.get('bad_frames') or 0)}"),
        ("手部检出率", _share(report.get("hand_rate"), counts.get("frames_with_hand"),
                            report.get("frames"), "帧")
                       + f" · 平均每帧 {_num(report.get('hands_per_frame'), 2)} 只"),
        ("世界坐标可用率", _share(report.get("world_rate"), counts.get("hands_with_world"),
                              counts.get("hands"), "只")),
        ("深度可用率", _share(report.get("depth_rate"), counts.get("hands_with_depth"),
                            counts.get("hands"), "只")
                       + f"（掌长 {MIN_PALM_MM:.0f}~{MAX_PALM_MM:.0f}mm 内才算）"),
        ("掌长 p5/p50/p95", palm_text),
        ("掌长跳变 p95/p99", jump_text),
        ("单帧耗时均值", detect_text),
    ]

    label_width = 18
    lines = ["真机可用性体检（live_check）", "─" * 66]
    lines.extend(f"{_ljust(name, label_width)}{value}" for name, value in rows)
    lines.append("─" * 66)
    lines.append("读法")
    lines.append("  · fps 明显低于 camera.target_fps ⇒ 瓶颈在「检测 → 平滑」这一段，不是相机；")
    lines.append("  · hand_rate 低大多是光线暗 / 距离远 / 手没进画面，先调站位与补光；")
    lines.append("  · 掌长合理区间成人约 60~110mm，明显越界说明该帧 3D 估计不可信。")
    lines.append("  · 掌长跳变的门要开在 p99 之上（当前 45%）：门低于 p99 ⇒ 在误杀正常手势，"
                 "depth_rate 会白白掉下来；")
    lines.append("    门远高于 max ⇒ 形同虚设，3D 崩坏的帧会被当成真实下压放进来。")
    lines.append(f"本次未落盘任何帧，只写了这一份 JSON"
                 + (f"：{json_path}" if json_path is not None else ""))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 数据源：摄像头 / 录屏
# ---------------------------------------------------------------------------

def _open_camera(camera_cfg: dict, index: int | None = None):
    """按 `config/dev.json` 的 `camera` 打开摄像头 → (source, open_ms, info)。"""
    camera_index = int(camera_cfg.get("index", 0) if index is None else index)
    started = time.perf_counter()
    camera = CameraCapture(
        index=camera_index,
        width=int(camera_cfg.get("width", 640)),
        height=int(camera_cfg.get("height", 480)),
        fps=int(camera_cfg.get("target_fps", 30)),
        # 与 src/app/camera_play.py 一致：镜像只在推理前翻，关键点坐标不翻。
        mirror=False,
        now=time.monotonic,
        fallback_width=camera_cfg.get("fallback_width"),
        fallback_height=camera_cfg.get("fallback_height"),
    ).start()
    open_ms = (time.perf_counter() - started) * 1000.0
    info = {
        "source": "camera",
        "camera_index": camera_index,
        "video": None,
        "no_camera": False,
        "backend": camera.backend or "",
        "requested_size": [int(camera_cfg.get("width", 640)),
                           int(camera_cfg.get("height", 480))],
    }
    return camera, open_ms, info


def _open_video(path: Path):
    """改用已有录屏帧 → (source, open_ms, info)。"""
    started = time.perf_counter()
    source = VideoFileCapture(str(path), mirror=False).start()
    open_ms = (time.perf_counter() - started) * 1000.0
    info = {
        "source": "video",
        "camera_index": None,
        "video": path.name,
        "no_camera": False,
        "backend": "视频文件",
        "requested_size": None,
    }
    return source, open_ms, info


def _latest_video(folder: Path | None = None) -> Path | None:
    """`_output/` 里最新的一段录屏（摄像头打不开时的替代数据源）。"""
    folder = ROOT / "_output" if folder is None else Path(folder)
    if not folder.is_dir():
        return None
    clips = []
    for path in folder.glob("*.mp4"):
        try:
            clips.append((path.stat().st_mtime, path))
        except OSError:  # 文件被占用/权限异常时跳过，不影响其它候选
            continue
    return max(clips)[1] if clips else None


# ---------------------------------------------------------------------------
# 测量
# ---------------------------------------------------------------------------

def _observe_frame(stats: LiveStats, tracker: HandTracker, smoother: VisionSmoother,
                   estimator: PalmDepthEstimator, frame, ts: float) -> None:
    """一帧：检测 → 平滑 → （有手才）五指深度。耗时分开记，便于定位瓶颈。"""
    started = time.perf_counter()
    hands = tracker.detect(frame, ts)
    ms_detect = (time.perf_counter() - started) * 1000.0

    started = time.perf_counter()
    smoother.process(hands, ts)
    ms_smooth = (time.perf_counter() - started) * 1000.0

    with_world = with_depth = 0
    palms: list[float] = []
    palms_by_side: list[tuple[str, float]] = []
    ms_depth = None
    if hands:
        started = time.perf_counter()
        for hand in hands:
            world = hand.world
            if world is None:
                continue
            with_world += 1
            # 与 `PalmDepthEstimator` 用**同一把钥匙**：槽位优先，没有槽位才退回手别。
            # 否则这里测出来的掌长跳变分布与门实际上看到的不是同一个口径。
            slot = getattr(hand, "slot", None)
            hand_id = str(slot) if slot else str(hand.handedness)
            # MediaPipe 世界坐标单位是米，`palm_size_mm` 要毫米。
            palm = palm_size_mm(world * 1000.0)
            palms.append(palm)
            palms_by_side.append((hand_id, palm))
            if estimator.depths(world, hand.handedness, ts, slot=slot):
                with_depth += 1
        ms_depth = (time.perf_counter() - started) * 1000.0

    stats.observe(hands=len(hands), with_world=with_world, with_depth=with_depth,
                  palms_mm=palms, palms_by_side=palms_by_side, ts=ts,
                  ms_detect=ms_detect, ms_smooth=ms_smooth, ms_depth=ms_depth)


def measure(source, tracker: HandTracker, smoother: VisionSmoother,
            estimator: PalmDepthEstimator, seconds: float, stats: LiveStats,
            known_size=None, idle_limit: int = 0):
    """连跑 `seconds` 秒，结果记进 `stats`。返回 (实际墙钟时长, 画面尺寸)。

    断帧、单帧异常都只计数不中断——手不在画面里时也必须能跑完。
    """
    started = time.perf_counter()
    frame_size = known_size
    streak = 0
    warned = 0
    while True:
        elapsed = time.perf_counter() - started
        if elapsed >= seconds:
            break
        item = source.read(timeout=READ_TIMEOUT_S)
        if item is None:
            stats.idle += 1
            streak += 1
            if idle_limit and streak >= idle_limit:  # 录屏放完了
                break
            continue
        streak = 0
        frame, ts = item
        if frame_size is None and getattr(frame, "shape", None) is not None:
            frame_size = (int(frame.shape[1]), int(frame.shape[0]))
        try:
            _observe_frame(stats, tracker, smoother, estimator, frame, float(ts))
        except Exception as exc:  # noqa: BLE001 - 单帧失败不该毁掉整轮测量
            stats.bad_frames += 1
            if warned < 3:
                print(f"[warn] 单帧处理失败，已跳过：{type(exc).__name__}: {exc}",
                      flush=True)
                warned += 1
    return time.perf_counter() - started, frame_size


def _smoother_from_config(vision_cfg: dict) -> VisionSmoother:
    """平滑参数取 config（与 src/app/camera_play.py 同一套键），耗时才有代表性。"""
    return VisionSmoother(
        min_cutoff=float(vision_cfg.get("x_min_cutoff", 2.5)),
        beta=float(vision_cfg.get("x_beta", 8.0)),
        d_cutoff=float(vision_cfg.get("d_cutoff", 1.0)),
        y_min_cutoff=float(vision_cfg.get("y_min_cutoff", 10.0)),
        y_beta=float(vision_cfg.get("y_beta", 20.0)),
        median_window=int(vision_cfg.get("median_window", 1)),
        max_step=float(vision_cfg.get("max_step", 0.18)),
        reset_after_s=float(vision_cfg.get("reset_after_s", 0.5)),
        hold_s=float(vision_cfg.get("hold_s", 0.5)),
        thumb_min_cutoff=float(vision_cfg.get("thumb_x_min_cutoff", 6.0)),
        thumb_beta=float(vision_cfg.get("thumb_x_beta", 16.0)),
        thumb_y_min_cutoff=float(vision_cfg.get("thumb_y_min_cutoff", 16.0)),
        thumb_y_beta=float(vision_cfg.get("thumb_y_beta", 30.0)),
        thumb_median_window=int(vision_cfg.get("thumb_median_window", 1)),
    )


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="真机可用性体检：不开窗口、不存帧，只输出聚合统计。")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS,
                        help=f"测量时长（秒，默认 {DEFAULT_SECONDS:g}，"
                             f"上限 {MAX_SECONDS:g}）")
    parser.add_argument("--video", type=Path, default=None,
                        help="用录屏文件代替摄像头（摄像头打不开时脚本会自动这么退）")
    parser.add_argument("--camera", type=int, default=None,
                        help="摄像头序号，覆盖 config 里的 camera.index")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "dev.json")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "_output")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    seconds = clamp_seconds(args.seconds)
    if abs(seconds - float(args.seconds)) > 1e-9:
        print(f"[note] --seconds {args.seconds:g} 已夹到 {seconds:g}s"
              f"（隐私上限 {MAX_SECONDS:g}s / 下限 {MIN_SECONDS:g}s）", flush=True)

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    camera_cfg = dict(config.get("camera") or {})
    vision_cfg = dict(config.get("vision") or {})

    model = Path(args.model)
    if not model.is_absolute():
        model = ROOT / model
    if not model.exists():
        print(f"找不到手部模型：{model}\n先跑一次 python scripts/fetch_models.py", flush=True)
        return 2

    idle_limit = 0
    try:
        if args.video is not None:
            source, open_ms, info = _open_video(Path(args.video))
            idle_limit = VIDEO_IDLE_LIMIT
        else:
            source, open_ms, info = _open_camera(camera_cfg, args.camera)
    except CameraOpenError as exc:
        # 不死磕：打印 no camera + 原因，改用 _output/ 里最新的一段录屏
        print(NO_CAMERA_TEXT, flush=True)
        print(str(exc), flush=True)
        fallback = _latest_video()
        if fallback is None:
            print("没有可用的录屏（_output/*.mp4），本次无法完成测量。", flush=True)
            return 2
        print(f"改用录屏帧继续测量：{fallback.name}", flush=True)
        try:
            source, open_ms, info = _open_video(fallback)
        except RuntimeError as fallback_exc:  # 录屏本身也坏了，只能如实报错退出
            print(f"录屏也打不开：{fallback_exc}", flush=True)
            return 2
        info["no_camera"] = True
        idle_limit = VIDEO_IDLE_LIMIT
    except RuntimeError as exc:   # 视频文件打不开
        print(f"打不开数据源：{exc}", flush=True)
        return 2

    # 跳变的配对窗口与门限都跟估计器走同一套配置，报告里的分位数才能直接对着门读。
    jump_gap_s = float(vision_cfg.get("world_depth_gap_s", DEFAULT_JUMP_GAP_S))
    max_palm_jump = float(vision_cfg.get("world_depth_max_jump", MAX_PALM_JUMP))
    info["max_palm_jump"] = max_palm_jump
    stats = LiveStats(jump_gap_s=jump_gap_s)
    frame_size = None   # measure() 会用摄像头已知尺寸、或第一帧的实际尺寸填上
    try:
        with HandTracker(
            model_path=str(model),
            mirror=False,
            swap_handedness=bool(camera_cfg.get("swap_handedness", False)),
            num_hands=int(camera_cfg.get("num_hands", 2)),
            min_hand_detection_confidence=float(
                camera_cfg.get("min_hand_detection_confidence", 0.4)),
            min_hand_presence_confidence=float(
                camera_cfg.get("min_hand_presence_confidence", 0.4)),
            min_tracking_confidence=float(
                camera_cfg.get("min_tracking_confidence", 0.55)),
        ) as tracker:
            smoother = _smoother_from_config(vision_cfg)
            estimator = PalmDepthEstimator(
                smoothing=float(vision_cfg.get("world_depth_smoothing", 0.55)),
                gap_reset_s=jump_gap_s,
                stats_window=int(vision_cfg.get("world_depth_stats_window", 240)),
                max_palm_jump=max_palm_jump,
                stale_after_s=float(vision_cfg.get("world_depth_stale_s", STALE_AFTER_S)),
            )
            print(f"开始测量 {seconds:g} 秒（不开窗口、不存帧，手请留在画面内）…", flush=True)
            elapsed, frame_size = measure(
                source, tracker, smoother, estimator, seconds, stats,
                known_size=getattr(source, "frame_size", None), idle_limit=idle_limit)
    finally:
        try:
            source.close()
        except Exception:  # noqa: BLE001 - 关不干净不该影响已经测到的数字
            pass

    info["dropped"] = getattr(source, "dropped", 0)
    info["errors"] = getattr(source, "errors", 0)
    report = stats.summary(info, elapsed=elapsed, frame_size=frame_size,
                           open_ms=open_ms, requested=args.seconds)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "live_check.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render_table(report, out_path), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
