"""录屏端到端评测：把一段录屏当"真实世界样本"，跑完整会话管线，产出一张可对账的 JSON。

这是什么
--------
输入一段已有录屏（默认 `_output/taps_*.mp4` 里最大的那份），输出
`_output/offline_eval.json`：帧层指标 → 槽位稳定性 → 敲击事件 → 帧耗时预算，四组数字。
全程离线：不接摄像头、不开窗口、不开声卡、不写任何帧到磁盘。

为什么需要它（与 `live_check.py` 的分工）
------------------------------------------
`live_check.py` 量的是**帧级**指标：手部检出率、世界坐标可用率、掌长分布、单帧耗时。
它把每一帧喂给"检测 → 平滑 → 五指深度"就停下，**不看事件**：这段录屏里到底震出了
多少敲击事件、事件间隔长什么样，它答不出来。

而单元测试是分模块的（检测器一套、平滑一套、会话一套），`fake_camera.py` 的合成画面
只有两三个固定姿态。也就是说：**没有任何一处端到端地跑过 `PianoSession`**——
"标定 → 单应性 → 键位滞回 → 3D 深度 → 敲击状态机 → 判定 → 发声调用"这一整条链
在真实画面上是否还连得通，只能靠这段录屏来回答。

所以这个脚本做三件 live_check 不做的事：

1. **跑完整会话管线**（`PianoSession`），而不只到检测器；
2. **量槽位稳定性**：`slot_churn_per_s`（同一只手被重建的次数/秒）与
   `handedness_flips_per_s`（同一槽位上手别翻转的次数/秒）。后者是
   "MediaPipe 手别不稳"那个问题的直接度量，放进来当**回归监控**——
   它一旦从 0 爬起来，说明槽位化解耦又退化了；
3. **量帧预算**：每帧端到端耗时 p50/p95/p99 与"超过 30fps 预算的帧占比"，
   分阶段计时（检测 / 平滑 / 深度 / 会话），作为下一轮性能优化的基线。

时间基：为什么是"按帧推进的假时钟"
-----------------------------------
真实的 App 里 `PianoSession` 的时间来自音频回调的采样计数。离线评测里没有任何东西
是"按真实时间发生"的：解码有多快就跑多快，用墙钟会让 30fps 的视频被当成 200fps，
检测器的速度/阈值全部失真。

但 `PianoSession` 并没有硬依赖声卡——它只要求 `synth.clock` 有 `started` 和 `now()`。
而 `AudioClock` 本身就是"被 tick(frames) 推着走"的采样计数器（`clock.py` 里的
`_run_null` 已经这么用过，不需要声卡）。所以这里**不造假时钟类**，而是用
`FrameClock` 把视频 pts 换算成采样数喂给真的 `AudioClock`：

    帧 t=1.400s → tick 到 1,400,000 → clock.now() == 1.400

微秒刻度（不是毫秒）是因为 30fps 一帧 33.333ms，毫秒会让帧间隔在 33/34ms 之间跳，
凭空给检测器的速度估计引入抖动。会话自己的时间基就是 `frame.ts - epoch`。

真正需要替身的是**合成器**：`src/core/audio/synth.py` 会去开一条输出流（声卡）。
`FrameSink` 只记下 `(t, key_id, velocity)`，不发声——离线评测的硬约束是不出声（用户就在
机器旁边），而且声卡打不开的环境会把整条视觉/判定链路一起拖死，那时测的就不是这条链了。

确定性与口径
------------
- 固定参数、不随机、不跳帧；同一段视频跑两次，**计数类**字段逐位相同
  （`deterministic: true` 指的就是这些字段）。
- **耗时类**字段（`timing` 整段）必然逐次不同：它测的是这台机器当时的负载，
  不是被测代码的性质。两次跑的数字对比写在 `docs/NIGHT_SHIFT_20261208.md` §9。
- 帧层指标直接复用 `live_check.LiveStats` 与 `live_check.percentile`：
  同一份累加器、同一份分位数实现，两边的 `hand_rate` / `world_rate` / 掌长才可比。

用法::

    python -m tools.night.offline_eval                 # 自动选 _output 里最大的录屏
    python -m tools.night.offline_eval --video _output/taps_xxx.mp4
    python -m tools.night.offline_eval --max-frames 537 # 只跑前 537 帧（与 live_check 对账用）
    python -m tools.night.offline_eval --no-shadow-veto --out _output/veto_off
                                                       # P2 否决层的 A/B：关掉这一侧拿基线
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 直接 `python tools/night/offline_eval.py` 时 sys.path[0] 是 tools/night，import src 会失败。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.audio.clock import AudioClock  # noqa: E402
from src.core.audio.midi import NoteTrack  # noqa: E402
from src.core.detector_types import FINGERS  # noqa: E402
from src.core.session import PianoSession  # noqa: E402
from src.app.keyboard import KeyboardLayout  # noqa: E402
from src.core.vision.aruco import (  # noqa: E402
    calibration_from_marker_corners, detect_markers, merge_marker_corners,
)
from src.core.vision.capture import VideoFileCapture  # noqa: E402
from src.core.vision.depth import (  # noqa: E402
    MAX_PALM_JUMP, MAX_PALM_MM, MIN_PALM_MM, STALE_AFTER_S, PalmDepthEstimator, palm_size_mm,
)
from src.core.vision.half_keyboard import trusted_band_mm  # noqa: E402
from src.core.vision.hands import HandTracker  # noqa: E402
from src.core.vision.partial import calibrate_partial  # noqa: E402
from src.core.vision.schema import hand_key  # noqa: E402
from src.core.vision.shadow_veto import ShadowVetoGate  # noqa: E402
from scripts.vision_demo import load_layout  # noqa: E402
# 分位数、累加器、平滑器构造、终端表格的宽度计算都直接用 live_check 的：
# 两个脚本的数字要能并排对账，口径就只能有一份实现。
from tools.night.live_check import (  # noqa: E402
    LiveStats, _ljust, _num, _smoother_from_config, percentile,
)

MODEL = ROOT / "models" / "hand_landmarker.task"
DEFAULT_CALIB_FRAMES = 240
# 标定时每 CALIB_STRIDE 帧看一次角标：标定只需要"某几帧看清了"，不必逐帧算。
CALIB_STRIDE = 5
# 角标识别前的放大倍数，按顺序逐级试（见 `calibrate_from_video` 的说明）：
# 小分辨率录屏在 1 倍下 27mm 的角标只有十几像素，6×6 模块分不开，角点误差可达十几像素。
MARKER_SCALES = (1.0, 2.0, 4.0)
# 30fps 一帧的时间预算：1000/30 = 33.33ms。超过它就意味着这一帧吃不完，
# 排队会一直往后积（"越跑越迟"），所以它是"实时"这条线的定义。
BUDGET_MS = 1000.0 / 30.0
# 假时钟的刻度：1µs。见文件头“时间基”。
CLOCK_RATE = 1_000_000
DETAIL_DIGITS = 2


# ---------------------------------------------------------------------------
# 纯计算：分位数 / 预算占比 / 事件间隔
# ---------------------------------------------------------------------------

def ms_stats(values, digits: int = DETAIL_DIGITS) -> dict:
    """一组毫秒数的 p50/p95/p99/mean/max/n。空输入时全部为 None。

    空集返回 None 而不是 0：**"没有测到"和"测到 0 毫秒"是两件事**，
    报告里把前者写成 0 会让"耗时为零"这种假数字混进基线。
    """
    data = sorted(float(v) for v in values)
    if not data:
        return {"p50": None, "p95": None, "p99": None, "mean": None, "max": None, "n": 0}
    return {
        "p50": round(float(percentile(data, 50)), digits),
        "p95": round(float(percentile(data, 95)), digits),
        "p99": round(float(percentile(data, 99)), digits),
        "mean": round(sum(data) / len(data), digits),
        "max": round(data[-1], digits),
        "n": len(data),
    }


def over_budget(values, budget_ms: float = BUDGET_MS) -> tuple[int, float]:
    """超过帧预算的帧数、占比。

    判定用**严格大于**：一帧正好用满 33.3ms 仍然追得上 30fps（预算是 33.33ms），
    把它算成"超预算"会让卡顿率在刚好达标时分出现假数字。空输入返回 (0, 0.0)——
    "一帧都没跑"不是"全部超预算"。
    """
    data = [float(v) for v in values]
    if not data:
        return 0, 0.0
    count = sum(1 for value in data if value > float(budget_ms))
    return count, count / len(data)


def gaps_ms(times_s) -> list[float]:
    """相邻事件间隔（毫秒）。只保留正间隔：同一时刻的多条记录不是"间隔 0"，
    而是同一次动作被拆成了几个事件，混进中位数会把分布拉向 0。"""
    times = sorted(float(t) for t in times_s)
    return [(b - a) * 1000.0 for a, b in zip(times, times[1:]) if b > a]


# ---------------------------------------------------------------------------
# 槽位稳定性
# ---------------------------------------------------------------------------

@dataclass
class SlotStability:
    """同一只手（`hand_key()`）在帧序列里的连续性——第 7 轮那个 bug 的回归监控。

    口径（报告里引用这些数字前先看这里）
    ------------------------------------
    - **键**：`hand_key(hand)`，有槽位用槽位（`h0`/`h1`…），没有槽位退回手别。
      不用裸 `handedness`：MediaPipe 会把同一只手在两帧之间标成 Left/Right 交替，
      那正是第 7 轮要解决的问题，用裸手别当键会把"手别抖"和"手丢了"混在一起。
    - **一段（run）**：同一个键**连续出现**的帧。`churn` = 重建次数 =
      Σ(每键的 run 数) − 出现的键数。手离开画面 1 帧再回来就算一次重建——
      这就是"跟踪状态被推倒重来"的次数，也是用户能感觉到的"手一抖就重新认手"。
    - **手别翻转**：只统计**相邻两帧都出现**的同一个键，它的 `handedness` 变了。
      跨过中断的手别变化归 churn，不重复计——否则一次掉手会被记成两笔。
    - 速率的分母是"处理过的视频秒数"（帧数 / fps），不是墙钟：本脚本的解码速度
      与视频本身无关，用墙钟算出来的"每秒"没有物理意义。

    只存计数，不存帧；`observe()` 收的是 `{键: 手别}`，因此可以脱离 cv2/MediaPipe 单测。
    """

    frames: int = 0
    presence: dict[str, int] = field(default_factory=dict)   # 键 → 出现帧数
    runs: dict[str, int] = field(default_factory=dict)       # 键 → 连续段数
    flips: dict[str, int] = field(default_factory=dict)      # 键 → 手别翻转次数
    sides: dict[str, dict[str, int]] = field(default_factory=dict)  # 键 → {手别: 帧数}
    _active: set = field(default_factory=set, repr=False)
    _last_side: dict = field(default_factory=dict, repr=False)

    def observe(self, keys: dict) -> None:
        """记一帧。`keys` 是 {键: 手别}；同一帧里同一个键只算一次。"""
        self.frames += 1
        present = {}
        for key, side in dict(keys or {}).items():
            name = str(key)
            present[name] = str(side)
        for name, side in present.items():
            self.presence[name] = self.presence.get(name, 0) + 1
            self.sides.setdefault(name, {})
            self.sides[name][side] = self.sides[name].get(side, 0) + 1
            if name in self._active:
                if self._last_side.get(name) != side:
                    self.flips[name] = self.flips.get(name, 0) + 1
            else:
                # 键不在上一帧 ⇒ 这是一段新的跟踪：`_last_side` 从这一帧重新起算，
                # 所以跨中断的手别变化不会被算成翻转（见口径说明）。
                self._active.add(name)
                self.runs[name] = self.runs.get(name, 0) + 1
            self._last_side[name] = side
        for name in list(self._active):
            if name not in present:
                self._active.discard(name)

    @property
    def churn(self) -> int:
        """槽位被重建的次数（每键第一段不算重建）。"""
        return sum(self.runs.values()) - len(self.runs)

    @property
    def flip_total(self) -> int:
        return sum(self.flips.values())

    def summary(self, duration_s: float) -> dict:
        """拼成 JSON 里 `slot_stability` 那一段。纯函数：只读自己。"""
        seconds = float(max(duration_s, 0.0))
        churn = self.churn
        flips = self.flip_total
        return {
            "definition": "key=hand_key(hand)；同一键连续帧=一段；键消失后再出现记 1 次重建；"
                          "手别翻转只在相邻两帧都出现时计",
            "frames": self.frames,
            "keys": sorted(self.presence),
            "per_key": {
                name: {
                    "frames": int(self.presence.get(name, 0)),
                    "runs": int(self.runs.get(name, 0)),
                    "churn": int(self.runs.get(name, 0)) - 1,
                    "handedness_flips": int(self.flips.get(name, 0)),
                    "sides": dict(sorted((self.sides.get(name) or {}).items())),
                }
                for name in sorted(self.presence)
            },
            "churn": churn,
            "churn_per_s": round(churn / seconds, 3) if seconds > 0 else 0.0,
            "handedness_flips": flips,
            "handedness_flips_per_s": round(flips / seconds, 3) if seconds > 0 else 0.0,
        }


# ---------------------------------------------------------------------------
# 事件层
# ---------------------------------------------------------------------------

@dataclass
class EventLog:
    """会话产出的事件，以及"动过但没成为事件"的那部分。

    为什么要记丢弃/合并计数：只看最终事件数，分不清"手根本没动"和"动了、但被状态机
    合并或放弃了"。第 7 轮那个槽位 bug 的表现恰恰是后者（两只手共用一套跟踪器，互相
    抑制，事件凭空变少），所以两者必须分开可见。

    事件的来源分两处，各有理由：
    - **时间轴**（时刻 / 键号 / 力度）取 `PianoSession.process()` 的返回值——那是
      "真的会走到发声调用"的那一份，不掺检测器内部视图；
    - **手别与槽位**只有检测器知道（会话返回的事件里没有这两个字段），由 `instrument()`
      在事件产生的瞬间同步记一笔。两份计数若不一致，`summary()` 里能看出来。
    """

    events: list = field(default_factory=list)
    produced: int = 0          # 检测器产生的（未合并/未拒收的）事件数
    palm_press_merged: int = 0  # 被 `_suppress_palm_press` 合并掉的事件数
    frames_with_merge: int = 0  # 发生过合并的帧数
    aborted: int = 0            # `_abort()` 放弃的按压（按住超时 / 滑音 / 连续丢失）
    rejected: int = 0           # `_finish_press()` 结算时被拒收的按压（证据不足）
    by_hand: dict = field(default_factory=dict)
    by_slot: dict = field(default_factory=dict)
    # P2 阴影否决层丢掉的事件。**与 `events` 分开记**：`events.total` 必须一直是
    # "真的会走到发声调用"的那一份（开关关掉时它就是改动前的 19），被否决的那部分
    # 单独列在这里，才看得出"19 里有多少条被阴影判成悬空"。
    vetoed: int = 0
    vetoed_events: list = field(default_factory=list)

    def add(self, event) -> None:
        """记一条会话事件（`src/core/types.py::TapEvent`）。"""
        finger = int(getattr(event, "finger", -1))
        self.events.append({
            "t": round(float(event.ts), 4),
            "key_id": int(event.key_id),
            "finger": FINGERS[finger] if 0 <= finger < len(FINGERS) else str(finger),
            "velocity": round(float(getattr(event, "velocity", 0.0)), 3),
            "confidence": round(float(getattr(event, "confidence", 0.0)), 3),
        })

    def note_veto(self, event, depth_mm=None) -> None:
        """记一条被阴影否决层丢掉的事件（含它当时的 3D 下压深度）。"""
        self.vetoed += 1
        finger = int(getattr(event, "finger", -1))
        row = {
            "t": round(float(event.ts), 4),
            "key_id": int(event.key_id),
            "finger": FINGERS[finger] if 0 <= finger < len(FINGERS) else str(finger),
        }
        if depth_mm is not None:
            row["peak_depth_mm"] = round(float(depth_mm), 2)
        self.vetoed_events.append(row)

    def note_event(self, hand, slot) -> None:
        """检测器产生一条事件时的旁证（手别 / 槽位）。"""
        self.produced += 1
        side = str(hand)
        self.by_hand[side] = self.by_hand.get(side, 0) + 1
        key = "（无）" if slot in (None, "") else str(slot)
        self.by_slot[key] = self.by_slot.get(key, 0) + 1

    def note_merge(self, produced: int, kept: int) -> None:
        merged = int(produced) - int(kept)
        if merged > 0:
            self.palm_press_merged += merged
            self.frames_with_merge += 1

    def summary(self, duration_s: float) -> dict:
        """拼成 JSON 里 `events` 那一段。纯函数：只读自己。"""
        seconds = float(max(duration_s, 0.0))
        times = [row["t"] for row in self.events]
        gaps = gaps_ms(times)
        by_finger: dict[str, int] = {}
        for row in self.events:
            by_finger[row["finger"]] = by_finger.get(row["finger"], 0) + 1
        total = len(self.events)
        return {
            "total": total,
            "per_10s": round(total / seconds * 10.0, 3) if seconds > 0 else 0.0,
            "first_s": round(min(times), 3) if times else None,
            "last_s": round(max(times), 3) if times else None,
            "interval_ms": {
                "p50": round(float(percentile(gaps, 50)), 1) if gaps else None,
                "p90": round(float(percentile(gaps, 90)), 1) if gaps else None,
                "max": round(max(gaps), 1) if gaps else None,
                "n": len(gaps),
            },
            "by_finger": dict(sorted(by_finger.items())),
            "by_hand": dict(sorted(self.by_hand.items())),
            "by_slot": dict(sorted(self.by_slot.items())),
            # 逐条事件（时刻 / 键号 / 手指 / 力度）：A/B 对比时"哪几条不见了"要能对上，
            # 光有总数分不清"少的是同一条"和"整体错位"。
            "events": list(self.events),
            "drop": {
                "events_from_detector": self.produced,
                "palm_press_merged": self.palm_press_merged,
                "frames_with_merge": self.frames_with_merge,
                "aborted": self.aborted,
                "rejected": self.rejected,
                "shadow_vetoed": self.vetoed,
            },
        }


def instrument(detector, log: EventLog) -> None:
    """把检测器里的"合并 / 放弃 / 拒收 / 产生"四处接出来。**只观察，不改判定。**

    为什么要拦在实例上：合并发生在 `_suppress_palm_press` 内部，放弃与拒收发生在
    状态机和结算里，而公开接口 `process()` 只给最终事件。约定里不许改检测器的判定
    逻辑，所以用一层透明包装记录"本来产生了多少"——参数与返回值原样透传，
    因此它不改变任何一次判定结果，也不碰文件。
    """
    original_suppress = detector._suppress_palm_press

    def counting_suppress(events):
        kept = original_suppress(events)
        log.note_merge(len(events), len(kept))
        return kept

    original_abort = detector._abort

    def counting_abort(tracker, now):
        log.aborted += 1
        return original_abort(tracker, now)

    original_finish = detector._finish_press

    def counting_finish(tracker, t_end, now):
        event = original_finish(tracker, t_end, now)
        if event is None:
            log.rejected += 1
        else:
            log.note_event(tracker.hand, tracker.slot)
        return event

    detector._suppress_palm_press = counting_suppress
    detector._abort = counting_abort
    detector._finish_press = counting_finish


# ---------------------------------------------------------------------------
# 时间基与合成器替身
# ---------------------------------------------------------------------------

class FrameClock:
    """按视频 pts 推进的时钟：对外就是 `started` + `now()`，内部是真正的 `AudioClock`。

    为什么这么绕而不是"直接返回 pts"：`PianoSession` 拿时钟是为了给事件打时间戳
    （`epoch + tap.t_down`），而所有事件的时刻都要落在同一条单调时间基上。让真的
    `AudioClock` 按采样数走，就等于把"视频时间"变成了一条和声卡同构的时间轴；
    把 pts 直接当返回值也能跑，但那样 `now()` 会跟着解码循环跳，重放同一段视频两次
    的时刻还可能不相等（浮点累加），不能当基准。

    `pts` 倒退时钳住不动：视频容器的 pts 偶有回退（B 帧/坏时间戳），
    而时钟一旦回退，检测器的 `now - last_t` 会变成负数，速度估计直接崩掉。
    """

    def __init__(self, rate: int = CLOCK_RATE) -> None:
        self._clock = AudioClock(int(rate))
        self._rate = int(rate)
        self._target = 0

    @property
    def started(self) -> bool:
        """会话构造函数要求这个属性；按帧推进的时钟永远"可用"。"""
        return True

    def advance_to(self, ts: float) -> float:
        """把时钟推到 `ts` 秒（只前进不后退），返回推完之后的 `now()`。"""
        value = float(ts)
        if not math.isfinite(value):
            return self.now()
        target = int(round(value * self._rate))
        if target > self._target:
            self._clock.tick(target - self._target)
            self._target = target
        elif not self._clock.started:
            self._clock.tick(0)  # 让 AudioClock 记下启动时刻（now() 仍是 0）
        return self.now()

    def now(self) -> float:
        return self._clock.now()


class FrameSink:
    """`PianoSession` 需要的合成器最小接口：`clock` + `play()` + `stop_all()`。

    为什么不能直接用真合成器：`src/core/audio/audio.py` 之外的东西会开一条声卡输出流。
    离线评测的硬约束是不出声（用户就在机器旁边），而且声卡打不开的环境下整条管线会被
    连带拖死——那样测出来的就不是视觉/判定链路了。这里只记录"会话要发哪些音"，
    顺带成为"事件真的走到了发声调用"的证据。

    `hold()` / `release()` / `emit()` 与 App 那边 `_NoteSink` 同一套语义：`session.process()`
    内部就会调 `play()`，阴影否决层只能事后判决，所以先暂存、判决完再逐条放行——
    这样 `notes` 里记的就是"开关打开后真的会响的那些"，和 `events.total` 同步。
    """

    def __init__(self, clock: FrameClock) -> None:
        self.clock = clock
        self.notes: list = []
        self._holding = False
        self._pending: list = []

    def hold(self) -> None:
        self._holding = True
        self._pending.clear()

    def release(self) -> list:
        self._holding = False
        pending = self._pending
        self._pending = []
        return pending

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        if self._holding:
            self._pending.append((int(key_id), float(velocity)))
            return
        self.emit(key_id, velocity)

    def emit(self, key_id: int, velocity: float = 1.0) -> None:
        self.notes.append((round(self.clock.now(), 4), int(key_id), round(float(velocity), 3)))

    def stop_all(self) -> None:
        """无长音；保持接口兼容。"""


# ---------------------------------------------------------------------------
# 视频元数据与标定
# ---------------------------------------------------------------------------

def probe_video(path: Path) -> dict:
    """只读元数据（分辨率 / fps / 声明的总帧数），不读帧内容。

    `declared_frames` 是容器里写的总帧数：与实际解码出来的帧数一减，就能看出
    "文件是否被提前截断/解码失败"，这比 `dropped`（文件源结构上恒 0）有意义。
    """
    import cv2  # noqa: PLC0415 - 只有真跑视频时才需要，单测 import 本模块不该拖 cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"打不开视频文件：{path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()
    return {
        "fps": round(fps if fps > 0 else 30.0, 3),
        "declared_frames": max(0, declared),
        "width": width,
        "height": height,
    }


def _partial_calibration(merged: dict, paper: dict, layout, image_size):
    """缺角标时的兜底标定，与 App `CameraPlay._partial_calibration` 同一套取值。

    为什么要照抄 App 的那几行 meta：`PianoSession` 靠 `meta["partial"]["trusted_band_mm"]`
    决定"只信任哪一半键床"。少了这几行，同侧两角标的标定会在离线评测里表现出
    比真机更好看的结果（不受限），两边的数字就不可比了。
    """
    result = calibrate_partial(merged, paper, layout)
    if not result.is_trustworthy:
        detail = getattr(result, "detail", "") or "角标太少或分布太差"
        return None, {"status": "unusable", "reason": str(detail),
                      "used_ids": list(result.used_ids)}
    candidate = result.calibration
    candidate.layout = layout
    candidate.meta.setdefault("image_size", [int(image_size[0]), int(image_size[1])])
    candidate.meta["paper"] = paper
    candidate.meta["mirrored"] = False
    band = trusted_band_mm(paper, result.used_ids) if result.same_side else None
    candidate.meta["partial"] = {
        "used_ids": list(result.used_ids),
        "missing_ids": list(result.missing_ids),
        "quality": result.quality,
        "trusted_band_mm": list(band) if band else None,
    }
    return candidate, {
        "status": "ok",
        "path": "partial",
        "used_ids": list(result.used_ids),
        "missing_ids": list(result.missing_ids),
        "quality": result.quality,
        "keybed_error_mm": round(float(result.keybed_error_mm), 3),
        "same_side": bool(result.same_side),
        "trusted_band_mm": list(band) if band else None,
        "elevation_deg": round(float(candidate.plane_elevation_deg()), 2),
    }


def _sample_markers(video: Path, config: dict, scale: float = 1.0) -> tuple[list, tuple]:
    """按步长抽样找角标 → ([(帧号, {id: 角点})], (宽, 高))，角点已换回原始像素坐标。

    只做角标检测，不跑手部模型；这是标定的独立一遍，与计时的评测窗口分开。
    抽样步长是固定的（`CALIB_STRIDE`），所以同一段视频两次跑挑中的是同一批帧。
    """
    import cv2  # noqa: PLC0415 - 只有真跑视频时才需要

    paper = config["keyboard_paper"]
    dictionary = paper["marker_dictionary"]
    factor = float(scale)
    source = VideoFileCapture(str(video), mirror=False).start()
    samples: list = []
    image_size = (0, 0)
    frame_index = 0
    try:
        while True:
            item = source.read()
            if item is None:
                break
            frame, _ts = item
            height, width = frame.shape[:2]
            image_size = (int(width), int(height))
            if frame_index % CALIB_STRIDE == 0:
                image = frame
                if factor != 1.0:
                    image = cv2.resize(frame, None, fx=factor, fy=factor,
                                       interpolation=cv2.INTER_CUBIC)
                markers = detect_markers(image, dictionary=dictionary)
                if factor != 1.0:
                    # 角点换回原始像素坐标：下游（单应性、键床毫米）都在原始尺度上算，
                    # 这样"放大几倍找角标"只影响识别精度，不影响坐标系。
                    markers = {mid: corners / factor for mid, corners in markers.items()}
                samples.append((frame_index, markers))
            frame_index += 1
    finally:
        source.close()
    return samples, image_size


def _fit_calibration(merged: dict, paper: dict, layout, centers: dict, image_size: tuple):
    """16 点最小二乘的全角标标定；角点对不齐时抛异常，由调用方决定怎么退。"""
    calibration = calibration_from_marker_corners(
        merged,
        paper_size_mm=paper["page_mm"],
        marker_size_mm=paper["marker_size_mm"],
        marker_ids=tuple(centers),
        marker_centers_mm=centers,
        layout=layout,
        extra_meta={"image_size": list(image_size), "paper": paper, "mirrored": False},
    )
    # 仰角是"这段录屏的机位有多斜"的唯一读数，报告里要和标定一起看。
    calibration.meta["elevation_deg"] = round(float(calibration.plane_elevation_deg()), 2)
    return calibration


def calibrate_from_video(video: Path, config: dict, frames: int = DEFAULT_CALIB_FRAMES):
    """找一段"四个角标都在"的帧来标定 → (calibration | None, 说明 dict)。

    **为什么不只看开头若干帧**：录制时机位、遮挡、纸张都会变（实测这份录屏前 640 帧
    只有下排两颗角标入镜），只看开头就永远只能拿到两角标的部分标定，而部分标定在
    斜机位下会把**离角标行越远**的位置外推得越离谱。

    **为什么也不把整段角点混着取中值**：不同时间段的角点属于不同机位，混起来拟合出的
    单应性互相矛盾（实测残差 199.86mm），比只用两颗角标还糟。所以按时间顺序切窗口，
    取第一个四角齐全且残差合格（<3mm，与 `Calibration.is_healthy` 同一把尺）的窗口。

    **为什么要放大再找角标**：27mm 的角标落在 460px 宽的录屏里只有十几像素，6×6 个模块
    根本分不开，角点误差能到十几像素；把帧放大 `MARKER_SCALES` 里的一档再检测，同一帧
    的四角标定残差会从 6.8mm 降到 2.0mm 左右（实测，见 §9）。角点在返回前就除回原始
    尺度，所以放大只是为了"看清楚"，不改变坐标系。按 1×→2×→4× 逐级试，第一个
    合格的就用，不会无谓地把整段视频按 4 倍解一遍。

    这条顺序与 App 的取舍一致：先要求四角标定，失败才退到部分标定并把键床限制到可信带。
    区别只是这里可以回看整段视频，而真人现场只有"现在"。
    """
    paper = config["keyboard_paper"]
    layout = load_layout(paper)
    centers = {int(k): v for k, v in paper["marker_centers_mm"].items()}
    window = max(1, int(frames) // CALIB_STRIDE)
    attempts: list = []
    fallback = None
    last_info: dict = {"status": "no_markers", "path": None}

    for scale in MARKER_SCALES:
        samples, image_size = _sample_markers(video, config, scale=scale)
        seen = sorted({marker for _index, sample in samples for marker in sample})
        last_info = {"frames_sampled": len(samples), "markers_seen": seen,
                     "image_size": list(image_size), "window_frames": int(frames),
                     "marker_scale": scale, "full_attempts": attempts}
        if not seen:
            continue
        for start in range(0, len(samples), window):
            chunk = samples[start:start + window]
            chunk_ids = {marker for _index, sample in chunk for marker in sample}
            if not all(marker in chunk_ids for marker in centers):
                continue
            merged = merge_marker_corners([sample for _index, sample in chunk],
                                          tuple(sorted(chunk_ids)))
            span = [chunk[0][0], chunk[-1][0]]
            try:
                candidate = _fit_calibration(merged, paper, layout, centers, image_size)
            except Exception as exc:  # noqa: BLE001 - 这窗口的角点解不出单应性，试下一个
                attempts.append({"scale": scale, "frames": span,
                                 "reproj_mm": None, "error": type(exc).__name__})
                continue
            reproj = round(float(candidate.reproj_err_mm), 3)
            attempts.append({"scale": scale, "frames": span, "reproj_mm": reproj})
            if candidate.is_healthy:
                last_info.update({"status": "ok", "path": "full", "window": span,
                                  "used_ids": sorted(merged), "missing_ids": [],
                                  "quality": "good", "reproj_mm": reproj,
                                  "elevation_deg": candidate.meta.get("elevation_deg"),
                                  "healthy": True, "full_attempts": attempts})
                return candidate, last_info
        if fallback is None:
            head = [sample for _index, sample in samples[:window]]
            head_ids = tuple(sorted({marker for sample in head for marker in sample}))
            if head_ids:
                candidate, detail = _partial_calibration(
                    merge_marker_corners(head, head_ids), paper, layout, image_size)
                if candidate is not None:
                    detail["marker_scale"] = scale
                    detail["reproj_mm"] = round(float(candidate.reproj_err_mm), 3)
                    fallback = (candidate, detail)

    if fallback is not None:
        candidate, detail = fallback
        last_info.update(detail)
        last_info["full_attempts"] = attempts
        last_info["status"] = "ok"
        last_info["window"] = [0, min(len(samples) - 1, window - 1) * CALIB_STRIDE]
        return candidate, last_info
    return None, last_info


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _slot_report(slots: SlotStability, slots_by_side: SlotStability,
                 duration_s: float) -> dict:
    """槽位稳定性 + "若按裸手别当键"的对照。纯函数：给两个累加器就能算。

    为什么要这份对照：只报"槽位抖了 23 次"没法判断它是好是坏。换成第 7 轮改动前的
    口径（以 handedness 为键）统计同一段画面，两个数字的差距就是"槽位解耦"买到的东西：
    手别一翻，旧键消失、新键出现，跟踪器/滤波器/基线都要从头再预热一遍。
    """
    report = slots.summary(duration_s)
    legacy = slots_by_side.summary(duration_s)
    report["keyed_by_handedness"] = {
        "churn": legacy["churn"],
        "churn_per_s": legacy["churn_per_s"],
        "handedness_flips": legacy["handedness_flips"],
        "keys": legacy["keys"],
    }
    report["churn_saved_by_slot"] = legacy["churn"] - report["churn"]
    return report


def _frame_layer(hands, estimator: PalmDepthEstimator, ts: float):
    """帧层：世界坐标可用性 + 掌长 + 深度耗时，与 `live_check._observe_frame` 同口径。

    为什么要另起一个 `PalmDepthEstimator` 来测深度耗时，而不是复用会话内部那个：
    `depths()` 每被调一次就会推进它自己的滞回/跳变门状态，多喂一次就改变了会话
    本身的行为。两个实例参数相同、输入序列相同，所以这里量到的耗时就是会话那一份
    的量级，而会话的门控状态一点没被碰过。

    返回 (有世界坐标的手数, 算得出深度的手数, 掌长列表, [(键, 掌长)], 深度耗时ms)。
    """
    with_world = with_depth = 0
    palms: list = []
    palms_by_key: list = []
    if not hands:
        return 0, 0, palms, palms_by_key, 0.0
    started = time.perf_counter()
    for hand in hands:
        world = hand.world
        if world is None:
            continue
        with_world += 1
        # MediaPipe 世界坐标单位是米，`palm_size_mm` 要毫米。
        palm = palm_size_mm(world * 1000.0)
        palms.append(palm)
        # 与 `PalmDepthEstimator` 同一把钥匙（槽位优先，无槽位退回手别），
        # 否则这里测出来的掌长跳变分布与门实际看到的不是同一个口径。
        palms_by_key.append((hand_key(hand), palm))
        if estimator.depths(world, hand.handedness, ts, slot=getattr(hand, "slot", None)):
            with_depth += 1
    return with_world, with_depth, palms, palms_by_key, (time.perf_counter() - started) * 1000.0


def _geometry_probe(hands, session, width: int, height: int) -> tuple[int, int, int, int]:
    """指尖在不在键床上——解释"手一直在动，为什么一个事件都没有"。

    为什么要单独量它：检测器弃掉一次按压最常见的原因是"整次按压都没落在键上"
    （`_finish_press` 里那条），而那是**几何**问题（标定/机位/键床范围），不是敲击
    判定问题。没有这个数字，报告里的 0 事件会被读成"检测器坏了"。

    键号判定直接用会话自己的 `layout.key_at_stable`（同一套键床边界），不另写一套，
    否则"探针说在键床上、会话说不在"这种自相矛盾会把排查带偏。

    返回 (手数, 至少一个指尖落在键床上的手数, 落在可信带内的手数, 指尖总数)。
    """
    if session is None or not hands:
        return 0, 0, 0, 0
    import numpy as np  # noqa: PLC0415 - 只有真跑视频时才需要

    band = getattr(session, "trusted_band", None)
    on_keybed = in_band = tips_total = 0
    for hand in hands:
        pixels = np.column_stack([hand.landmarks[:, 0] * width, hand.landmarks[:, 1] * height])
        desk = session.calibration.to_desk(pixels)
        hand_on_key = hand_in_band = False
        for index in (4, 8, 12, 16, 20):
            tips_total += 1
            x, y = float(desk[index][0]), float(desk[index][1])
            if session.layout.key_at_stable((x, y), last_key_id=None,
                                            hysteresis_mm=0.0) is not None:
                hand_on_key = True
            if band is not None and band[0] <= y <= band[1]:
                hand_in_band = True
        on_keybed += 1 if hand_on_key else 0
        in_band += 1 if hand_in_band else 0
    return len(hands), on_keybed, (in_band if band is not None else None), tips_total


def evaluate(video: Path, config: dict, model: Path, *, max_frames: int = 0,
             calib_frames: int = DEFAULT_CALIB_FRAMES,
             budget_ms: float = BUDGET_MS, shadow_veto: bool | None = None,
             depth_baseline: bool | None = None) -> dict:
    """跑一遍完整评测，返回要写进 `_output/offline_eval.json` 的内容。

    帧序列只走一遍：检测 → 平滑 → 帧层统计/槽位 → 会话。标定另走一遍（只读开头
    `calib_frames` 帧，且只做角标检测），这样**计时窗口里没有角标检测的开销**，
    帧预算的数字才是会话管线的数字。

    `shadow_veto` 是 P2 否决层的开关（`None` = 按 `config` 的 `detector.shadow_veto`）。
    它**只过滤会话产出的事件**：`events.total` 是过滤后（真的会响）的那一份，
    被丢掉的单独记在 `events.vetoed_events` 里，两边加起来才是判定器的账。
    回放路径按 `live=False` 传给否决层，所以 `shadow_veto_live_only=true` 时这里不否决。

    `depth_baseline` 是第 23 轮那层**逐指自适应零点**的开关（`None` = 按 `config` 的
    `vision.world_depth_baseline`，默认 false）。它只改 `PianoSession` 里那一个
    `PalmDepthEstimator`，帧层探针（`depth_probe`）仍旧不带零点——这样两边的
    帧层数字是同一份，“事件数变了”只可能来自会话这一侧。
    """
    started_at = time.perf_counter()
    config = dict(config)
    config["debug_taps"] = False   # 逐帧日志会盖住摘要表
    camera_cfg = dict(config.get("camera") or {})
    vision_cfg = dict(config.get("vision") or {})
    if depth_baseline is not None:
        vision_cfg["world_depth_baseline"] = bool(depth_baseline)
        config["vision"] = vision_cfg
    meta = probe_video(video)
    calibration, calib_info = calibrate_from_video(video, config, frames=calib_frames)

    jump_gap_s = float(vision_cfg.get("world_depth_gap_s", 0.35))
    # 跳变门的取值只用来在表里并排显示分布与门，不参与任何判定。
    max_palm_jump = float(vision_cfg.get("world_depth_max_jump", MAX_PALM_JUMP))
    stats = LiveStats(jump_gap_s=jump_gap_s)
    depth_probe = PalmDepthEstimator(
        smoothing=float(vision_cfg.get("world_depth_smoothing", 0.55)),
        gap_reset_s=jump_gap_s,
        stats_window=int(vision_cfg.get("world_depth_stats_window", 240)),
        max_palm_jump=max_palm_jump,
        stale_after_s=float(vision_cfg.get("world_depth_stale_s", STALE_AFTER_S)),
    )
    slots = SlotStability()
    # 同一份统计换成"裸手别当键"再跑一遍：这是第 7 轮改动前的口径，
    # 两个数字并排放着才能说清"槽位到底买到了什么"（见 summary 里的 keyed_by_handedness）。
    slots_by_side = SlotStability()
    events = EventLog()
    clock = FrameClock()
    sink = FrameSink(clock)
    session = None
    # P2 否决层：布局与判定链路同一份（`PianoSession` 内部也是 `KeyboardLayout(paper)`）。
    gate = ShadowVetoGate.from_config(
        config, layout=KeyboardLayout(config["keyboard_paper"]))
    if shadow_veto is not None:
        gate.enabled = bool(shadow_veto)
    # 每帧"检测器真正产生了哪些 tap"——否决报告要写出当时的下压深度，只有检测器知道。
    taps_this_frame: list = []
    if calibration is not None:
        session = PianoSession(config, sink, NoteTrack(), calibration)
        instrument(session.detector, events)
        original_process = session.detector.process

        def recording_process(motion):
            taps = original_process(motion)
            taps_this_frame.clear()
            taps_this_frame.extend(taps)
            return taps

        session.detector.process = recording_process
    # 有没有"只信任一半键床"的受限带，由标定决定（两角标同侧才有）。
    geometry = {"hands": 0, "on_keybed": 0, "in_band": 0, "tips": 0,
                "has_band": getattr(session, "trusted_band", None) is not None}

    frame_ms: list = []
    ms_detect: list = []
    ms_smooth: list = []
    ms_depth: list = []
    ms_session: list = []
    bad_frames = 0
    read_none = 0
    decode_errors = 0
    truncated = False
    frames = 0
    fps = float(meta["fps"])
    first_ts = last_ts = None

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
                if max_frames and frames >= int(max_frames):
                    truncated = True
                    break
                item = source.read()
                if item is None:
                    read_none += 1
                    # 声明的总帧数还没读满就读不到帧 ⇒ 解码提前结束（截断/坏帧）。
                    if frames < int(meta["declared_frames"]):
                        decode_errors += 1
                    break
                frame, ts = item
                ts = float(ts)
                height, width = frame.shape[:2]
                clock.advance_to(ts)   # 会话之前先把时钟推到这一帧
                t0 = time.perf_counter()
                try:
                    hands = tracker.detect(frame, ts)
                except Exception as exc:  # noqa: BLE001 - 单帧失败不该毁掉整轮
                    bad_frames += 1
                    print(f"[warn] 第 {frames} 帧检测失败，已跳过："
                          f"{type(exc).__name__}: {exc}", flush=True)
                    frames += 1
                    continue
                t1 = time.perf_counter()
                hand_frame = smoother.process(hands, ts)
                t2 = time.perf_counter()
                with_world, with_depth, palms, palms_by_key, depth_ms = _frame_layer(
                    hands, depth_probe, ts)
                slots.observe({hand_key(hand): str(hand.handedness) for hand in hands})
                slots_by_side.observe({str(hand.handedness): str(hand.handedness)
                                       for hand in hands})
                # 几何探针用**平滑后**的手（与会话看到的是同一份坐标）；
                # 它的耗时会算进 frame 总时长，但不算进 depth/session 两个分项。
                if session is not None and hand_frame.hands:
                    seen_hands, on_key, in_band, tips = _geometry_probe(
                        hand_frame.hands, session, width, height)
                    geometry["hands"] += seen_hands
                    geometry["on_keybed"] += on_key
                    geometry["tips"] += tips
                    if in_band is not None:
                        geometry["in_band"] += in_band
                t3 = time.perf_counter()
                session_ms = None
                if session is not None:
                    sink.hold()
                    try:
                        results = session.process(hand_frame, width, height)
                    except Exception as exc:  # noqa: BLE001 - 同上
                        bad_frames += 1
                        results = []
                        print(f"[warn] 第 {frames} 帧会话失败，已跳过："
                              f"{type(exc).__name__}: {exc}", flush=True)
                    pending = sink.release()
                    for index, (event, _judgement) in enumerate(results):
                        # 回放路径按 live=False 传：`shadow_veto_live_only` 打开时这里不否决。
                        if gate.should_veto(event, image=frame, hand_frame=hand_frame,
                                            calibration=calibration, width=width,
                                            height=height, live=False):
                            depth = (getattr(taps_this_frame[index], "peak_depth", None)
                                     if index < len(taps_this_frame) else None)
                            events.note_veto(event, depth)
                            continue
                        if index < len(pending):
                            sink.emit(*pending[index])
                        events.add(event)
                    session_ms = (time.perf_counter() - t3) * 1000.0
                t4 = time.perf_counter()

                stats.observe(
                    hands=len(hands), with_world=with_world, with_depth=with_depth,
                    palms_mm=palms, palms_by_side=palms_by_key, ts=ts,
                    ms_detect=(t1 - t0) * 1000.0,
                    ms_smooth=(t2 - t1) * 1000.0,
                    # 没有手时不计深度耗时：那一帧根本没做深度计算，
                    # 记 0 会把均值拉低成假数字（与 live_check 同一个约定）。
                    ms_depth=depth_ms if hands else None,
                )
                ms_detect.append((t1 - t0) * 1000.0)
                ms_smooth.append((t2 - t1) * 1000.0)
                if hands:
                    ms_depth.append(depth_ms)
                if session_ms is not None:
                    ms_session.append(session_ms)
                frame_ms.append((t4 - t0) * 1000.0)
                if first_ts is None:
                    first_ts = ts
                last_ts = ts
                frames += 1
    finally:
        source.close()

    span_s = frames / fps if fps > 0 else 0.0
    frame_layer = stats.summary(
        {"source": "video", "video": video.name, "dropped": 0, "errors": decode_errors,
         "max_palm_jump": max_palm_jump},
        elapsed=span_s, frame_size=(meta["width"], meta["height"]),
        open_ms=0.0, requested=span_s)
    over_count, over_ratio = over_budget(frame_ms, budget_ms)
    report = {
        "tool": "offline_eval",
        "deterministic": True,
        "deterministic_note": "计数类字段逐位可复现；timing 段测的是机器负载，逐次不同",
        "video": {
            "name": video.name,
            "width": int(meta["width"]),
            "height": int(meta["height"]),
            "fps": fps,
            "declared_frames": int(meta["declared_frames"]),
            "duration_s": round(meta["declared_frames"] / fps, 3) if fps > 0 else 0.0,
        },
        "decode": {
            "frames": frames,
            "truncated": truncated,
            "max_frames": int(max_frames),
            "read_none": read_none,
            "decode_errors": decode_errors,
            "missing_frames": 0 if truncated else max(0, int(meta["declared_frames"]) - frames),
            # 文件源的 `dropped` 结构上恒为 0（没有"只保留最新帧"的覆盖逻辑），
            # 留着是为了和 live_check 的 counts 字段名对齐。
            "dropped": int(getattr(source, "dropped", 0) or 0),
            "bad_frames": bad_frames,
            "seconds_processed": round(span_s, 3),
            "first_ts": round(first_ts, 4) if first_ts is not None else None,
            "last_ts": round(last_ts, 4) if last_ts is not None else None,
        },
        # 帧层：与 live_check 同一份累加器、同一份分位数实现，两边的百分比可直接对账。
        "frame_layer": {
            "hand_rate": frame_layer["hand_rate"],
            "hands_per_frame": frame_layer["hands_per_frame"],
            "world_rate": frame_layer["world_rate"],
            "depth_rate": frame_layer["depth_rate"],
            "palm_mm": frame_layer["palm_mm"],
            "palm_jump": frame_layer["palm_jump"],
            "max_palm_jump": frame_layer["max_palm_jump"],
            "counts": frame_layer["counts"],
        },
        "slot_stability": _slot_report(slots, slots_by_side, span_s),
        "session": {
            "calibration": calib_info,
            "status": "ok" if session is not None else "no_session",
            "started_ts": 0.0 if session is not None else None,
            # 几何探针：手在不在键床上。0 事件时靠它区分"手没动"和"手不在键床上"。
            "geometry": {
                "hands": geometry["hands"],
                "hands_on_keybed": geometry["on_keybed"],
                "hands_in_trusted_band": (geometry["in_band"] if geometry["has_band"] else None),
                "tips": geometry["tips"],
                "on_keybed_rate": (round(geometry["on_keybed"] / geometry["hands"], 4)
                                   if geometry["hands"] else 0.0),
                "in_trusted_band_rate": (
                    round(geometry["in_band"] / geometry["hands"], 4)
                    if geometry["has_band"] and geometry["hands"] else None),
            },
            "events": events.summary(span_s),
            # P2 阴影否决层：开关状态 + 它丢掉了哪些事件（含当时的下压深度）。
            # 五个计数按"事件走到哪一步停下"分工：`checked` = `no_finger` + `black_key`
            # + `shadow_checks`，只有 `shadow_checks` 那部分真的算了阴影证据。
            "shadow_veto": {
                "enabled": bool(gate.enabled),
                "live_only": bool(gate.live_only),
                "live": False,
                "checked": int(gate.checked),
                "no_finger": int(gate.no_finger),
                "black_key": int(gate.black_key),
                "shadow_checks": int(gate.shadow_checks),
                "vetoed": int(gate.vetoed),
                "events": list(events.vetoed_events),
            },
            "notes_played": len(sink.notes),
            "note_sink": "FrameSink（不发声，只记录）",
            "clock": "FrameClock(AudioClock@%d) 由视频 pts 推进" % CLOCK_RATE,
            # 第 23 轮：逐指自适应零点层的开关与它学到的零点（关着时 zeros_mm 为空字典）。
            # 只放"开关 + 学到了什么"，事件数在 `events` 里，两边对着看就是 A/B。
            "depth_baseline": _baseline_report(session),
        },
        "timing": {
            "budget_ms": round(float(budget_ms), 4),
            "frames": len(frame_ms),
            "frame": ms_stats(frame_ms),
            "stages": {
                "detect": ms_stats(ms_detect),
                "smooth": ms_stats(ms_smooth),
                "depth": ms_stats(ms_depth),
                "session": ms_stats(ms_session),
            },
            "over_budget": {"frames": over_count, "ratio": round(over_ratio, 4)},
            "note": "frame ≈ detect + smooth + 帧层记账(含 depth) + session；"
                    "depth 单独计时用的是并行估计器，不推进会话内部的门控状态",
        },
        "wall_seconds": round(time.perf_counter() - started_at, 2),
    }
    return report


# ---------------------------------------------------------------------------
# 终端摘要表
# ---------------------------------------------------------------------------

def render_table(report: dict, json_path: Path | None = None) -> str:
    """把 `evaluate()` 的结果排成中文摘要表（终端直接贴）。"""
    video = report.get("video") or {}
    decode = report.get("decode") or {}
    layer = report.get("frame_layer") or {}
    counts = layer.get("counts") or {}
    palms = layer.get("palm_mm") or {}
    jumps = layer.get("palm_jump") or {}
    slots = report.get("slot_stability") or {}
    session = report.get("session") or {}
    events = session.get("events") or {}
    timing = report.get("timing") or {}
    frame = timing.get("frame") or {}
    stages = timing.get("stages") or {}
    drop = events.get("drop") or {}
    gaps = events.get("interval_ms") or {}
    calib = session.get("calibration") or {}
    geo = session.get("geometry") or {}
    over = timing.get("over_budget") or {}

    rows = [
        ("录屏", f"{video.get('name') or '—'} · {int(video.get('width') or 0)}×"
                 f"{int(video.get('height') or 0)} @ {_num(video.get('fps'), 2)}fps · "
                 f"{int(video.get('declared_frames') or 0)} 帧 / "
                 f"{_num(video.get('duration_s'), 2)}s"),
        ("本次跑了", f"{int(decode.get('frames') or 0)} 帧 / "
                     f"{_num(decode.get('seconds_processed'), 2)}s"
                     + ("（--max-frames 截断）" if decode.get("truncated") else "")),
        ("解码质量", f"丢帧 {int(decode.get('dropped') or 0)}（文件源恒 0） · "
                     f"读空 {int(decode.get('read_none') or 0)} · "
                     f"解码错误 {int(decode.get('decode_errors') or 0)} · "
                     f"缺 {int(decode.get('missing_frames') or 0)} 帧 · "
                     f"异常帧 {int(decode.get('bad_frames') or 0)}"),
        ("手部检出率", _share(layer.get("hand_rate"), counts.get("frames_with_hand"),
                            decode.get("frames"), "帧")
                       + f" · 平均每帧 {_num(layer.get('hands_per_frame'), 2)} 只"),
        ("世界坐标可用率", _share(layer.get("world_rate"), counts.get("hands_with_world"),
                             counts.get("hands"), "只")),
        ("深度可用率", _share(layer.get("depth_rate"), counts.get("hands_with_depth"),
                            counts.get("hands"), "只")
                       + f"（掌长 {MIN_PALM_MM:.0f}~{MAX_PALM_MM:.0f}mm 内才算）"),
        ("掌长 p5/p50/p95", f"{_num(palms.get('p5'))} / {_num(palms.get('p50'))} / "
                            f"{_num(palms.get('p95'))} mm（n={int(palms.get('n') or 0)}）"),
        ("掌长跳变 p95/p99", f"{_num(jumps.get('p95'))} / {_num(jumps.get('p99'))} %"
                             f"（门 {_num((layer.get('max_palm_jump') or 0.0) * 100.0)}% · "
                             f"n={int(jumps.get('n') or 0)}）"),
        ("槽位抖动", f"{int(slots.get('churn') or 0)} 次 / "
                     f"{_num(slots.get('churn_per_s'), 3)} 次/秒"
                     f"（键 {', '.join(slots.get('keys') or []) or '—'}）"),
        ("手别翻转", f"{int(slots.get('handedness_flips') or 0)} 次 / "
                     f"{_num(slots.get('handedness_flips_per_s'), 3)} 次/秒"),
        ("标定", f"{calib.get('status') or '—'} / {calib.get('path') or '—'}"
                 f"（用 {calib.get('used_ids') or []}，缺 {calib.get('missing_ids') or []}；"
                 f"{calib.get('quality') or '—'}）"
                 + (f" · 只信任键床 {calib['trusted_band_mm'][0]:.0f}~"
                    f"{calib['trusted_band_mm'][1]:.0f}mm"
                    if calib.get("trusted_band_mm") else "")),
        ("敲击事件", f"{int(events.get('total') or 0)} 个 · "
                     f"{_num(events.get('per_10s'), 2)} 个/10 秒 · "
                     f"间隔中位数 {_num(gaps.get('p50'), 0)} ms（n={int(gaps.get('n') or 0)}）"),
        ("指尖在键床上", _share(geo.get("on_keybed_rate"), geo.get("hands_on_keybed"),
                            geo.get("hands"), "只手")
                       + (f" · 在可信带内 "
                          f"{_num((geo.get('in_trusted_band_rate') or 0.0) * 100.0)}%"
                          if geo.get("in_trusted_band_rate") is not None
                          else " · 没有受限带（四角标定）")
                       + f"（{int(geo.get('tips') or 0)} 个指尖样本）"),
        ("被丢弃的按压", f"手掌合并 {int(drop.get('palm_press_merged') or 0)} · "
                         f"放弃 {int(drop.get('aborted') or 0)} · "
                         f"结算拒收 {int(drop.get('rejected') or 0)}"),
        ("阴影否决", _veto_row(session.get("shadow_veto"))),
        ("深度零点", _baseline_row(session.get("depth_baseline"))),
        ("端到端帧耗时", f"p50 {_num(frame.get('p50'))} / p95 {_num(frame.get('p95'))} / "
                         f"p99 {_num(frame.get('p99'))} ms（n={int(frame.get('n') or 0)}）"
                         f" · 超 {_num(timing.get('budget_ms'), 1)}ms 的帧占 "
                         f"{_num((over.get('ratio') or 0.0) * 100.0)}%"
                         f"（{int(over.get('frames') or 0)} 帧）"),
        ("分阶段 p50", f"检测 {_num((stages.get('detect') or {}).get('p50'))} · "
                       f"平滑 {_num((stages.get('smooth') or {}).get('p50'))} · "
                       f"深度 {_num((stages.get('depth') or {}).get('p50'))} · "
                       f"会话 {_num((stages.get('session') or {}).get('p50'))} ms"),
    ]

    label_width = 18
    lines = ["录屏端到端评测（offline_eval）", "─" * 74]
    lines.extend(f"{_ljust(name, label_width)}{value}" for name, value in rows)
    lines.append("─" * 74)
    lines.append("读法")
    lines.append("  · 手部检出率 / 世界坐标可用率 与 live_check 同一份累加器，可直接对账；")
    lines.append("    两边的帧数不同只说明覆盖的帧范围不同（live_check 按墙钟 12s 停），不是口径不同。")
    lines.append("  · 槽位抖动 = 同一只手被重建的次数；它和手别翻转都该是 0（或极低）。"
                 "任一抬头说明槽位解耦在退化。")
    lines.append("  · 事件数是「这段录屏震出了多少次敲击」的实测值，不是「敲对了多少个音」；"
                 "被合并/放弃的按压单独列出来，便于分清「没动」和「动了但被拦」。")
    lines.append("  · 帧耗时只看 p50/p95/p99 与超预算占比：预算是 1000/30 ms，"
                 "严格大于才算超（正好用满仍在预算内）。")
    lines.append(f"只写了这一份 JSON"
                 + (f"：{json_path}" if json_path is not None else ""))
    return "\n".join(lines)


def _share(rate, part, whole, noun: str) -> str:
    whole = int(whole or 0)
    if not whole:
        return f"—（0 {noun}）"
    return f"{float(rate or 0.0) * 100:.1f} %（{int(part or 0)}/{whole} {noun}）"


def _veto_row(veto) -> str:
    """摘要表里"阴影否决"那一行。没有这一段（老报告/没跑会话）时显示“—”。"""
    if not veto:
        return "—（这份报告没有否决层数据）"
    state = "开" if veto.get("enabled") else "关"
    if veto.get("live_only"):
        state += "·只认实时"
    depths = [row["peak_depth_mm"] for row in (veto.get("events") or [])
              if row.get("peak_depth_mm") is not None]
    text = (f"{state} · 否决 {int(veto.get('vetoed') or 0)} 条 · "
            f"走过 {int(veto.get('checked') or 0)} 条（认不出手指 "
            f"{int(veto.get('no_finger') or 0)} · 黑键 "
            f"{int(veto.get('black_key') or 0)} · 真算阴影 "
            f"{int(veto.get('shadow_checks') or 0)}）")
    if depths:
        values = sorted(depths)
        text += (f" · 被否决时深度中位 {float(percentile(values, 50)):.1f}mm"
                 f"（{values[0]:.1f}~{values[-1]:.1f}）")
    return text


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def _baseline_report(session) -> dict:
    """第 23 轮那层逐指自适应零点的快照：开关 + 它学到的零点。

    关着（或没有会话）时只写 `{"enabled": false}`——报告里留一个明确的位置说明
    “这一轮跑了什么”，而不是让人猜这段数字是哪一套配置产出的。
    """
    layer = getattr(session, "depth_baseline", None) if session is not None else None
    if layer is None:
        return {"enabled": False, "fingers": 0, "zeros_mm": {}}
    zeros = {f"{key[0]}/{key[1]}": round(float(value), 3)
             for key, value in layer.zeros().items()}
    values = sorted(zeros.values())
    return {
        "enabled": bool(layer.enabled),
        "fingers": len(zeros),
        "zeros_mm": zeros,
        "p50_mm": float(percentile(values, 50)) if values else None,
        "min_mm": values[0] if values else None,
        "max_mm": values[-1] if values else None,
    }


def _baseline_row(baseline) -> str:
    """摘要表里“深度零点”那一行。"""
    if not baseline or not baseline.get("enabled"):
        return "关（world_depth_baseline=false，深度是绝对量）"
    zeros = baseline.get("zeros_mm") or {}
    if not zeros:
        return "开 · 还没学到零点"
    return (f"开 · {int(baseline.get('fingers') or 0)} 根手指"
            f" · 零点中位 {_num(baseline.get('p50_mm'))}mm"
            f"（{_num(baseline.get('min_mm'))}~{_num(baseline.get('max_mm'))}mm）")


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="录屏端到端评测：跑完整会话管线，产出槽位稳定性/事件/帧预算。")
    parser.add_argument("--video", type=Path, default=None,
                        help="录屏文件；默认自动选 _output/taps_*.mp4 里最大的一份")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "dev.json")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=ROOT / "_output")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="只跑前 N 帧（0 = 整段）；与 live_check 对账时用它对齐帧范围")
    parser.add_argument("--calib-frames", type=int, default=DEFAULT_CALIB_FRAMES,
                        help=f"标定窗口覆盖多少帧（内部每 {CALIB_STRIDE} 帧抽样一次；"
                             f"默认 {DEFAULT_CALIB_FRAMES}）")
    parser.add_argument("--budget-ms", type=float, default=BUDGET_MS,
                        help=f"帧预算（毫秒，默认 {BUDGET_MS:.2f} = 30fps）")
    # P2 阴影否决层的 A/B：不给开关时按 config 的 detector.shadow_veto（默认 true）。
    # 关掉这一侧是为了拿到"没有否决层时这段录屏本来有多少事件"的基线——
    # 两边的数字对着看，才知道否决层到底吃掉了多少。
    veto_group = parser.add_mutually_exclusive_group()
    veto_group.add_argument("--shadow-veto", dest="shadow_veto", action="store_true",
                            default=None, help="强制打开阴影否决层（默认按 config）")
    veto_group.add_argument("--no-shadow-veto", dest="shadow_veto", action="store_false",
                            default=None, help="关掉阴影否决层，拿改动前的基线")
    # 第 23 轮：逐指自适应零点的 A/B。不给开关时按 config 的 vision.world_depth_baseline
    # （默认 false）。两边的帧层数字是同一份，事件数变了只可能来自会话这一侧。
    baseline_group = parser.add_mutually_exclusive_group()
    baseline_group.add_argument("--depth-baseline", dest="depth_baseline",
                                action="store_true", default=None,
                                help="强制打开逐指自适应零点（默认按 config）")
    baseline_group.add_argument("--no-depth-baseline", dest="depth_baseline",
                                action="store_false", default=None,
                                help="关掉逐指自适应零点，拿改动前的基线（默认）")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    from tools.night.run_all import _video_for_replay  # noqa: PLC0415 - 与 run_all 同一选法

    video = Path(args.video) if args.video is not None else _video_for_replay()
    if video is None or not Path(video).is_file():
        print("没有可用的录屏（_output/taps_*.mp4），本次无法评测。", flush=True)
        return 2
    model = Path(args.model)
    if not model.is_absolute():
        model = ROOT / model
    if not model.exists():
        print(f"找不到手部模型：{model}\n先跑一次 python scripts/fetch_models.py", flush=True)
        return 2
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))

    print(f"开始评测 {Path(video).name}"
          f"（标定：每 {CALIB_STRIDE} 帧抽样、窗口 {args.calib_frames} 帧、"
          f"放大 {'/'.join(f'{s:g}' for s in MARKER_SCALES)}× 逐级试角标；"
          f"不接摄像头、不开窗口、不出声）…", flush=True)
    try:
        report = evaluate(Path(video), config, model,
                          max_frames=max(0, int(args.max_frames)),
                          calib_frames=max(1, int(args.calib_frames)),
                          budget_ms=float(args.budget_ms),
                          shadow_veto=args.shadow_veto,
                          depth_baseline=args.depth_baseline)
    except RuntimeError as exc:  # 文件打不开/不是视频：给一句可读的话，不要甩栈
        print(f"打不开录屏：{exc}", flush=True)
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "offline_eval.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(render_table(report, out_path), flush=True)
    # 有报告就算成功：没有会话/零事件也是"这段录屏的真实结果"，不该让 run_all 红。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
