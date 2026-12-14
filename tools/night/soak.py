"""长时浸泡与资源泄漏：连弹半小时会不会越跑越胖。

这是什么
--------
用户真的会连续弹半小时。已有的 `tests/test_soak.py` 只是"50 秒合成轨迹不崩"，它证明
的是**稳定性**（不卡、不乱响），答不了另一个问题：**跑久了资源会不会一直往上走**。
本工具就是那个问题的实测器：

- **驱动什么**：直接跑 App 的摄像头循环 `CameraPlay._frames()`（不是另写一条管线）。
  回放"录屏"当摄像头：`_output/taps_*.mp4` 循环播放、按 30fps 的墙钟节奏喂帧，
  每帧的时间戳取墙钟（和真机 `CameraCapture` 同口径）——所以检测器算出来的
  "毫米/秒"就是真的毫米/秒，不是被解码速度放大过的假速度。
- **周期性地折腾它**：每 `--round-s` 秒发一次「切曲」命令、每 `--recalib-s` 秒发一次
  「重标定」命令（走的是同一个 `commands` 队列、同一条 `_frames` 分支）。第三问
  （"重标定/切曲多轮后状态是否越积越多"）靠这个回答，而不是靠读代码猜。
- **每 `--interval-s` 秒采一次样**：`tracemalloc` 当前/峰值、进程 RSS、
  `gc.get_objects()` 个数、`sys.getallocatedblocks()`、线程数与线程名、
  进程句柄数（Windows 用 `GetProcessHandleCount`），以及**每个容器的长度与它的上限**
  （trackers / 深度门控滑窗 / 逐指零点 / 判定表 / 平滑器 / 各 deque）。

三个问题、三把尺子
------------------
1. **内存是否无界增长**：看 `tracemalloc` 当前值（Python 侧，能归因）与 RSS（含原生，
   mediapipe/numpy 的分配只有它看得见）对时间做最小二乘，看斜率是否显著为正。
2. **线程/句柄是否泄漏**：线程数是"必须恒定"的量（不是单调不增），句柄数是"单调增
   就是泄漏"。回放每播完一遍就 **关掉再重开** `VideoCapture`，正是为了让句柄计数
   有机会抓到"cv2 的句柄没释放"。
3. **多轮重标定/切曲后状态是否越积越多**：每个容器的 `len` 都有代码里的上限
   （见 `_state_tables` 的 `cap`），比"没涨"更强的说法是"涨到上限就停"。所以
   报告里同时给 `n`（实测最大值）和 `cap`（代码上限），`n > cap` 直接算失败。

为什么每次采样前先 `gc.collect()`
--------------------------------
循环引用（`CameraSnapshot` 里挂着 `preview`、session 与 tracker 互相指）在 CPython 里
要等分代回收才消失。不先收一遍，`gc.get_objects()` 数到的是"这次恰好还没轮到的垃圾"，
不是"活着的对象"——那样的曲线是锯齿，斜率毫无意义。收一遍之后剩下的才是真活着的
（或者被全局引用钉住的），这才是泄漏该有的样子。代价是采样时刻一次性几十毫秒，
在 30 秒的采样间隔里可以忽略。

为什么用弱引用记录 session / smoother
------------------------------------
`_frames` 里的 `smoother`、`session` 都是**局部变量**，外面拿不到。要读它们的状态表
就必须在构造处拦一道。这里用 `weakref.ref` 记录（不延长生命周期、不改任何行为），
再读 `ref()` 还活着的那一个——于是**"旧 session 有没有被回收"本身也成了一个可测的量**，
正是第三问要的答案。

确定性与边界
------------
- 计数类字段（帧数、切曲/重标次数、容器上限、句柄/线程在**某一时刻**的值）是可复核的；
- **趋势类字段逐次不同**：它测的是这台机器在这一次运行里的内存行为，含解释器/驱动的
  一次性分配，换台机器/换个时段结论可能不同。报告里因此只承诺"这一次 10 分钟里
  斜率是多少、显著不显著"，不承诺"永远不涨"。
- 本工具**不进** `run_all`（默认 10 分钟会把一键复跑拖成十几分钟）。想进流程就
  `--minutes 1`。
- 不开摄像头、不开麦（`mic=None` 直接绕开麦克风分支，且配置里 `mic.enabled` 也被
  临时置 false 兜底）、不出声（合成器替身 `_NoteSink` 的 `on_note=None`）。

用法::

    python -m tools.night.soak                     # 默认 10 分钟
    python -m tools.night.soak --minutes 1         # 冒烟
    python -m tools.night.soak --minutes 30 --interval-s 60
    python -m tools.night.soak --video _output/taps_xxx.mp4 --out _output/soak.json
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import sys
import threading
import time
import tracemalloc
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 直接 `python tools/night/soak.py` 时 sys.path[0] 是 tools/night，import src 会失败。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = ROOT / "models" / "hand_landmarker.task"
OUT_DIR = ROOT / "_output"
DEFAULT_OUT = OUT_DIR / "soak.json"

# 采样间隔与"预热"时长。预热是给一次性的分配留的余量：mediapipe 建图、numpy 的
# 第一批判、cv2 的第一次解码都在前几十帧里发生，把它们算进斜率会把"启动"误读成"泄漏"。
DEFAULT_INTERVAL_S = 30.0
DEFAULT_WARMUP_S = 60.0
# 折腾的节奏：切曲比重标定频繁（真实使用里换曲子远比重新标定常见）。
DEFAULT_ROUND_S = 40.0
DEFAULT_RECALIB_S = 120.0
# 发完「重标定」到发「切曲」之间的等待：重标定会把会话与谱面一起清掉，
# 采集角标约 2 秒（`vision.calibrate_timeout_s`），所以留 3 秒再开新一局。
CALIB_SETTLE_S = 3.0
# 重标定失败后多久重试、最多重试几次。
#
# 为什么要重试：`_frames` 收到「重标定」会**先把标定丢掉**（`calibration = None`），
# 失败的代价不是"标定没更新"，而是"从这一帧起没有会话"——预览照跑、一个音都不响，
# 要等下一次重标定成功才恢复。录制这几段录屏时角标只有 1~3 个可见，部分角标标定
# 偶尔会因留一残差过大被判失败（实测 10 分钟里 6 次里失败 2 次）。浸泡工具的任务是
# 让被测系统一直有活干，所以这里由**工具**重试，而不是去改 App 的行为。
CALIB_RETRY_S = 8.0
CALIB_RETRY_MAX = 3
# 显著性的门槛：|t| >= 2（约 95% 双侧，n>=6 时）且斜率为正。
T_CRITICAL = 2.0


# ---------------------------------------------------------------------------
# 进程级读数：句柄数、RSS
# ---------------------------------------------------------------------------

class _ProcessMetrics:
    """句柄数与常驻内存。Windows 走 ctypes（不引第三方依赖），其他平台给 None。

    为什么不用 psutil：发布用的运行时里没有这个包（它是 `requirements` 之外的），
    而"能拿到就拿"是本轮的明确要求。三个 Windows API 足够回答"有没有泄漏"：
    - `GetProcessHandleCount`：内核对本进程的句柄数（文件/事件/设备/HWND 都算）；
    - `GetProcessMemoryInfo`：工作集（RSS）与峰值工作集。

    `argtypes` 必须显式声明：64 位下 HANDLE 若按默认 c_int 传，句柄值会被截断成 0，
    API 返回 False——第一次跑这个工具就是被这个坑静默吃掉的（见 §34.4）。
    """

    def __init__(self) -> None:
        self.available = False
        self.note = ""
        self._handle_count = None
        self._memory_info = None
        self._process = None
        if sys.platform != "win32":
            self.note = "非 Windows：句柄数与 RSS 不采样（本工具只在 Windows 发布物上验收）"
            return
        try:
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.GetProcessHandleCount.argtypes = [wintypes.HANDLE,
                                                       ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetProcessHandleCount.restype = wintypes.BOOL
            process = kernel32.GetCurrentProcess()

            class _MemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                                   ctypes.POINTER(_MemoryCounters),
                                                   wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            self._handle_count = lambda: self._read_handles(kernel32, wintypes)
            self._memory_info = lambda: self._read_memory(psapi, _MemoryCounters, process)
            self._process = process
            # 先试一次：失败就整体当作"拿不到"，而不是每次采样都抛。
            if self._handle_count() is None and self._memory_info() is None:
                self.note = "ctypes 调用失败：句柄数与 RSS 不采样"
                return
            self.available = True
            self.note = "GetProcessHandleCount + GetProcessMemoryInfo"
        except Exception as exc:  # noqa: BLE001 - 拿不到读数不该让浸泡跑不起来
            self.note = f"读不到进程读数（{type(exc).__name__}: {exc}）"

    # -- 读 ---------------------------------------------------------------
    @staticmethod
    def _read_handles(kernel32, wintypes) -> int | None:
        """本进程当前打开的句柄数。"""
        try:
            count = wintypes.DWORD(0)
            if not kernel32.GetProcessHandleCount(kernel32.GetCurrentProcess(),
                                                  ctypes.byref(count)):
                return None
            return int(count.value)
        except Exception:  # noqa: BLE001
            return None

    def _read_memory(self, psapi, counters, process) -> tuple[float, float] | None:
        """(RSS, 峰值 RSS)，单位 MB。"""
        try:
            info = counters()
            info.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(process, ctypes.byref(info), info.cb):
                return None
            return (round(info.WorkingSetSize / 1048576.0, 1),
                    round(info.PeakWorkingSetSize / 1048576.0, 1))
        except Exception:  # noqa: BLE001
            return None

    def sample(self) -> dict:
        handles = self._handle_count() if self._handle_count else None
        memory = self._memory_info() if self._memory_info else None
        return {
            "handles": handles,
            "rss_mb": None if memory is None else memory[0],
            "rss_peak_mb": None if memory is None else memory[1],
        }


# ---------------------------------------------------------------------------
# 回放源：循环播放录屏，按墙钟节奏喂帧
# ---------------------------------------------------------------------------

class _LoopSource:
    """把一段录屏当摄像头：接口与 `CameraCapture` 对齐（`read(timeout)` / `stats()`）。

    两个刻意的设计：

    1. **时间戳取墙钟**（`time.monotonic()`），不是视频 pts。`PianoSession` 的
       `epoch` 来自 `_VisionClock`（也是墙钟），且检测器的速度/阈值全是"毫米/秒"；
       若把 pts 当 ts，而循环里的处理速度快于实时，速度就会被系统性地放大——那样
       测出来的不是产品行为，而是"快进播放"。按实时节奏喂 + 墙钟时间戳，等于让这条
       管线以真实用户的速度长跑。
    2. **每播完一遍就关掉再重开** `VideoCapture`。不重开就没有句柄释放动作，句柄计数
       也就验不出"泄漏"；重开让每一圈都产生一次 open/close 配对，泄漏会在计数上累积。
    """

    def __init__(self, path: Path, *, fps: float = 30.0, realtime: bool = True) -> None:
        from src.core.vision.capture import VideoFileCapture

        self.path = Path(path)
        self.fps = float(fps)
        self.realtime = bool(realtime)
        self.period = 1.0 / self.fps if self.fps > 0 else 0.0
        self.frames = 0
        self.loops = 0
        self.reopens_failed = 0
        self._capture = VideoFileCapture(str(self.path), mirror=False).start()
        self._deadline = time.monotonic()

    def _reopen(self) -> None:
        """关掉再打开：每圈一次 open/close 配对，句柄泄漏会在这里现形。"""
        from src.core.vision.capture import VideoFileCapture

        self._capture.close()
        try:
            self._capture = VideoFileCapture(str(self.path), mirror=False).start()
        except RuntimeError:
            self.reopens_failed += 1
            raise
        self.loops += 1

    def read(self, timeout: float = 0.0):  # noqa: ARG002 - 与 CameraCapture 同签名
        item = self._capture.read()
        if item is None:      # 这一圈播完了
            self._reopen()
            item = self._capture.read()
            if item is None:
                return None
        frame, _video_ts = item
        if self.realtime and self.period > 0:
            self._deadline += self.period
            delay = self._deadline - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                # 落后了就不追（一次性把欠债抹平）：追赶会让后面几帧挤在一起，
                # 速度估计凭空变大，那就不是在测"实时"了。
                self._deadline = time.monotonic()
        self.frames += 1
        return frame, time.monotonic()

    def stats(self) -> dict:
        """`draw_overlay` 只读 `dropped`；其余字段让报告能说清"喂了多少帧"。"""
        return {"fps": self.fps, "dropped": 0, "errors": self.reopens_failed,
                "frames": self.frames, "loops": self.loops}

    def close(self) -> None:
        self._capture.close()


# ---------------------------------------------------------------------------
# 拦截构造点：把 session / smoother 记进弱引用表
# ---------------------------------------------------------------------------

class _Recorder:
    """记录 `_frames` 内部造出来的会话与平滑器（弱引用，不延长生命周期）。

    同时用 `threading.Event` 与"创建次数"两个计数交叉验证："这个循环到底新建了几次
    会话"（= 切曲/重标次数）是解释后面曲线的前提，不能靠猜。
    """

    def __init__(self) -> None:
        self.sessions: list = []       # weakref.ref
        self.smoothers: list = []      # weakref.ref
        self.sessions_created = 0
        self.smoothers_created = 0

    # -- 读 ---------------------------------------------------------------
    def live_session(self):
        return _last_alive(self.sessions)

    def live_smoother(self):
        return _last_alive(self.smoothers)

    def alive_counts(self) -> tuple[int, int]:
        return (_alive(self.sessions), _alive(self.smoothers))

    # -- 写 ---------------------------------------------------------------
    def note_session(self, session) -> None:
        import weakref

        self.sessions_created += 1
        self.sessions.append(weakref.ref(session))

    def note_smoother(self, smoother) -> None:
        import weakref

        self.smoothers_created += 1
        self.smoothers.append(weakref.ref(smoother))


def _alive(refs: list) -> int:
    return sum(1 for ref in refs if ref() is not None)


def _last_alive(refs: list):
    for ref in reversed(refs):
        obj = ref()
        if obj is not None:
            return obj
    return None


@contextmanager
def _recorded_construction(module, recorder: _Recorder):
    """在 `module` 的命名空间里替换 `PianoSession` / `VisionSmoother` 的构造点。

    `_frames` 用的是模块级名字，所以换掉模块属性就能拦到——不需要改 App 的代码，
    也不需要把两个局部变量提成属性（那才是真正会改行为的事）。
    """
    original_session = module.PianoSession
    original_smoother = module.VisionSmoother

    def session_factory(*args, **kwargs):
        session = original_session(*args, **kwargs)
        recorder.note_session(session)
        return session

    def smoother_factory(*args, **kwargs):
        smoother = original_smoother(*args, **kwargs)
        recorder.note_smoother(smoother)
        return smoother

    module.PianoSession = session_factory
    module.VisionSmoother = smoother_factory
    try:
        yield recorder
    finally:
        module.PianoSession = original_session
        module.VisionSmoother = original_smoother


# ---------------------------------------------------------------------------
# 状态表：每个容器的实测长度与它的代码上限
# ---------------------------------------------------------------------------

def _entry(container, cap: int | None, why: str, *, size=None) -> dict:
    """一条状态表读数：实测长度、代码上限、上限的理由。"""
    if size is not None:
        count = int(size)
    else:
        try:
            count = len(container)
        except TypeError:
            count = 0
    return {"n": count, "cap": None if cap is None else int(cap), "cap_why": why}


def _state_tables(recorder: _Recorder, camera, taps_seen: int) -> dict:
    """把"跑久了会不会越积越多"的那些表全部量一遍。

    每个上限都不是猜的，都能指回构造它的那一行：
    - `detector.trackers`：`(槽位或手别, 手指)` 为键（`tap_detector._get_tracker`）。
      槽位只有 `h0`/`h1`（`hands.py`: `slot=f"h{index}"`），手别只有 Left/Right，
      所以上限 = 2 × 启用手指数。
    - `detector.last_tap_time`：键是琴键号，上限 = 键数（25）。
    - `session.last_tip_key`：键是 `(手 key, 手指)`，上限 = 2 × 5 指。
    - `depth.window`：`deque(maxlen=stats_window)`，那个 maxlen 就是上限。
    - `depth.state/last_t/palm_ok/seen_at/last_palm/sign`：键是 `(手, 指)` 或手，同上。
    - `depth.baseline.fingers`：逐指零点，键 `(手, 指)`；`samples` 是**按时间**裁剪的
      队列（`_trim`），所以它的上限是"窗口内的帧数"，不是常数——单独报总样本数。
    - `judge.judged`：已判音符 id 集合，上限 = 谱面音符数（换曲即换一个 judge）。
    - `smoother.filters/history/prev/last_t`：键是 `hand_key`，上限 = 手数上限。
    - `camera.taps`：摄像头线程 → 界面线程的敲击队列，界面每帧 `poll_camera` 排空
      （`game_window.py` 的 while 循环）；这里报"还没被取走的条数"，上限给 `None`
      并在结论里说明"由消费方每帧排空"。
    """
    tables: dict[str, dict] = {}
    session = recorder.live_session()
    smoother = recorder.live_smoother()
    if session is not None:
        detector = session.detector
        finger_cap = 2 * len(getattr(detector._config, "active_fingers", ()) or ())
        tables["detector.trackers"] = _entry(detector._trackers, finger_cap,
                                             "2 只手 × 启用手指数")
        tables["detector.last_tap_time"] = _entry(detector._last_tap_time, 25,
                                                  "键数（每个键一条冷却记录）")
        tables["session.last_tip_key"] = _entry(session._last_tip_key, 2 * 5,
                                                "2 只手 × 5 指")
        depth = session._depth
        tables["depth.window"] = _entry(depth._window, depth._window.maxlen,
                                        "deque maxlen = world_depth_stats_window")
        for name in ("_state", "_last_t", "_palm_ok", "_seen_at", "_last_palm"):
            tables[f"depth.{name.lstrip('_')}"] = _entry(getattr(depth, name), 10,
                                                         "2 只手 × 5 指")
        tables["depth.sign"] = _entry(depth.sign, 2, "每只手一个符号")
        baseline = depth.baseline
        if baseline is None:
            tables["depth.baseline.fingers"] = {"n": 0, "cap": 10,
                                                "cap_why": "逐指零点（本局未启用）",
                                                "samples": 0}
        else:
            samples = sum(len(state.samples) for state in baseline._fingers.values())
            tables["depth.baseline.fingers"] = {
                "n": len(baseline._fingers), "cap": 10, "cap_why": "2 只手 × 5 指",
                "samples": int(samples),
                "window_s": float(baseline.window_s),
            }
        tables["judge.judged"] = _entry(session.judge._judged,
                                        len(session.judge.track.notes) or 0,
                                        "谱面音符数（换曲 = 新 judge）")
    if smoother is not None:
        # `VisionSmoother` 是"掉点处理 + 平滑"的组合壳，按手记忆的那些表在里层
        # `LandmarkSmoother` 上（`smooth.py`：`self.smoother = LandmarkSmoother(...)`）。
        inner = getattr(smoother, "smoother", smoother)
        tables["smoother.filters"] = _entry(inner._filters, 4, "h0/h1/Left/Right 四个 key")
        tables["smoother.history"] = _entry(inner._history, 4, "同上")
        tables["smoother.prev"] = _entry(inner._prev, 4, "同上")
        tables["smoother.last_t"] = _entry(inner._last_t, 4, "同上")
        tables["smoother.hold_hands"] = _entry(
            getattr(getattr(smoother, "dropout", None), "_last", None), 2,
            "掉点保持最多记住一帧的两只手")
        lengths = [len(item) for table in inner._history.values() for item in table]
        tables["smoother.history_frames"] = {
            "n": int(max(lengths) if lengths else 0),
            "cap": int(max(inner.median_window, inner.thumb_median_window)),
            "cap_why": "每条 deque 的 maxlen = median_window",
        }
    taps_queued = camera.taps.qsize() if camera is not None else 0
    tables["camera.taps(queued)"] = {"n": int(taps_queued), "cap": None,
                                     "cap_why": "由界面每帧 poll_camera 排空（不设上限）",
                                     "drained": int(taps_seen)}
    return tables


def _table_growth(state_samples: list) -> tuple[list[str], dict]:
    """每个状态表的峰值，以及它**在同一个样本里**是否超出了自己的上限。

    上限是逐样本比的，不能拿"第一次看到的那个 cap"当全局常量——`judge.judged` 的上限
    就是"这一局的谱面音符数"，换曲就变（66 首 vs 107 首）。用第一个样本的 cap 去比
    后面的样本，会凭空造出一个越界（第 16 轮第一次跑就是这么误报的，见 §34.4）。
    """
    over: list[str] = []
    peak: dict[str, dict] = {}
    for sample in state_samples:
        for name, entry in (sample.get("session") or {}).items():
            count = int(entry.get("n") or 0)
            cap = entry.get("cap")
            record = peak.setdefault(name, {"max": 0, "cap": None, "cap_at_max": None,
                                            "worst_over": 0, "cap_why": entry.get("cap_why", "")})
            if count > record["max"]:
                record["max"] = count
                record["cap_at_max"] = cap
            if cap is not None:
                record["worst_over"] = max(record["worst_over"], count - int(cap))
                record["cap"] = int(cap) if record["cap"] is None else max(record["cap"], int(cap))
    for name, record in peak.items():
        if record["worst_over"] > 0:
            over.append(name)
    return over, peak


# ---------------------------------------------------------------------------
# 趋势：最小二乘斜率 + t 值
# ---------------------------------------------------------------------------

def _fit(xs: list[float], ys: list[float]) -> dict:
    """一元最小二乘：返回斜率、截距、斜率标准误、t 值、R²。

    不引 scipy（发布运行时里没有）。n < 3 时不给 t（那一刻还判断不了）。
    """
    n = len(xs)
    if n < 3:
        return {"n": n, "slope": 0.0, "intercept": ys[0] if ys else 0.0,
                "se": None, "t": None, "r2": None}
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    if sxx <= 0:
        return {"n": n, "slope": 0.0, "intercept": mean_y, "se": None, "t": None, "r2": None}
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    residuals = [y - (intercept + slope * x) for x, y in zip(xs, ys)]
    rss = sum(r * r for r in residuals)
    tss = sum((y - mean_y) ** 2 for y in ys)
    r2 = 1.0 - rss / tss if tss > 0 else (1.0 if rss == 0 else 0.0)
    se = math.sqrt(rss / (n - 2) / sxx) if n > 2 and sxx > 0 else None
    if se is None:
        t_value = None
    elif se == 0.0:
        # 残差恰好为 0（完全线性）：t 趋近无穷，这里钳到上限 99，而不是给 None——
        # 给 None 会把"最像泄漏的曲线"判成"判断不了"，方向正好反了。
        t_value = 99.0 if slope != 0 else 0.0
    else:
        t_value = slope / se
    return {"n": n, "slope": slope, "intercept": intercept, "se": se,
            "t": t_value, "r2": r2}


def _series(samples: list, path: tuple[str, ...]) -> list[float] | None:
    """从样本里抽出某个数值序列（None 值整点跳过）。"""
    values: list[float] = []
    for sample in samples:
        node = sample
        for key in path:
            if not isinstance(node, dict) or key not in node:
                node = None
                break
            node = node[key]
        if node is None:
            continue
        values.append(float(node))
    return values or None


def _trend(samples: list, path: tuple[str, ...], *, unit: str,
           margin: float | None = None) -> dict:
    """对一条序列做趋势判断：斜率（每分钟）、单调性、显著性与"够不够算泄漏"。

    三层判据，缺一不可，这是本轮"不把抖动说成泄漏"的代价：
    1. 斜率 > 0；
    2. `t >= T_CRITICAL`（统计显著，不是运气）；
    3. **单调**（去掉预热后每一步都不下降）——GC 锯齿、分配器的 arena 复用都会让
       一条"其实有界"的曲线拟合出正斜率，但不会让它单调；
    4. 终点 − 起点 ≥ `margin`（量级门槛：10 分钟涨 0.2MB 不值得叫泄漏）。
    `unbounded` 就是四条全过。`margin is None` 表示这一行**只做参考、不参与判定**
    （分配块数与线程数就属于这种：前者是 tracemalloc 的粗代理，后者按"必须恒定"单独判）。
    """
    xs: list[float] = []
    ys: list[float] = []
    for sample in samples:
        node = sample
        for key in path:
            if not isinstance(node, dict) or key not in node:
                node = None
                break
            node = node[key]
        if node is None:
            continue
        xs.append(float(sample["minutes"]))
        ys.append(float(node))
    fit = _fit(xs, ys)
    monotone = all(b >= a for a, b in zip(ys, ys[1:])) if len(ys) > 1 else True
    growth = (ys[-1] - ys[0]) if ys else 0.0
    significant = (fit["t"] is not None and fit["slope"] > 0
                   and fit["t"] >= T_CRITICAL)
    unbounded = bool(significant and monotone and margin is not None
                     and growth >= float(margin))
    return {
        "unit": unit,
        "n": len(ys),
        "first": ys[0] if ys else None,
        "last": ys[-1] if ys else None,
        "min": min(ys) if ys else None,
        "max": max(ys) if ys else None,
        "growth": round(growth, 4),
        "margin": margin,
        "slope_per_min": round(fit["slope"], 4),
        "t": None if fit["t"] is None else round(fit["t"], 2),
        "r2": None if fit["r2"] is None else round(fit["r2"], 3),
        "monotone": monotone,
        "significant": bool(significant),
        "unbounded": unbounded,
    }


# ---------------------------------------------------------------------------
# 采样
# ---------------------------------------------------------------------------

def _sample(*, index: int, started: float, metrics: _ProcessMetrics,
            recorder: _Recorder, camera, source: _LoopSource, sink,
            taps_seen: int, events_seen: int, memory_stats, label: str = "") -> dict:
    """采一次样。先 `gc.collect()`：剩下的才是活着的对象（见模块头）。"""
    wall = time.monotonic() - started
    collected = gc.collect()
    current = peak = None
    if memory_stats:
        current, peak = tracemalloc.get_traced_memory()
    threads = threading.enumerate()
    names: dict[str, int] = {}
    for thread in threads:
        names[thread.name] = names.get(thread.name, 0) + 1
    process = metrics.sample()
    session = recorder.live_session()
    snapshot = {
        "label": label,
        "index": int(index),
        "wall_s": round(wall, 2),
        "minutes": round(wall / 60.0, 3),
        "frames": int(source.frames),
        "loops": int(source.loops),
        "memory": {
            "tracemalloc_mb": None if current is None else round(current / 1048576.0, 2),
            "tracemalloc_peak_mb": None if peak is None else round(peak / 1048576.0, 2),
            "rss_mb": process["rss_mb"],
            "rss_peak_mb": process["rss_peak_mb"],
            "alloc_blocks": int(sys.getallocatedblocks()),
        },
        "objects": len(gc.get_objects()),
        "gc_collected": int(collected),
        "threads": {"count": len(threads), "names": names},
        "handles": process["handles"],
        "session": _state_tables(recorder, camera, taps_seen),
        "app": {
            "sessions_created": int(recorder.sessions_created),
            "smoothers_created": int(recorder.smoothers_created),
            "sessions_alive": int(recorder.alive_counts()[0]),
            "smoothers_alive": int(recorder.alive_counts()[1]),
            "calibrated": bool(getattr(camera.snapshot, "calibrated", False)),
            "notes_sent": int(getattr(sink, "sent", 0)),
            "taps_seen": int(taps_seen),
            "events_seen": int(events_seen),
            "has_session": session is not None,
        },
    }
    return snapshot


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------

def _songs(config: dict) -> list:
    """切曲用的两首内置曲（`assets/charts/*.mid`）。缺文件就空着，不影响浸泡。"""
    from src.app.song_library import song_from_track
    from src.core.audio.midi import load as load_midi

    out = []
    for name in ("minuet.mid", "ode.mid"):
        path = ROOT / "assets" / "charts" / name
        if not path.is_file():
            continue
        try:
            out.append(song_from_track(load_midi(path), name.removesuffix(".mid")))
        except Exception:  # noqa: BLE001 - 曲库坏了不该让浸泡跑不起来
            continue
    return out


def run(minutes: float = 10.0, *, video: Path | None = None, interval_s: float = DEFAULT_INTERVAL_S,
        warmup_s: float = DEFAULT_WARMUP_S, round_s: float = DEFAULT_ROUND_S,
        recalib_s: float = DEFAULT_RECALIB_S, realtime: bool = True,
        trace_memory: bool = True, out: Path = DEFAULT_OUT,
        progress: bool = True) -> dict:
    """跑一次浸泡，返回要写进 `_output/soak.json` 的内容。

    `minutes` 是**墙钟分钟**（实时节奏下就等于用户连续弹的时长）。到点后停摄像头线程、
    关回放源、再采一次"关掉之后"的样——那次读数单独标 `after_stop`，用来说明
    "退出时释放了什么"。
    """
    from src.app import camera_play
    from src.core.vision.hands import HandTracker

    video_path = Path(video) if video is not None else _default_video()
    if video_path is None:
        raise RuntimeError("_output/ 下没有 taps_*.mp4 录屏，无法回放浸泡")
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    # 逐帧日志会盖掉摘要，而且它自己会往 stdout 写几十万行。
    config["debug_taps"] = False
    # 兜底：这一路传 mic=None 已经绕开麦克风，这里再把开关置 false，
    # 免得以后有人改了 `from_config` 的默认值，浸泡悄悄去开麦。
    config = dict(config)
    config["mic"] = dict(config.get("mic") or {}, enabled=False)
    songs = _songs(config)

    metrics = _ProcessMetrics()
    recorder = _Recorder()
    source = _LoopSource(video_path, fps=float((config.get("camera") or {}).get("target_fps", 30)),
                         realtime=realtime)
    camera = camera_play.CameraPlay(config, MODEL, on_note=None)
    clock = camera_play._VisionClock()
    sink = camera_play._NoteSink(clock, None)   # on_note=None：一个音符都不出声
    tracker = HandTracker(
        model_path=str(MODEL), mirror=False,
        swap_handedness=bool((config.get("camera") or {}).get("swap_handedness", False)),
        num_hands=int((config.get("camera") or {}).get("num_hands", 2)),
        min_hand_detection_confidence=float(
            (config.get("camera") or {}).get("min_hand_detection_confidence", 0.4)),
        min_hand_presence_confidence=float(
            (config.get("camera") or {}).get("min_hand_presence_confidence", 0.4)),
        min_tracking_confidence=float(
            (config.get("camera") or {}).get("min_tracking_confidence", 0.55)),
    )

    if trace_memory:
        tracemalloc.start(1)
    samples: list[dict] = []
    taps_seen = 0
    events_seen = 0
    commands_sent = {"calibrate": 0, "round": 0}
    started = time.monotonic()
    next_sample = 0.0
    next_round = float(round_s)
    next_recalib = float(recalib_s)
    pending: list[tuple[float, str]] = [(0.0, "calibrate")]
    duration = max(0.0, float(minutes) * 60.0)
    failure = ""
    # 重标定守候：None = 没在等；否则 (下次检查时刻, 已尝试次数)。
    calib_watch: tuple[float, int] | None = (0.0, 1)
    calib_retries = 0
    calib_failures = 0

    def _log(message: str) -> None:
        if progress:
            print(message, flush=True)

    with _recorded_construction(camera_play, recorder), tracker:
        # 摄像头线程是怎么起的，这里就怎么起：App 里是 `Thread(target=self._run)`，
        # 而 `_run` 里除了开摄像头就是调 `_frames`。这里只把那两步拆开——设备换成回放源。
        worker = threading.Thread(target=_drive, name="soak-camera",
                                  args=(camera, source, tracker, clock, sink), daemon=True)
        worker.start()
        _log(f"[soak] 回放 {video_path.name}（{source.fps:.0f}fps，"
             f"{'实时' if realtime else '全速'}）→ {duration / 60:.1f} 分钟")
        try:
            while True:
                elapsed = time.monotonic() - started
                # 排空敲击队列：App 里由界面每帧 poll_camera 做（game_window.py），
                # 无头浸泡里这一步必须自己来，否则测的是"没人取"的队列。
                while True:
                    try:
                        camera.taps.get_nowait()
                        taps_seen += 1
                    except Exception:  # noqa: BLE001 - queue.Empty
                        break
                events_seen = max(events_seen, int(getattr(sink, "sent", 0)))
                # 排期：重标定 → 等标定采集 → 再切曲（重标定会把谱面一起清掉）。
                if elapsed >= next_recalib:
                    pending.append((0.0, "calibrate"))
                    pending.append((CALIB_SETTLE_S, "round"))
                    next_recalib += float(recalib_s)
                if elapsed >= next_round:
                    pending.append((0.0, "round"))
                    next_round += float(round_s)
                for due, command in list(pending):
                    if elapsed < due:
                        continue
                    pending.remove((due, command))
                    if command == "calibrate":
                        camera.commands.put(("calibrate", None))
                        calib_watch = (elapsed + CALIB_RETRY_S, 1)
                    else:
                        camera.commands.put(("round", songs[commands_sent["round"] % len(songs)]
                                             if songs else None))
                    commands_sent[command] += 1
                # 重标定守候：超时还没标定成功就再发一次（最多 CALIB_RETRY_MAX 次）。
                if calib_watch is not None and elapsed >= calib_watch[0]:
                    if getattr(camera.snapshot, "calibrated", False):
                        calib_watch = None
                    elif calib_watch[1] < CALIB_RETRY_MAX:
                        camera.commands.put(("calibrate", None))
                        calib_watch = (elapsed + CALIB_RETRY_S, calib_watch[1] + 1)
                        calib_retries += 1
                    else:
                        calib_failures += 1
                        calib_watch = None
                if elapsed >= next_sample:
                    snapshot = _sample(index=len(samples), started=started, metrics=metrics,
                                       recorder=recorder, camera=camera, source=source, sink=sink,
                                       taps_seen=taps_seen, events_seen=events_seen,
                                       memory_stats=trace_memory)
                    samples.append(snapshot)
                    _log(f"[soak] {snapshot['minutes']:5.1f} min | "
                         f"tm {_fmt(snapshot['memory']['tracemalloc_mb'])}MB "
                         f"rss {_fmt(snapshot['memory']['rss_mb'])}MB "
                         f"obj {snapshot['objects']} thr {snapshot['threads']['count']} "
                         f"hnd {_fmt(snapshot['handles'])} "
                         f"frames {snapshot['frames']} "
                         f"rounds {commands_sent['round']} "
                         f"recalib {commands_sent['calibrate']}")
                    next_sample += float(interval_s)
                    _checkpoint(out, samples, started, source, commands_sent, failure)
                if elapsed >= duration or not worker.is_alive():
                    if not worker.is_alive():
                        failure = "摄像头线程提前退出"
                    break
                time.sleep(min(0.2, max(0.02, next_sample - elapsed)))
        except KeyboardInterrupt:
            # 半路 Ctrl-C：已经采到的样本照样出报告，标一句"提前结束"。
            # 30 分钟的浸泡不该因为"最后少跑两分钟"就一个数字都留不下。
            failure = failure or "被 Ctrl-C 提前结束（%.1f 分钟）" % ((time.monotonic() - started) / 60.0)
        finally:
            camera.stop_event.set()
            worker.join(timeout=10.0)
            source.close()
            stopped = _sample(index=len(samples), started=started, metrics=metrics,
                              recorder=recorder, camera=camera, source=source, sink=sink,
                              taps_seen=taps_seen, events_seen=events_seen,
                              memory_stats=trace_memory, label="after_stop")
            samples.append(stopped)
            if trace_memory:
                tracemalloc.stop()

    report = _build_report(
        video=video_path, minutes=minutes, interval_s=interval_s, warmup_s=warmup_s,
        round_s=round_s, recalib_s=recalib_s, realtime=realtime, trace_memory=trace_memory,
        samples=samples, metrics=metrics, source=source, recorder=recorder,
        commands=commands_sent, sink=sink, taps_seen=taps_seen, failure=failure,
        songs=len(songs), calib_retries=calib_retries, calib_failures=calib_failures,
    )
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _checkpoint(out: Path, samples: list, started: float, source: "_LoopSource",
                commands: dict, failure: str) -> None:
    """每采到一个点就把样本落一次盘：半路被打断也留得下曲线。"""
    path = Path(out).with_suffix(".partial.json")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "tool": "soak",
            "partial": True,
            "note": "跑到一半的样本；正常结束后以 soak.json 为准",
            "minutes_elapsed": round((time.monotonic() - started) / 60.0, 2),
            "frames": int(source.frames),
            "commands": dict(commands),
            "failure": failure,
            "samples": samples,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _drive(camera, source, tracker, clock, sink) -> None:
    """摄像头线程里的那一段：`CameraPlay._run` 去掉"开设备"，只留逐帧循环。"""
    try:
        camera._frames(source, tracker, clock, sink, None)
    except Exception as exc:  # noqa: BLE001 - 线程里的异常要靠主循环报出来
        print(f"[soak] 摄像头线程退出：{type(exc).__name__}: {exc}", flush=True)


def _default_video() -> Path | None:
    videos = sorted(OUT_DIR.glob("taps_*.mp4"), key=lambda path: path.stat().st_size,
                    reverse=True)
    return videos[0] if videos else None


def _fmt(value) -> str:
    return "—" if value is None else f"{value:.1f}" if isinstance(value, float) else str(value)


# ---------------------------------------------------------------------------
# 报告：样本 → 三问三答
# ---------------------------------------------------------------------------

TREND_PATHS = (
    ("memory.tracemalloc_mb", "tracemalloc 当前值", "MB", 1.0),
    ("memory.rss_mb", "进程 RSS", "MB", 8.0),
    ("memory.alloc_blocks", "分配块数", "块", None),
    ("objects", "gc 对象数", "个", 2000.0),
    ("handles", "进程句柄数", "个", 16.0),
    ("threads.count", "线程数", "个", None),
)


def _windows(samples: list[dict], warmup_s: float) -> tuple[list[dict], str]:
    """趋势用的样本：丢掉预热段（一次性分配）与"关掉之后"那一取样。"""
    kept = [item for item in samples if item["wall_s"] >= warmup_s and item["label"] != "after_stop"]
    note = ("预热期（前 %.0fs）不计入斜率：mediapipe 建图、numpy/cv2 第一批缓存的分配"
            "都在那一段里，算进来会把启动读成泄漏" % warmup_s)
    if len(kept) < 3:
        kept = [item for item in samples if item["label"] != "after_stop"]
        note = ("本次运行短于预热期 + 3 个采样点，斜率用了全部样本（%d 个）；"
                "这个数字只够当冒烟看" % len(kept))
    return kept, note


def _build_report(*, video: Path, minutes: float, interval_s: float, warmup_s: float,
                  round_s: float, recalib_s: float, realtime: bool, trace_memory: bool,
                  samples: list[dict], metrics: _ProcessMetrics, source: _LoopSource,
                  recorder: _Recorder, commands: dict, sink, taps_seen: int,
                  failure: str, songs: int, calib_retries: int = 0,
                  calib_failures: int = 0) -> dict:
    kept, note = _windows(samples, warmup_s)
    trend = {name: _trend(kept, tuple(path.split(".")), unit=unit, margin=margin)
             for path, name, unit, margin in TREND_PATHS}
    over_cap, peak_tables = _table_growth([item for item in samples
                                           if item["label"] != "after_stop"])

    # 起点 / 中点 / 终点：按"夹住的中点"取，样本奇数时正好是中间那一个。
    middle = kept[len(kept) // 2] if kept else (samples[0] if samples else None)
    picked = {"start": kept[0] if kept else None, "mid": middle,
              "end": kept[-1] if kept else None,
              "after_stop": next((item for item in reversed(samples)
                                  if item["label"] == "after_stop"), None)}

    def _brief(sample):
        if sample is None:
            return None
        return {
            "label": sample["label"], "minutes": sample["minutes"],
            "frames": sample["frames"],
            "tracemalloc_mb": sample["memory"]["tracemalloc_mb"],
            "rss_mb": sample["memory"]["rss_mb"],
            "alloc_blocks": sample["memory"]["alloc_blocks"],
            "objects": sample["objects"],
            "threads": sample["threads"]["count"],
            "handles": sample["handles"],
            "notes_sent": sample["app"]["notes_sent"],
            "sessions_created": sample["app"]["sessions_created"],
        }

    thread_counts = [item["threads"]["count"] for item in kept]
    thread_names = kept[-1]["threads"]["names"] if kept else {}
    leaks = [name for name, item in trend.items() if item["unbounded"]]
    # 线程数不是"不涨"就算好：它必须**恒定**（少了是线程死了，多了是漏了）。
    threads_constant = len(set(thread_counts)) <= 1
    # 句柄/线程不设"显著"以外的宽容：句柄数单调增就是泄漏，哪怕只有几十个/分钟。
    growth_sentences: list[str] = []

    memory = trend["tracemalloc 当前值"]
    rss = trend["进程 RSS"]
    handles = trend["进程句柄数"]
    verdict = "stable"
    if leaks or over_cap or not threads_constant or failure:
        verdict = "leak_suspected" if (leaks or over_cap) else "unstable"

    coverage = {
        "frames": int(source.frames), "video_loops": int(source.loops),
        "video_reopen_failures": int(source.reopens_failed),
        "song_switches": int(commands.get("round", 0)),
        "recalibrations": int(commands.get("calibrate", 0)),
        "recalibration_retries": int(calib_retries),
        "recalibration_gave_up": int(calib_failures),
        "samples_with_session": int(sum(1 for item in samples
                                        if item["app"]["has_session"]
                                        and item["label"] != "after_stop")),
        "samples_counted": int(sum(1 for item in samples
                                   if item["label"] != "after_stop")),
        "songs_available": int(songs),
        "sessions_created": int(recorder.sessions_created),
        "smoothers_created": int(recorder.smoothers_created),
        "sessions_alive_at_end": int(recorder.alive_counts()[0]),
        "notes_sent": int(getattr(sink, "sent", 0)),
        "taps_drained": int(taps_seen),
    }
    if coverage["frames"] <= 0:
        growth_sentences.append("一帧都没跑起来：这条结论无效")

    report = {
        "tool": "soak",
        "deterministic": False,
        "deterministic_note": (
            "计数类字段（帧数、切曲/重标次数、容器 n 与 cap）可复核；趋势与内存绝对值"
            "测的是这台机器这一次的运行，换机器/换时段会不同，只承诺「这一次」"),
        "mode": "app",
        "mode_note": "跑的是 App 的 CameraPlay._frames 循环（设备换成回放源），不是另写的管线",
        "video": {"name": video.name, "fps": source.fps, "realtime": bool(realtime)},
        "plan": {"minutes": float(minutes), "interval_s": float(interval_s),
                 "warmup_s": float(warmup_s), "round_s": float(round_s),
                 "recalib_s": float(recalib_s), "tracemalloc": bool(trace_memory)},
        "process_metrics": {"available": bool(metrics.available), "note": metrics.note},
        "failure": failure,
        "coverage": coverage,
        "samples": samples,
        "windows": {name: _brief(item) for name, item in picked.items()},
        "trend": trend,
        "trend_note": note,
        "trend_critical_t": T_CRITICAL,
        "state_tables": {
            "peak": {name: record for name, record in sorted(peak_tables.items())},
            "over_cap": over_cap,
        },
        "conclusion": {
            "verdict": verdict,
            "q1_memory": _q1_sentence(memory, rss),
            "q2_threads_handles": _q2_sentence(thread_counts, thread_names, handles),
            "q3_state": _q3_sentence(len(peak_tables), over_cap),
            "leaks": leaks + [f"state_tables:{name}" for name in over_cap],
            "extra": growth_sentences,
        },
    }
    return report


def _q1_sentence(memory: dict, rss: dict) -> str:
    def _range(item):
        return (f"{_fmt(item['first'])} → {_fmt(item['last'])} "
                f"（斜率 {item['slope_per_min']:+.3f} {item['unit']}/min，"
                f"t={_fmt(item['t'])}，R²={_fmt(item['r2'])}）"
                f"{'，单调上升' if item['monotone'] and item['slope_per_min'] > 0 else ''}")

    head = "内存无界增长" if (memory["unbounded"] or rss["unbounded"]) else "内存没有无界增长"
    return (f"{head}：tracemalloc {_range(memory)}；RSS {_range(rss)}。"
            f"判据：斜率 > 0、t ≥ {T_CRITICAL}（约 95%，n={memory['n']}）、单调、"
            f"且终点−起点 ≥ 门槛（tracemalloc {_fmt(memory['margin'])}MB / "
            f"RSS {_fmt(rss['margin'])}MB）。")


def _q2_sentence(counts: list[int], names: dict, handles: dict) -> str:
    constant = "线程数恒定 %d" % counts[0] if counts and len(set(counts)) == 1 else (
        "线程数在 %s 之间变化" % sorted(set(counts)))
    name_text = "、".join(f"{name}×{count}" for name, count in sorted(names.items()))
    leak = "句柄单调上升（泄漏）" if handles["unbounded"] else "句柄数没有上升趋势"
    return (f"{constant}（{name_text}）；{leak}："
            f"{_fmt(handles['first'])} → {_fmt(handles['last'])} "
            f"（斜率 {handles['slope_per_min']:+.3f} 个/min，t={_fmt(handles['t'])}）。")


def _q3_sentence(count: int, over: list[str]) -> str:
    if over:
        return (f"{count} 个状态表里有 {len(over)} 个超过代码上限：{ '、'.join(over) }——"
                "这就是无界的那个")
    return (f"{count} 个状态表全部 ≤ 各自的代码上限（实测最大值与上限见 state_tables.peak）："
            "重标定与切曲把旧会话整个丢掉重建，没有叠加。"
            "上限不是常量，是每个容器自己的构造参数（deque maxlen / 键数 / 谱面音符数）")


def render(report: dict) -> str:
    """一张能在终端里对账的结论表。"""
    lines: list[str] = []
    windows = report["windows"]
    trend = report["trend"]
    plan = report["plan"]
    cover = report["coverage"]
    lines.append("=" * 78)
    lines.append(f"浸泡结论（{report['video']['name']}，{plan['minutes']:.1f} 分钟，"
                 f"{cover['frames']} 帧，{cover['song_switches']} 次切曲，"
                 f"{cover['recalibrations']} 次重标定）")
    lines.append("=" * 78)
    header = f"{'采样点':<10}{'分钟':>7}{'tracemalloc':>14}{'RSS':>10}{'对象数':>10}{'线程':>6}{'句柄':>7}"
    lines.append(header)
    for name in ("start", "mid", "end", "after_stop"):
        item = windows.get(name)
        if item is None:
            continue
        lines.append(
            f"{name:<10}{item['minutes']:>7.1f}"
            f"{_fmt(item['tracemalloc_mb']):>12}MB"
            f"{_fmt(item['rss_mb']):>8}MB"
            f"{item['objects']:>10}"
            f"{item['threads']:>6}"
            f"{_fmt(item['handles']):>7}")
    lines.append("-" * 78)
    lines.append(f"{'指标':<16}{'起点':>10}{'终点':>10}{'斜率/min':>12}{'t':>8}{'单调':>6}"
                 f"{'门槛':>8}  无界")
    for _path, label, _unit, margin in TREND_PATHS:
        item = trend[label]
        verdict = "是" if item["unbounded"] else ("否" if item["significant"] else "—")
        limit = "—" if margin is None else f"{margin:g}"
        lines.append(f"{label:<16}{_fmt(item['first']):>10}{_fmt(item['last']):>10}"
                     f"{item['slope_per_min']:>+12.3f}{_fmt(item['t']):>8}"
                     f"{('是' if item['monotone'] else '否'):>6}"
                     f"{limit:>8}  {verdict}")
    lines.append("-" * 78)
    conclusion = report["conclusion"]
    lines.append(f"[结论] {conclusion['verdict']}")
    lines.append(f"  ① 内存：{conclusion['q1_memory']}")
    lines.append(f"  ② 线程/句柄：{conclusion['q2_threads_handles']}")
    lines.append(f"  ③ 状态表：{conclusion['q3_state']}")
    if report["failure"]:
        lines.append(f"  !! 失败：{report['failure']}")
    lines.append(f"  趋势口径：{report['trend_note']}")
    lines.append(f"  进程读数：{report['process_metrics']['note']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="长时浸泡：回放录屏跑 N 分钟，看内存/线程/句柄/状态表")
    parser.add_argument("--minutes", type=float, default=10.0, help="浸泡时长（墙钟分钟，默认 10）")
    parser.add_argument("--video", type=Path, default=None, help="回放用的录屏（默认 _output 里最大的一份）")
    parser.add_argument("--interval-s", type=float, default=DEFAULT_INTERVAL_S, help="采样间隔（默认 30s）")
    parser.add_argument("--warmup-s", type=float, default=DEFAULT_WARMUP_S, help="预热时长，不计入斜率（默认 60s）")
    parser.add_argument("--round-s", type=float, default=DEFAULT_ROUND_S, help="每隔多久切一次曲（默认 40s）")
    parser.add_argument("--recalib-s", type=float, default=DEFAULT_RECALIB_S, help="每隔多久重标定一次（默认 120s）")
    parser.add_argument("--no-realtime", action="store_true", help="不按 30fps 墙钟节奏（全速跑，速度统计会失真）")
    parser.add_argument("--no-tracemalloc", action="store_true", help="关掉 tracemalloc（少一层开销，就没有 Python 侧归因）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="JSON 输出路径")
    args = parser.parse_args(argv)
    report = run(minutes=args.minutes, video=args.video, interval_s=args.interval_s,
                 warmup_s=args.warmup_s, round_s=args.round_s, recalib_s=args.recalib_s,
                 realtime=not args.no_realtime, trace_memory=not args.no_tracemalloc,
                 out=args.out)
    print()
    print(render(report))
    print(f"\n产物：{args.out}")
    if report["failure"]:
        return 1
    return 0 if report["conclusion"]["verdict"] != "leak_suspected" else 2


if __name__ == "__main__":
    raise SystemExit(main())

