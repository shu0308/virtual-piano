"""摄像头采集：独立读帧线程 + 只保留最新帧。

为什么不是「按需逐帧读」：
    OpenCV 的 VideoCapture 内部有 3–5 帧缓冲。如果推理比读帧慢，
    缓冲会越堆越多，延迟随时间线性增长——画面看着正常，判定却一直偏晚。
    所以这里读帧与推理解耦：读者只往一个"最新帧槽"里写，推理慢了就丢帧。

时间戳：
    构造函数接收 `now` 时钟函数。生产环境传 C 的 AudioClock.now（音频时钟，
    全系统唯一时间源）；单测里传假时钟。**不要在模块内部调用 time.time()。**

打不开怎么办：
    “摄像头打不开”在真机上绝大多数不是设备没插好，而是**打开方式**不对：
    首选分辨率驱动不支持、MSMF 后端在这台机器上坏了、或设备被别的软件占着。
    所以 `CameraCapture.start()` 会按顺序试几种方式（见 `_plans`），
    每种都真读一帧才算成功，全部失败才抛 `CameraOpenError`，并把
    “试过哪些分辨率/后端 + 最后一条底层错误”一起带上——用户照着就能自救。
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

_CV2_HINT = (
    "需要 opencv-python：pip install opencv-python\n"
    "（只用到读帧与颜色转换，不需要 opencv-contrib）"
)

# DirectShow 兜底只在 Windows 上有意义；Linux 走 v4l，后端编号是另一套。
_WINDOWS = sys.platform.startswith("win")

# 每次“打开尝试”最多读几帧算它真的能用，以及重试间隔。
# 为什么不是 1 帧：不少免驱摄像头打开后的头一两帧会返回 False。
_PROBE_TRIES = 3
_PROBE_DELAY_S = 0.05

_NUMERALS = "①②③④⑤⑥"


@dataclass(frozen=True)
class OpenPlan:
    """一种“打开方式”：分辨率 + 后端。"""

    width: int
    height: int
    backend_name: str
    backend_id: int


@dataclass(frozen=True)
class OpenAttempt:
    """一次打开尝试的记录。

    失败时用它拼异常消息（要能回答“试过什么、最后错在哪”）；
    成功时也留一条，方便现场排查“画面为什么不是配置里的分辨率”。
    """

    order: int
    width: int
    height: int
    backend: str
    error: str = ""  # 空串表示这次尝试成功

    def describe(self) -> str:
        mark = (_NUMERALS[self.order - 1] if self.order <= len(_NUMERALS)
                else f"({self.order})")
        return f"{mark} {self.width}×{self.height}（{self.backend}）：{self.error}"


class CameraOpenError(RuntimeError):
    """摄像头打不开、或打开了却读不到帧（所有打开方式都试过之后才抛）。

    单独一个类型：上层要能区分“摄像头本身打不开”和其它链路异常——前者配
    可操作的中文提示（关掉占用的程序 / 换个序号），后者保留原始信息。
    仍是 RuntimeError 子类，原有的 except RuntimeError 不用改。
    """

    def __init__(self, message: str, index: int, attempts: list[OpenAttempt]) -> None:
        super().__init__(message)
        self.index = index
        self.attempts = attempts

    @property
    def last_error(self) -> str:
        """最后一条底层错误：给界面上“原始错误：…”那一行用。"""
        for attempt in reversed(self.attempts):
            if attempt.error:
                return attempt.error
        return ""


def _attempts_summary(index: int, attempts: list[OpenAttempt]) -> str:
    """拼出能直接给用户看的失败说明：试过哪些方式 + 最后一条底层错误。"""
    lines = [f"摄像头 {index} 打不开（已试 {len(attempts)} 种方式）："]
    lines.extend(attempt.describe() for attempt in attempts)
    if attempts and attempts[-1].error:
        lines.append(f"最后一条底层错误：{attempts[-1].error}")
    return "\n".join(lines)


class FrameSlot:
    """线程安全的单槽缓冲，后写入覆盖未被取走的帧。纯 Python，可单测。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._seq = 0
        self.dropped = 0

    def put(self, frame: np.ndarray, ts: float) -> None:
        with self._lock:
            if self._frame is not None:
                self.dropped += 1
            self._frame = frame
            self._ts = float(ts)
            self._seq += 1

    def get(self) -> tuple[np.ndarray, float] | None:
        """取走最新帧；没有新帧返回 None（调用方应跳过这一拍）。"""
        with self._lock:
            if self._frame is None:
                return None
            frame, ts = self._frame, self._ts
            self._frame = None
            return frame, ts

    def peek(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            if self._frame is None:
                return None
            return self._frame, self._ts

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq


class CameraCapture:
    """后台线程读摄像头，前台只取最新帧。

    用法::

        cam = CameraCapture(index=0, now=clock.now).start()
        try:
            item = cam.read()
            if item is None:      # 这一拍没有新帧
                continue
            frame, ts = item
        finally:
            cam.close()
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 60,
        mirror: bool = True,
        now: Callable[[], float] = time.monotonic,
        fallback_width: int | None = None,
        fallback_height: int | None = None,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        # 备用分辨率（配置里的 camera.fallback_width/height）：首选档位打不开时
        # 用它重试一次。没配就退化成“和首选一样”，等于不做这一步。
        self.fallback_width = int(fallback_width or width)
        self.fallback_height = int(fallback_height or height)
        self.target_fps = fps
        self.mirror = mirror
        self.now = now
        self.slot = FrameSlot()
        self._cap = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._frames = 0
        self._errors = 0
        # DSHOW 兜底只在 Windows 注册（Linux 上的后端编号是另一套）。
        self.dshow = _WINDOWS
        # 下面三项是“这台机器最后是怎么打开成功的”证据，给界面排查用。
        self.frame_size: tuple[int, int] | None = None  # 实际读到的画面尺寸
        self.backend = ""  # 生效的后端名
        self.open_attempts: list[OpenAttempt] = []

    # ---------------- 生命周期 ----------------

    def _plans(self, cv2) -> list[OpenPlan]:
        """按“代价从低到高”列出要试的打开方式。

        顺序有讲究：先用配置里的首选分辨率（多数机器一次就成），再用备用分辨率
        （不少免驱摄像头只认自己的原生档），最后才换后端——同一台机器 MSMF
        打不开、DSHOW 能开，是“摄像头打不开”最常见的成因。
        """
        plans = [OpenPlan(self.width, self.height, "默认后端", cv2.CAP_ANY)]
        if (self.fallback_width, self.fallback_height) != (self.width, self.height):
            plans.append(OpenPlan(self.fallback_width, self.fallback_height,
                                  "默认后端", cv2.CAP_ANY))
        if self.dshow and hasattr(cv2, "CAP_DSHOW"):
            plans.append(OpenPlan(self.width, self.height, "DirectShow", cv2.CAP_DSHOW))
        return plans

    def _open_once(self, cv2, plan: OpenPlan):
        """按一种方式打开并试读一帧，返回 (cap, frame, 错误描述)。

        必须真读一帧：Windows 的 MSMF 经常“isOpened() 为真但永远读不出画面”，
        只看 isOpened() 会把这种情况当成功，表现就是一片黑、过 3 秒才报错。
        """
        try:
            cap = cv2.VideoCapture(self.index, plan.backend_id)
        except Exception as exc:  # noqa: BLE001 - 个别版本遇到不认识的后端编号会直接抛
            return None, None, f"{type(exc).__name__}: {exc}"
        if not cap.isOpened():
            cap.release()
            return None, None, "打不开设备（isOpened=False）"
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, plan.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, plan.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 尽量让驱动少排队
        for _ in range(_PROBE_TRIES):
            ok, frame = cap.read()
            if ok and frame is not None and getattr(frame, "size", 0):
                return cap, frame, ""
            time.sleep(_PROBE_DELAY_S)
        cap.release()
        return None, None, "已打开但读不到帧"

    def start(self) -> "CameraCapture":
        cv2 = _load_cv2()
        attempts: list[OpenAttempt] = []
        for order, plan in enumerate(self._plans(cv2), start=1):
            cap, frame, error = self._open_once(cv2, plan)
            attempts.append(OpenAttempt(order, plan.width, plan.height,
                                        plan.backend_name, error))
            if cap is None:
                continue
            self._cap = cap
            # 实际尺寸取探针帧的形状，而不是 cap.get(宽/高)：驱动经常无视
            # 我们要的分辨率，只按 frame 说话才不会骗到下游的标定。
            self.frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            self.backend = plan.backend_name
            self.open_attempts = attempts
            if order > 1:
                print(f"[camera] 前 {order - 1} 种方式打不开，已降到 "
                      f"{plan.width}×{plan.height}（{plan.backend_name}），"
                      f"实际画面 {self.frame_size[0]}×{self.frame_size[1]}", flush=True)
            break
        else:
            raise CameraOpenError(_attempts_summary(self.index, attempts),
                                  self.index, attempts)
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="vision-capture", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        cv2 = _load_cv2()
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self._errors += 1
                time.sleep(0.005)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)  # 镜像在 A 这里翻一次，下游不要再翻
            self.slot.put(frame, self.now())
            self._frames += 1

    def read(self, timeout: float = 0.0) -> tuple[np.ndarray, float] | None:
        """取最新帧；timeout>0 时等一小会儿。没有新帧返回 None。"""
        item = self.slot.get()
        if item is not None or timeout <= 0:
            return item
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            item = self.slot.get()
            if item is not None:
                return item
            time.sleep(0.002)
        return None

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "CameraCapture":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------- 统计 ----------------

    @property
    def dropped(self) -> int:
        return self.slot.dropped

    @property
    def errors(self) -> int:
        return self._errors

    def stats(self) -> dict[str, float]:
        width, height = self.frame_size or (0, 0)
        return {
            "frames": float(self._frames),
            "dropped": float(self.slot.dropped),
            "errors": float(self._errors),
            # 实际画面尺寸：降级到备用分辨率时它会变，也是“画面为什么糊”的依据。
            "width": float(width),
            "height": float(height),
        }


class VideoFileCapture:
    """读视频文件，接口与 CameraCapture 一致（联调与离线验收用）。"""

    def __init__(
        self,
        path: str,
        mirror: bool = False,
        loop: bool = False,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self.path = path
        self.mirror = mirror
        self.loop = loop
        self.now = now
        self._cap = None
        self._frame_idx = 0

    def start(self) -> "VideoFileCapture":
        cv2 = _load_cv2()
        cap = cv2.VideoCapture(self.path)
        if not cap.isOpened():
            raise RuntimeError(f"打不开视频文件：{self.path}")
        self._cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        return self

    def read(self, timeout: float = 0.0):
        cv2 = _load_cv2()
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok:
            if not self.loop:
                return None
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
            if not ok:
                return None
        if self.mirror:
            frame = cv2.flip(frame, 1)
        ts = self._frame_idx / self.fps
        self._frame_idx += 1
        return frame, ts

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "VideoFileCapture":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def dropped(self) -> int:
        return 0


def _load_cv2():
    try:
        import cv2  # noqa: PLC0415

        return cv2
    except ImportError as exc:  # pragma: no cover - 依赖缺失时给出可执行的提示
        raise RuntimeError(_CV2_HINT) from exc
