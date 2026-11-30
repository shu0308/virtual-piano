"""摄像头采集：独立读帧线程 + 只保留最新帧。

为什么不是「按需逐帧读」：
    OpenCV 的 VideoCapture 内部有 3–5 帧缓冲。如果推理比读帧慢，
    缓冲会越堆越多，延迟随时间线性增长——画面看着正常，判定却一直偏晚。
    所以这里读帧与推理解耦：读者只往一个"最新帧槽"里写，推理慢了就丢帧。

时间戳：
    构造函数接收 `now` 时钟函数。生产环境传 C 的 AudioClock.now（音频时钟，
    全系统唯一时间源）；单测里传假时钟。**不要在模块内部调用 time.time()。**
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

_CV2_HINT = (
    "需要 opencv-python：pip install opencv-python\n"
    "（只用到读帧与颜色转换，不需要 opencv-contrib）"
)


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
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.target_fps = fps
        self.mirror = mirror
        self.now = now
        self.slot = FrameSlot()
        self._cap = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._frames = 0
        self._errors = 0

    # ---------------- 生命周期 ----------------

    def start(self) -> "CameraCapture":
        cv2 = _load_cv2()
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            raise RuntimeError(
                f"打不开摄像头 index={self.index}。检查是否被微信/QQ/浏览器占用，"
                "或换 --camera 1 试试。"
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 尽量让驱动少排队
        self._cap = cap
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
        return {
            "frames": float(self._frames),
            "dropped": float(self.slot.dropped),
            "errors": float(self._errors),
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
