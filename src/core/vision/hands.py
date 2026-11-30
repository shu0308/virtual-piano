"""MediaPipe Hand Landmarker 封装。

对外只吐 `Hand`（21 点归一化 + 手别 + 置信度），不吐 MediaPipe 的对象，
这样 B 的 tap.py 单测时可以拿构造出来的 Hand 直接跑，不需要装 mediapipe。

镜像约定
    相机拍到的画面，左右和用户自己看到的相反。这里把镜像统一做在 A 内部：
    先把图像水平翻转再送进模型，于是输出的坐标天然是"使用者视角"，
    但 MediaPipe 的 handedness 会因为画面被翻转而标反，所以要再翻回来一次。
    下游（B/D）拿到的一定是解剖学意义上的 Left/Right，不要再翻第二次。

模型文件
    models/hand_landmarker.task 不在仓库里（体积大），首次运行前先跑
    `python scripts/fetch_models.py`。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .schema import Hand

DEFAULT_MODEL_PATH = "models/hand_landmarker.task"

_MODEL_HINT = (
    "找不到手部模型 {path}。先下载一次：\n"
    "    python scripts/fetch_models.py\n"
    "或用 --model 指定已有的 .task 文件路径。"
)

_MEDIA_HINT = "需要 mediapipe：pip install mediapipe（Python 3.12 及以下）"

_SWAP = {"Left": "Right", "Right": "Left"}


class HandTracker:
    """MediaPipe Tasks API 的薄封装。线程不安全，请只在推理线程里用。"""

    def __init__(
        self,
        model_path: str | os.PathLike[str] = DEFAULT_MODEL_PATH,
        num_hands: int = 1,
        mirror: bool = True,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = os.fspath(model_path)
        self.num_hands = num_hands
        self.mirror = mirror
        self.min_hand_detection_confidence = min_hand_detection_confidence
        self.min_hand_presence_confidence = min_hand_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._landmarker = None
        self._mp = None
        self._last_ms = -1

    # ---------------- 生命周期 ----------------

    def _build(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(_MEDIA_HINT) from exc

        if not os.path.exists(self.model_path):
            raise RuntimeError(_MODEL_HINT.format(path=self.model_path))

        options = mp_vision.HandLandmarkerOptions(
            # Python opens the file so Windows Unicode paths also work.
            base_options=mp_python.BaseOptions(model_asset_buffer=Path(self.model_path).read_bytes()),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=int(self.num_hands),
            min_hand_detection_confidence=float(self.min_hand_detection_confidence),
            min_hand_presence_confidence=float(self.min_hand_presence_confidence),
            min_tracking_confidence=float(self.min_tracking_confidence),
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._mp = mp

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:  # pragma: no cover - 关闭失败不该影响退出
                pass
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        self._build()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---------------- 推理 ----------------

    def detect(self, bgr, ts: float = 0.0) -> list[Hand]:
        """一帧 BGR 图像 → 手列表。ts 必须是单调递增的秒。"""
        if self._landmarker is None:
            self._build()
        cv2 = _load_cv2()

        frame = cv2.flip(bgr, 1) if self.mirror else bgr
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        # detect_for_video 要求时间戳严格递增，同一毫秒重复调用会抛异常
        ms = int(round(float(ts) * 1000.0))
        if ms <= self._last_ms:
            ms = self._last_ms + 1
        self._last_ms = ms

        result = self._landmarker.detect_for_video(mp_image, ms)
        hands: list[Hand] = []
        for landmarks, categories in zip(result.hand_landmarks, result.handedness):
            arr = np.array(
                [[lm.x, lm.y, getattr(lm, "z", 0.0) or 0.0] for lm in landmarks],
                dtype=np.float32,
            )
            vis = np.array(
                [1.0 if getattr(lm, "visibility", None) is None else float(lm.visibility) for lm in landmarks],
                dtype=np.float32,
            )
            label = "Right"
            if categories:
                name = getattr(categories[0], "category_name", "") or ""
                if self.mirror:
                    name = _SWAP.get(name, name)
                label = name or "Right"
            hands.append(Hand(landmarks=arr, handedness=label, visibility=vis))
        return hands

    def detect_frame(self, bgr, ts: float = 0.0):
        """便捷入口：直接返回 HandFrame（不平滑，平滑交给 smooth.py）。"""
        from .schema import HandFrame

        return HandFrame(ts=float(ts), hands=self.detect(bgr, ts=ts), interpolated=False)


def _load_cv2():
    try:
        import cv2  # noqa: PLC0415

        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("需要 opencv-python：pip install opencv-python") from exc
