"""MediaPipe Hand Landmarker 封装。

对外只吐 `Hand`（21 点归一化 + 手别 + 置信度），不吐 MediaPipe 的对象，
这样 B 的 tap.py 单测时可以拿构造出来的 Hand 直接跑，不需要装 mediapipe。

镜像与手别解耦
    * ``mirror`` 只负责“推理前是否水平翻转图像”。翻转只影响模型看到的画面，
      不影响下游坐标系：若翻转，21 点 x 会在返回前反翻转回原图坐标。
    * ``swap_handedness`` 只负责“是否交换模型输出的 Left/Right 标签”。
      两者互不推导。本机实测桌面相机 ``mirror=False`` 时模型输出已与真实手别一致，
      因此 ``config/dev.json`` 里 ``camera.swap_handedness`` 默认 false；
      换摄像头/换 MediaPipe 版本后若发现左右手仍标反，只改这一个开关即可。
    下游（B/D）拿到的一定是解剖学意义上的 Left/Right，不要再翻第二次。

模型文件
    models/hand_landmarker.task 不在仓库里（体积大），首次运行前先跑
    `python scripts/fetch_models.py`。
"""

from __future__ import annotations

import os
import time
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


class StageMarks:
    """`HandTracker.detect` 的三段计时器：`pre` / `infer` / `post`。

    为什么需要它：整帧开销剖析必须把 `detect_for_video` 前后那两小段
    （颜色转换 + `mp.Image` 构造、把结果搬成 `Hand`）与推理本身分开，否则
    "检测阶段占八成"这句话回答不了"该改哪一段"——三段的优化手段完全不同。

    为什么不写成上下文管理器或装饰器：剖析工具不能给被测路径加可测的开销。
    没挂 sink 时 `stamp()` 只做一次身份判断就返回，**一次时钟都不读**；
    默认路径直接用模块级的 `NO_MARKS` 共享实例，也不额外建对象。
    """

    KEYS = ("pre", "infer", "post")
    __slots__ = ("sink", "_clock", "_marks")

    def __init__(self, sink: dict | None = None, clock=None) -> None:
        self.sink = sink
        self._clock = clock if clock is not None else time.perf_counter
        self._marks: list[float] = []

    def stamp(self) -> None:
        if self.sink is None:
            return
        self._marks.append(self._clock())

    def flush(self) -> None:
        """把 4 个时间点折成 3 段毫秒数写进 sink。

        点数不对就原样丢掉、不抛异常：计时是旁观者，任何情况下都不该让
        一帧检测失败——那会把"剖析"变成"行为变更"。
        """
        marks, self._marks = self._marks, []
        if self.sink is None or len(marks) != len(self.KEYS) + 1:
            return
        for name, start, end in zip(self.KEYS, marks, marks[1:]):
            self.sink[name] = (end - start) * 1000.0


# 默认路径用的空实例：sink 为空 ⇒ stamp() 不读时钟，_marks 永远是空列表。
NO_MARKS = StageMarks()


class HandTracker:
    """MediaPipe Tasks API 的薄封装。线程不安全，请只在推理线程里用。"""

    def __init__(
        self,
        model_path: str | os.PathLike[str] = DEFAULT_MODEL_PATH,
        num_hands: int = 1,
        mirror: bool = True,
        swap_handedness: bool = False,
        # 实测发现：检测阈值 0.5 时，手稍快/光线稍差就整帧丢手，画面和判定一起卡。
        # 把“首次检测/存在性”降到 0.4，只把“跨帧跟踪”保持 0.55，
        # 既不容易丢手，又不会把背景误检成手。
        min_hand_detection_confidence: float = 0.4,
        min_hand_presence_confidence: float = 0.4,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        self.model_path = os.fspath(model_path)
        self.num_hands = num_hands
        self.mirror = mirror
        # 独立开关：只决定是否交换 Left/Right，不再和 mirror 绑在一起。
        self.swap_handedness = bool(swap_handedness)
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

    def detect(self, bgr, ts: float = 0.0, *, marks: StageMarks | None = None) -> list[Hand]:
        """一帧 BGR 图像 → 手列表。ts 必须是单调递增的秒。

        `marks` 是剖析用的旁路（见 `StageMarks`）：传它就把三段耗时写进它的
        sink，不传就走模块级空实例。两条路径产生的 `Hand` 完全相同。
        """
        if self._landmarker is None:
            self._build()
        cv2 = _load_cv2()
        marks = marks if marks is not None else NO_MARKS

        marks.stamp()
        frame = cv2.flip(bgr, 1) if self.mirror else bgr
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        # detect_for_video 要求时间戳严格递增，同一毫秒重复调用会抛异常
        ms = int(round(float(ts) * 1000.0))
        if ms <= self._last_ms:
            ms = self._last_ms + 1
        self._last_ms = ms

        marks.stamp()
        result = self._landmarker.detect_for_video(mp_image, ms)
        marks.stamp()
        hands: list[Hand] = []
        world_hands = list(getattr(result, "hand_world_landmarks", []) or [])
        # 槽位按**本帧序号**赋（h0/h1…）：不承诺跨帧身份跟踪，只保证同一帧里两只手
        # 不同槽位。下游据此把“按手记忆”的状态分开——MediaPipe 会把两只手都标成
        # 同一侧，只靠 handedness 分不开。顺带用 index 取对应的世界坐标。
        for index, (landmarks, categories) in enumerate(zip(result.hand_landmarks,
                                                            result.handedness)):
            arr = np.array(
                [[lm.x, lm.y, getattr(lm, "z", 0.0) or 0.0] for lm in landmarks],
                dtype=np.float32,
            )
            # 推理前如果翻转了图像，模型返回的关键点也是翻转图坐标。
            # 这里把 x 反翻转回原始画面坐标：下游画骨架、映射键位都继续用原图，
            # 不会出现“画面没翻、骨架却左右镜像”的问题。
            if self.mirror:
                arr[:, 0] = 1.0 - arr[:, 0]
            label = "Right"
            score = 1.0
            if categories:
                name = getattr(categories[0], "category_name", "") or ""
                # 左右手标签是否交换只由 swap_handedness 决定，与 mirror 完全解耦。
                # 这样“图像/坐标不镜像”和“标签判对”可以分别调整，不会互相带偏。
                if self.swap_handedness:
                    name = _SWAP.get(name, name)
                label = name or "Right"
                score = float(getattr(categories[0], "score", 1.0) or 1.0)
            # MediaPipe 手部模型的 21 点通常不带 visibility（为 None）。
            # 旧代码此时一律填 1.0，等于告诉下游“每个点都绝对可信”，
            # 低置信度手的噪声也就畅通无阻。这里改用手别分类分数作为整只手的置信度，
            # 让平滑器和敲击检测器能对“不确定的手”降权。
            vis = np.array(
                [
                    score if getattr(lm, "visibility", None) is None else float(lm.visibility)
                    for lm in landmarks
                ],
                dtype=np.float32,
            )
            # 世界坐标（以手为中心的米制 3D）：敲击深度靠它才不受机位角度影响。
            # 拿不到时保持 None，下游会自动退回图像口径。
            world = None
            if index < len(world_hands) and world_hands[index]:
                world = np.array(
                    [[lm.x, lm.y, lm.z] for lm in world_hands[index]], dtype=np.float32)
            hands.append(Hand(landmarks=arr, handedness=label, visibility=vis,
                              score=score, world=world, slot=f"h{index}"))
        marks.stamp()
        marks.flush()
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
