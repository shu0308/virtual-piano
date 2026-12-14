"""P3 接触 CNN 的**接口层**：把队友 B 的 40×40 指尖分类器接成"另一个否决证据"，默认关。

为什么只留接口、不启用
----------------------
1. **本机没有它能跑起来的条件。** 没有 TensorFlow/Keras（离线、不能 `pip install`），
   也没有 `models/touch_detection_model.h5`——权重按约定不入库，只能由队友单独交付。
   一条从来没在本机跑通过一次的推理链路，不该成为默认路径。
2. **训练尺度与这台机器的素材对不上。** 本机唯一的真人素材是 460×252 的录屏
   （`_output/shadow_probe.json`：`mm_per_px=2.056`、`px_per_mm=0.486`、一把白键只有
   11.4px、一张纸面亮度中位 103）。在这种分辨率下裁一个 40×40 的窗口，覆盖 ≈82mm
   纸面（3.5 把白键），而模型训练时那 40px ≈ 一个指尖加一圈纸面。同一个网络在错误
   尺度上吐出来的概率没有意义——所以帧宽低于 `MIN_FRAME_WIDTH`（=本机素材宽度 460）
   时**一律不推理、直接放行**。
3. 上面两条合起来意味着：这一层在本机**无法验证**。没验证过的判定默认必须是关的，
   这是本仓库的口径红线（"验证到哪一层就说到哪一层"）。

TensorFlow 是**可选依赖**
-------------------------
本模块在顶层只依赖 numpy（以及同样只依赖 numpy 的 `paper_contact` / `shadow_veto`）。
`import tensorflow` 只出现在 `load_contact_model()` 里面，而且只在"权重文件确实存在"
之后才会发生，所以没装 TF 的机器上 import 本模块的代价与 import 一个常量文件相同
（实测数字见 `docs/NIGHT_SHIFT_20261208.md` §22）。

权重**不入库**
--------------
`models/touch_detection_model.h5` 由队友 B 训练并单独交付，仓库里只有代码与训练脚本
（`contrib/teammate/train_paper_contact.py`）。**缺文件是正常状态，不是故障**，因此
`load_contact_model()` 对缺文件只返回一句中文说明，不抛异常、不打 traceback。

与阴影否决层（`shadow_veto.py`）的关系
--------------------------------------
两者都是**否决层**：只有否决权，没有主动判定权，都不改 `session.py` 的判定链路。
叠放规则（就是 `CameraPlay._run_events` 里的真实顺序）：

    ① 阴影证据先算。它是毫米/像素口径、默认开、而且比一次 CNN 推理便宜得多；
       它否决了就不再花推理的 CPU。
    ② CNN 只在"3D 深度已经判到一次敲击、阴影层没有否决"之后作为**第二票**：
       接触概率 < 阈值 → 否决。阈值配置化（`detector.paper_contact_threshold`）。
    ③ 任一票否决即丢掉这次敲击；两票都不能把"没判到敲击"变成"判到敲击"。
    ④ 两层的"看不清"口径一致：标定/坐标不可用、找不到那根手指、分辨率不足、
       算不出概率 → 一律**放行**（宁放过不错杀）。
    ⑤ 计数分开记：`CameraSnapshot.vetoed` 仍然只算阴影层那笔账；CNN 丢掉的条数只进
       `PaperContactGate.vetoed` 与 debug 日志。两个数字混在一起会让"否决 n"这句话
       失去唯一含义（见 `shadow_veto.py` 模块头）。

怎么启用（队友把 .h5 发来之后，三步）
-------------------------------------
1. 把权重放成 `models/touch_detection_model.h5`（相对工作目录，即仓库根/发布目录）；
2. `pip install tensorflow`（要能 `from tensorflow.keras.models import load_model`）；
3. `config/dev.json` 里把 `detector.paper_contact_ai` 改成 `true`，重启。
   启动时**只试一次**加载，诊断页"触键策略"那一行会从「规则」变成「AI」或「AI 不可用」。

降级行为（缺 TF / 缺权重 / 权重格式不对）
------------------------------------------
不抛异常、不打 traceback、**不重试**（`PaperContactGate.attempts` 记着试过几次）；
`contact_source` 变成「AI 不可用」，`contact_note` 带上原因（哪一步缺什么）；
判定链路与默认路径**逐字节一致**——CNN 一次都不跑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

import numpy as np

from src.core.vision.paper_contact import (
    CROP_SIZE, MODEL_PATH as DEFAULT_MODEL_PATH, fingertip_crop,
)
from src.core.vision.shadow_veto import _to_normalized, locate_finger

# 开关默认值（与 `config/dev.json` 的 `detector.paper_contact_ai` 对齐，两边一致由
# `tests/test_contact_model.py` 钉住）：没验证过的东西默认关。
DEFAULT_ENABLED = False
# 否决阈值：接触概率低于它才否决。"只否决、不判定"的方向要求往**保守**取——0.5 会把
# 一半"说不清"的帧当成没接触，0.35 相当于"要更像没接触才动手"。这个数字**没有**在
# 真机上标定过（本机没有权重），启用前必须自己核对一遍。
DEFAULT_THRESHOLD = 0.35
# 帧宽下限（像素）。理由见模块头第 2 条：本机素材 460×252 裁出的 40×40 覆盖 ≈82mm，
# 与训练尺度差约 3 倍；低于这个宽度时概率不可信，宁可不推理。
MIN_FRAME_WIDTH = 460
# 默认**跳过拇指**（`detector.paper_contact_exclude_fingers`）。
#
# 队友原话：“我训练那个模型的时候没训练拇指”——没有拇指样本的网络，对拇指输出的
# 概率不是“低置信”，而是**没有定义**。把未定义的概率当成否决证据，就是把“模型没见过”
# 判成“没有接触”，症状正是队友反馈的“拇指彻底不响”。
#
# 这一条与"只否决、不判定"的方向一致：排除一只手指 = 对那只手指少一票，判定链路上
# 它回到 3D 深度口径（本仓库的主口径），不会因此多响一次。
# 想让拇指也参与否决时，把配置改成 `[]` 或 `["index"]` 这类明确列表。
DEFAULT_EXCLUDE_FINGERS = ("thumb",)
# 与 `core.detector_types.FINGERS` 同表（同一顺序：下标 0~4）。这里拷一份是为了让本模块
# 只依赖 numpy（见模块头“TensorFlow 是可选依赖”那一节：接触层不该顺手把判定层拖进来）。
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

# 状态文案（`CameraSnapshot.contact_source` / 诊断页那一行直接显示这三个之一）。
SOURCE_RULE = "规则"
SOURCE_AI = "AI"
SOURCE_AI_UNAVAILABLE = "AI 不可用"


# ---------------------------------------------------------------------------
# 加载：缺文件 / 缺 TF / 权重格式不对都只是"一句中文说明"
# ---------------------------------------------------------------------------

def load_contact_model(path=None) -> tuple[object | None, str]:
    """试着加载队友的 `.h5`，返回 `(模型 | None, 中文说明)`。**任何情况下都不抛异常。**

    顺序是有意的：**先看文件、再碰 TensorFlow**。缺权重时（本机常态）连
    `import tensorflow` 都不该发生——否则每次启动都要为一个不存在的模型付 TF 的
    导入代价，而且那条 ImportError 会把"缺权重"这个更该先说的事实盖掉。

    `path` 为 None 时用 `paper_contact.MODEL_PATH`（相对工作目录，与队友原代码一致）。
    """
    target = Path(path) if path is not None else Path(DEFAULT_MODEL_PATH)
    try:
        exists = target.is_file()
    except OSError as exc:  # 盘符不可达这类：也算"没有权重"，但要说清是读不到
        return None, f"权重读不到（{type(exc).__name__}）：{target}"
    if not exists:
        return None, f"缺权重 {target.as_posix()}（不入库，需队友单独提供 .h5）"

    try:
        import tensorflow  # noqa: F401  # 只能在函数里 import：见模块头"可选依赖"
    except ImportError:
        return None, "缺 TensorFlow（可选依赖，pip install tensorflow 后重启）"
    except Exception as exc:  # noqa: BLE001 - DLL 加载失败等：属于"装了但用不了"
        return None, f"TensorFlow 导入失败（{type(exc).__name__}）：装是装了但加载不起来"

    try:
        from src.core.vision.paper_contact import PaperContactClassifier

        model = PaperContactClassifier.load(target)
    except Exception as exc:  # noqa: BLE001 - 权重损坏/形状不符/keras 版本不匹配
        return None, f"权重格式不符（{type(exc).__name__}: {exc}）"
    return model, f"已加载 {target.as_posix()}"


# ---------------------------------------------------------------------------
# 推理：一批归一化指尖坐标 → 一批接触概率
# ---------------------------------------------------------------------------

def contact_probs(model, image, points) -> list[float]:
    """一批**归一化**指尖坐标（`[0,1]`，图像帧口径）→ 一批"接触概率"。

    返回值的长度永远等于 `len(points)`，下标一一对应：
    - `nan` = 这个点**算不出来**（越界、坐标非有限值、裁不出 40×40）；
    - `[0,1]` 的数字 = 模型给的接触概率（1 = 碰到）。
    模型不可用（None）、图像不可用、或模型调用抛异常时返回**空列表**（"一条都没算
    出来"），绝不抛给调用方——这条链路挂在摄像头线程上，一次推理异常不该让画面消失。

    `model` 的接口是 `PaperContactClassifier`（或同签名的替身）：它收一批裁切图、
    自己完成 `/255` 与"上游预测的是 untouched 类、要取 1−p"的换算。本函数不重复
    这套约定，只负责"坐标 → 裁切 → 批量调用 → 摊回原下标"。
    """
    if model is None:
        return []
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) < 2:
        return []
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return []
    points = points.reshape(-1, 2)

    crops: list = []
    usable: list[bool] = []
    for point in points:
        crop = fingertip_crop(image, point)
        ok = crop is not None and tuple(np.shape(crop)[:2]) == (CROP_SIZE, CROP_SIZE)
        usable.append(ok)
        if ok:
            crops.append(crop)
    if not crops:
        return [float("nan")] * len(usable)

    try:
        values = [float(value) for value in model.touch_probabilities(crops)]
    except Exception:  # noqa: BLE001 - 见 docstring：这条链路不能因为一次推理挂掉
        return []
    if len(values) != len(crops):
        return []
    out: list[float] = []
    pending = iter(values)
    for ok in usable:
        out.append(next(pending) if ok else float("nan"))
    return out


# ---------------------------------------------------------------------------
# 接线用的门（开关 + 只加载一次 + 计数）
# ---------------------------------------------------------------------------

def _as_exclusions(value) -> tuple[str, ...]:
    """`paper_contact_exclude_fingers` 的容错解析。

    与 `_as_threshold` 同一套路：配置是手改的，写错时退回**默认值**（跳过拇指），
    而不是悄悄变成“谁都不跳过”——后者会把拇指的误否决又放回来，而那正是要修的东西。
    区分三种输入：
    - 缺省（None）：用 `DEFAULT_EXCLUDE_FINGERS`；
    - 明确给了列表（含空列表 `[]`）：只认其中合法的手指名，空列表就是“一个都不跳”；
    - 其它（字符串、数字、字典、不可迭代对象）：退回默认值。
    手指名不合法（拼错）的条目被丢掉而不是整体报错——一只手指拼错不该让整张表失效。
    """
    if value is None:
        return DEFAULT_EXCLUDE_FINGERS
    if isinstance(value, str):
        # 单个字符串当“一个手指名”处理而不是“一串字母”，这是现场最可能的写法。
        value = [value]
    if isinstance(value, dict):
        return DEFAULT_EXCLUDE_FINGERS  # 形状写错了（像是从别处抄了字典）
    try:
        items = list(value)
    except TypeError:
        return DEFAULT_EXCLUDE_FINGERS
    picked = tuple(str(name).strip().lower() for name in items
                   if str(name).strip().lower() in FINGER_NAMES)
    if items and not picked:
        # 给了内容、却一个合法名字都没有 ⇒ 写错了（拼错/抄错），不是“故意不排除”。
        # 这两件事必须分开：`[]` 是明确表态，`["thum"]` 是笔误，笔误要退回安全默认值。
        return DEFAULT_EXCLUDE_FINGERS
    return picked


def _finger_of(event) -> str | None:
    """事件里的手指名（`TapEvent.finger` 是 0~4 的下标）。取不到返回 None。"""
    raw = getattr(event, "finger", None)
    try:
        index = int(raw)
    except (TypeError, ValueError):
        return None
    if 0 <= index < len(FINGER_NAMES):
        return FINGER_NAMES[index]
    return None


def _as_threshold(value) -> float:
    """`config/dev.json` 是手改的：阈值写错（字符串、null、越界）时退回默认值而不是崩。

    `CameraPlay.__init__` 里 `float("abc")` 会直接把启动带走——配置是系统边界，
    这一处必须容错，而且容错方式要可预测（退回 0.35，写日志由调用方决定）。
    """
    try:
        threshold = float(value if value is not None else DEFAULT_THRESHOLD)
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD
    if not isfinite(threshold) or not 0.0 < threshold <= 1.0:
        return DEFAULT_THRESHOLD
    return threshold


@dataclass
class PaperContactGate:
    """把开关、加载状态、分辨率闸与**计数**包成一层，供 `camera_play` 用。

    与 `ShadowVetoGate` 同一层、同一套路：`should_veto()` 只回答"要不要丢掉这一次
    敲击"，返回 False 时什么都不改变（包括"看不清"的情况）。

    计数按"事件走到哪一步停下"分工，`checked` 恒等于前五项之和：
    - `checked`：走进这一层的事件数（开关关掉时连这个都不加）；
    - `low_res`：帧太窄，没推理就放行；
    - `excluded`：这根手指在排除列表里（默认就是拇指），不推理、直接放行；
    - `no_finger`：在手部结果里找不到"指尖确实落在事件那个键上"的那根手指；
    - `no_reading`：推理跑了但没拿到概率（裁切失败 / 模型异常）；
    - `ai_checks`：真的拿到了一次概率；
    - `vetoed`：被 CNN 否决的条数（**`ai_checks` 的子集**，不进上面那条等式）。
      **不进** `CameraSnapshot.vetoed`（见模块头 ⑤）。
    """

    enabled: bool = DEFAULT_ENABLED
    threshold: float = DEFAULT_THRESHOLD
    model_path: Path = field(default_factory=lambda: Path(DEFAULT_MODEL_PATH))
    min_frame_width: int = MIN_FRAME_WIDTH
    # 不参与否决的手指（默认拇指）：模型没训过的手指，它的概率不是证据。
    exclude_fingers: tuple[str, ...] = DEFAULT_EXCLUDE_FINGERS
    layout: object | None = None
    model: object | None = None
    # `status` 是加载结果的中文说明（成功也有一句"已加载 …"），`attempts` 只可能是 0 或 1。
    status: str = ""
    attempts: int = 0
    checked: int = 0
    low_res: int = 0
    excluded: int = 0
    no_finger: int = 0
    no_reading: int = 0
    ai_checks: int = 0
    vetoed: int = 0
    last: tuple | None = field(default=None)

    @classmethod
    def from_config(cls, config, layout=None) -> "PaperContactGate":
        """按配置造门；**开关为真时当场试一次加载**（"启动时只尝试一次"就落在这里）。

        开关为假时 `ensure_loaded()` 立刻返回，不做任何 I/O、不 import TF——默认路径
        的启动耗时因此一丝不变（`tests/test_contact_model.py` 用计时与 spy 钉住它）。
        """
        detector = (config or {}).get("detector") or {}
        gate = cls(
            enabled=bool(detector.get("paper_contact_ai", DEFAULT_ENABLED)),
            threshold=_as_threshold(detector.get("paper_contact_threshold")),
            exclude_fingers=_as_exclusions(
                detector.get("paper_contact_exclude_fingers")),
            layout=layout,
        )
        gate.ensure_loaded()
        return gate

    # -- 加载 -----------------------------------------------------------

    def ensure_loaded(self):
        """只尝试一次：之后的调用都只看 `attempts`，不重试、不重复 import。"""
        if self.attempts:
            return self.model
        if not self.enabled:
            # 开关关着：不加载、不记状态（诊断页据此显示"规则"）。`attempts` 保持 0，
            # 免得"关掉以后又打开"这种现场改动被当成"已经试过了"。
            return None
        self.attempts = 1
        self.model, self.status = load_contact_model(self.model_path)
        return self.model

    @property
    def source(self) -> str:
        """当前触键策略：`规则` / `AI` / `AI 不可用`（诊断页与快照直接显示）。"""
        if not self.enabled:
            return SOURCE_RULE
        return SOURCE_AI if self.ensure_loaded() is not None else SOURCE_AI_UNAVAILABLE

    def reset(self) -> None:
        """清零计数（重新标定 / 换曲时调，与 `ShadowVetoGate.reset` 同一个时机）。

        只清计数，**不动加载状态**：模型一次加载、整场复用，换一张纸不会让它重新 import
        TensorFlow（那要几秒）。
        """
        self.checked = 0
        self.low_res = 0
        self.excluded = 0
        self.no_finger = 0
        self.no_reading = 0
        self.ai_checks = 0
        self.vetoed = 0
        self.last = None

    # -- 判定 -----------------------------------------------------------

    def should_veto(self, event, *, image=None, hand_frame=None, calibration=None,
                    width: int = 0, height: int = 0, mirrored: bool = False,
                    layout=None) -> bool:
        """这一次敲击该不该因为"接触概率太低"被丢掉（True = 丢掉）。

        顺序就是优先级：开关 → 模型可用 → **逐指排除** → 分辨率 → 认手 → 推理 → 阈值。
        前几步任何一步不满足都直接 False，**且不会调用模型**（开关关掉时连
        `contact_probs` 都不该被碰一次，`tests/test_contact_model.py` 用 spy 钉住）。

        排除放在分辨率之前：它是“这根手指根本没有证据”的**定性**判断，与这一帧多大、
        裁不裁得出来无关；放在最前面也不会白花 `locate_finger` 的几何计算。
        """
        if not self.enabled:
            return False
        if self.ensure_loaded() is None:
            return False  # 加载失败过：这层永远沉默，判定链路照旧
        self.checked += 1
        if _finger_of(event) in self.exclude_fingers:
            self.excluded += 1
            return False  # 模型没训过这根手指：它的概率不是证据，放行
        if int(width) < int(self.min_frame_width):
            self.low_res += 1
            return False  # 尺度不对：概率不可信（模块头第 2 条），放行
        layer = layout if layout is not None else self.layout
        if layer is None or hand_frame is None or calibration is None:
            self.no_finger += 1
            return False
        # 认手复用阴影否决层那一套几何（"指尖投影落在事件那个键上"），不写第二份。
        located = locate_finger(hand_frame, event, layer, calibration, width, height,
                                mirrored=mirrored)
        if located is None:
            self.no_finger += 1
            return False
        tip_px = np.asarray(located[0], dtype=float).reshape(-1)[:2]
        # 归一化与镜像折算只此一份（阴影否决层那条路径），不在这里写第二遍。
        point = _to_normalized([tip_px], width, height, mirrored=mirrored)[0]
        probs = contact_probs(self.model, image, [point])
        if not probs:
            self.no_reading += 1
            return False
        probability = probs[0]
        if not isfinite(probability):
            self.no_reading += 1
            return False
        self.ai_checks += 1
        if probability < float(self.threshold):
            self.vetoed += 1
            self.last = (getattr(event, "key_id", None), float(probability))
            return True
        return False


__all__ = [
    "CROP_SIZE", "DEFAULT_ENABLED", "DEFAULT_EXCLUDE_FINGERS", "DEFAULT_MODEL_PATH",
    "DEFAULT_THRESHOLD", "FINGER_NAMES", "MIN_FRAME_WIDTH", "PaperContactGate",
    "SOURCE_AI", "SOURCE_AI_UNAVAILABLE", "SOURCE_RULE", "contact_probs",
    "load_contact_model",
]
