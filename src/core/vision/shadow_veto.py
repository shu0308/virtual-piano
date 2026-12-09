"""P2 阴影否决层：用"指尖前方有亮缝 + 独立暗带"证明手指**没有接触**纸面。

要治的是什么
------------
真机使用者的原话是"手指还没碰到琴键就响了，或者真碰到了却不响"。现在的敲击判定
用的是"指尖相对掌面的 3D 下压量"（`src/core/vision/depth.py`，`press_depth_enter=6.0mm`）：

- 悬停时手指自己在空中蜷曲 → 读数过阈 → **空响**；
- 整手一起下压、手指不蜷 → 读数≈0 → **漏响**。

队友 B 的 `fingertip_shadow.has_separated_shadow` 给了一条**反向证据**：如果指尖前方
能看到"一段亮纸缝 + 紧接着一条独立暗带"，说明指尖还悬在纸上方（真的压下去时纸面被
指尖挡住，那道亮缝会消失）。它的逻辑是"我证明不了你碰到了，但我能证明你没碰到"。

为什么只做否决，不做主动判定
----------------------------
1. **证据是单向的。** 看到暗带 ⇒ 没接触；**没**看到暗带 ⇒ 可能压住了，也可能光照太暗、
   分辨率太低、有反光、指节挡住了——三种情况在图像上分不开。把它反过来用（"没看见
   暗带就算敲了"）等于把"看不清"当成"接触"，空响会比现在更多。
2. **判据是像素尺度的。** 亮缝中位数 ≥155、暗带落在 `[0.40×paper, paper−28]`、色彩
   `ptp ≤ 30`、沿射线搜 2~12px——全是**像素/亮度**口径，换一台相机、换一张更暗的纸、
   换一个曝光就变。而 3D 深度门是**毫米**口径且与机位角度无关（`depth.py` 的头注释）。
   用最稳定的信号决定"响不响"、用最不稳定的信号只做一票否决，是这两层唯一合理的分工。
3. **它只有白键。** 判据建立在"白键 = 亮纸"上，黑键区域本来就暗，暗带不可靠。当主判据
   会让黑键整片失效；当否决层，黑键上"什么都不做"是安全的。

所以本模块**只有否决权**：`should_veto()` 返回 True 时丢掉这一次敲击，返回 False 时
什么都不改变（包括"看不清"的情况——宁放过不错杀）。

边界（引用这些数字前先读这一段）
------------------------------
- 只在**白键**上生效；黑键直接放行；
- 标定/图像/坐标任何一环不可用、或指尖/指节像素越界 → 一律不否决；
- 否决之后这次敲击**不发声、不亮键、不计入界面判定**；但 `PianoSession` 内部的判定器
  在 `process()` 里已经记过这一笔（不动 `src/core/session.py` 是本轮红线），
  状态带上的"否决 n"就是这笔账的唯一可见处；
- 适配层（本文件）负责坐标域、白键回调、镜像折算；**队友那个函数一行没改**。

适配点（与 `docs/NIGHT_SHIFT_20261208.md` §18.7 的 6 条对应）
--------------------------------------------------------------
1. 坐标域：它吃 `[0,1]` 归一化坐标并自己乘 `(width, height)`；我们给它**图像帧**的
   归一化坐标（`像素 / 画面尺寸`），见 `_to_normalized`；
2. `is_white_key(pixels)` 回调：它把一组**像素**坐标传进来，我们要回答"是不是同一把
   白键"。`make_same_key_predicate` 做"像素 →（单应性）桌面毫米 →（键位布局）键号"
   这一步，并要求整组像素落在**同一把**、且与事件键号一致的白键上；
3. 只认白键：`is_white_key_id`；
4. 镜像：适配层只在入口折算一次（`x → width − x`），下游一律图像帧口径，与
   `PianoSession.process(mirrored=True)` 里 `xs = 1 - x` 的约定一致；
5. 阈值没动（155 / 0.40 / 28 / ptp 30 / 2~12px 全在队友函数里）；
6. Python ≥3.10 的 `np.ptp` / `zip(strict=True)` 由队友函数用，与本文件无关。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.core.detector_types import FINGERS
from src.core.vision.fingertip_shadow import has_separated_shadow

# ---------------------------------------------------------------------------
# 开关（对应 `config/dev.json` 的 `detector.shadow_veto` /
# `detector.shadow_veto_live_only`，两边必须一致，由 tests/test_shadow_veto.py 钉住）
# ---------------------------------------------------------------------------
# 默认**开**：否决只可能少响，不可能多响；实测误杀率见 §19（默认开的前提就在那里）。
DEFAULT_ENABLED = True
# 默认**关**：不加"只对实时摄像头生效"的闸，录屏回放也照样跑否决层——
# 否则离线评测测的就不是线上那条链路了。打开它只在"回放画面分辨率明显低于真机、
# 阴影判据不可信"这类场景下才有意义。
DEFAULT_LIVE_ONLY = False

# MediaPipe 21 点：指尖下标与**近端指节**（PIP；拇指取 IP）下标。
# 队友函数用 `指尖 − 指节` 定"手指前方"，所以这里要的是指尖后面那一节。
TIPS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
JOINTS = {"thumb": 3, "index": 6, "middle": 10, "ring": 14, "pinky": 18}

# 指尖与指节的像素间距下限。低于它"手指前方"就没有方向可言：一段 6px 的线段端点
# 落 1px 误差，方向能偏约 9.5°，射线会打到不是手指前方的地方。队友函数内部另有
# `< 4px` 的判断（那是防除零），我们这层取得更严，属于"宁可少否决"。
MIN_FINGER_PX = 6.0


# ---------------------------------------------------------------------------
# 像素 ↔ 归一化坐标 ↔ 键号
# ---------------------------------------------------------------------------

def _to_normalized(points, width: int, height: int, *, mirrored: bool = False) -> np.ndarray:
    """像素坐标 → 队友函数要的归一化坐标（**图像帧**口径）。

    `mirrored=True` 表示传进来的像素处在**镜像空间**（自拍预览左右翻转后的坐标）：
    先按 `x → width − x` 折回图像与标定所在的真实坐标系，再归一化。镜像在整条链路里
    只在这里折算一次，下游（包括白键回调）拿到的都是图像帧像素。
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out = pts / np.array([float(width), float(height)], dtype=float)
    if mirrored:
        out[:, 0] = 1.0 - out[:, 0]
    return out


def _inside(point, width: int, height: int) -> bool:
    """像素是否落在画面内（半开区间，与 numpy 索引一致）。"""
    x, y = float(point[0]), float(point[1])
    return 0.0 <= x < width and 0.0 <= y < height


def is_white_key_id(layout, key_id) -> bool:
    """这个键号是不是白键。`layout` 用 `KeyboardLayout`（鸭子类型：只要有 `white_keys`）。

    黑键在 `layout.white_keys` 里找不到，返回 False —— 否决层因此在黑键上完全沉默。
    """
    if layout is None or key_id is None:
        return False
    return any(key.key_id == key_id for key in layout.white_keys)


def key_ids_at(pixels, layout, calibration) -> list[int | None]:
    """一组像素坐标 → 键号（None 表示不在键床上）。标定不可用时返回空列表。"""
    if layout is None or calibration is None:
        return []
    pts = np.asarray(pixels, dtype=float).reshape(-1, 2)
    if pts.size == 0:
        return []
    try:
        desk = calibration.to_desk(pts)
    except Exception:  # noqa: BLE001 - 见模块头"边界"：坐标算不出来时一律放过
        return []
    out: list[int | None] = []
    for x, y in np.asarray(desk, dtype=float).reshape(-1, 2):
        if not np.isfinite([x, y]).all():
            return []
        out.append(layout.key_at((float(x), float(y))))
    return out


def make_same_key_predicate(layout, calibration, key_id):
    """造队友要的 `is_white_key(pixels)` 回调：整组像素都在**同一把白键**上才返回 True。

    要求"与事件键号一致"是有意的保守：暗带采样点落在指尖前方 2~12px，指尖贴在键缝上时
    这些点很可能已经跨到邻键。跨键就当作"证据不足"放过——否决层错杀的代价（真敲的音
    被吞掉）比漏杀的代价（多一声空响）更让人难受。
    """

    def on_same_key(pixels) -> bool:
        ids = key_ids_at(pixels, layout, calibration)
        if not ids:
            return False
        if any(value != key_id for value in ids):
            return False
        return is_white_key_id(layout, key_id)

    return on_same_key


# ---------------------------------------------------------------------------
# 核心：阴影证据（适配层）
# ---------------------------------------------------------------------------

def shadow_separates(image, tip_px, joint_px, is_white_key=None, layout=None,
                     calibration=None, *, mirrored: bool = False,
                     key_id=None) -> bool:
    """指尖像素 + 指节像素 → 队友的"亮缝 + 独立暗带"证据（True = **没接触**）。

    `is_white_key` 是队友要的回调（收 `(N,2)` **像素**、返回一行 bool）；不传时用
    `layout` + `calibration` + `key_id` 现造一个 `make_same_key_predicate`。
    返回 True 的含义永远是"可以否决这次敲击"，而不是"检测到一次敲击"。

    任何一环不可用都返回 False（宁可放过）：图像为空/太薄、标定或布局缺失、
    指尖或指节非有限值、点越界、指尖与指节挨得太近、队友函数抛异常。
    """
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) < 2:
        return False
    height, width = int(shape[0]), int(shape[1])
    if width < 2 or height < 2 or np.asarray(image).size == 0:
        return False
    if layout is None or calibration is None:
        return False
    tip = np.asarray(tip_px, dtype=float).reshape(-1)[:2]
    joint = np.asarray(joint_px, dtype=float).reshape(-1)[:2]
    if tip.size != 2 or joint.size != 2 or not np.isfinite(np.hstack([tip, joint])).all():
        return False
    # 越界一律放过：队友函数会按 valid 掩码把越界射线整条剪掉，全剪完只剩空数组，
    # 那种"空输入"不该被当成"没有证据"以外的任何结论。
    if not (_inside(tip, width, height) and _inside(joint, width, height)):
        return False
    if float(np.linalg.norm(tip - joint)) < MIN_FINGER_PX:
        return False
    predicate = is_white_key
    if predicate is None:
        if key_id is None:
            return False
        predicate = make_same_key_predicate(layout, calibration, key_id)
    normalized = _to_normalized(np.vstack([tip, joint]), width, height, mirrored=mirrored)
    try:
        return bool(has_separated_shadow(image, normalized[0], normalized[1], predicate))
    except Exception:  # noqa: BLE001 - 摄像头线程不能因为一个启发式挂掉
        return False


def should_veto(event, tip_px, joint_px, *, image=None, is_white_key=None, layout=None,
                calibration=None, mirrored: bool = False, enabled: bool = DEFAULT_ENABLED,
                live: bool = True, live_only: bool = DEFAULT_LIVE_ONLY) -> bool:
    """这一次敲击该不该被否决（True = 有"没接触"证据，丢掉它）。

    顺序就是优先级：开关 → 只对实时生效的闸 → 键号存在 → **白键** → 阴影证据。
    前四步任何一步不满足都直接 False，**且不会调用底层阴影函数**（开关关掉时连算都
    不算是硬要求：`tests/test_shadow_veto.py` 用 spy 钉住了这一点）。
    """
    if not enabled or (live_only and not live):
        return False
    key_id = getattr(event, "key_id", None)
    if key_id is None or layout is None:
        return False
    if not is_white_key_id(layout, key_id):
        return False  # 黑键：判据不成立，一律放过
    return shadow_separates(image, tip_px, joint_px, is_white_key, layout, calibration,
                            mirrored=mirrored, key_id=key_id)


# ---------------------------------------------------------------------------
# 事件 → 指尖/指节像素
# ---------------------------------------------------------------------------

def locate_finger(hand_frame, event, layout, calibration, width: int, height: int, *,
                  mirrored: bool = False):
    """在 `hand_frame` 里找到"产生这条事件的那根手指" → `(tip_px, joint_px)` 或 None。

    为什么要认手：双手演奏时同一个手指名在两只手上各有一份，随手挑一只会把另一只手的
    指尖拿去问阴影。认手的方法与判定链路同一套几何——把指尖投到桌面毫米再看落在哪个键
    （`layout.key_at`），等于要求"这个指尖确实落在事件那个键上"。

    找不到就返回 None（不否决）。典型是：指尖正好压在键缝上、键位滞回把它算成邻键，
    或者这一帧手已经离开画面。这两种情况都不该让我们替判定链路改主意。

    返回的坐标仍是**入口口径**（`mirrored=True` 时就是镜像空间），镜像折算交给
    `shadow_separates`，保证整条链路只折算一次。
    """
    if hand_frame is None or layout is None or calibration is None:
        return None
    key_id = getattr(event, "key_id", None)
    finger = _finger_name(getattr(event, "finger", None))
    if key_id is None or finger is None:
        return None
    tip_index, joint_index = TIPS[finger], JOINTS[finger]
    for hand in getattr(hand_frame, "hands", ()) or ():
        marks = np.asarray(getattr(hand, "landmarks", None), dtype=float)
        if marks.ndim != 2 or marks.shape[0] <= max(tip_index, joint_index):
            continue
        tip_px = marks[tip_index, :2] * np.array([width, height], dtype=float)
        joint_px = marks[joint_index, :2] * np.array([width, height], dtype=float)
        probe = np.vstack([tip_px, joint_px])
        if mirrored:
            probe[:, 0] = float(width) - probe[:, 0]
        key = key_ids_at(probe[:1], layout, calibration)
        if key and key[0] == key_id:
            return tip_px, joint_px
    return None


def _finger_name(index) -> str | None:
    try:
        return FINGERS[int(index)]
    except (TypeError, ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# 接线用的门（开关 + 计数 + 每帧适配）
# ---------------------------------------------------------------------------

@dataclass
class ShadowVetoGate:
    """把开关、白键过滤、坐标适配与**计数**包成一层，供 `camera_play` / `offline_eval` 用。

    计数字段只用于显示与对账，不参与判定。它们按"事件走到哪一步停下的"分工，
    所以 `checked` 一定等于后四项之和：
    - `checked`：走进这一层的事件数；
    - `no_finger`：在手部结果里找不到"指尖确实落在事件那个键上"的那根手指 → 放行；
    - `black_key`：找到了，但事件在黑键上（判据不成立）→ 放行；
    - `shadow_checks`：找到了、是白键，**真的算了一次阴影证据**；
    - `vetoed`：被否决的条数，状态带显示的就是它。
    """

    enabled: bool = DEFAULT_ENABLED
    live_only: bool = DEFAULT_LIVE_ONLY
    layout: object | None = None
    vetoed: int = 0
    checked: int = 0
    shadow_checks: int = 0
    no_finger: int = 0
    black_key: int = 0
    # 最近一次否决的说明（(键号, 手指名)），只给 debug 日志用
    last: tuple | None = field(default=None)

    @classmethod
    def from_config(cls, config, layout=None) -> "ShadowVetoGate":
        detector = (config or {}).get("detector") or {}
        return cls(
            enabled=bool(detector.get("shadow_veto", DEFAULT_ENABLED)),
            live_only=bool(detector.get("shadow_veto_live_only", DEFAULT_LIVE_ONLY)),
            layout=layout,
        )

    def reset(self) -> None:
        """清零计数（重新标定 / 换曲时调，与 `unmatched` 同一个时机）。"""
        self.vetoed = 0
        self.checked = 0
        self.shadow_checks = 0
        self.no_finger = 0
        self.black_key = 0
        self.last = None

    def should_veto(self, event, image=None, hand_frame=None, calibration=None,
                    width: int = 0, height: int = 0, *, live: bool = True,
                    mirrored: bool = False, layout=None) -> bool:
        """照 `should_veto` 的规矩判一次，并更新计数。接口与判定链路一样"只看这一帧"。"""
        if not self.enabled or (self.live_only and not live):
            return False
        self.checked += 1
        layer = layout if layout is not None else self.layout
        if layer is None or hand_frame is None or calibration is None:
            self.no_finger += 1
            return False
        located = locate_finger(hand_frame, event, layer, calibration, width, height,
                                mirrored=mirrored)
        if located is None:
            self.no_finger += 1
            return False
        key_id = getattr(event, "key_id", None)
        if not is_white_key_id(layer, key_id):
            # 黑键：判据建立在"白键 = 亮纸"上，这里连阴影都不算（省一次卷积，也让
            # `shadow_checks` 精确等于"真的拿阴影证据喂过判定的条数"）。
            self.black_key += 1
            return False
        tip_px, joint_px = located
        self.shadow_checks += 1
        veto = should_veto(event, tip_px, joint_px, image=image, layout=layer,
                           calibration=calibration, mirrored=mirrored,
                           enabled=True, live=live, live_only=False)
        if veto:
            self.vetoed += 1
            self.last = (key_id, _finger_name(getattr(event, "finger", None)))
        return veto
