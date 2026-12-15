"""敲击检测：从连续手部帧中识别“手指真的按下并回弹”。

核心思路（参考虚拟钢琴/触控敲击检测的常见做法）：
1. **迟滞双阈值**：指尖下压深度超过 ``press_depth_enter`` 才算“按下开始”，
   回落到 ``press_depth_exit`` 才算“抬起”。两个阈值不同，天然抗抖动，
   并且“先过上线、再回下线”本身就证明了这是一次按下-回弹，而不是悬停。
2. **深度主判定 + 速度辅助**：只要下压深度越过 ``press_depth_enter`` 就成立；
   速度不再做 60mm/s 之类的硬否决，只保留一个很低的下限（``min_down_velocity``
   的 15%），用来挡住“几乎没在往下走”的纯横向平移，并参与综合可信度加权。
   这样慢速下压也能触发，快速横滑仍然不会误触。
   **深度本身取“指尖绝对下压”和“指尖相对掌心下压”的较大值**（palm_relative）：
   纸键只有几毫米行程，多指和弦常常是整个手腕一起落下，只看绝对高度会把
   每根手指的行程算少；只看掌心相对量又会丢掉“手腕下压型”的和弦。
3. **抗尖峰基线**：悬停基线取“最近 3 帧最高点”做上快下慢的跟随，
   单帧向上跳变不会把基线抬高，避免随后的真实下压被吃掉。
4. **滑音抑制**：按下期间如果横向漂移超过“键宽 × slide_x_ratio”，或者
   同一次按压覆盖了多个键且单一键占比不足，就判定为“指尖划过键位”并丢弃。
5. **时长约束**：保留最短按压时长，证据充分可提前发声，回弹前不重复触发。
6. **可见性/插值门控**：A 部分插值出来的点或低 visibility 的点不能作为证据。
7. **丢失结算**：按压已成立但回弹帧丢失时，只要证据够也照常发声
   （``settle_on_loss``），而不是整次丢弃——否则快速敲击会“按下去了却没声音”。
8. **亚帧插值**：用线性插值估计越过阈值的那一瞬间，30fps 下也能把时刻误差
   压到一帧以内，这对 offset 校准和判定精度很关键。
9. **多指并行**：每个 (手, 手指) 各自一份状态机，同一帧里多指越阈就各自出声；
   只有 5 指同帧一起越阈才当手掌整体下压压成一个音。

状态机每个 (手, 手指) 一份：IDLE → PRESSING → IDLE。
"""

from __future__ import annotations  # 延迟解析类型注解

from collections import Counter, deque  # 统计按下期间指尖落在各个键上的帧数 / 抗尖峰短窗口
from dataclasses import dataclass, field  # 数据类，描述按压过程与跟踪器
from enum import Enum  # 跟踪器状态用枚举

from .config import DETECTOR_CONFIG, NUM_KEYS, DetectorConfig  # 检测参数与键数
from .hand_landing import HandLanding
from .keyboard import DEFAULT_LAYOUT, KeyboardLayout  # 25 键布局
from .detector_types import (  # 公共数据类型
    FINGERS,  # 五指名称顺序
    HandFrame,  # 一帧手部数据
    Landmark,  # 关键点
    TapEvent,  # 敲击事件输出
    TIP_INDEX,  # 指尖索引表
)


class _State(str, Enum):  # 跟踪器状态
    """单个指尖的状态。"""

    IDLE = "idle"  # 空闲：等待下一次“按下”
    PRESSING = "pressing"  # 按压中：已经越过进入阈值，等待回弹


@dataclass(slots=True)  # 每次按压临时创建，用 slots 控制开销
class _Press:  # 一次进行中的按压过程
    """记录一次按压从开始到结束的全部证据。"""

    t_start: float  # 亚帧插值后的“按下开始”时刻
    key_start: int | None  # 按下开始瞬间所在的键号（可能仍在键床上方，为 None）
    x_start: float  # 按下开始瞬间的指尖横坐标
    depth_peak: float  # 按压过程中的最大深度（毫米）
    velocity_peak: float  # 按压过程中的最大下压速度（毫米/秒）
    frames: int  # 处于按下状态的帧数
    keys: list[int] = field(default_factory=list)  # 每一帧的键号样本，用于稳定性统计
    # 深度加权票数：越接近压到底的帧，对“落在哪个键”的话语权越大。
    # 按下刚开始时指尖还在纸面上方，透视会让横坐标偏一点，按起始帧选键容易选错。
    key_votes: dict[int, float] = field(default_factory=dict)
    vis_sum: float = 0.0  # 可见度累加，用于计算平均可见度
    # 相对掌心的最大主动下压量（毫米）。总深度可能来自整只手被带着下落，
    # 这个量更接近“手指自己是否主动发力”，用于区分主动敲击与被动联动。
    rel_depth_peak: float | None = None
    # 一旦被判定为相邻手指的被动跟随，本次按压直到抬起都不再输出，
    # 防止按住超过联动窗口后又在 hold_commit 分支里补响。
    passive: bool = False
    # 同一手邻指在本次起音瞬间的主动位移门槛；等到峰值再判，避免误删慢起的和弦。
    neighbor_floor: float = 0.0


@dataclass(slots=True)
class _TapRecord:
    """一次已经通过全部质量校验的按压，供相邻手指联动判断使用。"""

    t_down: float
    hand: str
    finger: str
    depth: float
    relative_depth: float | None
    # 若本次按压被判定为被动跟随，指向真正的主动指记录；主动指本身为 None。
    # 保留被抑制的记录可处理“中指→无名指→小指”的连续带动。
    leader: _TapRecord | None = None


@dataclass(slots=True)  # 每个指尖一个长期跟踪器
class _Tracker:  # 指尖跟踪状态
    """单个 (手, 手指) 的跨帧跟踪器。"""

    hand: str  # 左手或右手
    finger: str  # 手指名称
    rest_y: float | None = None  # 指尖静止时的纵坐标（基线），首次出现时初始化
    last_t: float | None = None  # 最近一次有效样本的时刻，用于算速度
    last_depth: float | None = None  # 最近一次有效样本的深度（毫米）
    smooth_v: float = 0.0  # 一阶低通后的纵向速度（毫米/秒）
    prev_depth: float | None = None  # 上一有效帧的深度，用于亚帧插值与“新一次下压”判定
    prev_key: int | None = None  # 上一有效样本所在纸键
    prev_x: float = 0.0
    prev_t: float | None = None  # 上一有效帧的时刻，用于亚帧插值
    state: _State = _State.IDLE  # 当前状态
    press: _Press | None = None  # 进行中的按压（仅 PRESSING 时非空）
    missing: int = 0  # 连续不可见/丢失的帧数
    last_seen: float | None = None  # 最近一次出现在画面中的时刻
    cooldown_until: float = -1e9  # 冷却截止时刻，丢弃后短时间内不再触发
    needs_release: bool = False  # 提前结算后，必须先观察到回弹再允许同指起音
    warmup: int = 0  # 还剩多少帧用于建立静止基线
    warmup_min_y: float | None = None  # 预热期间见过的最高指尖位置（y 最小）
    # --- 多指/和弦相关：手部相对深度 ---
    rest_rel: float | None = None  # 指尖相对掌心的悬停基线（图像归一化 y）
    warmup_min_rel: float | None = None  # 预热期间相对掌心见过的最高位置
    # 抗尖峰短窗口：只看最近 3 帧里最高的位置做“抬起”跟随。
    # 单帧向上跳变（多指时非常常见）不会把基线带高，从而避免随后的真实下压被吃掉。
    recent_y: deque = field(default_factory=lambda: deque(maxlen=3))
    recent_rel: deque = field(default_factory=lambda: deque(maxlen=3))
    motion_at: float = -1e9
    motion_mm: float = 0.0
    assist_depth: float = 0.0


class TapDetector:  # 敲击检测器：逐帧输入，事件输出
    """把连续手部帧转换成敲击事件序列。"""

    def __init__(self, config: DetectorConfig = DETECTOR_CONFIG, layout: KeyboardLayout = DEFAULT_LAYOUT, *, calibrated: bool = False, verbose: bool = False, precision: bool = False) -> None:  # 构造时注入参数
        self._precision = precision and calibrated
        self._config = config  # 保存检测参数
        self._layout = layout
        self._calibrated = calibrated  # 保存键盘布局
        # verbose=True 时把“越阈/放弃原因/最终事件”打印到控制台，
        # 用来定位“按了但不响”究竟断在检测的哪一步。
        self._verbose = bool(verbose)
        # 只处理配置里启用的指尖。按 FINGERS 的固定顺序取交集，
        # 保证状态机遍历顺序稳定，也避免配置写错名字时静默失效。
        requested = getattr(config, "active_fingers", FINGERS) or FINGERS
        if isinstance(requested, str):
            requested = (requested,)
        enabled = set(requested)
        self._active_fingers = tuple(finger for finger in FINGERS if finger in enabled)
        if not self._active_fingers:
            raise ValueError("detector.active_fingers 至少需要包含一根有效手指")
        self._trackers: dict[tuple[str, str], _Tracker] = {}  # 每个 (手, 手指) 一个跟踪器
        self._last_tap_time: dict[int, float] = {}  # 每个琴键最近一次敲击的按下时刻，用于去抖
        # 最近的按压记录（含被判定为被动跟随而没发声的），用于相邻手指联动分析。
        self._landings: dict[str, HandLanding] = {}
        self._landing_sides: set[str] = set()
        self._recent_taps: deque[_TapRecord] = deque(maxlen=32)

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def process(self, frame: HandFrame, *, contact=None) -> list[TapEvent]:  # 处理一帧，返回本帧新产生的敲击
        """处理一帧手部数据，返回本帧产生的新敲击事件（可能为空）。"""
        # 手在该帧消失：如果按压已经积累够证据，仍然结算发声（见 settle_on_loss），
        # 而不是把整次按压直接扔掉——快速敲击的回弹帧最容易丢。
        self._landing_sides.clear()
        if self._precision:
            # A missing hand must not turn a pending movement into an audible release.
            present = set() if frame.interpolated else {h.side for h in frame.hands}
            for key in list(self._trackers):
                if key[0] not in present:
                    del self._trackers[key]
                    self._landings.pop(key[0], None)
        events: list[TapEvent] = self._expire_missing(frame.timestamp)
        if frame.interpolated and self._config.reject_interpolated:  # 整帧都是 A 补出来的
            self._invalidate_history()  # 断开跨帧证据链，避免下一次有效帧误判为新下压
            return events  # 整帧不可信，但已结算的事件仍然有效
        for hand in frame.hands:  # 遍历本帧检测到的每一只手
            # 只遍历启用集合里的手指；每根手指各自维护独立的基线/深度状态，
            # 因此食指按下后换中指，也能从各自的状态机里正确产生事件。
            if not self._rebase_landing(hand, frame.timestamp):
                self._observe_finger_motion(hand, frame.timestamp)
            for finger in self._active_fingers:
                tip = hand.landmarks[TIP_INDEX[finger]]  # 取出该手指的指尖关键点
                tracker = self._get_tracker(hand.side, finger)  # 取出或创建跟踪器
                event = self._update_tracker(tracker, frame.timestamp, tip, contact)  # 更新状态机
                if event is not None:  # 本次更新产生了一次敲击
                    if self._calibrated and not self._precision:
                        self._landings[hand.side].played = True
                    events.append(event)  # 收集事件
        events = self._suppress_palm_press(events)  # 抑制手掌整体下压造成的连击
        events.sort(key=lambda item: item.t_down)  # 按按下时刻排序，方便下游按时间处理
        return events  # 返回本帧事件

    def is_landing(self, side: str) -> bool:
        """Whether mic assistance should ignore this hand's settling noise."""
        return str(side).lower() in self._landing_sides

    def _rebase_landing(self, hand, now: float) -> bool:
        if not self._calibrated:
            return False
        guard = self._landings.setdefault(hand.side, HandLanding())
        tips = {name: tip for name, index in TIP_INDEX.items()
                if self._is_valid(tip := hand.landmarks[index])}
        rebase = guard.observe(now, tips, self._config)
        if self._precision:
            # During a lateral sweep, several fingertips translate together.
            shifts = []
            for name, tip in tips.items():
                tr = self._trackers.get((hand.side, name))
                if tr is not None and tr.prev_t is not None:
                    shifts.append((tip.x - tr.prev_x) / self._layout.key_width)
            if any(sum(sign * dx > .23 for dx in shifts) >= 3 for sign in (-1, 1)):
                rebase = True
                guard.landing = True
                guard.quiet_since = now
        if guard.landing:
            self._landing_sides.add(hand.side)
        if rebase:
            # Drop partial presses before hold/loss can turn them into a note.
            # The normal update below immediately seeds the new resting pose.
            for finger in self._active_fingers:
                self._trackers.pop((hand.side, finger), None)
        return rebase

    def _suppress_palm_press(self, events: list[TapEvent]) -> list[TapEvent]:
        """同一只手多个指尖几乎同时越阈 → 更像手掌整体下压，只保留最可信的一个。

        真实 3~4 指和弦很常见，所以默认要 5 根指尖同帧越阈才视为手掌；
        手掌拍下去时全部指尖一起下沉，会把一次动作拆成好几声。这里按手分组，
        达到 ``palm_press_fingers`` 且时间跨度不超过两帧的事件只留一个。
        落回同一个键的重复事件由 ``_last_tap_time`` 的同键冷却单独处理，
        两指落在不同键上的和弦（多指并行）照常全部发声。
        """
        threshold = int(getattr(self._config, "palm_press_fingers", 5))
        if threshold <= 1 or len(events) < threshold:
            return events
        window = 2.0 * float(getattr(self._config, "frame_dt_hint", 1.0 / 30.0))
        by_hand: dict[str, list[TapEvent]] = {}
        for event in events:
            by_hand.setdefault(event.hand, []).append(event)
        kept: list[TapEvent] = []
        for group in by_hand.values():
            if len(group) >= threshold and max(e.t_down for e in group) - min(
                    e.t_down for e in group) <= window:
                # 保留综合可信度最高的那个（同分时取深度更大的）
                kept.append(max(group, key=lambda e: (e.confidence, e.peak_depth)))
            else:
                kept.extend(group)
        return kept

    def process_many(self, frames: list[HandFrame]) -> list[TapEvent]:  # 批量处理多帧的便捷接口
        """批量处理帧序列，返回按时间排序的全部敲击事件。"""
        events: list[TapEvent] = []  # 汇总所有帧的事件
        for frame in frames:  # 逐帧处理
            events.extend(self.process(frame))  # 追加该帧事件
        events.sort(key=lambda item: item.t_down)  # 汇总后再次排序，保证跨帧有序
        return events  # 返回结果

    def flush(self) -> None:  # 结束会话时清理未闭合的按压
        """丢弃所有仍在进行中的按压（会话结束、没有回弹证据）。"""
        for tracker in self._trackers.values():  # 遍历所有跟踪器
            tracker.state = _State.IDLE  # 回到空闲状态
            tracker.press = None  # 丢弃未闭合的按压
            tracker.needs_release = False
            tracker.missing = 0  # 清空丢失计数
            tracker.prev_t = None  # 断开跨帧插值链路
            tracker.prev_depth = None  # 断开新下压的证据链
            tracker.smooth_v = 0.0  # 速度清零

    def reset(self) -> None:  # 完全重置检测器
        """清空所有跟踪状态与去抖记录。"""
        self._trackers.clear()  # 清空跟踪器
        self._last_tap_time.clear()  # 清空去抖记录
        self._landings.clear()
        self._landing_sides.clear()
        self._recent_taps.clear()  # 清空跨手指联动历史

    def _invalidate_history(self) -> None:  # 让所有跟踪器忘记上一帧的证据
        """断开亚帧插值与速度的跨帧链路，防止用旧样本拼凑出假敲击。"""
        for tracker in self._trackers.values():  # 遍历所有跟踪器
            tracker.prev_t = None  # 清除上一帧时刻
            tracker.prev_depth = None  # 清除上一帧深度
            tracker.smooth_v = 0.0  # 速度清零

    # ------------------------------------------------------------------
    # 内部：跟踪器生命周期
    # ------------------------------------------------------------------

    def _get_tracker(self, side: str, finger: str) -> _Tracker:  # 取出或创建跟踪器
        """按 (手, 手指) 取跟踪器，不存在则新建。"""
        key = (side, finger)  # 字典键
        tracker = self._trackers.get(key)  # 尝试取出已有跟踪器
        if tracker is None:  # 第一次看到这个指尖
            tracker = _Tracker(  # 新建跟踪器
                hand=side,
                finger=finger,
                warmup=self._config.baseline_warmup_frames,  # 先观察几帧再判定
            )
            self._trackers[key] = tracker  # 登记到字典
        return tracker  # 返回跟踪器

    def _log(self, message: str) -> None:  # 诊断日志（默认关闭）
        if self._verbose:
            print(f"[tap] {message}", flush=True)

    def _expire_missing(self, now: float) -> list[TapEvent]:  # 处理画面中消失的手
        """按压过程中如果手消失太久，就放弃这次按压。

        注意：放弃 ≠ 一定不发声。按压阶段已经攒够证据（越阈、落在键上、没判滑音）时，
        会先按“丢失结算”出一次事件，再清理状态。快速敲击的回弹帧最容易丢点，
        旧逻辑在这里直接丢弃，表现就是“手指明明按下去了却没有声音”。
        """
        limit = self._config.max_missing_frames * self._config.frame_dt_hint  # 允许消失的最长时间
        events: list[TapEvent] = []
        for tracker in self._trackers.values():  # 遍历所有跟踪器
            if tracker.state is not _State.PRESSING:  # 只关心按压中的跟踪器
                continue  # 空闲状态无需处理
            if tracker.last_seen is None:  # 还没有见过（理论上不会发生）
                continue  # 跳过
            if now - tracker.last_seen > limit:  # 消失时间超过容忍上限
                event = self._abort(tracker, now, settle=True)  # 放弃这次按压（可能结算一次）
                if event is not None:
                    events.append(event)
        events.sort(key=lambda item: item.t_down)
        return events

    # ------------------------------------------------------------------
    # 内部：单帧状态机
    # ------------------------------------------------------------------

    def _update_tracker(self, tracker: _Tracker, now: float, tip: Landmark, contact=None) -> TapEvent | None:  # 单指尖单帧更新
        """更新一个指尖的状态机，必要时返回敲击事件。"""
        cfg = self._config  # 缩短参数访问路径
        if self._precision and (not self._is_valid(tip) or tip.key_id is None):
            # Never finish a pending tap by crossing the paper boundary.
            self._trackers.pop((tracker.hand, tracker.finger), None)
            return None
        tracker.last_seen = now  # 记录本帧“看到了”这个指尖
        # 手断流太久：旧基线/旧速度/未闭合的按压都不可信。
        # 不重建的话，手重新出现时仍拿“消失前的高度”比较，会凭空多出一次下压。
        if tracker.last_t is not None and now - tracker.last_t > cfg.baseline_reset_gap:
            tracker.rest_y = None
            tracker.rest_rel = None
            tracker.needs_release = False
            tracker.warmup = cfg.baseline_warmup_frames
            tracker.warmup_min_y = None
            tracker.warmup_min_rel = None
            tracker.recent_y.clear()
            tracker.recent_rel.clear()
            tracker.state = _State.IDLE
            tracker.press = None
            tracker.prev_t = None
            tracker.prev_depth = None
            tracker.smooth_v = 0.0

        valid = self._is_valid(tip)  # 判断指尖样本是否可信
        if valid and tracker.last_t is not None and now <= tracker.last_t:  # 时间没有前进（重复帧/乱序）
            return None  # 忽略该样本，避免除零与状态错乱
        if tracker.rest_y is None:  # 首次看到这个指尖 / 断流后重建
            tracker.rest_y = tip.y  # 先用当前高度占位，预热期会继续修正
        if valid:
            # 抗尖峰短窗口：只保留最近 3 帧样本，供“抬起”基线判断用。
            # 多指时 MediaPipe 常给出单帧向上跳变，直接拿当前帧做“上快”跟随
            # 会把基线永久抬高，随后的 2~3mm 真实下压就再也越不过阈值。
            tracker.recent_y.append(float(tip.y))
            if tip.relative_y is not None:
                tracker.recent_rel.append(float(tip.relative_y))
        # 深度换算成毫米：同一个归一化深度，在画面近处和远处对应的真实位移差很多。
        # depth_scale_mm 由单应性按指尖像素位置给出；缺失时用 400mm/单位兜底。
        scale = float(getattr(tip, "depth_scale_mm", 400.0) or 400.0)
        if not (50.0 <= scale <= 5000.0):
            scale = 400.0
        depth = self._depth(tracker, tip, scale)  # 正值表示比静止位置更靠下（按下方向）
        # 单独保留“相对掌心”的下压量：总深度取绝对/相对两者较大值，
        # 但判断被动联动时必须知道手指自己主动弯曲了多少。
        relative_depth = None
        if tip.relative_y is not None and tracker.rest_rel is not None:
            relative_depth = (float(tip.relative_y) - tracker.rest_rel) * scale
        velocity = self._velocity(tracker, now, depth, valid)  # 计算平滑后的纵向速度
        if tracker.state is _State.IDLE:  # 空闲状态：寻找“按下开始”
            event = self._handle_idle(tracker, now, tip, depth, relative_depth, velocity, valid, scale, contact)  # 空闲态处理
        else:  # 按压中：寻找“回弹结束”或“判定为滑音”
            event = self._handle_pressing(tracker, now, tip, depth, relative_depth, velocity, valid)  # 按压态处理
        if not valid:  # 无效样本不更新插值/速度历史
            tracker.prev_t = None  # 断开亚帧插值链路
            tracker.prev_depth = None  # 断开“连续两次观测”的证据链
            tracker.smooth_v = 0.0  # 速度清零，避免跨不可见帧累积
            return event  # 直接返回（可能为空）
        tracker.prev_x = tip.x
        tracker.prev_key = tip.key_id
        tracker.prev_t = now  # 记录本帧时刻，供下次亚帧插值
        tracker.prev_depth = depth  # 记录本帧深度，供下次亚帧插值
        tracker.last_t = now  # 记录有效样本时刻
        tracker.last_depth = depth  # 记录有效样本深度
        tracker.smooth_v = velocity  # 保存平滑速度
        return event  # 返回事件

    def _observe_finger_motion(self, hand, now: float) -> None:
        """先观察整手，再按指结算。抬起的手指没有 TapEvent，也可能带动邻指。"""
        for finger in self._active_fingers:
            tracker = self._get_tracker(hand.side, finger)
            tip = hand.landmarks[TIP_INDEX[finger]]
            tracker.assist_depth = 0.0
            if (not self._calibrated or not self._is_valid(tip)
                    or tracker.prev_t is None or not 0 < now - tracker.prev_t <= .1
                    or tracker.rest_rel is None or tip.relative_y is None
                    or not tracker.recent_rel or tip.key_id is None):
                tracker.motion_mm = 0.0
                continue
            scale = tip.depth_scale_mm or 400.0
            if not 50 <= scale <= 5000:
                scale = 400.0
            relative = (tip.relative_y - tracker.rest_rel) * scale
            step = (tip.relative_y - tracker.recent_rel[-1]) * scale
            # 连续弹奏时基线会跟着抬高。回弹到基线也能带动邻指，不能只看距基线的值。
            # 向上只作为邻指抑制证据，永远不把抬指本身当作一个新音。
            lift = (max(tracker.recent_rel) - tip.relative_y) * scale
            motion = lift if step < 0 else relative
            if motion >= self._enter_threshold(finger) and abs(step) >= .5:
                tracker.motion_at = now
                tracker.motion_mm = motion
            # 高亮允许静止、抬起和滑动，麦克风补音只允许连续同键的真实下行。
            moving_down = tracker.recent_y and (tip.y - tracker.recent_y[-1]) * scale >= .5
            if ((not self._precision or moving_down)
                    and tip.key_id == tracker.prev_key and not tracker.needs_release
                    and now >= tracker.cooldown_until and step >= .5
                    and abs(tip.x - tracker.prev_x) <= self._layout.key_width * .35):
                tracker.assist_depth = max(0.0, relative)

    def _neighbor_floor(self, tracker: _Tracker, now: float) -> float:
        cfg = self._config
        if not self._calibrated or not cfg.coupling_suppress or cfg.coupling_window_s <= 0:
            return 0.0
        i = FINGERS.index(tracker.finger)
        strongest = 0.0
        for j in (i - 1, i + 1):
            if not 0 <= j < len(FINGERS):
                continue
            other = self._trackers.get((tracker.hand, FINGERS[j]))
            if other is not None and 0 <= now - other.motion_at <= cfg.coupling_window_s:
                strongest = max(strongest, other.motion_mm)
        # 即使邻指动作特别大，明确独立下压的音仍可通过。
        if self._precision:
            return min(1.7 * self._enter_threshold(tracker.finger),
                       strongest * max(.62, cfg.coupling_relative_ratio))
        return min(1.25 * self._enter_threshold(tracker.finger),
                   strongest * cfg.coupling_relative_ratio)

    def can_assist(self, side: str, finger: str, key: int) -> bool:
        """麦克风只确认当前有主动下压证据的同一指、同一键。"""
        tracker = self._trackers.get((side.lower(), finger))
        return bool(tracker and tracker.prev_t is not None and tracker.prev_key == key
                    and not tracker.needs_release and tracker.assist_depth >= max(
                        .8 * self._enter_threshold(finger) if self._precision else 0.,
                        .5 * self._enter_threshold(finger), self._neighbor_floor(tracker, tracker.prev_t)))

    def _handle_idle(self, tracker: _Tracker, now: float, tip: Landmark, depth: float, relative_depth: float | None, velocity: float, valid: bool, scale: float, contact=None) -> TapEvent | None:  # 空闲态逻辑
        """空闲态：更新基线，并在满足条件时进入按压态。"""
        cfg = self._config  # 参数别名
        # 每根手指的进入阈值：无名指/小指/拇指的行程天然更小，单独缩放，
        # 避免它们在 3.0mm 的统一门槛下被稳定漏掉。
        enter = self._enter_threshold(tracker.finger)
        if self._precision and tracker.prev_t is not None:
            if (tracker.prev_key != tip.key_id or now - tracker.prev_t > .1
                    or abs(tip.x - tracker.prev_x) > self._layout.key_width * .35):
                tracker.assist_depth = 0.
                return None
        if tracker.rest_y is None:  # 理论防御：基线还没建立
            return None  # 本帧无法判断
        # 只有接近阈值的独立下压才询问 CNN。正常下压直接走原判定，
        # 轻敲通过后也要满足持续时长、回弹、联动抑制和同键去重。
        light = .8 * enter
        if (contact is not None and self._calibrated and valid and not tracker.needs_release
                and now >= tracker.cooldown_until and tracker.prev_t is not None
                and now - tracker.prev_t <= .1 and tracker.prev_depth is not None
                and tracker.prev_depth < light <= depth < enter
                and tip.key_id is not None and tip.key_id == tracker.prev_key
                and abs(tip.x - tracker.prev_x) <= self._layout.key_width * .35
                and relative_depth is not None and relative_depth >= light * .8
                # 滤波可能使轻敲在速度峰值后一帧才越阈，按手指行程调整速度门槛。
                and max(velocity, tracker.smooth_v) >= cfg.min_down_velocity * .75 * enter / max(1e-6, cfg.press_depth_enter)
                ):
            if contact(tracker.finger, tip):
                enter = light
            elif self._precision:
                tracker.assist_depth = 0.
        # 预热：刚看到指尖时，用户可能已经把手指按在纸上。
        # 如果直接把第一帧当“静止高度”，之后永远压不到阈值（基线太低）。
        # 先观察几帧，取最高点（y 最小）作为悬停基线，再开始判定。
        # 首个真实样本只能建基线。预热中若已出现相对掌心的明确下压，
        # 把它交给正常的按压状态机，仍须后续帧确认，绝不直接发声。
        early_stroke = (
            valid and tracker.prev_depth is not None and tracker.prev_depth < enter <= depth
            and velocity >= cfg.min_down_velocity
            and (relative_depth is None or relative_depth >= enter * .65)
        )
        if tracker.warmup > 0 and not early_stroke:
            if valid:
                if tracker.warmup_min_y is None or tip.y < tracker.warmup_min_y:
                    tracker.warmup_min_y = tip.y
                tracker.rest_y = tracker.warmup_min_y
                if tip.relative_y is not None:
                    if (tracker.warmup_min_rel is None
                            or tip.relative_y < tracker.warmup_min_rel):
                        tracker.warmup_min_rel = tip.relative_y
                    tracker.rest_rel = tracker.warmup_min_rel
                tracker.warmup -= 1
            return None
        if not valid:  # 不可信样本
            return None  # 不作为按下证据
        tracker.warmup = 0
        if tracker.needs_release:
            if depth > self._exit_threshold(tracker.finger):
                return None
            tracker.needs_release = False
        # 基线要能跟手整体上下移动，但必须“上快下慢”：
        # - 手指抬得比基线还高（> baseline_lift_mm）：说明基线估计偏低，快速跟上去；
        # - 手指在基线附近/略低：慢慢跟，避免把真正的下压当成基线漂移吃掉。
        # “抬得多高”取最近 3 帧里最高的位置（recent_y 的最小值），这样单帧尖峰
        # 不会把基线抬走；真正的抬手最多晚 2 帧跟上，用户感知不到。
        lift_ref = min(tracker.recent_y) if tracker.recent_y else tip.y
        lift_mm = (tracker.rest_y - lift_ref) * scale
        if lift_mm > cfg.baseline_lift_mm:
            tracker.rest_y += cfg.baseline_fast_alpha * (lift_ref - tracker.rest_y)
        elif depth < enter * 0.5:
            tracker.rest_y += cfg.baseline_alpha * (tip.y - tracker.rest_y)
        # 相对掌心基线同理：只跟“确实抬起来了”的窗口最高点。
        if tracker.rest_rel is not None and tip.relative_y is not None:
            rel_ref = min(tracker.recent_rel) if tracker.recent_rel else tip.relative_y
            if self._precision and len(tracker.recent_rel) == 3:
                # A single up-jump followed by recovery is not a downstroke.
                rel_ref = sorted(tracker.recent_rel)[1]
            rel_lift = (tracker.rest_rel - rel_ref) * scale
            if rel_lift > cfg.baseline_lift_mm:
                tracker.rest_rel += cfg.baseline_fast_alpha * (rel_ref - tracker.rest_rel)
            elif depth < enter * 0.5:
                tracker.rest_rel += cfg.baseline_alpha * (tip.relative_y - tracker.rest_rel)
        depth = self._depth(tracker, tip, scale)  # 基线变化后按毫米重算深度
        if now < tracker.cooldown_until:  # 仍处于丢弃后的冷却期
            return None  # 暂不接受新按压
        if tracker.prev_depth is None:  # 没有相邻的上一帧观测
            return None  # 无法证明这是“从键面上方压下来”的新动作
        if tracker.prev_depth >= enter:  # 上一帧已经处于按下深度
            return None  # 说明手指一直按着，本次不是新的下压
        if depth < enter:  # 还没达到按下阈值
            return None  # 继续等待
        # 速度不作为硬性否决：慢速下压（约 15mm/s）也要能响。
        # 只保留一个很低的下限（参考速度的 15%，默认约 3.6mm/s），
        # 用来排除“深度只是抖动、指尖几乎没在往下走”的纯横向平移。
        velocity_floor = cfg.min_down_velocity * cfg.velocity_floor_ratio
        if self._precision and enter != light:
            # An upstroke of the palm can increase relative depth without a real tap.
            travel = (tip.y - tracker.recent_y[-2]) * scale if len(tracker.recent_y) >= 2 else 0.
            if travel < .35 or velocity < .55 * cfg.min_down_velocity:
                tracker.assist_depth = 0.
                return None
        if velocity < velocity_floor:
            self._log(f"越阈但纵向速度 {velocity:.1f}mm/s < 下限 "
                      f"{velocity_floor:.1f}mm/s（疑似纯平移）")
            return None  # 不算敲击
        key = tip.key_id if self._calibrated else self._layout.key_at(tip.x)  # 指尖横坐标映射到琴键
        if key is not None and not (0 <= key < NUM_KEYS):  # 异常键号
            key = None  # 当作"暂时不在键上"，不要因此否决整次下压
        # 注意：这里**不要求**按下瞬间已经在键上。
        # 手指从纸面上方压下来时，触发阈值的那一帧可能还在键床上方（y 略小），
        # 旧代码此时直接 return，等再压深时又因为 prev_depth 已过阈值而永远不启动，
        # 表现为"靠近键床上沿的键怎么敲都不响"。允许带 None 启动，后面按最深处补票。
        t_start = self._crossing_time(tracker.prev_t, now, tracker.prev_depth, depth, enter)  # 亚帧插值求越过阈值时刻
        tracker.state = _State.PRESSING  # 进入按压态
        weight = max(depth, 1e-6)  # 本帧对键位的投票权重：压得越深越可信
        tracker.press = _Press(  # 创建按压记录
            t_start=t_start,  # 按下开始时刻
            key_start=key,  # 起始键号（仅作诊断，不用于否决结果）
            x_start=tip.x,  # 起始横坐标
            depth_peak=depth,  # 当前深度作为初始峰值
            velocity_peak=velocity,  # 当前速度作为初始峰值
            frames=1,  # 第一帧
            keys=[] if key is None else [key],  # 第一个键号样本
            key_votes={} if key is None else {key: weight},  # 深度加权票数
            vis_sum=tip.visibility,  # 可见度累加
            neighbor_floor=self._neighbor_floor(tracker, now),
            rel_depth_peak=relative_depth,  # 相对掌心的主动下压量
        )
        tracker.missing = 0  # 重置丢失计数
        self._log(f"越阈进入按压 {tracker.hand}/{tracker.finger} "
                  f"depth={depth:.1f}mm v={velocity:.0f}mm/s key={key}")
        # 低帧率下，两帧之间可能已完成大部分下压。必须在上一帧已有
        # 明确下沉、这一帧继续主动弯曲且键位稳定时，才使用越阈前的证据。
        # 只有一个突变样本、整手平移或未标定时仍等待下一帧。
        if (cfg.hold_commit_seconds > 0 and self._calibrated
                and key is not None and key == tracker.prev_key
                and tracker.prev_t is not None and now - tracker.prev_t <= .1
                and tracker.prev_depth >= .5 * enter and tracker.smooth_v >= velocity_floor
                and abs(tip.x - tracker.prev_x) <= self._layout.key_width * .35
                and velocity >= 2 * cfg.min_down_velocity
                and relative_depth is not None and relative_depth >= 2 * enter):
            return self._commit_held(tracker, now)
        return None

    def _commit_held(self, tracker: _Tracker, now: float) -> TapEvent | None:
        # _finish_press 仍检查最短时长、帧数、键位、置信度和被动联动。
        event = self._finish_press(tracker, now, now)
        if event is not None:
            tracker.needs_release = True
            tracker.state = _State.IDLE
            tracker.press = None
            tracker.missing = 0
        return event

    def _handle_pressing(self, tracker: _Tracker, now: float, tip: Landmark, depth: float, relative_depth: float | None, velocity: float, valid: bool) -> TapEvent | None:  # 按压态逻辑
        """按压态：累积证据，判断滑音/超时，或在回弹时输出事件。"""
        cfg = self._config  # 参数别名
        exit_ = self._exit_threshold(tracker.finger)  # 该手指的抬起阈值（与进入阈值同比例缩放）
        press = tracker.press  # 取出进行中的按压
        if press is None:  # 防御：状态不一致
            tracker.state = _State.IDLE  # 回到空闲
            return None  # 本帧不产生事件
        if now - press.t_start > cfg.max_press_duration:  # 按压时间过长（与样本是否有效无关）
            self._log(f"放弃 {tracker.hand}/{tracker.finger}：按住超时 "
                      f"{now - press.t_start:.2f}s")
            self._abort(tracker, now)  # 判定为长按，丢弃
            return None  # 不产生事件
        if not valid:  # 无效样本
            tracker.missing += 1  # 丢失计数加一
            if tracker.missing > cfg.max_missing_frames:  # 丢失超过容忍帧数
                self._log(f"放弃 {tracker.hand}/{tracker.finger}：连续丢失 "
                          f"{tracker.missing} 帧")
                # 证据够就照常结算发声（回弹帧丢失不该吞掉已经发生的敲击），
                # 不够才真正丢弃。
                return self._abort(tracker, now, settle=True)  # 放弃该次按压（可能结算一次）
            return None  # 无效帧不参与几何判定
        if self._precision and tip.key_id != press.key_start:
            self._abort(tracker, now)
            tracker.assist_depth = 0.
            return None
        if abs(tip.x - press.x_start) > self._layout.key_width * cfg.slide_x_ratio:  # 横向漂移过大
            drift = abs(tip.x - press.x_start) / max(1e-6, self._layout.key_width)
            self._log(f"放弃 {tracker.hand}/{tracker.finger}：横向漂移 "
                      f"{drift * 100:.0f}% 键宽")
            self._abort(tracker, now)  # 判定为滑音，丢弃
            return None  # 不产生事件
        key = tip.key_id if self._calibrated else self._layout.key_at(tip.x)  # 当前键号
        if (self._precision and press.frames == 1 and depth <= exit_
                and tracker.prev_t is not None and now - tracker.prev_t < .045):
            # A single down-jump that disappears in one normal video frame.
            tracker.state = _State.IDLE
            tracker.press = None
            return None
        press.frames += 1  # 帧数加一（有效帧都算，即使这一帧没落在键上）
        press.vis_sum += tip.visibility  # 累加可见度
        press.depth_peak = max(press.depth_peak, depth)  # 更新最大深度
        if relative_depth is not None:
            press.rel_depth_peak = (relative_depth if press.rel_depth_peak is None
                                    else max(press.rel_depth_peak, relative_depth))
        press.velocity_peak = max(press.velocity_peak, velocity)  # 更新最大速度
        tracker.missing = 0  # 有有效样本就清空丢失计数
        if key is not None:
            press.keys.append(key)  # 记录键号样本
            # 深度加权：越接近压到底的帧，越能代表"手指真正落在哪个键"。
            # 起始帧在纸面上方，透视偏移最大，旧代码却用它一票否决，是错键主因。
            press.key_votes[key] = press.key_votes.get(key, 0.0) + max(depth, 1e-6)
        if depth > exit_:  # 还没回到抬起阈值
            # 连续两帧落在同一键、下压充分且横向稳定时提前确认。
            # 轻按、手腕整体下沉、跨键等仍等回弹或完整的 hold 窗口。
            enter = self._enter_threshold(tracker.finger)
            firm = (
                key is not None and key == press.key_start
                and len(press.key_votes) == 1 and len(press.keys) == press.frames
                and tracker.prev_depth is not None and tracker.prev_depth >= enter
                and depth >= enter and press.depth_peak >= 1.25 * enter
                and press.velocity_peak >= cfg.min_down_velocity
                and abs(tip.x - press.x_start) <= self._layout.key_width * .35
                and (press.rel_depth_peak is None or press.rel_depth_peak >= .65 * enter)
            )
            hold = cfg.hold_commit_seconds
            if hold > 0 and (firm or now - press.t_start >= hold):
                return self._commit_held(tracker, now)
            return None
        t_end = self._crossing_time(tracker.prev_t, now, tracker.prev_depth, depth, exit_)  # 亚帧插值求回弹时刻
        event = self._finish_press(tracker, t_end, now)  # 结算这次按压
        tracker.state = _State.IDLE  # 回到空闲态
        tracker.press = None  # 清空按压记录
        tracker.missing = 0  # 清空丢失计数
        # 已确认的音按按下时间去重；抬起后不再为同一根手指额外叠加一个冷却窗。
        if event is None:
            tracker.cooldown_until = now + cfg.refractory_seconds
        return event  # 返回可能为 None 的事件

    # ------------------------------------------------------------------
    # 内部：结算与工具函数
    # ------------------------------------------------------------------

    def _finish_press(self, tracker: _Tracker, t_end: float, now: float) -> TapEvent | None:  # 把按压记录结算成事件
        """校验按压证据，合格时构造 TapEvent，否则返回 None。"""
        cfg = self._config  # 参数别名
        press = tracker.press  # 取出按压记录
        if press is None:  # 防御
            return None  # 没有记录可结算
        if press.passive:  # 已判定为相邻手指带动，整次按压都不再发声
            return None
        if press.frames < cfg.min_press_frames:  # 按下帧数太少
            self._log(f"丢弃 {tracker.hand}/{tracker.finger}：帧数 {press.frames} < "
                      f"{cfg.min_press_frames}")
            return None  # 视为抖动
        duration = t_end - press.t_start  # 按压持续时长
        if duration < cfg.min_press_duration:  # 时长太短
            self._log(f"丢弃 {tracker.hand}/{tracker.finger}：时长 {duration * 1000:.0f}ms < "
                      f"{cfg.min_press_duration * 1000:.0f}ms")
            return None  # 视为抖动
        if duration > cfg.max_press_duration:  # 时长过长（理论上已被超时分支拦截）
            self._log(f"丢弃 {tracker.hand}/{tracker.finger}：时长 {duration:.2f}s 过长")
            return None  # 不是敲击
        # 以“深度加权票数”选键，而不是按帧数或起始帧：
        # 手指压到底的那几帧最接近纸面，透视误差最小，最能代表真实落点。
        if press.key_votes:
            key = max(press.key_votes, key=press.key_votes.get)
            total_votes = sum(press.key_votes.values())
            stability = press.key_votes[key] / total_votes if total_votes > 0 else 0.0
        else:  # 防御：整次按压都没有落在键上
            counts = Counter(press.keys)  # 统计每个键出现的帧数
            if not counts:
                self._log(f"丢弃 {tracker.hand}/{tracker.finger}：整次按压都没落在键上")
                return None
            key, stable_frames = counts.most_common(1)[0]
            stability = stable_frames / max(press.frames, 1)
        if stability < cfg.key_stability_ratio:  # 按键过程中跨键过多
            self._log(f"丢弃 {tracker.hand}/{tracker.finger}：键稳定性 "
                      f"{stability:.2f} < {cfg.key_stability_ratio}")
            return None  # 判定为滑音
        # 不再用 key != key_start 否决：按下开始瞬间指尖还在纸面上方，
        # 透视会让横坐标偏 1~2 个键宽，旧逻辑会把正确的敲击直接丢掉。
        last = self._last_tap_time.get(key)  # 该琴键上一次敲击的按下时刻
        if last is not None and press.t_start - last + 1e-9 < cfg.refractory_seconds:  # 间隔过短
            self._log(f"丢弃 {tracker.hand}/{tracker.finger}：同键冷却 "
                      f"{press.t_start - last:.3f}s < {cfg.refractory_seconds}s")
            return None  # 去抖，避免同一次敲击被相邻手指重复触发
        mean_vis = press.vis_sum / press.frames  # 平均可见度
        depth_score = min(1.0, press.depth_peak / (self._enter_threshold(tracker.finger) * 2.0))  # 深度得分，封顶 1（按手指阈值归一）
        # 速度改为“加权项”而不是硬门槛：达到参考速度即满分，
        # 20mm/s 的慢速下压也能拿到约 0.7 的速度分，不会被一刀切掉。
        velocity_score = min(1.0, press.velocity_peak / max(1e-6, cfg.min_down_velocity))
        confidence = (0.45 * stability + 0.25 * mean_vis
                      + 0.15 * depth_score + 0.15 * velocity_score)  # 综合可信度
        if confidence < cfg.confidence_threshold:  # 可信度不足
            self._log(f"丢弃 {tracker.hand}/{tracker.finger}：可信度 "
                      f"{confidence:.2f} < {cfg.confidence_threshold}")
            return None  # 丢弃低质量事件
        # 所有质量校验通过后，再判断它是不是相邻主动手指带来的被动运动。
        # 被抑制的记录也保留：小指可以与“被中指带动的无名指”相邻比较，
        # 并沿着 leader 追溯到真正的主动中指，而不是把中指+小指的和弦规则扩大化。
        record = _TapRecord(
            t_down=press.t_start,
            hand=tracker.hand,
            finger=tracker.finger,
            depth=press.depth_peak,
            relative_depth=press.rel_depth_peak,
        )
        leader = self._passive_leader(record)
        record.leader = leader
        if (leader is None and press.neighbor_floor > 0 and press.rel_depth_peak is not None
                and press.rel_depth_peak < press.neighbor_floor):
            # 邻指可能仍在抬起或尚未结算，不能只和已经发声的指尖比较。
            # 不写入发声历史，也不占该键冷却；同一次按压若继续独立下压仍可通过。
            return None
        self._recent_taps.append(record)
        if leader is not None:
            press.passive = True
            self._log(f"抑制被动联动 {tracker.hand}/{tracker.finger}："
                      f"主动指={leader.finger} depth={press.depth_peak:.2f}/"
                      f"{leader.depth:.2f}mm rel={press.rel_depth_peak}/"
                      f"{leader.relative_depth}")
            return None
        self._last_tap_time[key] = press.t_start  # 记录本次敲击时刻用于去抖
        self._log(f"产生事件 {tracker.hand}/{tracker.finger} key={key} "
                  f"depth={press.depth_peak:.1f}mm v={press.velocity_peak:.0f}mm/s "
                  f"conf={confidence:.2f}")
        return TapEvent(  # 构造不可变的敲击事件
            key=key,  # 琴键编号
            t_down=press.t_start,  # 按下时刻
            t_up=max(t_end, press.t_start),  # 回弹时刻，防御负时长
            hand=tracker.hand,  # 左右手
            finger=tracker.finger,  # 手指名称
            peak_depth=press.depth_peak,  # 最大深度
            peak_velocity=press.velocity_peak,  # 最大下压速度
            confidence=confidence,  # 综合可信度
        )

    def _abort(self, tracker: _Tracker, now: float, *, settle: bool = False) -> TapEvent | None:  # 丢弃当前按压
        """放弃进行中的按压，并进入短暂冷却。

        ``settle=True`` 时先尝试按当前证据结算一次：用于“按压已经成立、但回弹/后续帧丢失”
        的场景。结算仍然要走 ``_finish_press`` 的全部校验（帧数、时长、键稳定性、
        同键冷却、可信度），所以不会因为放宽放弃策略而放大误响。
        """
        event = None
        if (settle and not self._precision and self._config.settle_on_loss and tracker.state is _State.PRESSING
                and tracker.press is not None and tracker.press.frames >= 2):
            event = self._finish_press(tracker, now, now)  # 以当前时刻作为抬起时刻结算
        tracker.state = _State.IDLE  # 回到空闲
        tracker.press = None  # 清空按压记录
        tracker.missing = 0  # 清空丢失计数
        tracker.prev_t = None  # 断开跨帧插值链路
        tracker.prev_depth = None  # 断开新下压的证据链
        tracker.smooth_v = 0.0  # 速度清零
        tracker.cooldown_until = now + self._config.refractory_seconds  # 冷却，避免立即重复触发
        return event

    def mark_key_tapped(self, key: int | None, timestamp: float) -> None:  # 外部辅助通道登记一次发声
        """登记“这个键刚刚已经响过”，让视觉链路在冷却窗口内不再重复发声。

        麦克风辅助敲击会在同一击上抢在视觉判定之前发声；如果视觉随后把同一次按压
        也结算出来，就会听到两下。这里复用已有的同键冷却表，天然完成去重。
        """
        if key is None:
            return
        key = int(key)
        if 0 <= key < NUM_KEYS:
            self._last_tap_time[key] = float(timestamp)

    def _passive_leader(self, record: _TapRecord) -> _TapRecord | None:
        """若 ``record`` 更像相邻手指带来的被动运动，返回真正的主动指。

        比较范围严格限制为：同一只手、相邻手指、按下开始时刻落在短时间窗内。
        主动指确实在弯曲发力时，优先看跟随者相对掌心是否也主动下压；跟随者
        即使被带着压得很深，只要主动相对量不足仍抑制。只有相对量不可用时才
        退回总深度比例，因此真实和弦里“较轻但确实主动”的音不会被误删。
        """
        cfg = self._config
        if not cfg.coupling_suppress:
            return None
        window = max(0.0, float(cfg.coupling_window_s))
        if window <= 0:
            return None
        record_index = FINGERS.index(record.finger)
        for previous in reversed(self._recent_taps):
            if previous.hand != record.hand:
                continue
            lag = record.t_down - previous.t_down
            # 允许 20ms 的亚帧插值误差；更晚出现的记录不能反过来当领先者。
            if lag < -0.020 or lag > window:
                continue
            if abs(record_index - FINGERS.index(previous.finger)) != 1:
                continue
            # previous 若也是跟随者，就沿联动链找到真正的主动指；
            # 但当前手指仍只与相邻的 previous 比较，不直接扩大比较范围。
            leader = previous.leader or previous
            if not -0.020 <= record.t_down - leader.t_down <= window:
                continue
            leader_rel = (leader.relative_depth if leader.relative_depth is not None
                          else leader.depth)
            record_rel = (record.relative_depth if record.relative_depth is not None
                          else record.depth)
            depth_weak = record.depth < leader.depth * float(cfg.coupling_depth_ratio)
            # 主动指只要有明确的相对掌心下压，就以相对量为准；不要再除以总深度，
            # 否则整只手下落较多时会错误地认为这个主动量“不可靠”。
            relative_reliable = (leader.relative_depth is not None and
                                 leader_rel >= max(0.8, self._enter_threshold(leader.finger) * 0.65))
            if relative_reliable and record.relative_depth is not None:
                # 跟随指无论总深度被带得多深，只要主动相对量不足就抑制；
                # 真实和弦中较轻但主动下压充分的音则会保留下来。
                if record_rel < leader_rel * float(cfg.coupling_relative_ratio):
                    return leader
            elif depth_weak:
                # 缺少相对掌心证据时才退回总深度比例；手腕下压型真实和弦
                # 各指深度接近，不会在这里被过滤。
                return leader
        return None

    def _enter_threshold(self, finger: str) -> float:  # 该手指的“按下开始”阈值（毫米）
        """按手指缩放的进入阈值。

        无名指、小指更短，拇指发力方向偏斜，它们敲同一张纸时在图像里的纵向
        行程只有食指/中指的七到八成。统一用 3.0mm 会把这几根手指稳定漏掉，
        而放宽全局阈值又会增加食指/中指的误响，所以按手指单独缩放。
        """
        cfg = self._config
        scales = cfg.finger_enter_scale or {}
        scale = float(scales.get(str(finger), 1.0) or 1.0)
        return max(.2, cfg.press_depth_enter * scale)

    def _exit_threshold(self, finger: str) -> float:  # 该手指的“抬起”阈值（毫米）
        """抬起阈值与进入阈值保持同样的回差比例，避免短手指滞回变窄。"""
        cfg = self._config
        ratio = cfg.press_depth_exit / max(1e-6, cfg.press_depth_enter)
        return self._enter_threshold(finger) * ratio

    def _depth(self, tracker: _Tracker, tip: Landmark, scale: float) -> float:  # 计算指尖下压深度（毫米）
        """返回该指尖的下压深度：绝对高度与“相对掌心高度”两者取大。

        为什么要两者取大：
        - 只用绝对高度：整只手一起落下弹和弦时，指尖确实压到纸上，但每根手指的
          行程会被各自的悬停基线吃掉一部分，实测 2~3mm 的和弦会整体漏响；
        - 只用相对掌心：手腕不动、只靠手指弯曲发力时准确，但“手腕整体下压”的
          和弦相对行程几乎为 0。
        取较大值即可覆盖两种发力方式；误响仍由迟滞 + 速度下限 + 键稳定性把关。
        """
        depth_abs = (tip.y - tracker.rest_y) * scale
        if not self._config.palm_relative or tip.relative_y is None:
            return depth_abs
        if tracker.rest_rel is None:  # 相对基线还没建立（例如首帧没有掌心参考）
            tracker.rest_rel = float(tip.relative_y)
        depth_rel = (float(tip.relative_y) - tracker.rest_rel) * scale
        if self._precision:
            # Pure wrist translation is not evidence of individual key presses.
            return depth_rel
        return max(depth_abs, depth_rel)

    def _is_valid(self, tip: Landmark) -> bool:  # 判断指尖样本是否可信
        """指尖样本是否满足可见性与非插值要求。"""
        cfg = self._config  # 参数别名
        if tip.visibility < cfg.min_visibility:  # 可见度太低
            return False  # 不可信
        if tip.presence < cfg.min_visibility:  # 存在置信度太低
            return False  # 不可信
        if cfg.reject_interpolated and tip.interpolated:  # 该点是 A 插值补出来的
            return False  # 不可作为敲击证据
        return True  # 通过所有检查

    def _velocity(self, tracker: _Tracker, now: float, depth: float, valid: bool) -> float:  # 计算平滑纵向速度
        """返回平滑后的纵向速度（向下为正，毫米/秒）。"""
        if not valid:  # 无效样本不参与速度估计
            return tracker.smooth_v  # 沿用上一次的平滑速度
        if tracker.last_t is None or tracker.last_depth is None:  # 第一次有效样本
            return 0.0  # 没有历史，速度为 0
        dt = now - tracker.last_t  # 采样间隔
        if dt <= 0:  # 重复时间戳
            return tracker.smooth_v  # 沿用旧值
        raw = (depth - tracker.last_depth) / dt  # 原始纵向速度（毫米/秒）
        alpha = self._config.velocity_smoothing  # 低通系数
        return alpha * tracker.smooth_v + (1.0 - alpha) * raw  # 一阶低通，抑制抖动

    @staticmethod  # 纯函数，不依赖实例状态
    def _crossing_time(t0: float | None, t1: float, d0: float, d1: float, threshold: float) -> float:  # 亚帧线性插值
        """估计深度曲线越过 threshold 的时刻。"""
        if t0 is None or t1 <= t0:  # 没有上一帧或时间异常
            return t1  # 退化为当前帧时刻
        delta = d1 - d0  # 深度变化量
        if abs(delta) < 1e-9:  # 深度几乎没变
            return t1  # 无法插值，取当前帧
        fraction = (threshold - d0) / delta  # 阈值在两点之间的比例
        fraction = min(1.0, max(0.0, fraction))  # 钳制到 [0, 1]，防止外推
        return t0 + fraction * (t1 - t0)  # 线性插值得到亚帧时刻
