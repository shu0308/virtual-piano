"""敲击检测：从连续手部帧中识别“手指真的按下并回弹”。

核心思路（参考虚拟钢琴/触控敲击检测的常见做法）：
1. **迟滞双阈值**：指尖下压深度超过 ``press_depth_enter`` 才算“按下开始”，
   回落到 ``press_depth_exit`` 才算“抬起”。两个阈值不同，天然抗抖动，
   并且“先过上线、再回下线”本身就证明了这是一次按下-回弹，而不是悬停。
2. **速度门限**：只按下得够快（``min_down_velocity``）的样本，指尖缓慢下沉
   或悬停不会被当成敲击。
3. **滑音抑制**：按下期间如果横向漂移超过“键宽 × slide_x_ratio”，或者
   同一次按压覆盖了多个键且单一键占比不足，就判定为“指尖划过键位”并丢弃。
4. **时长约束**：太短是抖动，太长是按住不放，都不是“敲击”。
5. **可见性/插值门控**：A 部分插值出来的点或低 visibility 的点不能作为证据。
6. **亚帧插值**：用线性插值估计越过阈值的那一瞬间，30fps 下也能把时刻误差
   压到一帧以内，这对 offset 校准和判定精度很关键。

状态机每个 (手, 手指) 一份：IDLE → PRESSING → IDLE。
"""

from __future__ import annotations  # 延迟解析类型注解

from collections import Counter  # 统计按下期间指尖落在各个键上的帧数
from dataclasses import dataclass, field  # 数据类，描述按压过程与跟踪器
from enum import Enum  # 跟踪器状态用枚举
from math import isfinite  # 判断 3D 深度是否有效

from .config import DETECTOR_CONFIG, NUM_KEYS, DetectorConfig  # 检测参数与键数
from .keyboard import DEFAULT_LAYOUT, KeyboardLayout  # 25 键布局
from .detector_types import (  # 公共数据类型
    FINGERS,  # 五指名称顺序
    HandFrame,  # 一帧手部数据
    Landmark,  # 关键点
    TapEvent,  # 敲击事件输出
    TIP_INDEX,  # 指尖索引表
)


# 逐指深度增益的合理区间（见 `TapDetector._parse_finger_gain`）：0.2 以下等于
# “这根手指永不发声”，5 以上会把 0.6mm 的抖动放大成一次越阈。区间外的配置项被丢弃。
MIN_FINGER_GAIN = 0.2
MAX_FINGER_GAIN = 5.0


class _State(str, Enum):  # 跟踪器状态    """单个指尖的状态。"""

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


@dataclass(slots=True)  # 每个指尖一个长期跟踪器
class _Tracker:  # 指尖跟踪状态
    """单个 (手, 手指) 的跨帧跟踪器。"""

    hand: str  # 左手或右手（解剖学手别，事件里要显示它）
    finger: str  # 手指名称
    # 这只手在本帧的槽位（h0/h1…）。跟踪器的 key 用槽位，`hand` 仍保留手别：
    # 双手被标成同一侧时，只有槽位能把两只手的跟踪器分开。
    slot: str | None = None
    rest_y: float | None = None  # 指尖静止时的纵坐标（基线），首次出现时初始化
    last_t: float | None = None  # 最近一次有效样本的时刻，用于算速度
    last_depth: float | None = None  # 最近一次有效样本的深度（毫米）
    smooth_v: float = 0.0  # 一阶低通后的纵向速度（毫米/秒）
    prev_depth: float | None = None  # 上一有效帧的深度，用于亚帧插值与“新一次下压”判定
    prev_t: float | None = None  # 上一有效帧的时刻，用于亚帧插值
    state: _State = _State.IDLE  # 当前状态
    press: _Press | None = None  # 进行中的按压（仅 PRESSING 时非空）
    missing: int = 0  # 连续不可见/丢失的帧数
    last_seen: float | None = None  # 最近一次出现在画面中的时刻
    cooldown_until: float = -1e9  # 冷却截止时刻，丢弃后短时间内不再触发
    warmup: int = 0  # 还剩多少帧用于建立静止基线
    warmup_min_y: float | None = None  # 预热期间见过的最小“深度原值”（=最抬起）
    # 深度口径：world（3D 世界坐标掌面法向投影）或 image（图像纵坐标）。
    # 两者单位不同，切换时必须重置基线与速度，否则会凭空造出一次下压。
    channel: str = "image"


class TapDetector:  # 敲击检测器：逐帧输入，事件输出
    """把连续手部帧转换成敲击事件序列。"""

    def __init__(self, config: DetectorConfig = DETECTOR_CONFIG, layout: KeyboardLayout = DEFAULT_LAYOUT, *, calibrated: bool = False, verbose: bool = False) -> None:  # 构造时注入参数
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
        # 图像口径的几何增益：mm/单位乘上它（=tan(相机仰角)），用于把“纸面投影位移”
        # 换算回垂直下落。1.0 表示不校正（改动前的行为）。
        self.image_depth_gain: float = 1.0
        # 逐指深度增益（`detector.finger_gain`，缺省空 = 五指全 1.0）。只乘进**判定用的
        # 深度**（进而带出速度），不动阈值本身，也不动图像口径的 scale 与“抬起”判据。
        self._finger_gain: dict[str, float] = self._parse_finger_gain(
            getattr(config, "finger_gain", None))
        self._trackers: dict[tuple[str, str], _Tracker] = {}  # 每个 (手, 手指) 一个跟踪器
        self._last_tap_time: dict[int, float] = {}  # 每个琴键最近一次敲击的按下时刻，用于去抖

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_finger_gain(raw) -> dict[str, float]:
        """把配置里的 `finger_gain` 洗成 {手指: 增益}。

        配置是手改的（JSON），所以这里只做**边界**校验：未知手指名、非数字、
        非有限值、小于 `MIN_FINGER_GAIN` 或大于 `MAX_FINGER_GAIN` 的条目一律丢掉
        （丢掉 = 该指退回 1.0），而不是抛异常把启动带走。
        上下界不是审美：增益直接乘在毫米深度上，0 会让该指永远敲不响，
        10 会把 0.6mm 的抖动放大成一次越阈。1.0 之外的取值都算“改判定”，
        必须落在一个还能解释的区间里。
        """
        if not raw:
            return {}
        try:
            items = dict(raw).items()
        except (TypeError, ValueError):  # 配置写成了字符串/列表
            return {}
        out: dict[str, float] = {}
        for finger, value in items:
            if finger not in FINGERS:
                continue
            try:
                gain = float(value)
            except (TypeError, ValueError):
                continue
            if not isfinite(gain) or not (MIN_FINGER_GAIN <= gain <= MAX_FINGER_GAIN):
                continue
            if gain != 1.0:  # 1.0 是“没有这一项”，不占字典（乘 1.0 也是精确运算）
                out[str(finger)] = gain
        return out

    def _gain_for(self, finger: str) -> float:
        """某根手指的深度增益（没有配置项时是 1.0）。"""
        return self._finger_gain.get(finger, 1.0)

    def process(self, frame: HandFrame) -> list[TapEvent]:  # 处理一帧，返回本帧新产生的敲击
        """处理一帧手部数据，返回本帧产生的新敲击事件（可能为空）。"""
        self._expire_missing(frame.timestamp)  # 先处理“手在该帧消失”的情况
        if frame.interpolated and self._config.reject_interpolated:  # 整帧都是 A 补出来的
            self._invalidate_history()  # 断开跨帧证据链，避免下一次有效帧误判为新下压
            return []  # 整帧不可信，不作为敲击证据
        events: list[TapEvent] = []  # 收集本帧的敲击事件
        for hand in frame.hands:  # 遍历本帧检测到的每一只手
            # 跟踪器的 key 取**槽位**（有的话）：两只手被标成同一侧时，只按 side 取 key
            # 会让它们共用一套基线/速度/按压状态，同名手指互相抑制，一次下压都出不来。
            # 没有槽位时 key 就是 side，行为与改动前一致。
            slot = getattr(hand, "slot", None)
            key = slot or hand.side
            # 只遍历启用集合里的手指；每根手指各自维护独立的基线/深度状态，
            # 因此食指按下后换中指，也能从各自的状态机里正确产生事件。
            for finger in self._active_fingers:
                tip = hand.landmarks[TIP_INDEX[finger]]  # 取出该手指的指尖关键点
                tracker = self._get_tracker(key, finger, side=hand.side, slot=slot)
                event = self._update_tracker(tracker, frame.timestamp, tip)  # 更新状态机
                if event is not None:  # 本次更新产生了一次敲击
                    events.append(event)  # 收集事件
        events = self._suppress_palm_press(events)  # 抑制手掌整体下压造成的连击
        events.sort(key=lambda item: item.t_down)  # 按按下时刻排序，方便下游按时间处理
        return events  # 返回本帧事件

    def _suppress_palm_press(self, events: list[TapEvent]) -> list[TapEvent]:
        """同一只手多个指尖几乎同时越阈 → 更像手掌整体下压，只保留最可信的一个。

        真实和弦通常不会让 3 根以上指尖在同一两帧内一起越过进入阈值；
        而手掌拍下去时全部指尖一起下沉，会把一次动作拆成好几声。这里按手分组，
        达到 ``palm_press_fingers`` 且时间跨度不超过两帧的事件只留一个。

        分组按 (手别, 槽位)：两只手被标成同一侧时只按手别分组，会把两只手的
        和弦并成一组、只留一个音。没有槽位时分组键与改动前等价。
        """
        threshold = int(getattr(self._config, "palm_press_fingers", 3))
        if threshold <= 1 or len(events) < threshold:
            return events
        window = 2.0 * float(getattr(self._config, "frame_dt_hint", 1.0 / 30.0))
        by_hand: dict[tuple[str, str | None], list[TapEvent]] = {}
        for event in events:
            by_hand.setdefault((event.hand, event.slot), []).append(event)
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
            tracker.missing = 0  # 清空丢失计数
            tracker.prev_t = None  # 断开跨帧插值链路
            tracker.prev_depth = None  # 断开新下压的证据链
            tracker.smooth_v = 0.0  # 速度清零

    def reset(self) -> None:  # 完全重置检测器
        """清空所有跟踪状态与去抖记录。"""
        self._trackers.clear()  # 清空跟踪器
        self._last_tap_time.clear()  # 清空去抖记录

    def mark_key_tapped(self, key: int, timestamp: float) -> None:  # 外部（麦克风）已为这一击发声
        """把“某键刚刚已经响过”写进同一张同键冷却表。

        麦克风辅助补出一个音之后调用它：同一击里视觉链路稍后结算到同一个键时，会在
        `_finish_press` 里被 `refractory_seconds` 的去抖挡掉，不会出现“视觉 + 麦克风
        各响一次”的双击。只写这张表，不动任何阈值与状态机——不调用它时行为逐位不变。
        """
        self._last_tap_time[int(key)] = float(timestamp)

    def _invalidate_history(self) -> None:  # 让所有跟踪器忘记上一帧的证据
        """断开亚帧插值与速度的跨帧链路，防止用旧样本拼凑出假敲击。"""
        for tracker in self._trackers.values():  # 遍历所有跟踪器
            tracker.prev_t = None  # 清除上一帧时刻
            tracker.prev_depth = None  # 清除上一帧深度
            tracker.smooth_v = 0.0  # 速度清零

    # ------------------------------------------------------------------
    # 内部：跟踪器生命周期
    # ------------------------------------------------------------------

    def _get_tracker(self, key: str, finger: str, side: str | None = None,
                     slot: str | None = None) -> _Tracker:  # 取出或创建跟踪器
        """按 (手 key, 手指) 取跟踪器，不存在则新建。

        `key` 有槽位时是槽位（h0/h1…），否则就是手别；`side` 是解剖学手别，只用来填
        跟踪器与事件里的 `hand`/`slot` 字段，不参与 key。
        """
        tracker_key = (key, finger)  # 字典键
        tracker = self._trackers.get(tracker_key)  # 尝试取出已有跟踪器
        if tracker is None:  # 第一次看到这个指尖
            tracker = _Tracker(  # 新建跟踪器
                hand=side or key,
                finger=finger,
                slot=slot,
                warmup=self._config.baseline_warmup_frames,  # 先观察几帧再判定
            )
            self._trackers[tracker_key] = tracker  # 登记到字典
        return tracker  # 返回跟踪器

    def _log(self, message: str) -> None:  # 诊断日志（默认关闭）
        if self._verbose:
            print(f"[tap] {message}", flush=True)

    def _expire_missing(self, now: float) -> None:  # 处理画面中消失的手
        """按压过程中如果手消失太久，就放弃这次按压。"""
        limit = self._config.max_missing_frames * self._config.frame_dt_hint  # 允许消失的最长时间
        for tracker in self._trackers.values():  # 遍历所有跟踪器
            if tracker.state is not _State.PRESSING:  # 只关心按压中的跟踪器
                continue  # 空闲状态无需处理
            if tracker.last_seen is None:  # 还没有见过（理论上不会发生）
                continue  # 跳过
            if now - tracker.last_seen > limit:  # 消失时间超过容忍上限
                self._abort(tracker, now)  # 放弃这次按压，不产生事件

    # ------------------------------------------------------------------
    # 内部：单帧状态机
    # ------------------------------------------------------------------

    def _update_tracker(self, tracker: _Tracker, now: float, tip: Landmark) -> TapEvent | None:  # 单指尖单帧更新
        """更新一个指尖的状态机，必要时返回敲击事件。"""
        cfg = self._config  # 缩短参数访问路径
        tracker.last_seen = now  # 记录本帧“看到了”这个指尖
        # 手断流太久：旧基线/旧速度/未闭合的按压都不可信。
        # 不重建的话，手重新出现时仍拿“消失前的高度”比较，会凭空多出一次下压。
        if tracker.last_t is not None and now - tracker.last_t > cfg.baseline_reset_gap:
            tracker.rest_y = None
            tracker.warmup = cfg.baseline_warmup_frames
            tracker.warmup_min_y = None
            tracker.state = _State.IDLE
            tracker.press = None
            tracker.prev_t = None
            tracker.prev_depth = None
            tracker.smooth_v = 0.0

        valid = self._is_valid(tip)  # 判断指尖样本是否可信
        if valid and tracker.last_t is not None and now <= tracker.last_t:  # 时间没有前进（重复帧/乱序）
            return None  # 忽略该样本，避免除零与状态错乱
        raw, scale, channel = self._depth_channel(tip)  # 本次使用哪个深度口径
        if tracker.channel != channel:  # 口径切换（例如 3D 世界坐标时有时无）
            # 两套口径的单位不可比，旧基线/旧速度/未闭合按压全部作废。
            tracker.channel = channel
            tracker.rest_y = None
            tracker.warmup = cfg.baseline_warmup_frames
            tracker.warmup_min_y = None
            tracker.prev_t = None
            tracker.prev_depth = None
            tracker.last_t = None
            tracker.last_depth = None
            tracker.smooth_v = 0.0
            tracker.state = _State.IDLE
            tracker.press = None
        if tracker.rest_y is None:  # 首次看到这个指尖 / 断流后重建 / 刚换口径
            tracker.rest_y = raw  # 先用当前值占位，预热期会继续修正
        # 深度换算成毫米：world 口径已经是毫米（scale=1）；image 口径要按指尖
        # 所在位置把归一化 y 换算成毫米（近处/远处灵敏度不同）。
        # `gain` 是逐指增益（缺省 1.0）：只乘在判定用的深度上，`scale` 本身不动，
        # 所以下面“抬得比基线高”的判据不受它影响。
        gain = self._gain_for(tracker.finger)
        depth = (raw - tracker.rest_y) * scale * gain  # 正值表示比静止位置更靠下（按下方向）
        velocity = self._velocity(tracker, now, depth, valid)  # 计算平滑后的纵向速度
        if tracker.state is _State.IDLE:  # 空闲状态：寻找“按下开始”
            event = self._handle_idle(tracker, now, tip, raw, depth, velocity, valid, scale,
                                      gain)  # 空闲态处理
        else:  # 按压中：寻找“回弹结束”或“判定为滑音”
            event = self._handle_pressing(tracker, now, tip, depth, velocity, valid)  # 按压态处理
        if not valid:  # 无效样本不更新插值/速度历史
            tracker.prev_t = None  # 断开亚帧插值链路
            tracker.prev_depth = None  # 断开“连续两次观测”的证据链
            tracker.smooth_v = 0.0  # 速度清零，避免跨不可见帧累积
            return event  # 直接返回（可能为空）
        tracker.prev_t = now  # 记录本帧时刻，供下次亚帧插值
        tracker.prev_depth = depth  # 记录本帧深度，供下次亚帧插值
        tracker.last_t = now  # 记录有效样本时刻
        tracker.last_depth = depth  # 记录有效样本深度
        tracker.smooth_v = velocity  # 保存平滑速度
        return event  # 返回事件

    def _depth_channel(self, tip: Landmark) -> tuple[float, float, str]:  # 选择深度口径
        """返回 (深度原值, 每单位多少毫米, 口径名)。

        - ``world``：`Landmark.press_mm` 由 session 用 MediaPipe 手部世界坐标
          （掌面法向投影）算好，单位已经是毫米，**与相机摆放角度无关**；
        - ``image``：退回改动前的口径——归一化图像 y × `depth_scale_mm`。
          它在斜机位下测的其实是“指尖在纸面上的投影位移”，灵敏度随俯角漂移
          （量化结果见 `tools/night/tilt_model.py`）。
        """
        press = getattr(tip, "press_mm", None)
        if press is not None:
            value = float(press)
            if isfinite(value):
                return value, 1.0, "world"
        scale = float(getattr(tip, "depth_scale_mm", 400.0) or 400.0)
        if not (50.0 <= scale <= 5000.0):
            scale = 400.0
        return float(tip.y), scale * float(self.image_depth_gain), "image"

    def _handle_idle(self, tracker: _Tracker, now: float, tip: Landmark, raw: float, depth: float, velocity: float, valid: bool, scale: float, gain: float = 1.0) -> TapEvent | None:  # 空闲态逻辑
        """空闲态：更新基线，并在满足条件时进入按压态。"""
        cfg = self._config  # 参数别名
        if tracker.rest_y is None:  # 理论防御：基线还没建立
            return None  # 本帧无法判断
        # 预热：刚看到指尖时，用户可能已经把手指按在纸上。
        # 如果直接把第一帧当“静止高度”，之后永远压不到阈值（基线太低）。
        # 先观察几帧，取最抬起的那一帧作为悬停基线，再开始判定。
        if tracker.warmup > 0:
            if valid:
                if tracker.warmup_min_y is None or raw < tracker.warmup_min_y:
                    tracker.warmup_min_y = raw
                tracker.rest_y = tracker.warmup_min_y
                tracker.warmup -= 1
            return None
        if not valid:  # 不可信样本
            return None  # 不作为按下证据
        # 基线要能跟手整体上下移动，但必须“上快下慢”：
        # - 手指抬得比基线还高（> baseline_lift_mm）：说明基线估计偏低，快速跟上去；
        # - 手指在基线附近/略低：慢慢跟，避免把真正的下压当成基线漂移吃掉。
        # 这里**不乘**逐指增益：`baseline_lift_mm` 描述的是“抬起来多少毫米”，
        # 与判定口径无关；乘上增益会让拇指的“抬起快跟”阈值被 2.3 倍地收紧。
        lift_mm = (tracker.rest_y - raw) * scale
        if lift_mm > cfg.baseline_lift_mm:
            tracker.rest_y += cfg.baseline_fast_alpha * (raw - tracker.rest_y)
        elif depth < cfg.press_depth_enter * 0.5:
            tracker.rest_y += cfg.baseline_alpha * (raw - tracker.rest_y)
        depth = (raw - tracker.rest_y) * scale * gain  # 基线变化后按毫米重算深度
        if now < tracker.cooldown_until:  # 仍处于丢弃后的冷却期
            return None  # 暂不接受新按压
        if tracker.prev_depth is None:  # 没有相邻的上一帧观测
            return None  # 无法证明这是“从键面上方压下来”的新动作
        if tracker.prev_depth >= cfg.press_depth_enter:  # 上一帧已经处于按下深度
            return None  # 说明手指一直按着，本次不是新的下压
        if depth < cfg.press_depth_enter:  # 还没达到按下阈值
            return None  # 继续等待
        # 速度下限：velocity_floor_ratio=1.0 时就是旧的硬门槛（行为不变）；
        # 小于 1 时只挡"几乎没在往下走"的平移（V8 的软下限机制）。
        if velocity < cfg.min_down_velocity * cfg.velocity_floor_ratio:
            return None  # 不算敲击
        key = tip.key_id if self._calibrated else self._layout.key_at(tip.x)  # 指尖横坐标映射到琴键
        if key is not None and not (0 <= key < NUM_KEYS):  # 异常键号
            key = None  # 当作"暂时不在键上"，不要因此否决整次下压
        # 注意：这里**不要求**按下瞬间已经在键上。
        # 手指从纸面上方压下来时，触发阈值的那一帧可能还在键床上方（y 略小），
        # 旧代码此时直接 return，等再压深时又因为 prev_depth 已过阈值而永远不启动，
        # 表现为"靠近键床上沿的键怎么敲都不响"。允许带 None 启动，后面按最深处补票。
        t_start = self._crossing_time(tracker.prev_t, now, tracker.prev_depth, depth, cfg.press_depth_enter)  # 亚帧插值求越过阈值时刻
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
        )
        tracker.missing = 0  # 重置丢失计数
        self._log(f"越阈进入按压 {tracker.hand}/{tracker.finger} "
                  f"depth={depth:.1f}mm v={velocity:.0f}mm/s key={key}")
        return None  # 按下瞬间不产生事件，等回弹后再输出

    def _handle_pressing(self, tracker: _Tracker, now: float, tip: Landmark, depth: float, velocity: float, valid: bool) -> TapEvent | None:  # 按压态逻辑
        """按压态：累积证据，判断滑音/超时，或在回弹时输出事件。"""
        cfg = self._config  # 参数别名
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
                self._abort(tracker, now)  # 放弃该次按压
            return None  # 无效帧不参与几何判定
        if abs(tip.x - press.x_start) > self._layout.key_width * cfg.slide_x_ratio:  # 横向漂移过大
            drift = abs(tip.x - press.x_start) / max(1e-6, self._layout.key_width)
            self._log(f"放弃 {tracker.hand}/{tracker.finger}：横向漂移 "
                      f"{drift * 100:.0f}% 键宽")
            self._abort(tracker, now)  # 判定为滑音，丢弃
            return None  # 不产生事件
        key = tip.key_id if self._calibrated else self._layout.key_at(tip.x)  # 当前键号
        press.frames += 1  # 帧数加一（有效帧都算，即使这一帧没落在键上）
        press.vis_sum += tip.visibility  # 累加可见度
        press.depth_peak = max(press.depth_peak, depth)  # 更新最大深度
        press.velocity_peak = max(press.velocity_peak, velocity)  # 更新最大速度
        tracker.missing = 0  # 有有效样本就清空丢失计数
        if key is not None:
            press.keys.append(key)  # 记录键号样本
            # 深度加权：越接近压到底的帧，越能代表"手指真正落在哪个键"。
            # 起始帧在纸面上方，透视偏移最大，旧代码却用它一票否决，是错键主因。
            press.key_votes[key] = press.key_votes.get(key, 0.0) + max(depth, 1e-6)
        if depth > cfg.press_depth_exit:  # 还没回到抬起阈值
            # 按住不抬：钢琴演奏里手指经常停在键上。旧逻辑只在回弹时结算，
            # 一直按着会被 max_press_duration 丢掉 → 表现为“按了不响”。
            # 压下超过 hold_commit_seconds 且证据足够就先结算一次；
            # 结算后回到 IDLE，下一帧 prev_depth 仍 >= enter，不会按住重复触发。
            hold = float(getattr(cfg, "hold_commit_seconds", 0.10))
            if hold > 0 and now - press.t_start >= max(hold, cfg.min_press_duration):
                event = self._finish_press(tracker, now, now)
                if event is not None:
                    tracker.state = _State.IDLE
                    tracker.press = None
                    tracker.missing = 0
                    tracker.cooldown_until = now + cfg.refractory_seconds
                    return event
            return None  # 继续等待回弹
        t_end = self._crossing_time(tracker.prev_t, now, tracker.prev_depth, depth, cfg.press_depth_exit)  # 亚帧插值求回弹时刻
        event = self._finish_press(tracker, t_end, now)  # 结算这次按压
        tracker.state = _State.IDLE  # 回到空闲态
        tracker.press = None  # 清空按压记录
        tracker.missing = 0  # 清空丢失计数
        tracker.cooldown_until = now + cfg.refractory_seconds  # 同一指尖短暂冷却，避免抖出第二次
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
        if last is not None and press.t_start - last < cfg.refractory_seconds:  # 间隔过短
            self._log(f"丢弃 {tracker.hand}/{tracker.finger}：同键冷却 "
                      f"{press.t_start - last:.3f}s < {cfg.refractory_seconds}s")
            return None  # 去抖，避免同一次敲击被相邻手指重复触发
        mean_vis = press.vis_sum / press.frames  # 平均可见度
        depth_score = min(1.0, press.depth_peak / (cfg.press_depth_enter * 2.0))  # 深度得分，封顶 1
        base_confidence = 0.5 * stability + 0.3 * mean_vis + 0.2 * depth_score  # 旧三项
        velocity_weight = max(0.0, min(1.0, float(cfg.velocity_confidence_weight)))
        if velocity_weight > 0.0:
            # 速度得分：越接近 min_down_velocity 越可信（封顶 1）。
            velocity_score = min(1.0, press.velocity_peak / max(1e-6, cfg.min_down_velocity))
            confidence = (1.0 - velocity_weight) * base_confidence + velocity_weight * velocity_score
        else:
            confidence = base_confidence  # 默认 0：与旧公式逐位相同
        if confidence < cfg.confidence_threshold:  # 可信度不足
            self._log(f"丢弃 {tracker.hand}/{tracker.finger}：可信度 "
                      f"{confidence:.2f} < {cfg.confidence_threshold}")
            return None  # 丢弃低质量事件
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
            slot=tracker.slot,  # 手的槽位（同侧双手去重要用）
        )

    def _abort(self, tracker: _Tracker, now: float) -> None:  # 丢弃当前按压
        """放弃进行中的按压，并进入短暂冷却。"""
        tracker.state = _State.IDLE  # 回到空闲
        tracker.press = None  # 清空按压记录
        tracker.missing = 0  # 清空丢失计数
        tracker.prev_t = None  # 断开跨帧插值链路
        tracker.prev_depth = None  # 断开新下压的证据链
        tracker.smooth_v = 0.0  # 速度清零
        tracker.cooldown_until = now + self._config.refractory_seconds  # 冷却，避免立即重复触发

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
