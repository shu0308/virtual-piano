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

from .config import DETECTOR_CONFIG, NUM_KEYS, DetectorConfig  # 检测参数与键数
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
    key_start: int  # 按下开始瞬间所在的键号
    x_start: float  # 按下开始瞬间的指尖横坐标
    depth_peak: float  # 按压过程中的最大深度
    velocity_peak: float  # 按压过程中的最大下压速度
    frames: int  # 处于按下状态的帧数
    keys: list[int] = field(default_factory=list)  # 每一帧的键号样本，用于稳定性统计
    contacted: bool = False
    vis_sum: float = 0.0  # 可见度累加，用于计算平均可见度


@dataclass(slots=True)  # 每个指尖一个长期跟踪器
class _Tracker:  # 指尖跟踪状态
    """单个 (手, 手指) 的跨帧跟踪器。"""

    hand: str  # 左手或右手
    finger: str  # 手指名称
    rest_y: float | None = None  # 指尖静止时的纵坐标（基线），首次出现时初始化
    last_t: float | None = None  # 最近一次有效样本的时刻，用于算速度
    last_y: float | None = None  # 最近一次有效样本的纵坐标
    smooth_v: float = 0.0  # 一阶低通后的纵向速度（归一化/秒）
    prev_depth: float | None = None  # 上一有效帧的深度，用于亚帧插值与“新一次下压”判定
    prev_t: float | None = None  # 上一有效帧的时刻，用于亚帧插值
    state: _State = _State.IDLE  # 当前状态
    press: _Press | None = None  # 进行中的按压（仅 PRESSING 时非空）
    missing: int = 0  # 连续不可见/丢失的帧数
    last_seen: float | None = None  # 最近一次出现在画面中的时刻
    cooldown_until: float = -1e9  # 冷却截止时刻，丢弃后短时间内不再触发


class TapDetector:  # 敲击检测器：逐帧输入，事件输出
    """把连续手部帧转换成敲击事件序列。"""

    def __init__(self, config: DetectorConfig = DETECTOR_CONFIG, layout: KeyboardLayout = DEFAULT_LAYOUT, *, calibrated: bool = False, trigger_on_press: bool = False) -> None:  # 构造时注入参数
        self._config = config  # 保存检测参数
        self._layout = layout
        self._calibrated = calibrated
        self._trigger_on_press = trigger_on_press
        self._trackers: dict[tuple[str, str], _Tracker] = {}  # 每个 (手, 手指) 一个跟踪器
        self._last_tap_time: dict[int, float] = {}  # 每个琴键最近一次敲击的按下时刻，用于去抖

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------

    def process(self, frame: HandFrame) -> list[TapEvent]:  # 处理一帧，返回本帧新产生的敲击
        """处理一帧手部数据，返回本帧产生的新敲击事件（可能为空）。"""
        self._expire_missing(frame.timestamp)  # 先处理“手在该帧消失”的情况
        if frame.interpolated and self._config.reject_interpolated:  # 整帧都是 A 补出来的
            self._invalidate_history()  # 断开跨帧证据链，避免下一次有效帧误判为新下压
            return []  # 整帧不可信，不作为敲击证据
        events: list[TapEvent] = []  # 收集本帧的敲击事件
        for hand in frame.hands:  # 遍历本帧检测到的每一只手
            for finger in FINGERS:  # 遍历五根手指
                tip = hand.landmarks[TIP_INDEX[finger]]  # 取出该手指的指尖关键点
                tracker = self._get_tracker(hand.side, finger)  # 取出或创建跟踪器
                event = self._update_tracker(tracker, frame.timestamp, tip)  # 更新状态机
                if event is not None:  # 本次更新产生了一次敲击
                    events.append(event)  # 收集事件
        events.sort(key=lambda item: item.t_down)  # 按按下时刻排序，方便下游按时间处理
        return events  # 返回本帧事件

    def held_fingers(self) -> set[tuple[str, str]]:
        return {finger for finger, tracker in self._trackers.items() if tracker.press is not None and tracker.press.contacted}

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
            tracker = _Tracker(hand=side, finger=finger)  # 新建跟踪器
            self._trackers[key] = tracker  # 登记到字典
        return tracker  # 返回跟踪器

    def _expire_missing(self, now: float) -> None:  # 处理画面中消失的手
        """按压过程中如果手消失太久，就放弃这次按压。"""
        limit = self._config.max_missing_frames * self._config.frame_dt_hint  # 允许消失的最长时间
        if self._trigger_on_press:
            limit = max(limit, .18)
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
        if (self._trigger_on_press and tracker.last_seen is not None
                and now - tracker.last_seen > 0.18):
            tracker.rest_y = tracker.last_y = tracker.last_t = None
            tracker.prev_depth = tracker.prev_t = None
            tracker.smooth_v = 0.0
        valid = self._is_valid(tip)
        if self._trigger_on_press and not valid:
            # A merged or invisible tip cannot update a baseline or start a
            # new attack. _expire_missing releases a held note by time, not fps.
            tracker.prev_depth = tracker.prev_t = None
            tracker.smooth_v = 0.0
            return None
        tracker.last_seen = now
        if valid and tracker.last_t is not None and now <= tracker.last_t:  # 时间没有前进（重复帧/乱序）
            return None  # 忽略该样本，避免除零与状态错乱
        if self._trigger_on_press and tracker.prev_t is None and tracker.press is None:
            tracker.rest_y = tracker.last_y = tracker.last_t = None
        if tracker.rest_y is None:  # 首次看到这个指尖
            tracker.rest_y = tip.y  # 用当前高度作为静止基线
        depth = tip.y - tracker.rest_y  # 当前深度：正值表示比静止位置更靠下（按下方向）
        if (self._trigger_on_press and tracker.press is None and tracker.prev_t is not None
                and depth < cfg.press_depth_enter and tip.y - tracker.last_y >= cfg.press_depth_enter):
            # A fast repeat can start above the slow-moving rest estimate.
            tracker.rest_y = tracker.last_y
            tracker.prev_depth = 0.
            depth = tip.y - tracker.rest_y
        velocity = self._velocity(tracker, now, tip.y, valid)  # 计算平滑后的纵向速度
        was_pressed = tracker.press is not None
        if tracker.state is _State.IDLE:  # 空闲状态：寻找“按下开始”
            event = self._handle_idle(tracker, now, tip, depth, velocity, valid)  # 空闲态处理
        else:  # 按压中：寻找“回弹结束”或“判定为滑音”
            event = self._handle_pressing(tracker, now, tip, depth, velocity, valid)  # 按压态处理
        if not valid:  # 无效样本不更新插值/速度历史
            tracker.prev_t = None  # 断开亚帧插值链路
            tracker.prev_depth = None  # 断开“连续两次观测”的证据链
            tracker.smooth_v = 0.0  # 速度清零，避免跨不可见帧累积
            return event  # 直接返回（可能为空）
        if self._calibrated and (event is not None and not self._trigger_on_press
                                 or was_pressed and tracker.press is None and self._trigger_on_press):
            tracker.rest_y = tip.y
            depth = 0.0
        tracker.prev_t = now  # 记录本帧时刻，供下次亚帧插值
        tracker.prev_depth = depth  # 记录本帧深度，供下次亚帧插值
        tracker.last_t = now  # 记录有效样本时刻
        tracker.last_y = tip.y  # 记录有效样本高度
        tracker.smooth_v = velocity  # 保存平滑速度
        return event  # 返回事件

    def _handle_idle(self, tracker: _Tracker, now: float, tip: Landmark, depth: float, velocity: float, valid: bool) -> TapEvent | None:  # 空闲态逻辑
        """空闲态：更新基线，并在满足条件时进入按压态。"""
        cfg = self._config  # 参数别名
        if tracker.rest_y is None:  # 理论防御：基线还没建立
            return None  # 本帧无法判断
        if valid and depth < cfg.press_depth_enter * 0.5:  # 明显处于静止高度
            tracker.rest_y += cfg.baseline_alpha * (tip.y - tracker.rest_y)  # 缓慢跟踪手部整体漂移
            depth = tip.y - tracker.rest_y  # 基线变化后重算深度
        if not valid:  # 不可信样本
            return None  # 不作为按下证据
        if now < tracker.cooldown_until:  # 仍处于丢弃后的冷却期
            return None  # 暂不接受新按压
        if tracker.prev_depth is None:  # 没有相邻的上一帧观测
            return None  # 无法证明这是“从键面上方压下来”的新动作
        if self._trigger_on_press:
            # A residual smoothed velocity must not turn a hovering frame into a tap.
            delta = tip.y - tracker.last_y
            dt = now - tracker.last_t
            if delta < max(cfg.press_depth_exit * 0.5, cfg.min_down_velocity * dt):
                return None
        if tracker.prev_depth >= cfg.press_depth_enter and (
                not self._trigger_on_press or depth <= tracker.prev_depth):
            return None
        if depth < cfg.press_depth_enter:  # 还没达到按下阈值
            return None  # 继续等待
        if velocity < cfg.min_down_velocity:  # 下压速度不够，可能只是缓慢下沉
            return None  # 不算敲击
        key = tip.key_id if self._calibrated else self._layout.key_at(tip.x)  # 指尖横坐标映射到琴键
        if key is None:
            return None
        if not (0 <= key < NUM_KEYS):  # 键号必须合法
            return None  # 异常坐标直接忽略
        t_start = self._crossing_time(tracker.prev_t, now, tracker.prev_depth, depth, cfg.press_depth_enter)  # 亚帧插值求越过阈值时刻
        tracker.state = _State.PRESSING  # 进入按压态
        tracker.press = _Press(  # 创建按压记录
            t_start=t_start,  # 按下开始时刻
            key_start=key,  # 起始键号
            x_start=tip.x,  # 起始横坐标
            depth_peak=depth,  # 当前深度作为初始峰值
            velocity_peak=velocity,  # 当前速度作为初始峰值
            frames=1,  # 第一帧
            keys=[key],  # 第一个键号样本
            vis_sum=tip.visibility,  # 可见度累加
        )
        tracker.missing = 0  # 重置丢失计数
        if self._trigger_on_press:
            tracker.press.contacted = True
            return TapEvent(key, t_start, t_start, tracker.hand, tracker.finger,
                            depth, velocity, tip.visibility)
        return None

    def _handle_pressing(self, tracker: _Tracker, now: float, tip: Landmark, depth: float, velocity: float, valid: bool) -> TapEvent | None:  # 按压态逻辑
        """按压态：累积证据，判断滑音/超时，或在回弹时输出事件。"""
        cfg = self._config  # 参数别名
        press = tracker.press  # 取出进行中的按压
        if press is None:  # 防御：状态不一致
            tracker.state = _State.IDLE  # 回到空闲
            return None  # 本帧不产生事件
        if not self._trigger_on_press and now - press.t_start > cfg.max_press_duration:  # 按压时间过长（与样本是否有效无关）
            self._abort(tracker, now)  # 判定为长按，丢弃
            return None  # 不产生事件
        if not valid:  # 无效样本
            tracker.missing += 1  # 丢失计数加一
            if tracker.missing > cfg.max_missing_frames:  # 丢失超过容忍帧数
                self._abort(tracker, now)  # 放弃该次按压
            return None  # 无效帧不参与几何判定
        if abs(tip.x - press.x_start) > self._layout.key_width * cfg.slide_x_ratio:  # 横向漂移过大
            self._abort(tracker, now)  # 判定为滑音，丢弃
            return None  # 不产生事件
        key = tip.key_id if self._calibrated else self._layout.key_at(tip.x)  # 当前键号
        if key is not None:
            press.frames += 1  # 帧数加一
            press.keys.append(key)  # 记录键号样本
            press.vis_sum += tip.visibility  # 累加可见度
            press.depth_peak = max(press.depth_peak, depth)  # 更新最大深度
            press.velocity_peak = max(press.velocity_peak, velocity)  # 更新最大速度
            tracker.missing = 0  # 有有效样本就清空丢失计数
        release_depth = cfg.press_depth_exit
        if self._calibrated:
            # A player can lift enough to release without returning to the
            # exact height from which the first paper tap started.
            release_depth = max(release_depth, press.depth_peak - cfg.press_depth_enter * 0.65)
        if depth > release_depth:
            return None
        t_end = self._crossing_time(tracker.prev_t, now, tracker.prev_depth, depth, release_depth)
        event = None if self._trigger_on_press else self._finish_press(tracker, t_end, now)  # 结算这次按压
        tracker.state = _State.IDLE  # 回到空闲态
        tracker.press = None  # 清空按压记录
        tracker.missing = 0  # 清空丢失计数
        tracker.cooldown_until = (max(now, press.t_start + cfg.refractory_seconds)
                                  if self._trigger_on_press else now + cfg.refractory_seconds)  # 同一指尖短暂冷却，避免抖出第二次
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
            return None  # 视为抖动
        duration = t_end - press.t_start  # 按压持续时长
        if duration < cfg.min_press_duration:  # 时长太短
            return None  # 视为抖动
        if duration > cfg.max_press_duration:  # 时长过长（理论上已被超时分支拦截）
            return None  # 不是敲击
        counts = Counter(press.keys)  # 统计每个键出现的帧数
        key, stable_frames = counts.most_common(1)[0]  # 取出现最多的键及其帧数
        stability = stable_frames / press.frames  # 单一键占比
        if stability < cfg.key_stability_ratio:  # 按键过程中跨键过多
            return None  # 判定为滑音
        if key != press.key_start:  # 主键与按下起始键不一致
            return None  # 说明按下瞬间就骑在键缝上，丢弃以减少误判
        last = self._last_tap_time.get(key)  # 该琴键上一次敲击的按下时刻
        if last is not None and press.t_start - last < cfg.refractory_seconds:  # 间隔过短
            return None  # 去抖，避免同一次敲击被相邻手指重复触发
        mean_vis = press.vis_sum / press.frames  # 平均可见度
        depth_score = min(1.0, press.depth_peak / (cfg.press_depth_enter * 2.0))  # 深度得分，封顶 1
        confidence = 0.5 * stability + 0.3 * mean_vis + 0.2 * depth_score  # 综合可信度
        if confidence < cfg.confidence_threshold:  # 可信度不足
            return None  # 丢弃低质量事件
        self._last_tap_time[key] = press.t_start  # 记录本次敲击时刻用于去抖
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

    def _velocity(self, tracker: _Tracker, now: float, y: float, valid: bool) -> float:  # 计算平滑纵向速度
        """返回平滑后的纵向速度（向下为正）。"""
        if not valid:  # 无效样本不参与速度估计
            return tracker.smooth_v  # 沿用上一次的平滑速度
        if tracker.last_t is None or tracker.last_y is None:  # 第一次有效样本
            return 0.0  # 没有历史，速度为 0
        dt = now - tracker.last_t  # 采样间隔
        if dt <= 0:  # 重复时间戳
            return tracker.smooth_v  # 沿用旧值
        raw = (y - tracker.last_y) / dt  # 原始纵向速度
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
