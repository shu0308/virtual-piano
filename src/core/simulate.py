"""合成手部帧生成器：用于测试与离线评测。

真实摄像头数据难以在单元测试里复现，因此这里用一个可参数化的“敲击轨迹”模型
生成 30fps 的 HandFrame 序列：
- 指尖静止在 ``rest_y``；
- 敲击时先以线性速度下压到 ``peak_depth``，保持 ``hold`` 秒，再线性抬回；
- 可选 ``x_end`` 模拟指尖横向滑动（用于验证滑音抑制）。

生成结果是标准 ``HandFrame``，因此检测器无需任何特殊适配即可处理。
"""

from __future__ import annotations  # 延迟解析类型注解

from dataclasses import dataclass  # 轨迹参数用数据类描述

from .config import FRAME_RATE  # 默认帧率
from .keyboard import DEFAULT_LAYOUT, KeyboardLayout  # 键盘布局，用于把键号换算成横坐标
from .detector_types import (  # 公共数据类型
    FINGERS,  # 五指顺序
    Hand,  # 手
    HandFrame,  # 帧
    Landmark,  # 关键点
    NUM_LANDMARKS,  # 每只手关键点数量
    TIP_INDEX,  # 指尖索引
)


@dataclass(frozen=True, slots=True)  # 轨迹参数只读，便于多处共享
class TapMotion:  # 一次合成敲击的运动参数
    """描述一次指尖敲击的完整运动过程。"""

    key: int  # 目标琴键编号，0~24
    t_down: float  # 触及峰值深度的时刻（秒）
    hold: float = 0.12  # 在峰值深度停留的时长（秒）
    peak_depth: float = 0.035  # 峰值下压深度（归一化坐标，向下为正）
    pre_roll: float = 0.06  # 从静止位置压到峰值的时长（秒）
    post_roll: float = 0.08  # 从峰值抬回静止位置的时长（秒）
    finger: str = "index"  # 使用哪根手指
    side: str = "right"  # 使用哪只手
    rest_y: float = 0.62  # 指尖静止时的纵坐标
    x_end: float | None = None  # 若给出，指尖在按压期间从键中心横向移动到该坐标（模拟滑音）
    visibility: float = 1.0  # 该手指所有关键点的可见度
    interpolated: bool = False  # 该手指是否标记为 A 部分的插值结果

    @property
    def t_start(self) -> float:  # 开始下压的时刻
        """指尖开始离开静止位置的时刻。"""
        return self.t_down - self.pre_roll  # 峰值时刻往前推 pre_roll

    @property
    def t_up(self) -> float:  # 开始抬起的时刻
        """峰值保持结束、开始抬起的时刻。"""
        return self.t_down + self.hold  # 峰值时刻往后推 hold

    @property
    def t_end(self) -> float:  # 完全回到静止位置的时刻
        """指尖回到静止位置的时刻。"""
        return self.t_up + self.post_roll  # 抬起时刻往后推 post_roll

    def active(self, timestamp: float) -> bool:  # 判断该时刻是否处于运动区间
        """timestamp 是否落在本次敲击的运动区间内。"""
        return self.t_start <= timestamp <= self.t_end  # 闭区间，边界也视为运动

    def depth_at(self, timestamp: float) -> float:  # 计算某时刻的下压深度
        """返回该时刻的下压深度（未激活时为 0）。"""
        if timestamp <= self.t_start or timestamp >= self.t_end:  # 运动区间之外
            return 0.0  # 深度为 0
        if timestamp < self.t_down:  # 下压阶段
            ratio = (timestamp - self.t_start) / self.pre_roll  # 线性进度 0→1
            return self.peak_depth * ratio  # 深度线性增加到峰值
        if timestamp <= self.t_up:  # 保持阶段
            return self.peak_depth  # 维持峰值深度
        ratio = (timestamp - self.t_up) / self.post_roll  # 抬起进度 0→1
        return self.peak_depth * (1.0 - ratio)  # 深度线性回落到 0

    def x_at(self, timestamp: float, layout: KeyboardLayout = DEFAULT_LAYOUT) -> float:  # 计算某时刻的横坐标
        """返回该时刻的指尖横坐标；设置 x_end 时在运动区间内线性漂移。"""
        start_x = layout.center(self.key)  # 默认从键中心开始
        if self.x_end is None:  # 没有设置横向漂移
            return start_x  # 始终停在键中心
        if timestamp <= self.t_start:  # 运动开始前
            return start_x  # 停在起点
        if timestamp >= self.t_end:  # 运动结束后
            return self.x_end  # 停在终点
        ratio = (timestamp - self.t_start) / (self.t_end - self.t_start)  # 全程线性进度
        return start_x + (self.x_end - start_x) * ratio  # 线性插值横坐标

    def crossing_time(self, threshold: float, rising: bool = True) -> float:  # 解析计算越过阈值的时刻
        """返回深度曲线（线性模型）越过 threshold 的精确时刻。"""
        if rising:  # 下压阶段越过阈值
            return self.t_start + self.pre_roll * (threshold / self.peak_depth)  # 按线性比例求时刻
        return self.t_up + self.post_roll * (1.0 - threshold / self.peak_depth)  # 抬起阶段越过阈值


def _default_landmarks(rest_y: float) -> list[Landmark]:  # 构造一只手的默认关键点
    """生成 21 个关键点：非指尖点放在手腕附近，指尖先放在静止高度。"""
    landmarks: list[Landmark] = []  # 结果列表
    for index in range(NUM_LANDMARKS):  # 逐个关键点
        y = 0.95 if index not in TIP_INDEX.values() else rest_y  # 指尖默认在静止高度，其余靠近手腕
        landmarks.append(Landmark(x=0.5, y=y, z=0.0, visibility=1.0, presence=1.0))  # 构造默认关键点
    return landmarks  # 返回列表


def render_session(
    motions: list[TapMotion],  # 该会话内的所有敲击轨迹
    duration: float,  # 会话总时长（秒）
    fps: float = FRAME_RATE,  # 采样帧率，默认 30fps
    layout: KeyboardLayout = DEFAULT_LAYOUT,  # 键盘布局
    frame_interpolated: bool = False,  # 是否把整帧标记为插值帧
) -> list[HandFrame]:  # 生成帧序列
    """按给定敲击轨迹渲染出连续的 HandFrame 序列。"""
    sides: list[str] = []  # 需要渲染的左右手集合
    for motion in motions:  # 遍历轨迹
        if motion.side not in sides:  # 首次出现的手
            sides.append(motion.side)  # 记录到集合
    frame_count = int(duration * fps)  # 总帧数
    frames: list[HandFrame] = []  # 结果帧列表
    for frame_index in range(frame_count):  # 逐帧生成
        timestamp = frame_index / fps  # 当前帧时间戳
        hands: list[Hand] = []  # 本帧的所有手
        for side in sides:  # 为每只手生成关键点
            side_motions = [motion for motion in motions if motion.side == side]  # 该手相关的轨迹
            rest_y = side_motions[0].rest_y if side_motions else 0.62  # 该手的静止高度
            landmarks = _default_landmarks(rest_y)  # 生成默认关键点
            for finger in FINGERS:  # 逐根手指覆盖指尖
                finger_motions = [motion for motion in side_motions if motion.finger == finger]  # 该手指的相关轨迹
                active_motions = [  # 找出该手指当前正在运动的轨迹
                    motion
                    for motion in finger_motions
                    if motion.active(timestamp)  # 处于运动区间内
                ]
                completed = [motion for motion in finger_motions if motion.t_end < timestamp]  # 已经结束的轨迹
                upcoming = [motion for motion in finger_motions if motion.t_start > timestamp]  # 尚未开始的轨迹
                if active_motions:  # 本帧正在敲击
                    motion = active_motions[-1]  # 同一手指同时只支持一条轨迹，取最后一条
                    base_x = motion.x_at(timestamp, layout)  # 使用轨迹给出的横向位置
                elif completed:  # 停在上一段轨迹结束的位置，避免结束后“瞬移”
                    last = max(completed, key=lambda item: item.t_end)  # 最近结束的一条轨迹（按结束时刻取最大）
                    base_x = last.x_at(last.t_end, layout)  # 结束位置的横坐标
                elif upcoming:  # 还没有开始任何轨迹，停在第一段的起点
                    first = min(upcoming, key=lambda item: item.t_start)  # 最早开始的一条轨迹
                    base_x = first.x_at(first.t_start, layout)  # 起点横坐标
                else:  # 该手指整场都没有轨迹
                    base_x = 0.5  # 放在画面中间
                default_tip = landmarks[TIP_INDEX[finger]]  # 取出该手指的默认指尖
                default_tip.x = base_x  # 静止横坐标与最近敲击位置保持一致
                default_tip.y = rest_y  # 静止纵坐标统一为基线高度
                if not active_motions:  # 该手指本帧静止
                    continue  # 保留默认位置
                tip = Landmark(  # 构造运动中的指尖
                    x=base_x,  # 横向位置
                    y=active_motions[-1].rest_y + active_motions[-1].depth_at(timestamp),  # 纵向位置 = 静止高度 + 下压深度
                    z=0.0,  # 合成数据不提供深度
                    visibility=active_motions[-1].visibility,  # 可见度
                    presence=active_motions[-1].visibility,  # 存在置信度与可见度一致
                    interpolated=active_motions[-1].interpolated,  # 是否为插值点
                )
                landmarks[TIP_INDEX[finger]] = tip  # 覆盖该手指的指尖关键点
            hands.append(Hand(landmarks=landmarks, side=side, score=1.0))  # 组装一只手
        frames.append(  # 组装一帧
            HandFrame(
                timestamp=timestamp,  # 时间戳
                hands=hands,  # 手列表
                frame_index=frame_index,  # 帧序号
                image_width=1280,  # 模拟画面宽度
                image_height=720,  # 模拟画面高度
                interpolated=frame_interpolated,  # 整帧插值标记
            )
        )
    return frames  # 返回完整帧序列
