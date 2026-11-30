"""公共数据类型与 25 键布局的基础测试。"""

import pytest  # 测试框架

from src.core.config import NUM_KEYS  # 键数常量
from src.core.keyboard import DEFAULT_LAYOUT, KeyboardLayout  # 键盘布局
from src.core.detector_types import (  # 公共类型
    Hand,  # 手
    HandFrame,  # 帧
    Landmark,  # 关键点
    NUM_LANDMARKS,  # 关键点数量
    TapEvent,  # 敲击事件
    normalize_side,  # 左右手规范化
)


def make_landmarks() -> list[Landmark]:  # 构造一组合法的 21 个关键点
    """生成 21 个坐标递增的关键点，便于定位测试。"""
    return [Landmark(x=index / NUM_LANDMARKS, y=0.5) for index in range(NUM_LANDMARKS)]  # 逐点构造


def test_keyboard_has_25_keys():  # 验证键盘有 25 个键且编号 0~24
    """默认布局必须覆盖 0~24 共 25 个键。"""
    assert DEFAULT_LAYOUT.num_keys == NUM_KEYS  # 键数等于全局常量
    assert NUM_KEYS == 25  # 全局约定就是 25 键
    for key in range(NUM_KEYS):  # 遍历所有键号
        center = DEFAULT_LAYOUT.center(key)  # 取键中心
        assert DEFAULT_LAYOUT.key_at(center) == key  # 键中心必须映射回自身


def test_keyboard_maps_and_clamps():  # 验证越界坐标会被钳制
    """键盘外侧的坐标应钳制到最近的有效键。"""
    assert DEFAULT_LAYOUT.key_at(-0.5) == 0  # 左侧越界钳制到 0
    assert DEFAULT_LAYOUT.key_at(0.0) == 0  # 左边界属于 0 号键
    assert DEFAULT_LAYOUT.key_at(0.999) == 24  # 接近右边界属于 24 号键
    assert DEFAULT_LAYOUT.key_at(1.5) == 24  # 右侧越界钳制到 24
    assert DEFAULT_LAYOUT.key_at(1.0) == 24  # 右边界也钳制到 24


def test_keyboard_custom_range_and_errors():  # 验证自定义范围与非法参数
    """自定义左右边界时键宽应随之变化，非法参数应报错。"""
    layout = KeyboardLayout(num_keys=25, x_min=0.2, x_max=0.8)  # 自定义有效区间
    assert layout.key_width == pytest.approx(0.024)  # 键宽应为 0.6/25
    assert layout.key_at(0.2) == 0  # 自定义左边界
    assert layout.key_at(0.8) == 24  # 右边界钳制到最后一键
    assert layout.inside(0.5)  # 区间内判定为真
    assert not layout.inside(0.9)  # 区间外判定为假
    with pytest.raises(ValueError):  # 非法宽度应抛错
        KeyboardLayout(num_keys=25, x_min=0.5, x_max=0.5)  # 左右边界相同
    with pytest.raises(IndexError):  # 越界键号应抛错
        DEFAULT_LAYOUT.bounds(25)  # 25 号键不存在


def test_hand_requires_21_landmarks():  # 验证手部关键点数量校验
    """少于 21 个关键点的手应被拒绝。"""
    with pytest.raises(ValueError):  # 数量不对应抛错
        Hand(landmarks=make_landmarks()[:20], side="right")  # 少一个点


def test_hand_normalizes_side_and_reads_tip():  # 验证左右手规范化与指尖读取
    """大小写不同的 side 应被规范化，tip 必须返回对应关键点。"""
    hand = Hand(landmarks=make_landmarks(), side="LEFT")  # 大写左右手
    assert hand.side == "left"  # 构造后应变成小写
    assert hand.tip("thumb") is hand.landmarks[4]  # 拇指指尖索引为 4
    assert hand.tip("pinky") is hand.landmarks[20]  # 小指指尖索引为 20
    with pytest.raises(KeyError):  # 未知手指应抛错
        hand.tip("ring_finger")  # 非法名称
    with pytest.raises(ValueError):  # 非法左右手应抛错
        normalize_side("middle")  # 既不是 left 也不是 right


def test_hand_frame_get_hand_and_flags():  # 验证按左右手取手与插值标记
    """HandFrame 应能按 side 取手，并保留插值标记。"""
    left = Hand(landmarks=make_landmarks(), side="left")  # 左手
    right = Hand(landmarks=make_landmarks(), side="right")  # 右手
    frame = HandFrame(timestamp=1.0, hands=[left, right], interpolated=True)  # 包含两只手的帧
    assert frame.get_hand("left") is left  # 取到左手
    assert frame.get_hand("RIGHT") is right  # 大小写不敏感
    assert frame.get_hand("left").interpolated is False  # 手的插值标记默认为假
    assert frame.interpolated is True  # 整帧插值标记被保留
    empty = HandFrame(timestamp=2.0, hands=[])  # 空帧
    assert empty.get_hand("left") is None  # 没有手时返回 None


def test_landmark_trustworthy():  # 验证关键点可信标记
    """插值点应被视为不可信。"""
    assert Landmark(x=0.1, y=0.1).is_trustworthy  # 原始点可信
    assert not Landmark(x=0.1, y=0.1, interpolated=True).is_trustworthy  # 插值点不可信


def test_tap_event_duration():  # 验证敲击事件的时长计算
    """TapEvent 的 duration 应为回弹减按下，且不为负。"""
    tap = TapEvent(key=3, t_down=1.0, t_up=1.2, hand="right", finger="index", peak_depth=0.03, peak_velocity=0.5, confidence=0.9)  # 正常事件
    assert tap.duration == pytest.approx(0.2)  # 时长为 0.2 秒
    inverted = TapEvent(key=3, t_down=1.2, t_up=1.0, hand="right", finger="index", peak_depth=0.03, peak_velocity=0.5, confidence=0.9)  # 时间写反
    assert inverted.duration == 0.0  # 防御性下限为 0
