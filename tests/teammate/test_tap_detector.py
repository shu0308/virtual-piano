"""敲击检测器测试：覆盖“真敲击”与各类“假敲击”。"""

import pytest  # 测试框架

from src.core.config import DETECTOR_CONFIG  # 默认检测参数
from src.core.simulate import TapMotion, render_session  # 合成帧生成
from src.core.tap_detector import TapDetector  # 被测检测器


def run_detector(motions: list[TapMotion], duration: float = 1.0, **kwargs) -> list:  # 便捷函数：渲染帧并跑检测
    """生成帧序列并返回检测到的全部敲击事件。"""
    frames = render_session(motions, duration, **kwargs)  # 渲染合成帧
    return TapDetector().process_many(frames)  # 批量检测


def make_tap(key: int = 7, t_down: float = 0.5, **kwargs) -> TapMotion:  # 构造一个默认敲击轨迹
    """用常用参数构造敲击轨迹，个别参数可覆盖。"""
    return TapMotion(key=key, t_down=t_down, **kwargs)  # 转发参数


def test_clean_tap_detected_once_with_accurate_timing():  # 干净敲击应只产生一次事件且时刻准确
    """单次干净敲击：一次事件、键号正确、亚帧时刻误差小于 8ms。"""
    motion = make_tap(key=7, t_down=0.5, hold=0.12)  # 正常敲击
    events = run_detector([motion], duration=1.0)  # 检测
    assert len(events) == 1  # 只应有一次敲击
    event = events[0]  # 取出唯一事件
    assert event.key == 7  # 键号正确
    assert event.hand == "right"  # 默认右手
    assert event.finger == "index"  # 默认食指
    expected_down = motion.crossing_time(DETECTOR_CONFIG.press_depth_enter)  # 解析求越过按下阈值的时刻
    expected_up = motion.crossing_time(DETECTOR_CONFIG.press_depth_exit, rising=False)  # 解析求越过抬起阈值的时刻
    assert event.t_down == pytest.approx(expected_down, abs=0.008)  # 亚帧插值误差应在 8ms 内
    assert event.t_up == pytest.approx(expected_up, abs=0.008)  # 回弹时刻同样准确
    assert event.duration == pytest.approx(0.213, abs=0.01)  # 时长约为 213ms
    assert event.confidence > 0.8  # 干净敲击可信度应很高
    assert event.peak_depth >= DETECTOR_CONFIG.press_depth_enter  # 峰值深度必须越过阈值


@pytest.mark.parametrize("key", [0, 1, 7, 12, 18, 24])  # 覆盖键盘两端与中间
def test_key_mapping_across_keyboard(key: int):  # 不同位置的键都应正确映射
    """合成轨迹落在哪个键，检测结果就必须是哪个键。"""
    events = run_detector([make_tap(key=key, t_down=0.25)], duration=0.8)  # 检测
    assert len(events) == 1  # 一次敲击
    assert events[0].key == key  # 键号一致


def test_two_fingers_produce_two_events():  # 两个手指同时敲击应产生两个事件
    """同一只手两根手指、两个不同键应分别识别。"""
    motions = [  # 两条同时发生的轨迹
        make_tap(key=3, t_down=0.4, finger="index"),  # 食指敲 3 号键
        make_tap(key=9, t_down=0.4, finger="middle"),  # 中指敲 9 号键
    ]
    events = run_detector(motions, duration=0.9)  # 检测
    assert len(events) == 2  # 应有两个事件
    assert {event.key for event in events} == {3, 9}  # 键号集合正确
    assert {event.finger for event in events} == {"index", "middle"}  # 手指集合正确


def test_both_hands_are_labeled():  # 左右手都应被正确标注
    """左手小指与右手拇指的敲击应带各自的 hand 标记。"""
    motions = [  # 左右手各一次
        make_tap(key=20, t_down=0.4, side="left", finger="pinky"),  # 左手小指
        make_tap(key=2, t_down=0.4, side="right", finger="thumb"),  # 右手拇指
    ]
    events = run_detector(motions, duration=0.9)  # 检测
    assert len(events) == 2  # 两次敲击
    by_hand = {event.hand: event for event in events}  # 按左右手建索引
    assert by_hand["left"].key == 20  # 左手命中 20 号键
    assert by_hand["right"].key == 2  # 右手命中 2 号键


def test_shallow_graze_is_rejected():  # 浅层划过不算敲击
    """指尖只轻微下探并横向移动，不应产生事件。"""
    motion = make_tap(key=5, t_down=0.3, hold=0.2, peak_depth=0.006, x_end=0.8)  # 深度低于进入阈值
    events = run_detector([motion], duration=0.9)  # 检测
    assert events == []  # 不应有任何事件


def test_horizontal_slide_during_press_is_rejected():  # 按压期间横向滑过键位应被拒绝
    """深度足够但横向漂移超过容差的“划过”必须被丢弃。"""
    motion = make_tap(key=5, t_down=0.3, hold=0.2, peak_depth=0.030, x_end=0.45)  # 从键中心滑到远处
    events = run_detector([motion], duration=0.9)  # 检测
    assert events == []  # 滑音不应产生事件


def test_low_visibility_is_rejected():  # 低可见度不算证据
    """visibility 低于阈值的指尖不应触发敲击。"""
    motion = make_tap(key=7, t_down=0.4, visibility=0.1)  # 可见度极低
    events = run_detector([motion], duration=0.9)  # 检测
    assert events == []  # 不应有事件


def test_interpolated_landmarks_are_rejected():  # 插值点不算证据
    """被标记为 interpolated 的指尖不应触发敲击。"""
    motion = make_tap(key=7, t_down=0.4, interpolated=True)  # 指尖是 A 补出来的
    events = run_detector([motion], duration=0.9)  # 检测
    assert events == []  # 不应有事件


def test_whole_frame_interpolated_is_rejected():  # 整帧插值不算证据
    """整帧被标记为插值时，检测器应直接跳过。"""
    events = run_detector([make_tap(key=7, t_down=0.4)], duration=0.9, frame_interpolated=True)  # 整帧插值
    assert events == []  # 不应有事件


def test_held_press_is_not_a_tap():  # 长按不是敲击
    """按住超过最大时长应被丢弃。"""
    motion = make_tap(key=7, t_down=0.3, hold=2.2)  # 按住 2.2 秒
    events = run_detector([motion], duration=3.0)  # 检测
    assert events == []  # 长按不产生敲击


def test_short_refractory_double_tap_is_suppressed():  # 极短间隔的同键重复触发应被抑制
    """同一琴键 80ms 内的第二次触发应被去抖丢弃。"""
    motions = [  # 两个手指几乎同时敲同一键
        make_tap(key=5, t_down=0.40, hold=0.08, finger="index"),  # 第一次
        make_tap(key=5, t_down=0.48, hold=0.08, finger="middle"),  # 间隔 80ms 的第二次
    ]
    events = run_detector(motions, duration=1.0)  # 检测
    assert len(events) == 1  # 去抖后只剩一次


def test_separated_double_tap_is_detected():  # 间隔足够的双击应全部识别
    """同一琴键间隔 300ms 的两次敲击都应保留。"""
    motions = [  # 两次分离的敲击
        make_tap(key=5, t_down=0.40, hold=0.08, finger="index"),  # 第一次
        make_tap(key=5, t_down=0.70, hold=0.08, finger="middle"),  # 第二次
    ]
    events = run_detector(motions, duration=1.0)  # 检测
    assert len(events) == 2  # 两次都应保留
    assert events[0].t_down < events[1].t_down  # 结果按时间排序


def test_hand_dropout_aborts_press():  # 按到一半手消失应放弃
    """按压中手部连续丢失超过容忍帧数，不应产生事件。"""
    frames = render_session([make_tap(key=7, t_down=0.5, hold=0.2)], duration=1.0)  # 渲染正常轨迹
    for frame in frames:  # 人为制造漏检
        if 0.52 <= frame.timestamp <= 0.68:  # 在按压中段
            frame.hands = []  # 移除所有手
    events = TapDetector().process_many(frames)  # 检测
    assert events == []  # 证据不完整，不应产生事件


def test_no_motion_means_no_events():  # 静态画面不应有任何事件
    """手指静止时检测器必须保持沉默。"""
    events = run_detector([], duration=1.0)  # 没有任何运动
    assert events == []  # 无事件
    detector = TapDetector()  # 单独测试 flush
    detector.flush()  # 空会话清理不应报错


def test_events_are_time_sorted():  # 批量结果应按时间排序
    """多帧多事件汇总后必须按按下时刻升序排列。"""
    motions = [  # 故意把晚的轨迹放在前面
        make_tap(key=12, t_down=0.65),  # 晚
        make_tap(key=2, t_down=0.30),  # 早
    ]
    events = run_detector(motions, duration=1.0)  # 检测
    assert [event.key for event in events] == [2, 12]  # 早的排前面
    times = [event.t_down for event in events]  # 取出时刻
    assert times == sorted(times)  # 时刻升序


def test_same_finger_repeat_tap():  # 同一手指连续两次敲击
    """同一手指完成一次回弹后，应能再次触发下一次敲击。"""
    motions = [  # 同一手指，两段互不重叠的按压
        make_tap(key=5, t_down=0.30, hold=0.06),  # 第一次
        make_tap(key=5, t_down=0.60, hold=0.06),  # 第二次
    ]
    events = run_detector(motions, duration=1.0)  # 检测
    assert len(events) == 2  # 两次都应识别


def test_slow_press_is_not_a_tap():  # 缓慢下压不是敲击
    """下压速度低于门限时，即使深度足够也不产生事件。"""
    motion = make_tap(key=5, t_down=0.60, pre_roll=0.40, peak_depth=0.030)  # 用 400ms 缓慢压下去
    events = run_detector([motion], duration=1.0)  # 检测
    assert events == []  # 缓慢动作不算敲击


def test_flush_aborts_open_press():  # flush 应丢弃未闭合按压
    """会话中途 flush 后，即使后续回弹也不应补发事件。"""
    frames = render_session([make_tap(key=7, t_down=0.5, hold=0.2)], duration=1.0)  # 渲染轨迹
    detector = TapDetector()  # 新建检测器
    events = []  # 收集事件
    for frame in frames:  # 逐帧处理
        if frame.timestamp < 0.56:  # 按压进行中
            events.extend(detector.process(frame))  # 正常处理
        elif frame.timestamp < 0.57:  # 在按压中途结束会话
            detector.flush()  # 丢弃未闭合按压
            break  # 不再处理后续帧
    assert events == []  # 不应产生事件
