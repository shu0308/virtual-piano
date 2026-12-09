"""offset 校准测试：稳健估计、离群剔除与配对采样。"""

import pytest  # 测试框架

from src.core.calibration import OffsetCalibrator  # 被测校准器
from src.core.detector_types import Note, TapEvent  # 公共类型


def tap(key: int, timestamp: float) -> TapEvent:  # 构造敲击事件
    """用给定键号与时刻构造敲击事件。"""
    return TapEvent(  # 其余字段取默认值
        key=key,  # 键号
        t_down=timestamp,  # 按下时刻
        t_up=timestamp + 0.08,  # 回弹时刻
        hand="right",  # 左右手
        finger="index",  # 手指
        peak_depth=0.03,  # 峰值深度
        peak_velocity=0.5,  # 峰值速度
        confidence=0.9,  # 可信度
    )


def test_empty_calibrator():  # 没有样本时的结果
    """空校准器应返回不可用的零 offset。"""
    result = OffsetCalibrator().estimate()  # 直接估计
    assert result.offset == 0.0  # offset 为 0
    assert result.samples_total == 0  # 样本数为 0
    assert result.accepted is False  # 不可用


def test_median_is_robust_to_outlier():  # 中位数应抵抗离群值
    """一个 500ms 的离谱样本不应带偏 40ms 的真实延迟。"""
    calibrator = OffsetCalibrator()  # 新建校准器
    calibrator.extend([0.04] * 10)  # 十个 40ms 样本
    calibrator.add(0.5)  # 一个 500ms 离群样本（超出 Good 窗口会被直接过滤）
    result = calibrator.estimate()  # 估计
    assert result.offset == pytest.approx(0.04)  # 结果仍是 40ms
    assert result.samples_total == 11  # 原始样本数
    assert result.samples_used == 10  # 离群样本被过滤
    assert result.accepted is True  # 样本充足且稳定


def test_mad_filters_in_window_outlier():  # MAD 应剔除窗口内但明显偏离的样本
    """180ms 样本虽在 Good 窗口内，但应被 MAD 判为离群。"""
    calibrator = OffsetCalibrator()  # 新建校准器
    calibrator.extend([0.02, 0.02, 0.03, 0.03, 0.04, 0.04, 0.05, 0.05])  # 八个正常样本
    calibrator.add(0.18)  # 一个明显偏晚的样本
    result = calibrator.estimate()  # 估计
    assert result.samples_used == 8  # 离群样本被剔除
    assert result.offset == pytest.approx(0.035)  # 保留样本的中位数


def test_insufficient_samples_not_accepted():  # 样本不足时结果不可用
    """只有 3 个样本时应给出估计但标记为不可用。"""
    calibrator = OffsetCalibrator()  # 新建校准器
    calibrator.extend([0.05, 0.05, 0.05])  # 三个一致样本
    result = calibrator.estimate()  # 估计
    assert result.offset == pytest.approx(0.05)  # 仍给出估计
    assert result.samples_used == 3  # 使用了三个样本
    assert result.accepted is False  # 但样本不足，不推荐采用


def test_apply_subtracts_offset():  # apply 应把实际时刻换算到谱面坐标
    """offset=50ms 时，1.0s 的敲击应修正为 0.95s。"""
    calibrator = OffsetCalibrator()  # 新建校准器
    calibrator.extend([0.05] * 8)  # 八个 50ms 样本
    assert calibrator.apply(1.0) == pytest.approx(0.95)  # 减去 50ms


def test_add_pairs_collects_errors():  # 从音符与敲击配对采样
    """两个音符应收集到两个误差样本。"""
    notes = [Note(key=3, time=1.0), Note(key=4, time=2.0)]  # 两个音符
    taps = [tap(3, 1.05), tap(4, 1.90)]  # 一次偏晚、一次偏早
    calibrator = OffsetCalibrator()  # 新建校准器
    added = calibrator.add_pairs(notes, taps)  # 配对采样
    assert added == 2  # 新增两个样本
    assert calibrator.estimate().offset == pytest.approx(-0.025)  # 中位数为 (-0.1 + 0.05)/2
    assert calibrator.estimate().accepted is False  # 两个样本还不够


def test_add_pairs_requires_same_key():  # 默认只采样键号一致的配对
    """按错键的敲击不应进入校准样本。"""
    calibrator = OffsetCalibrator()  # 新建校准器
    added = calibrator.add_pairs([Note(key=3, time=1.0)], [tap(4, 1.0)])  # 键号不一致
    assert added == 0  # 不产生样本
    assert calibrator.sample_count == 0  # 样本集合为空


def test_clear_removes_samples():  # clear 应清空样本
    """清空后样本数与估计都回到初始状态。"""
    calibrator = OffsetCalibrator()  # 新建校准器
    calibrator.extend([0.02, 0.03])  # 加入两个样本
    assert calibrator.sample_count == 2  # 样本数为 2
    calibrator.clear()  # 清空
    assert calibrator.sample_count == 0  # 样本数归零
    assert calibrator.estimate().accepted is False  # 估计结果不可用
