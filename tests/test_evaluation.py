"""评测模块测试：混淆矩阵、漏判/多余、时间误差统计与文本报告。"""

import pytest  # 测试框架

from src.core.config import NUM_KEYS  # 键数
from src.core.evaluation import evaluate  # 被测评测函数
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


def test_confusion_matrix_and_counts():  # 混淆矩阵应记录命中、按错键、漏判与多余
    """构造 1 命中 + 1 按错键 + 1 漏判 + 1 多余，逐项核对。"""
    notes = [Note(key=5, time=1.0), Note(key=6, time=2.0), Note(key=7, time=3.0)]  # 三个音符
    taps = [tap(5, 1.02), tap(7, 2.0), tap(9, 2.5)]  # 命中、按错键、多余敲击
    report = evaluate(notes, taps)  # 评测
    assert report.matched == 2  # 两个敲击按时间配对
    assert report.same_key == 1  # 一个键号正确
    assert report.wrong_key == 1  # 一个按错键
    assert report.missing == 1  # 一个音符漏判
    assert report.extra == 1  # 一个多余敲击
    assert report.cell(5, 5) == 1  # 期望 5 → 检测 5
    assert report.cell(6, 7) == 1  # 期望 6 → 检测 7
    assert report.cell(7, NUM_KEYS) == 1  # 期望 7 → 漏判列
    assert report.cell(NUM_KEYS, 9) == 1  # 多余行 → 检测 9


def test_accuracy_properties():  # 键位准确率与敲击命中率
    """两个配对中一个键位正确：键位准确率 50%。"""
    notes = [Note(key=5, time=1.0), Note(key=6, time=2.0), Note(key=7, time=3.0)]  # 三个音符
    taps = [tap(5, 1.02), tap(7, 2.0), tap(9, 2.5)]  # 同上
    report = evaluate(notes, taps)  # 评测
    assert report.key_accuracy == pytest.approx(0.5)  # 1/2
    assert report.tap_hit_rate == pytest.approx(2 / 3)  # 2/3 的敲击被配对
    assert report.timing.count == 1  # 只有键号正确的配对参与时间统计
    assert report.timing.mean == pytest.approx(0.02)  # 该配对误差为 +20ms


def test_matrix_shape():  # 混淆矩阵应为 26×26
    """25 键加一行一列，矩阵必须是 26×26。"""
    report = evaluate([], [])  # 空评测
    assert len(report.matrix) == NUM_KEYS + 1  # 行数
    assert all(len(row) == NUM_KEYS + 1 for row in report.matrix)  # 每行列数
    assert sum(sum(row) for row in report.matrix) == 0  # 全零


def test_offset_changes_pairing():  # offset 应影响时间统计
    """晚 100ms 的敲击，扣除 offset 后误差应为 0。"""
    report = evaluate([Note(key=5, time=1.0)], [tap(5, 1.1)], offset=0.1)  # 使用 offset
    assert report.cell(5, 5) == 1  # 配对成功
    assert report.timing.mean == pytest.approx(0.0)  # 误差被抵消


def test_tap_outside_window_becomes_extra():  # 超窗敲击记为多余
    """音符 1.0s、敲击 1.5s：一个漏判、一个多余。"""
    report = evaluate([Note(key=5, time=1.0)], [tap(6, 1.5)])  # 时间差 500ms
    assert report.missing == 1  # 音符漏判
    assert report.extra == 1  # 敲击多余
    assert report.cell(5, NUM_KEYS) == 1  # 漏判列
    assert report.cell(NUM_KEYS, 6) == 1  # 多余行


def test_timing_statistics():  # 时间统计量应正确
    """三个键号正确的配对：均值、中位数、RMSE 应可核对。"""
    notes = [Note(key=1, time=1.0), Note(key=2, time=2.0), Note(key=3, time=3.0)]  # 三个音符
    taps = [tap(1, 1.02), tap(2, 1.96), tap(3, 3.10)]  # 误差 +20ms、-40ms、+100ms
    report = evaluate(notes, taps)  # 评测
    assert report.timing.count == 3  # 三个样本
    assert report.timing.mean == pytest.approx(0.08 / 3)  # 平均误差
    assert report.timing.median == pytest.approx(0.02)  # 中位数为 +20ms
    expected_rmse = ((0.02 ** 2 + 0.04 ** 2 + 0.10 ** 2) / 3) ** 0.5  # 手算 RMSE
    assert report.timing.rmse == pytest.approx(expected_rmse)  # 与实现一致
    assert report.timing.minimum == pytest.approx(-0.04)  # 最小误差（最提前）
    assert report.timing.maximum == pytest.approx(0.10)  # 最大误差（最滞后）


def test_format_text_contains_summary():  # 文本报告应包含关键信息
    """报告文本应包含键位命中、混淆项与 offset。"""
    notes = [Note(key=5, time=1.0), Note(key=6, time=2.0)]  # 两个音符
    taps = [tap(5, 1.0), tap(7, 2.0)]  # 一个命中、一个按错键
    text = evaluate(notes, taps).format_text()  # 生成文本
    assert "键位评测报告" in text  # 标题
    assert "键位命中 1/2" in text  # 命中统计
    assert "-> 05 : 1" in text  # 非零矩阵项
    assert "-> 07 : 1" in text  # 按错键项
    assert "offset=" in text  # offset


def test_empty_format_text():  # 空数据报告
    """没有音符与敲击时，文本应提示无数据。"""
    text = evaluate([], []).format_text()  # 空评测文本
    assert "（无数据）" in text  # 明确提示
    assert "时间误差：没有键号正确的配对样本" in text  # 时间统计提示
