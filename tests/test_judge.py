"""判定引擎测试：等级、连击、准确率、offset 与异常输入。"""

import pytest  # 测试框架

from src.core.config import JudgmentWindows  # 判定窗口
from src.core.judge.diagnostics import JudgeEngine, classify_timing, format_session, judge_all  # 判定组件
from src.core.detector_types import Judgment, Note, TapEvent  # 公共类型


def tap(key: int, timestamp: float) -> TapEvent:  # 构造一个最简敲击事件
    """用给定键号与时刻构造敲击事件。"""
    return TapEvent(  # 各字段按默认值填充
        key=key,  # 琴键编号
        t_down=timestamp,  # 按下时刻
        t_up=timestamp + 0.08,  # 回弹时刻
        hand="right",  # 左右手
        finger="index",  # 手指
        peak_depth=0.03,  # 峰值深度
        peak_velocity=0.5,  # 峰值速度
        confidence=0.9,  # 可信度
    )


def test_classify_timing_boundaries():  # 验证各判定窗口的边界
    """时间误差应严格按窗口划分等级。"""
    windows = JudgmentWindows()  # 默认窗口 80/140/200ms
    assert classify_timing(0.0, windows) is Judgment.PERFECT  # 零误差
    assert classify_timing(0.080, windows) is Judgment.PERFECT  # Perfect 上边界
    assert classify_timing(-0.080, windows) is Judgment.PERFECT  # 提前同样对称
    assert classify_timing(0.0801, windows) is Judgment.GREAT  # 刚超出 Perfect
    assert classify_timing(0.140, windows) is Judgment.GREAT  # Great 上边界
    assert classify_timing(0.1401, windows) is Judgment.GOOD  # 刚超出 Great
    assert classify_timing(0.200, windows) is Judgment.GOOD  # Good 上边界
    assert classify_timing(0.2001, windows) is Judgment.MISS  # 超出 Good


def test_invalid_windows_rejected():  # 验证窗口参数校验
    """非递增的窗口配置应直接报错。"""
    with pytest.raises(ValueError):  # 窗口顺序错误
        JudgmentWindows(perfect=0.2, great=0.1, good=0.3)  # Great 小于 Perfect


def test_perfect_session():  # 全部精准命中
    """两个音符都精准敲击：全 Perfect、准确率 100%、连击 2。"""
    notes = [Note(key=0, time=1.0), Note(key=1, time=1.5)]  # 两个音符
    taps = [tap(0, 1.0), tap(1, 1.5)]  # 两次精准敲击
    result = judge_all(notes, taps)  # 判定
    assert result.counts[Judgment.PERFECT] == 2  # 两个 Perfect
    assert result.accuracy == pytest.approx(1.0)  # 准确率 100%
    assert result.max_combo == 2  # 最大连击 2
    assert result.final_combo == 2  # 结束连击 2
    assert result.extra_taps == []  # 没有多余敲击


def test_good_and_miss_reduce_accuracy():  # 混入 Good 与 Miss 的准确率
    """1 个 Perfect + 1 个 Good + 1 个 Miss 的加权准确率应为 1.4/3。"""
    notes = [Note(key=3, time=1.0), Note(key=4, time=2.0), Note(key=5, time=3.0)]  # 三个音符
    taps = [tap(3, 1.0), tap(4, 2.18)]  # 第一个精准，第二个偏晚 180ms
    result = judge_all(notes, taps)  # 判定
    assert result.counts[Judgment.PERFECT] == 1  # 一个 Perfect
    assert result.counts[Judgment.GOOD] == 1  # 一个 Good
    assert result.counts[Judgment.MISS] == 1  # 第三个音符漏敲
    assert result.weighted_score == pytest.approx(1.4)  # 1.0 + 0.4
    assert result.accuracy == pytest.approx(1.4 / 3.0)  # 加权平均
    assert result.max_combo == 2  # 前两个连续命中
    assert result.final_combo == 0  # 最后 Miss 让连击归零


def test_combo_resets_on_miss():  # 连击在 Miss 处中断
    """命中、命中、Miss、命中：最大连击 2，结束连击 1。"""
    notes = [Note(key=index, time=float(index + 1)) for index in range(4)]  # 四个音符
    taps = [tap(0, 1.0), tap(1, 2.0), tap(3, 4.0)]  # 跳过第三个音符
    result = judge_all(notes, taps)  # 判定
    assert result.max_combo == 2  # 最大连击为前两个
    assert result.final_combo == 1  # 最后一个是命中
    assert result.counts[Judgment.MISS] == 1  # 一个漏敲


def test_offset_compensation():  # offset 应把系统性延迟抵消
    """玩家整体晚 120ms 时，offset=0.12 应判 Perfect。"""
    notes = [Note(key=3, time=1.0)]  # 一个音符
    taps = [tap(3, 1.12)]  # 晚 120ms 敲击
    without = judge_all(notes, taps, offset=0.0)  # 不校准
    with_offset = judge_all(notes, taps, offset=0.12)  # 校准后
    assert without.counts[Judgment.GREAT] == 1  # 120ms 属于 Great
    assert with_offset.counts[Judgment.PERFECT] == 1  # 校准后变成 Perfect


def test_wrong_key_is_extra_and_note_misses():  # 按错键不算命中
    """时间对但键号错：音符判 Miss，敲击记为多余。"""
    notes = [Note(key=5, time=1.0)]  # 目标 5 号键
    result = judge_all(notes, [tap(6, 1.0)])  # 敲了 6 号键
    assert result.counts[Judgment.MISS] == 1  # 音符漏判
    assert len(result.extra_taps) == 1  # 敲击成为多余
    assert result.extra_taps[0].key == 6  # 多余敲击键号正确
    assert result.accuracy == 0.0  # 准确率为 0


def test_late_tap_after_window():  # 超过窗口的敲击不能匹配
    """音符 1.0s、敲击 1.3s：音符 Miss，敲击多余。"""
    notes = [Note(key=3, time=1.0)]  # 一个音符
    result = judge_all(notes, [tap(3, 1.3)])  # 晚 300ms
    assert result.counts[Judgment.MISS] == 1  # 音符漏判
    assert len(result.extra_taps) == 1  # 敲击多余


def test_extra_tap_without_notes():  # 没有谱面时的敲击
    """没有任何音符时，敲击全部进入多余列表。"""
    result = judge_all([], [tap(10, 1.0)])  # 空谱面
    assert result.total_notes == 0  # 音符数为 0
    assert result.accuracy == 0.0  # 准确率为 0
    assert len(result.extra_taps) == 1  # 一次多余敲击


def test_streaming_engine_advance():  # 流式推进时间应产生 Miss
    """推进到窗口之后，待判定音符应立即变成 Miss。"""
    engine = JudgeEngine()  # 新建引擎
    engine.add_note(Note(key=2, time=1.0))  # 加入音符
    engine.add_note(Note(key=3, time=2.0))  # 再加入一个
    produced = engine.advance(1.25)  # 推进到 1.25s，第一个音符已过期
    assert len(produced) == 1  # 只产生一个 Miss
    assert produced[0].judgment is Judgment.MISS  # 判定为 Miss
    assert engine.pending_count == 1  # 第二个音符仍在等待


def test_streaming_engine_push_tap():  # 流式敲击判定
    """流式输入精准敲击应判 Perfect 并清空待判定队列。"""
    engine = JudgeEngine()  # 新建引擎
    engine.add_note(Note(key=2, time=1.0))  # 加入音符
    produced = engine.push_tap(tap(2, 1.01))  # 精准敲击
    assert len(produced) == 1  # 产生一个判定
    assert produced[0].judgment is Judgment.PERFECT  # 判 Perfect
    assert engine.pending_count == 0  # 队列已空


def test_offset_setter():  # offset 应可在运行中更新
    """修改 offset 后新判定应使用新值。"""
    engine = JudgeEngine(offset=0.0)  # 初始 offset 为 0
    engine.offset = 0.1  # 运行中更新
    assert engine.offset == pytest.approx(0.1)  # 读回一致


def test_format_session_text():  # 会话摘要应包含关键指标
    """摘要文本应包含判定统计与准确率。"""
    result = judge_all([Note(key=1, time=1.0)], [tap(1, 1.0)])  # 一次 Perfect
    text = format_session(result)  # 生成摘要
    assert "Perfect 1" in text  # 包含 Perfect 数量
    assert "准确率" in text  # 包含准确率标签
    assert "最大连击" in text  # 包含连击标签
