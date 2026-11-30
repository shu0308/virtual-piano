"""判定引擎：把敲击事件与谱面音符配对，给出 Perfect/Great/Good/Miss、连击与准确率。

工作方式：
- 谱面音符按时间进入待判定队列。
- 每来一次敲击，先在“尚未判定且时间窗口内”的音符中找时间最近的一个；
  键号必须一致才算命中，否则该敲击记为多余敲击（按错键）。
- 当时间推进到某音符的 Good 窗口之后仍无敲击，就自动判 Miss。
- 会话结束时按音符时间顺序重算连击与准确率，保证与实时输入顺序无关。

``offset`` 的含义是“玩家习惯性延迟”：期望敲击时刻 = 音符时刻 + offset，
判定误差 = 实际敲击时刻 - 期望敲击时刻。
"""

from __future__ import annotations  # 延迟解析类型注解

from ..config import JUDGMENT_WEIGHTS, JUDGMENT_WINDOWS, JudgmentWindows  # 判定窗口与权重
from ..detector_types import (  # 公共数据类型
    Judgment,  # 判定等级
    JudgedNote,  # 单音符判定结果
    Note,  # 谱面音符
    SessionResult,  # 会话汇总
    TapEvent,  # 敲击事件
)


def classify_timing(error: float, windows: JudgmentWindows = JUDGMENT_WINDOWS) -> Judgment:  # 按时间误差判定等级
    """根据（已扣除 offset 的）时间误差给出判定等级。"""
    absolute = abs(error)  # 只看误差绝对值，早晚对称处理
    if absolute <= windows.perfect:  # 落在 Perfect 窗口
        return Judgment.PERFECT  # 判 Perfect
    if absolute <= windows.great:  # 落在 Great 窗口
        return Judgment.GREAT  # 判 Great
    if absolute <= windows.good:  # 落在 Good 窗口
        return Judgment.GOOD  # 判 Good
    return Judgment.MISS  # 超出所有窗口


def judgment_weight(judgment: Judgment) -> float:  # 取某个判定等级的得分权重
    """返回判定等级对准确率的权重。"""
    return JUDGMENT_WEIGHTS[judgment.value]  # 从配置表读取，保证权重只有一处定义


class JudgeEngine:  # 判定引擎
    """流式判定引擎：push_note / push_tap / advance / finish。"""

    def __init__(self, windows: JudgmentWindows = JUDGMENT_WINDOWS, offset: float = 0.0) -> None:  # 构造引擎
        self._windows = windows  # 判定窗口
        self._offset = offset  # 玩家习惯性延迟（秒）
        self._pending: list[Note] = []  # 尚未判定的音符，按时间升序维护
        self._results: list[JudgedNote] = []  # 已产生的判定
        self._extra_taps: list[TapEvent] = []  # 没有匹配到音符的敲击

    # ------------------------------------------------------------------
    # 配置与状态
    # ------------------------------------------------------------------

    @property
    def offset(self) -> float:  # 只读访问当前 offset
        """当前生效的 offset（秒）。"""
        return self._offset  # 返回内部值

    @offset.setter
    def offset(self, value: float) -> None:  # 允许运行中重新校准
        """更新 offset，仅影响之后的新判定。"""
        self._offset = float(value)  # 保存为浮点，防止整数混入

    @property
    def pending_count(self) -> int:  # 待判定音符数量
        """尚未判定、也尚未过期判 Miss 的音符数量。"""
        return len(self._pending)  # 直接返回队列长度

    def reset(self) -> None:  # 清空会话
        """清空所有待判定音符与已产生结果。"""
        self._pending.clear()  # 清空待判定队列
        self._results.clear()  # 清空结果
        self._extra_taps.clear()  # 清空多余敲击

    # ------------------------------------------------------------------
    # 输入
    # ------------------------------------------------------------------

    def add_note(self, note: Note) -> None:  # 加入一个谱面音符
        """把音符放入待判定队列，并保持按时间升序。"""
        self._pending.append(note)  # 先追加到末尾
        self._pending.sort(key=lambda item: (item.time, item.key))  # 稳定排序，保证窗口判定顺序正确

    def add_notes(self, notes: list[Note]) -> None:  # 批量加入音符
        """批量加入谱面音符。"""
        for note in notes:  # 逐个加入
            self.add_note(note)  # 复用单条逻辑

    def push_tap(self, tap: TapEvent) -> list[JudgedNote]:  # 输入一次敲击
        """处理一次敲击，返回因此产生的判定（最多一个）。"""
        expired = self.advance(tap.t_down)  # 先让所有已错过窗口的音符判 Miss
        best_index: int | None = None  # 最近音符在待判定列表中的下标
        best_error = 0.0  # 最近音符对应的时间误差
        for index, note in enumerate(self._pending):  # 遍历所有待判定音符
            error = tap.t_down - (note.time + self._offset)  # 计算扣除 offset 后的时间误差
            if abs(error) > self._windows.good:  # 超出 Good 窗口，不可能是候选
                continue  # 跳过
            if best_index is None or abs(error) < abs(best_error):  # 找到更近的音符
                best_index = index  # 记录下标
                best_error = error  # 记录误差
        if best_index is None:  # 没有任何时间窗口内的音符
            self._extra_taps.append(tap)  # 记为多余敲击
            return expired  # 返回可能已经产生的 Miss
        note = self._pending[best_index]  # 取出候选音符
        if note.key != tap.key:  # 时间对上了但按错键
            self._extra_taps.append(tap)  # 敲击记为多余
            return expired  # 音符继续等待正确敲击，超时后判 Miss
        del self._pending[best_index]  # 从待判定队列移除该音符
        judgment = classify_timing(best_error, self._windows)  # 按误差给出等级
        judged = JudgedNote(note=note, judgment=judgment, tap=tap, timing_error=best_error)  # 构造判定结果
        self._results.append(judged)  # 记录结果
        expired.append(judged)  # 把本次判定与之前的 Miss 一起返回
        return expired  # 返回新增判定

    def advance(self, now: float) -> list[JudgedNote]:  # 推进时间，结算过期音符
        """把时间推进到 now，所有已经错过 Good 窗口的音符判 Miss。"""
        produced: list[JudgedNote] = []  # 收集本次产生的 Miss
        while self._pending:  # 只要还有待判定音符
            note = self._pending[0]  # 队首是最早的音符
            deadline = note.time + self._offset + self._windows.good  # 该音符最晚可判定的时刻
            if now <= deadline:  # 还没到截止时刻
                break  # 后续音符更晚，无需继续
            self._pending.pop(0)  # 移除过期音符
            judged = JudgedNote(note=note, judgment=Judgment.MISS)  # 构造 Miss 判定
            self._results.append(judged)  # 记录结果
            produced.append(judged)  # 收集返回值
        return produced  # 返回产生的 Miss

    # ------------------------------------------------------------------
    # 结算
    # ------------------------------------------------------------------

    def finish(self) -> SessionResult:  # 结束会话并汇总
        """结算剩余音符，返回整个会话的统计结果。"""
        self.advance(float("inf"))  # 把所有剩余音符判 Miss
        ordered = sorted(self._results, key=lambda item: (item.note.time, item.note.key))  # 按音符时间排序
        counts = {level: 0 for level in Judgment}  # 四个等级的计数器
        combo = 0  # 当前连击
        max_combo = 0  # 最大连击
        weighted = 0.0  # 加权得分
        for judged in ordered:  # 按时间顺序遍历判定
            counts[judged.judgment] += 1  # 累计等级次数
            weighted += judgment_weight(judged.judgment)  # 累计加权得分
            if judged.hit:  # 命中
                combo += 1  # 连击加一
                max_combo = max(max_combo, combo)  # 更新最大连击
            else:  # 未命中
                combo = 0  # 连击中断
        total = len(ordered)  # 音符总数
        accuracy = weighted / total if total else 0.0  # 准确率，空谱面时为 0
        extra = sorted(self._extra_taps, key=lambda item: item.t_down)  # 多余敲击按时间排序
        return SessionResult(  # 构造汇总结果
            judgments=ordered,  # 逐音符判定
            extra_taps=extra,  # 多余敲击
            counts=counts,  # 等级统计
            total_notes=total,  # 音符总数
            weighted_score=weighted,  # 加权得分
            accuracy=accuracy,  # 准确率
            max_combo=max_combo,  # 最大连击
            final_combo=combo,  # 结束连击
        )


def judge_all(notes: list[Note], taps: list[TapEvent], windows: JudgmentWindows = JUDGMENT_WINDOWS, offset: float = 0.0) -> SessionResult:  # 批量判定便捷函数
    """对一批谱面音符与敲击事件做完整判定。"""
    engine = JudgeEngine(windows=windows, offset=offset)  # 创建引擎
    engine.add_notes(notes)  # 一次性加入谱面
    for tap in sorted(taps, key=lambda item: item.t_down):  # 敲击按时间顺序输入
        engine.push_tap(tap)  # 逐次判定
    return engine.finish()  # 汇总返回


def format_session(result: SessionResult) -> str:  # 生成便于控制台查看的会话摘要
    """把会话结果格式化成多行文本。"""
    counts = result.counts  # 取出等级统计
    lines = [  # 组织输出行
        f"判定统计: Perfect {counts[Judgment.PERFECT]} | Great {counts[Judgment.GREAT]} | "
        f"Good {counts[Judgment.GOOD]} | Miss {counts[Judgment.MISS]}",  # 第一行输出各等级数量
        f"准确率: {result.accuracy * 100:.1f}%  最大连击: {result.max_combo}  "
        f"多余敲击: {len(result.extra_taps)}",  # 第二行输出准确率、连击、多余敲击
    ]
    return "\n".join(lines)  # 合并为多行字符串
