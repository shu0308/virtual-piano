"""评测手段：键位混淆矩阵与时间误差统计。

与判定引擎的分工：
- 判定引擎回答“这一音弹得准不准”，键号不一致不算命中；
- 评测模块回答“检测与谱面到底差在哪”：按时间窗口把敲击与音符配对后，
  即使按错键也能统计出“期望键 → 实际检测键”的混淆关系，
  从而定位是指尖定位偏了、还是漏检/多检。

混淆矩阵维度为 (N+1) × (N+1)，N = 25：
- 第 0~24 行：期望琴键；第 25 行：“多余敲击”（没有对应音符的敲击）；
- 第 0~24 列：实际检测琴键；第 25 列：“漏判”（没有敲击的音符）。
"""

from __future__ import annotations  # 延迟解析类型注解

from dataclasses import dataclass, field  # 数据类
from statistics import median, pstdev  # 中位数与总体标准差

from .config import JUDGMENT_WINDOWS, NUM_KEYS, JudgmentWindows  # 窗口与键数
from .detector_types import Note, TapEvent  # 谱面与敲击类型


@dataclass(slots=True)  # 时间统计是纯数据
class TimingStats:  # 时间误差统计
    """一组时间误差（秒）的统计量。"""

    count: int = 0  # 样本数
    mean: float = 0.0  # 平均值
    median: float = 0.0  # 中位数
    mad: float = 0.0  # 中位数绝对偏差
    std: float = 0.0  # 总体标准差
    rmse: float = 0.0  # 均方根误差
    minimum: float = 0.0  # 最小误差（最提前）
    maximum: float = 0.0  # 最大误差（最滞后）

    @classmethod  # 工厂方法
    def from_errors(cls, errors: list[float]) -> "TimingStats":  # 从误差列表计算统计量
        """根据误差列表计算全部统计量。"""
        if not errors:  # 没有样本
            return cls()  # 返回全零结果
        center = median(errors)  # 中位数
        mad = median([abs(error - center) for error in errors])  # 中位数绝对偏差
        mean = sum(errors) / len(errors)  # 平均值
        rmse = (sum(error * error for error in errors) / len(errors)) ** 0.5  # 均方根误差
        std = pstdev(errors) if len(errors) > 1 else 0.0  # 样本多于一个才计算标准差
        return cls(  # 返回统计结果
            count=len(errors),  # 样本数
            mean=mean,  # 平均值
            median=center,  # 中位数
            mad=mad,  # MAD
            std=std,  # 标准差
            rmse=rmse,  # 均方根误差
            minimum=min(errors),  # 最小值
            maximum=max(errors),  # 最大值
        )


@dataclass(slots=True)  # 报告是纯数据，附带格式化方法
class EvaluationReport:  # 一次评测的完整结果
    """键位混淆矩阵 + 时间误差 + 配对统计。"""

    num_keys: int  # 琴键数量
    matrix: list[list[int]]  # (N+1)×(N+1) 混淆矩阵
    notes_total: int  # 谱面音符数
    taps_total: int  # 敲击事件数
    matched: int  # 成功按时间配对的音符-敲击对数量
    same_key: int  # 配对中键号一致的数量
    wrong_key: int  # 配对中键号不一致的数量
    missing: int  # 没有敲击的音符数量
    extra: int  # 没有音符的敲击数量
    offset: float  # 评测时使用的 offset（秒）
    timing: TimingStats = field(default_factory=TimingStats)  # 仅键号正确配对的时间误差统计

    @property
    def key_accuracy(self) -> float:  # 键位准确率
        """配对成功且键号正确的比例。"""
        return self.same_key / self.matched if self.matched else 0.0  # 没有配对时为 0

    @property
    def tap_hit_rate(self) -> float:  # 敲击命中率
        """被成功配对到音符的敲击比例。"""
        return self.matched / self.taps_total if self.taps_total else 0.0  # 没有敲击时为 0

    def cell(self, expected: int, detected: int) -> int:  # 读取矩阵单元
        """读取矩阵中 (期望键, 检测键) 的计数；越界抛错。"""
        return self.matrix[expected][detected]  # 直接索引

    def format_text(self) -> str:  # 生成可读报告
        """生成适合控制台查看的评测报告文本。"""
        n = self.num_keys  # 键数
        width = len(str(n - 1))  # 键号显示宽度（25 键时为 2）
        lines = [  # 组织输出行
            "=== 键位评测报告 ===",  # 标题
            f"谱面音符 {self.notes_total} 个，敲击 {self.taps_total} 次，按时间配对 {self.matched} 对",  # 概览
            f"键位命中 {self.same_key}/{self.matched}（{self.key_accuracy * 100:.1f}%），"
            f"按错键 {self.wrong_key}，漏判 {self.missing}，多余敲击 {self.extra}",  # 键位准确率
            f"敲击命中率 {self.tap_hit_rate * 100:.1f}%（{self.matched}/{self.taps_total}）",  # 敲击命中率
            f"offset={self.offset * 1000:+.1f}ms",  # 使用的 offset
        ]
        timing = self.timing  # 时间统计
        if timing.count:  # 有样本才输出时间统计
            lines.append(  # 追加时间统计行
                f"时间误差（仅键号正确，n={timing.count}）：均值 {timing.mean * 1000:+.1f}ms，"
                f"中位数 {timing.median * 1000:+.1f}ms，MAD {timing.mad * 1000:.1f}ms，"
                f"标准差 {timing.std * 1000:.1f}ms，RMSE {timing.rmse * 1000:.1f}ms，"
                f"范围 [{timing.minimum * 1000:+.1f}, {timing.maximum * 1000:+.1f}]ms"
            )
        else:  # 没有可统计的配对
            lines.append("时间误差：没有键号正确的配对样本")  # 提示无数据
        lines.append("混淆矩阵（仅列出非零项；行=期望，列=检测）：")  # 矩阵说明
        nonzero = 0  # 非零项计数
        for expected in range(n + 1):  # 遍历行
            for detected in range(n + 1):  # 遍历列
                count = self.matrix[expected][detected]  # 读取单元
                if count == 0:  # 跳过零值
                    continue  # 继续下一个
                nonzero += 1  # 非零项加一
                row_label = f"{expected:0{width}d}" if expected < n else "多余"  # 行标签
                col_label = f"{detected:0{width}d}" if detected < n else "漏判"  # 列标签
                lines.append(f"  {row_label} -> {col_label} : {count}")  # 输出一行非零单元
        if nonzero == 0:  # 整个矩阵为空
            lines.append("  （无数据）")  # 提示无数据
        return "\n".join(lines)  # 合并为多行文本


def evaluate(
    notes: list[Note],  # 谱面音符
    taps: list[TapEvent],  # 检测到的敲击
    windows: JudgmentWindows = JUDGMENT_WINDOWS,  # 判定窗口，用于确定配对范围
    offset: float = 0.0,  # 系统延迟补偿
    num_keys: int = NUM_KEYS,  # 键数，决定矩阵大小
) -> EvaluationReport:  # 执行评测
    """按时间窗口配对音符与敲击，生成混淆矩阵与统计报告。"""
    matrix = [[0] * (num_keys + 1) for _ in range(num_keys + 1)]  # 初始化 (N+1)×(N+1) 矩阵
    used = [False] * len(notes)  # 标记音符是否已配对
    matched = 0  # 配对数量
    same_key = 0  # 键号一致数量
    wrong_key = 0  # 键号不一致数量
    errors: list[float] = []  # 键号正确配对的时间误差
    for tap in sorted(taps, key=lambda item: item.t_down):  # 敲击按时间顺序处理
        best_index = -1  # 最近音符下标
        best_error = 0.0  # 最近音符的误差
        for index, note in enumerate(notes):  # 遍历所有音符
            if used[index]:  # 已配对的跳过
                continue  # 继续找
            error = tap.t_down - (note.time + offset)  # 扣除 offset 后的时间误差
            if abs(error) > windows.good:  # 超出 Good 窗口，不配对
                continue  # 跳过
            if best_index < 0 or abs(error) < abs(best_error):  # 找到更近的音符
                best_index = index  # 记录下标
                best_error = error  # 记录误差
        if best_index < 0:  # 没找到可配对的音符
            matrix[num_keys][tap.key] += 1  # 记入“多余敲击”行
            continue  # 处理下一个敲击
        used[best_index] = True  # 标记音符已配对
        note = notes[best_index]  # 取出音符
        matrix[note.key][tap.key] += 1  # 记录“期望键 → 检测键”
        matched += 1  # 配对数加一
        if note.key == tap.key:  # 键号一致
            same_key += 1  # 键位命中加一
            errors.append(best_error)  # 收集时间误差
        else:  # 键号不一致
            wrong_key += 1  # 按错键加一
    missing = 0  # 漏判数量
    for index, note in enumerate(notes):  # 遍历所有音符
        if used[index]:  # 已配对
            continue  # 跳过
        matrix[note.key][num_keys] += 1  # 记入“漏判”列
        missing += 1  # 漏判加一
    return EvaluationReport(  # 构造评测报告
        num_keys=num_keys,  # 键数
        matrix=matrix,  # 混淆矩阵
        notes_total=len(notes),  # 音符总数
        taps_total=len(taps),  # 敲击总数
        matched=matched,  # 配对数量
        same_key=same_key,  # 键号正确数量
        wrong_key=wrong_key,  # 键号错误数量
        missing=missing,  # 漏判数量
        extra=len(taps) - matched,  # 多余敲击数量
        offset=offset,  # 使用的 offset
        timing=TimingStats.from_errors(errors),  # 时间误差统计
    )
