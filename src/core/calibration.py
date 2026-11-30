"""offset 校准：估计玩家“敲击相对谱面的系统性延迟/提前”。

方法：收集若干次“实际敲击时刻 - 谱面时刻”的样本，用**中位数**作为 offset，
再用 MAD（中位数绝对偏差）剔除离群样本。相比平均数，中位数与 MAD 对
漏检、错敲造成的极端值更稳健，这是节奏游戏校准的常用做法。

约定：``offset`` 为正表示玩家整体偏晚。校准后引擎用
``实际时刻 - 谱面时刻 - offset`` 作为判定误差。
"""

from __future__ import annotations  # 延迟解析类型注解

from dataclasses import dataclass  # 结果用不可变数据类描述
from statistics import median, pstdev  # 中位数与总体标准差

from .config import JUDGMENT_WINDOWS, JudgmentWindows  # 用 Good 窗口过滤明显异常样本
from .detector_types import Note, TapEvent  # 谱面与敲击类型


@dataclass(frozen=True, slots=True)  # 校准结果只读
class CalibrationResult:  # 一次校准的输出
    """一次 offset 校准的结果。"""

    offset: float  # 估计出的系统延迟（秒），正值表示整体偏晚
    mad: float  # 中位数绝对偏差，衡量样本离散程度
    std: float  # 剔除离群值后的总体标准差
    samples_total: int  # 输入的原始样本数
    samples_used: int  # 剔除离群值后参与估计的样本数
    accepted: bool  # 样本量/离散度是否达标，达标才建议正式采用

    @property
    def summary(self) -> str:  # 便于打印的一行摘要
        """返回人类可读的校准摘要。"""
        return (  # 拼接各关键指标
            f"offset={self.offset * 1000:+.1f}ms, MAD={self.mad * 1000:.1f}ms, "
            f"std={self.std * 1000:.1f}ms, 样本 {self.samples_used}/{self.samples_total}, "
            f"{'可用' if self.accepted else '样本不足或离散过大'}"
        )


class OffsetCalibrator:  # 增量式 offset 校准器
    """收集时间误差样本并给出稳健的 offset 估计。"""

    def __init__(
        self,
        windows: JudgmentWindows = JUDGMENT_WINDOWS,  # 用于过滤明显异常样本的窗口
        min_samples: int = 8,  # 至少需要多少有效样本才认为结果可用
        outlier_sigma: float = 3.0,  # 以多少个稳健标准差作为离群阈值
        max_mad: float = 0.060,  # MAD 超过该值说明敲击太不稳定，结果不建议采用
    ) -> None:  # 构造校准器
        self._windows = windows  # 保存判定窗口
        self._min_samples = min_samples  # 保存最小样本量
        self._outlier_sigma = outlier_sigma  # 保存离群阈值倍数
        self._max_mad = max_mad  # 保存可接受的最大离散度
        self._errors: list[float] = []  # 时间误差样本集合

    @property
    def sample_count(self) -> int:  # 当前样本数
        """已收集的原始样本数量。"""
        return len(self._errors)  # 直接返回列表长度

    def clear(self) -> None:  # 清空样本
        """丢弃所有已收集样本。"""
        self._errors.clear()  # 清空列表

    def add(self, error: float) -> None:  # 加入一个时间误差样本
        """加入一个“实际敲击时刻 - 谱面时刻”的误差样本（秒）。"""
        self._errors.append(float(error))  # 保存为浮点

    def extend(self, errors: list[float]) -> None:  # 批量加入样本
        """批量加入时间误差样本。"""
        for error in errors:  # 逐个加入
            self.add(error)  # 复用单条逻辑

    def add_pairs(self, notes: list[Note], taps: list[TapEvent], require_same_key: bool = True) -> int:  # 从音符与敲击自动取样本
        """按时间最近原则把敲击与音符配对，收集误差样本，返回新增样本数。"""
        used = [False] * len(notes)  # 标记音符是否已被配对，避免一个音符被重复使用
        added = 0  # 统计新增样本数
        for tap in sorted(taps, key=lambda item: item.t_down):  # 敲击按时间顺序处理
            best_index = -1  # 最近的未使用音符下标
            best_error = 0.0  # 对应的时间误差
            for index, note in enumerate(notes):  # 遍历所有音符
                if used[index]:  # 已配对的音符跳过
                    continue  # 继续找
                if require_same_key and note.key != tap.key:  # 要求键号一致时过滤按错键的敲击
                    continue  # 不算样本
                error = tap.t_down - note.time  # 原始时间误差（未扣 offset）
                if abs(error) > self._windows.good:  # 超出 Good 窗口，不作为校准样本
                    continue  # 跳过
                if best_index < 0 or abs(error) < abs(best_error):  # 找到更近的音符
                    best_index = index  # 记录下标
                    best_error = error  # 记录误差
            if best_index >= 0:  # 找到了可配对的音符
                used[best_index] = True  # 标记音符已使用
                self.add(best_error)  # 收集误差样本
                added += 1  # 计数加一
        return added  # 返回新增样本数

    def estimate(self) -> CalibrationResult:  # 计算稳健的 offset
        """根据已收集样本估计 offset。"""
        total = len(self._errors)  # 原始样本数
        if total == 0:  # 没有任何样本
            return CalibrationResult(0.0, 0.0, 0.0, 0, 0, False)  # 返回不可用结果
        candidates = [error for error in self._errors if abs(error) <= self._windows.good]  # 先用 Good 窗口去掉明显异常
        if not candidates:  # 所有样本都超出窗口
            return CalibrationResult(0.0, 0.0, 0.0, total, 0, False)  # 返回不可用结果
        center = median(candidates)  # 中位数作为初步 offset
        deviations = [abs(error - center) for error in candidates]  # 计算各样本到中位数的绝对偏差
        mad = median(deviations)  # MAD：偏差的中位数
        sigma = 1.4826 * mad  # 把 MAD 换算成正态分布下的稳健标准差
        if sigma > 1e-9:  # 离散度非零
            limit = self._outlier_sigma * sigma  # 离群判定阈值
            kept = [error for error in candidates if abs(error - center) <= limit]  # 只保留离群阈值内的样本
        else:  # 所有样本完全相同
            kept = list(candidates)  # 全部保留
        offset = median(kept)  # 用保留样本的中位数作为最终 offset
        std = pstdev(kept) if len(kept) > 1 else 0.0  # 样本标准差，单样本时为 0
        accepted = len(kept) >= self._min_samples and mad <= self._max_mad  # 样本量够且足够稳定才可用
        return CalibrationResult(  # 返回校准结果
            offset=offset,  # 估计出的系统延迟
            mad=mad,  # 原始候选样本的离散度
            std=std,  # 保留样本的标准差
            samples_total=total,  # 原始样本数
            samples_used=len(kept),  # 实际参与估计的样本数
            accepted=accepted,  # 是否建议采用
        )

    def apply(self, timestamp: float) -> float:  # 用当前估计修正一个时刻
        """把实际敲击时刻修正到“对齐谱面”的坐标系。"""
        return timestamp - self.estimate().offset  # 减去估计出的系统延迟

    @staticmethod  # 纯函数
    def corrected_error(tap_time: float, note_time: float, offset: float) -> float:  # 计算扣除 offset 后的误差
        """返回判定引擎使用的误差口径。"""
        return tap_time - note_time - offset  # 实际时刻减谱面时刻再减系统延迟
