"""B 部分核心：敲击检测、判定引擎、offset 校准与评测。"""

from .calibration import CalibrationResult, OffsetCalibrator  # 导出 offset 校准
from .config import (  # 导出全局配置
    DETECTOR_CONFIG,  # 默认检测参数
    FRAME_DT,  # 单帧时长
    FRAME_RATE,  # 帧率
    JUDGMENT_WINDOWS,  # 默认判定窗口
    NUM_KEYS,  # 键数
)
from .evaluation import EvaluationReport, TimingStats, evaluate  # 导出评测
from .judge.diagnostics import JudgeEngine, classify_timing, format_session, judge_all  # 导出判定引擎
from .keyboard import DEFAULT_LAYOUT, KeyboardLayout  # 导出键盘布局
from .simulate import TapMotion, render_session  # 导出合成数据工具
from .tap_detector import TapDetector  # 导出敲击检测器
from .detector_types import (  # 导出公共数据类型
    Hand,  # 手
    HandFrame,  # 帧
    Landmark,  # 关键点
    Judgment,  # 判定等级
    JudgedNote,  # 单音符判定
    Note,  # 谱面音符
    SessionResult,  # 会话结果
    TapEvent,  # 敲击事件
)

__all__ = [  # 明确对外接口，方便 A 部分按需导入
    "CalibrationResult",
    "DEFAULT_LAYOUT",
    "DETECTOR_CONFIG",
    "EvaluationReport",
    "FRAME_DT",
    "FRAME_RATE",
    "Hand",
    "HandFrame",
    "JUDGMENT_WINDOWS",
    "JudgeEngine",
    "JudgedNote",
    "Judgment",
    "KeyboardLayout",
    "Landmark",
    "NUM_KEYS",
    "Note",
    "OffsetCalibrator",
    "SessionResult",
    "TapDetector",
    "TapEvent",
    "TapMotion",
    "TimingStats",
    "classify_timing",
    "evaluate",
    "format_session",
    "judge_all",
    "render_session",
]
