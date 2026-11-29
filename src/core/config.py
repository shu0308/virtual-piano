"""B 部分的可调参数与全局常量。

这里集中管理三类配置：
1. 全局常量：琴键数量、帧率等“项目级约定”，A/B 两部分都从这里取。
2. ``DetectorConfig``：敲击检测阈值（深度、速度、时长、滑音抑制等）。
3. ``JudgmentWindows``：Perfect / Great / Good 的时间窗口。

30fps 约束：一帧约 33.3ms，因此判定窗口按“放宽一档”设计（Perfect ±80ms），
避免帧量化本身就把 Perfect 判成 Great。
"""

from __future__ import annotations  # 延迟解析类型注解

from dataclasses import dataclass  # 用数据类声明不可变配置


# ---------------------------------------------------------------------------
# 一、全局约定
# ---------------------------------------------------------------------------

NUM_KEYS = 25  # 键盘固定 25 键
KEY_IDS: tuple[int, ...] = tuple(range(NUM_KEYS))  # 琴键编号 0~24
FRAME_RATE = 30.0  # 目标采集帧率 30fps
FRAME_DT = 1.0 / FRAME_RATE  # 一帧的时长（秒），约 0.0333s


# ---------------------------------------------------------------------------
# 二、敲击检测配置
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)  # 配置对象不可变，避免运行中被意外改写
class DetectorConfig:  # 敲击检测器参数
    """敲击检测阈值。

    深度与速度都使用“归一化坐标”，即画面高度的比例。例如画面高 720px 时，
    0.018 的深度约等于 13px，属于轻微的指尖下压。
    """

    min_visibility: float = 0.5  # 指尖 visibility/presence 低于该值就视为不可信
    reject_interpolated: bool = True  # 是否拒绝把 A 部分插值出的点/帧当作敲击证据
    baseline_alpha: float = 0.04  # 静止基线（指尖自然高度）的滑动更新系数
    press_depth_enter: float = 0.018  # 进入“按下”状态的深度阈值（迟滞上阈值）
    press_depth_exit: float = 0.007  # 回到“抬起”状态的深度阈值（迟滞下阈值）
    min_down_velocity: float = 0.20  # 进入按下状态所需的最小下压速度（归一化/秒）
    min_press_frames: int = 2  # 一次敲击至少要有几帧处于按下状态（30fps 下约 66ms）
    min_press_duration: float = 0.045  # 一次敲击的最短持续时间（秒），过滤瞬时抖动
    max_press_duration: float = 1.20  # 一次敲击的最长持续时间（秒），超过视为长按而非敲击
    max_missing_frames: int = 2  # 按键过程中允许连续丢失/不可见的帧数
    slide_x_ratio: float = 0.60  # 按下期间横向漂移超过“键宽×该比例”就判定为滑音
    key_stability_ratio: float = 0.75  # 按下期间同一琴键样本占比低于该值就判定为滑音
    refractory_seconds: float = 0.10  # 同一琴键两次敲击的最小间隔（秒），做去抖
    velocity_smoothing: float = 0.50  # 纵向速度的一阶低通系数，越大越平滑
    frame_dt_hint: float = FRAME_DT  # 首帧没有上一帧时用于估速的默认帧间隔
    confidence_threshold: float = 0.35  # 综合可信度低于该值的敲击事件直接丢弃


# ---------------------------------------------------------------------------
# 三、判定时间窗口
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)  # 窗口组合同样不可变
class JudgmentWindows:  # 判定窗口（单位：秒）
    """时间误差到判定等级的映射窗口。

    30fps 下的取值依据：一帧 33.3ms，Perfect 取约 2.4 帧，Great 约 4.2 帧，
    Good 约 6 帧；再宽就属于明显失误。
    """

    perfect: float = 0.080  # 误差绝对值 ≤ 80ms 判 Perfect
    great: float = 0.140  # 误差绝对值 ≤ 140ms 判 Great
    good: float = 0.200  # 误差绝对值 ≤ 200ms 判 Good，超过则 Miss

    def __post_init__(self) -> None:  # 构造后校验窗口单调性
        if not (0.0 < self.perfect <= self.great <= self.good):  # 三个窗口必须递增
            raise ValueError("判定窗口必须满足 0 < perfect ≤ great ≤ good")  # 窗口写反会让判定逻辑失效


# ---------------------------------------------------------------------------
# 四、默认实例与判定权重
# ---------------------------------------------------------------------------

DETECTOR_CONFIG = DetectorConfig()  # 默认检测参数，可直接传给 TapDetector
JUDGMENT_WINDOWS = JudgmentWindows()  # 默认判定窗口，可直接传给 JudgeEngine

JUDGMENT_WEIGHTS: dict[str, float] = {  # 各判定等级对准确率的贡献权重
    "perfect": 1.0,  # Perfect 全额得分
    "great": 0.7,  # Great 计 70%
    "good": 0.4,  # Good 计 40%
    "miss": 0.0,  # Miss 不得分
}
