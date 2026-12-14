"""B 部分的可调参数与全局常量。

这里集中管理三类配置：
1. 全局常量：琴键数量、帧率等“项目级约定”，A/B 两部分都从这里取。
2. ``DetectorConfig``：敲击检测阈值（深度、速度、时长、滑音抑制等）。
3. ``JudgmentWindows``：Perfect / Great / Good 的时间窗口。

30fps 约束：一帧约 33.3ms，因此判定窗口按“放宽一档”设计（Perfect ±80ms），
避免帧量化本身就把 Perfect 判成 Great。
"""

from __future__ import annotations  # 延迟解析类型注解

from dataclasses import dataclass, field  # 用数据类声明不可变配置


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

    深度/速度改成**毫米**（由单应性按指尖位置换算），不再用“画面高度比例”。
    原因：同一比例在画面近处和远处对应的真实位移差 2~3 倍，固定比例阈值
    必然一边太灵敏、一边太迟钝，这是实测“有时碰一下就响、有时按到底也不响”的
    主要原因。换算见 ``Calibration.depth_scale_mm``。

    典型敲击：指尖每秒下压 200~500mm，行程 10~25mm；悬停漂移通常 <30mm/s。
    """

    min_visibility: float = 0.30  # 指尖 visibility/presence 低于该值就视为不可信
    reject_interpolated: bool = True  # 是否拒绝把 A 部分保持出来的点/帧当作敲击证据
    # 允许参与敲击判定的手指集合。旧实现硬编码五根手指全开，手掌整体下压时
    # 多根指尖同时越阈会造成连击误判；默认收敛到拇指+食指+中指：既保留拇指
    # 演奏低音/和弦的能力，又不会让无名指、小指的轻微抖动频繁误触。
    # 想恢复五指可写成 ["thumb","index","middle","ring","pinky"]。
    active_fingers: tuple[str, ...] = ("thumb", "index", "middle")
    # 同一只手在同一帧里有这么多指尖同时触发时，视为“手掌整体下压”而非多个独立敲击，
    # 只保留最可信的一个事件。真实和弦通常不会一次出现这么多指尖同帧越阈。
    palm_press_fingers: int = 3
    baseline_alpha: float = 0.02  # 静止基线（指尖自然高度）的慢速跟随系数
    baseline_fast_alpha: float = 0.55  # 手指抬得比基线还高时的快速跟随系数
    baseline_lift_mm: float = 2.0  # 高于基线多少毫米算“抬起”，触发快速跟随
    baseline_warmup_frames: int = 5  # 首次出现先观察几帧，取最高点当基线
    baseline_reset_gap: float = 0.35  # 断流超过多少秒就重建基线（秒）
    # 门槛比旧版（8.0mm / 90mm/s / 0.10s）放宽：实测手指敲纸面的有效下压
    # 常在 6~10mm、速度 80~200mm/s，旧值会把“较轻但真实”的敲击漏掉。
    # 悬停漂移一般 <30mm/s 且深度 <2mm，因此放宽后仍不会把悬停当成敲击。
    press_depth_enter: float = 6.0  # 进入“按下”状态的深度阈值（毫米，迟滞上阈值）
    press_depth_exit: float = 2.5  # 回到“抬起”状态的深度阈值（毫米，迟滞下阈值）
    min_down_velocity: float = 60.0  # 进入按下状态所需的最小下压速度（毫米/秒）
    # 速度门软化：旧行为是"速度 < min_down_velocity 直接否决"（硬门槛）。
    # 1.0 = 与旧行为逐位等价（默认，不改任何既有结论）；0.15 = 门槛降到
    # min_down_velocity × 0.15，只挡"几乎没在往下走"的纯横向平移。
    # 这是 V8 的 `velocity_floor_ratio` 机制（比值无量纲，可搬；参考速度不可搬）。
    velocity_floor_ratio: float = 1.0
    # 综合可信度里"速度得分"的权重：0 = 旧公式 0.5·稳定 + 0.3·可见 + 0.2·深度 原样；
    # 0.15 = 旧三项整体乘 0.85 再加 0.15 × min(1, v_peak/min_down_velocity)
    # （对应 V8 的 0.45/0.25/0.15/0.15 四项骨架）。
    velocity_confidence_weight: float = 0.0
    min_press_frames: int = 1  # 一次敲击至少要有几帧处于按下状态
    min_press_duration: float = 0.020  # 一次敲击的最短持续时间（秒），过滤瞬时抖动
    # 手指按下后不抬起（钢琴里很常见）时，旧逻辑只等回弹，永远等不到事件。
    # 按下超过该秒数且证据足够就先结算一次；随后靠 prev_depth 阻止按住期间重复触发。
    hold_commit_seconds: float = 0.07
    max_press_duration: float = 1.20  # 一次敲击的最长持续时间（秒），超过视为长按而非敲击
    max_missing_frames: int = 3  # 按键过程中允许连续丢失/不可见的帧数
    slide_x_ratio: float = 0.90  # 按下期间横向漂移超过“键宽×该比例”就判定为滑音
    key_stability_ratio: float = 0.65  # 按下期间主键深度票数占比低于该值就判定为滑音
    refractory_seconds: float = 0.08  # 同一琴键两次敲击的最小间隔（秒），做去抖
    velocity_smoothing: float = 0.45  # 纵向速度的一阶低通系数，越大越平滑
    frame_dt_hint: float = FRAME_DT  # 首帧没有上一帧时用于估速的默认帧间隔
    confidence_threshold: float = 0.30  # 综合可信度低于该值的敲击事件直接丢弃
    # 逐指深度增益：`{"thumb": 2.3}` 表示判定用的下压深度乘 2.3（只影响判定，
    # 不改 `press_depth_enter/exit` 与 `min_down_velocity` 的默认值）。
    #
    # 缺省空字典 = 五指全 1.0，**行为与没有这一项时逐位相同**（乘 1.0 在 IEEE754 下
    # 是精确运算，`tests/test_thumb.py` 用 struct 逐位比对钉住这条）。
    # 为什么需要它：`depth.py` 量的是“指尖沿**掌面法向**低于自己 MCP 的距离”，
    # 而拇指的屈曲方向与掌面法向不共面（拇指在掌面外旋），同一个真实下落只能换到
    # 一部分深度。量出来的比值见 `docs/NIGHT_SHIFT_20261208.md` §28：
    # 真机录屏（`_output/thumb_study.json`）拇指峰值深度 p50 = 16.40mm，
    # 食指 36.34mm、中指 38.05mm（2.27 倍）；几何模型给同向结论（2.31 倍）。
    # 默认**不开启**：本仓库的红线是“未在真机验证过的判定默认关”，
    # 且这段录屏上拇指的 61/66 次按压是被键位几何丢掉的、不是被深度阈值丢掉的
    # （阈值 6mm 而拇指峰值 p50 16.40mm），把增益当默认值改的是没被测到的那一段。
    finger_gain: dict = field(default_factory=dict)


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
