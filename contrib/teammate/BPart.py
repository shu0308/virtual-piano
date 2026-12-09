# 来源：队友 B 分支 virtual-piano-main:/BPart.py，原样搬入供参考；按他们的 src API 写，不保证在本仓库能跑。
"""B 部分演示入口：敲击检测 → offset 校准 → 判定 → 混淆矩阵评测。

直接运行本文件（PyCharm 里右键 Run 'BPart'）即可看到完整链路：
1. 按 30fps 合成一段“玩家演奏”的手部帧；
2. 检测器从帧序列里提取敲击事件；
3. 用未校准的判定展示系统延迟的影响；
4. 用 OffsetCalibrator 估计并抵消该延迟；
5. 输出判定统计、准确率、连击，以及 25 键混淆矩阵评测报告。
"""

from __future__ import annotations  # 延迟解析类型注解

from src.core.calibration import OffsetCalibrator  # offset 校准器
from src.core.config import FRAME_RATE  # 帧率，用于在输出中展示
from src.core.evaluation import evaluate  # 混淆矩阵评测
from src.core.judge.diagnostics import format_session, judge_all  # 判定引擎与会话摘要
from src.core.simulate import TapMotion, render_session  # 合成手部帧
from src.core.tap_detector import TapDetector  # 敲击检测器
from src.core.detector_types import Note, TapEvent  # 谱面音符与敲击事件


PLAYER_LATENCY = 0.20  # 模拟玩家整体比谱面晚 200ms 敲击（需要通过校准抵消）
NOTE_START = 0.60  # 第一个音符的时刻
NOTE_INTERVAL = 0.50  # 音符间隔
NOTE_COUNT = 12  # 音符总数
CHART_KEYS = [0, 2, 4, 6, 8, 10, 14, 16, 18, 20, 22, 24]  # 12 个音符使用的琴键（0~24）
FINGER_PATTERN = [  # 手指/左右手分配模式，循环使用
    ("left", "pinky"),  # 左手小指
    ("left", "ring"),  # 左手无名指
    ("left", "middle"),  # 左手中指
    ("left", "index"),  # 左手食指
    ("left", "thumb"),  # 左手拇指
    ("right", "thumb"),  # 右手拇指
    ("right", "index"),  # 右手食指
    ("right", "middle"),  # 右手中指
    ("right", "ring"),  # 右手无名指
    ("right", "pinky"),  # 右手小指
]
SKIPPED_INDEX = 4  # 故意漏敲第 5 个音符（下标 4）
WRONG_KEY_INDEX = 7  # 故意弹错第 8 个音符（下标 7）
WRONG_KEY_BY = -1  # 弹错时键号偏移 -1
EXTRA_TAP_TIME = 4.35  # 额外“乱弹”一次的时刻（与最近音符相距超过 200ms）
EXTRA_TAP_KEY = 7  # 额外敲击的琴键


def build_notes() -> list[Note]:  # 构造谱面
    """生成 12 个等间隔音符，键号覆盖 0~24。"""
    return [  # 逐个生成音符
        Note(key=CHART_KEYS[index], time=NOTE_START + index * NOTE_INTERVAL)  # 音符 = 键号 + 时刻
        for index in range(NOTE_COUNT)  # 遍历 12 个音符
    ]


def build_motions(notes: list[Note]) -> list[TapMotion]:  # 构造“玩家演奏”的轨迹
    """根据谱面生成带系统延迟的敲击轨迹，并注入漏敲、错键、多余敲击。"""
    motions: list[TapMotion] = []  # 收集所有轨迹
    for index, note in enumerate(notes):  # 遍历谱面音符
        if index == SKIPPED_INDEX:  # 这个音符故意不弹
            continue  # 跳过，制造 Miss
        side, finger = FINGER_PATTERN[index % len(FINGER_PATTERN)]  # 取本轮的手与手指
        key = note.key + WRONG_KEY_BY if index == WRONG_KEY_INDEX else note.key  # 指定音符故意弹错键
        motions.append(  # 生成一条敲击轨迹
            TapMotion(
                key=key,  # 实际落下的键
                t_down=note.time + PLAYER_LATENCY,  # 玩家整体晚 100ms
                hold=0.10,  # 按压保持 100ms
                side=side,  # 使用的手
                finger=finger,  # 使用的手指
            )
        )
    motions.append(  # 追加一次没有对应音符的乱弹
        TapMotion(
            key=EXTRA_TAP_KEY,  # 乱弹的键
            t_down=EXTRA_TAP_TIME,  # 乱弹时刻
            hold=0.10,  # 按压保持 100ms
            side="right",  # 右手
            finger="index",  # 食指
        )
    )
    return motions  # 返回全部轨迹


def print_taps(taps: list[TapEvent]) -> None:  # 打印检测结果概览
    """输出敲击总数与前几条明细。"""
    print(f"[2] 检测到 {len(taps)} 次敲击")  # 事件数量
    for tap in taps[:3]:  # 只展示前三条
        print(  # 打印单条明细
            f"    键 {tap.key:02d} | {tap.hand}/{tap.finger} | "
            f"t_down={tap.t_down:.3f}s | 时长 {tap.duration * 1000:.0f}ms | 置信度 {tap.confidence:.2f}"  # 各字段
        )


def main() -> None:  # 演示主流程
    """运行完整的检测 → 校准 → 判定 → 评测链路。"""
    notes = build_notes()  # 生成谱面
    motions = build_motions(notes)  # 生成演奏轨迹
    duration = NOTE_START + NOTE_COUNT * NOTE_INTERVAL + 0.5  # 总时长留出余量
    frames = render_session(motions, duration, fps=FRAME_RATE)  # 渲染 30fps 手部帧
    print(f"[1] 合成 {len(frames)} 帧 @ {FRAME_RATE:.0f}fps，谱面 {len(notes)} 个音符，"
          f"实际演奏 {len(motions)} 次")  # 输入概览
    detector = TapDetector()  # 创建检测器
    taps = detector.process_many(frames)  # 从帧序列检测敲击
    print_taps(taps)  # 输出检测结果

    raw_result = judge_all(notes, taps)  # 不校准直接判定
    print(f"\n[3] 未校准判定（玩家整体偏晚 {PLAYER_LATENCY * 1000:.0f}ms）：")  # 提示
    print(format_session(raw_result))  # 输出未校准结果

    calibrator = OffsetCalibrator()  # 创建校准器
    collected = calibrator.add_pairs(notes, taps)  # 从本次演奏中收集时间误差样本
    calibration = calibrator.estimate()  # 估计系统延迟
    print(f"\n[4] 校准：收集 {collected} 个样本，{calibration.summary}")  # 输出校准摘要

    calibrated = judge_all(notes, taps, offset=calibration.offset)  # 用校准后的 offset 重新判定
    print("\n[5] 校准后判定：")  # 提示
    print(format_session(calibrated))  # 输出校准后结果

    report = evaluate(notes, taps, offset=calibration.offset)  # 生成键位评测报告
    print("\n[6] " + report.format_text())  # 输出混淆矩阵与时间统计


if __name__ == "__main__":  # 直接运行脚本时执行演示
    main()  # 启动主流程
