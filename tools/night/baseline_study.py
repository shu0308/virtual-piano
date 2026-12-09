"""第 23 轮：深度自适应零点的手术式验证（合成场景，跑同一套 `PianoSession` 管线）。

为什么用合成场景而不是真实录屏
------------------------------
要证明的是**机制**：“悬停时深度常驻在一个偏高的值上，会不会让状态机空响一次后再也
不响？”。真实录屏里没法把“悬停偏移”这一个变量单独拧到 7mm 再关掉，也没法回答
“同一只手、同一串敲击、只差一个零点层”会怎样。所以这里用**合成的手**：世界坐标直接
按“每指深度”造出来（掌面法向取 +z，指尖 z 就是深度，误差 0），其他一切照真机走——

    Hand.world → PalmDepthEstimator（平滑 + 门控 + 可选零点）→ PianoSession → TapDetector

`tools/night/measure_session.py` 用的是同一套造数手法（`tilt_model.HandPose` + 合成相机
+ 真标定）。这里把“手型”换成可控的解析手，是为了让**深度这个自变量**干净：
0.1mm 的差别就是 0.1mm，不会被姿态插值的副作用盖住。

场景（每个场景都跑两遍，只差 `vision.world_depth_baseline`）
------------------------------------------------------------
S1  静态蜷曲 + 敲击：悬停深度常驻 +7mm，再叠 10 次 +12mm 敲击脉冲。
S1b 渐变蜷曲 + 敲击：悬停从 0 慢慢漂到 +7mm（约 4.7mm/s，模拟“手指慢慢蜷起来”），
    然后同样 10 次敲击。**这一组是 S1 的“慢速版”**：S1 的静跳会被检测器自己的
    `rest_y` 预热吃掉，慢漂才会卡进 `rest_y` 的跟随死区（3~6mm）。
S2  整手下沉：深度恒定 3mm（低于入阈 6mm），不该有任何事件。
S3  正常敲击：0 ↔ +12mm 方波，不该损伤正常手感。
S4  长按不动：一次压到 +12mm 并保持 2 秒，只该有 1 次事件。
S5  悬停抖动：深度在 5.5±0.8mm 抖（正好骑在入阈下沿），看零点会不会引入新误触。

用法::

    python -m tools.night.baseline_study
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.audio.midi import NoteTrack
from src.core.session import PianoSession
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame
from tools.night.tilt_model import Camera, paper_calibration, to_hand_local, to_image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "_output"
FPS = 30.0
DT = 1.0 / FPS
KEY_ID = 12                     # 中央 C 右侧的白键（C5），避开黑键覆盖区
WIDTH, HEIGHT = 1280, 720       # 与 config["camera"] 一致
TAP_AMP_MM = 12.0
TAPS = 10

# 合成手的骨架（毫米）。掌面法向取 +z，所以“指尖 z − 自己 MCP 的 z”就是深度本身。
MCP = {"thumb": 2, "index": 5, "middle": 9, "ring": 13, "pinky": 17}
TIP = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}
MCP_MM = {
    "thumb": (40.0, -45.0, 0.0),
    "index": (25.0, -10.0, 0.0),
    "middle": (0.0, -8.0, 0.0),
    "ring": (-20.0, -10.0, 0.0),
    "pinky": (-38.0, -14.0, 0.0),
}
LENGTH_MM = {"thumb": 55.0, "index": 62.0, "middle": 66.0, "ring": 60.0, "pinky": 48.0}
WRIST_MM = (0.0, -70.0, 0.0)
# 手的落点：让**深度 7mm 时**的食指指尖正好落在键 12 的下半部（y≈190mm，
# 避开黑键覆盖区 y<168.5mm）。手的横坐标随深度有一点透视漂移（7→12→19mm 时
# 指尖 x 从 214.3 漂到 202.2mm），仍在键 12 的 198.3~221.8mm 之内。
HAND_ORIGIN = (189.28, 227.8)


# ---------------------------------------------------------------------------
# 造数：世界坐标 → 真机口径的 HandFrame
# ---------------------------------------------------------------------------


def hand_world(depths: dict[str, float], origin=HAND_ORIGIN) -> np.ndarray:
    """按“每指深度”造 21 点世界坐标（毫米，掌面法向 = +z）。"""
    ox, oy = origin
    out = np.zeros((21, 3), dtype=np.float64)
    out[0] = np.array([WRIST_MM[0] + ox, WRIST_MM[1] + oy, WRIST_MM[2]])
    for finger, mcp in MCP_MM.items():
        base = np.array([mcp[0] + ox, mcp[1] + oy, mcp[2]])
        out[MCP[finger]] = base
        tip = base + np.array([0.0, -LENGTH_MM[finger] * 0.55,
                               float(depths.get(finger, 0.0))])
        out[TIP[finger]] = tip
    # 指间关节（不参与深度计算，只为让 21 点连续、to_image 不出现折返）。
    for finger, mcp_index in MCP.items():
        a, b = out[mcp_index], out[TIP[finger]]
        for k, frac in enumerate((0.35, 0.7), start=1):
            out[mcp_index + k] = a + (b - a) * frac
    return out


def frame_at(depth_mm: float, ts: float, camera: Camera) -> VisionHandFrame:
    """一帧“拍到的”手：图像关键点由世界坐标投影得到，世界坐标直接喂给深度估计。"""
    world_mm = hand_world({"index": float(depth_mm)})
    image = to_image(world_mm, camera)
    return VisionHandFrame(ts=float(ts), hands=[VisionHand(
        image.astype(np.float32), "Right", score=0.95,
        world=to_hand_local(world_mm), slot="h0")])


class _Clock:
    started = True

    def now(self) -> float:
        return 0.0


class _Synth:
    """`PianoSession` 需要的最小合成器接口：`clock` + `play()`。不发声。"""

    def __init__(self) -> None:
        self.clock = _Clock()
        self.played: list[tuple[int, float]] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.played.append((key_id, velocity))


# ---------------------------------------------------------------------------
# 深度轨迹
# ---------------------------------------------------------------------------


def _ramp(start: float, end: float, frames: int) -> list[float]:
    """`frames` 帧内从 start 线性走到 end（最后一帧正好是 end）。"""
    return [start + (end - start) * (i + 1) / frames for i in range(frames)]


@dataclass(frozen=True)
class Scene:
    id: str
    name: str
    profile: str
    expect: str
    taps: int
    depths: tuple
    # 第一拍的帧号：这之前的任何事件都算“空响”（用户还没敲）。
    tap_start: int = 0


def _taps_at(hover: float, *, lead: int, amp: float = TAP_AMP_MM, count: int = TAPS,
             twitch_amp: float = 0.0) -> tuple[list[float], int]:
    """悬停 → (可选的快速微抖) → 10 次敲击。返回 (深度序列, 第一拍帧号)。"""
    depths = [hover] * lead
    if twitch_amp > 0.0:
        # 3 帧推上去、3 帧退回来：约 6mm/0.1s = 180mm/s，是真人手上很常见的“抖一下”。
        depths += _ramp(hover, hover + twitch_amp, 3)
        depths += _ramp(hover + twitch_amp, hover, 3)
        depths += [hover] * 12
    start = len(depths)
    for _ in range(count):
        depths += _ramp(hover, hover + amp, 4)
        depths += [hover + amp] * 3
        depths += _ramp(hover + amp, hover, 4)
        depths += [hover] * 14
    depths += [hover] * 20
    return depths, start


def build_scenes() -> list[Scene]:
    scenes = []

    # S1：静态蜷曲。悬停深度常驻 7mm（手指一直弯着），叠 10 次 +12mm 敲击。
    depths, start = _taps_at(7.0, lead=30)
    scenes.append(Scene(
        id="S1", name="静态蜷曲 + 敲击",
        profile="悬停深度恒 +7mm，叠 10 次 +12mm 脉冲（峰值 19mm）",
        expect="关：只出 1 次甚至 0 次（卡在 PRESSING）；开：接近 10 次",
        taps=TAPS, depths=tuple(depths), tap_start=start))

    # S1b：慢速蜷曲。0 → 7mm 用 45 帧（4.7mm/s），穿过检测器 rest_y 的跟随死区；
    # 漂完之后抖一下（看会不会空响），再敲 10 次（看真按会不会被否掉）。
    drift = _ramp(0.0, 7.0, 45)
    tail, start = _taps_at(7.0, lead=90, twitch_amp=6.0)
    depths = [0.0] * 6 + drift + tail
    scenes.append(Scene(
        id="S1b", name="渐变蜷曲 + 抖一下 + 敲击",
        profile="悬停 0→+7mm（45 帧，4.7mm/s）漂完，静置 90 帧，抖一下（+6mm/0.1s），"
                "再叠 10 次 +12mm 脉冲",
        expect="关：抖动空响 1 次、10 拍全哑；开：空响 0、接近 10 拍",
        taps=TAPS, depths=tuple(depths), tap_start=len([0.0] * 6 + drift) + start))

    # S2：整手下沉。深度恒定 3mm，低于入阈 6mm。
    scenes.append(Scene(
        id="S2", name="整手下沉（3mm 恒定）",
        profile="深度恒 3mm（低于入阈 6mm），120 帧",
        expect="两边都 0 次（不应引入新误触）",
        taps=0, depths=tuple([3.0] * 120)))

    # S3：正常敲击。0 ↔ +12mm。
    depths, start = _taps_at(0.0, lead=30)
    scenes.append(Scene(
        id="S3", name="正常敲击",
        profile="悬停 0mm，10 次 0↔+12mm 方波",
        expect="两边都是 10 次（不应损伤正常手感）",
        taps=TAPS, depths=tuple(depths), tap_start=start))

    # S4：长按不动。一次压到 12mm 并保持 2 秒（60 帧）。
    long_press = ([0.0] * 20 + _ramp(0.0, 12.0, 4) + [12.0] * 60
                  + _ramp(12.0, 0.0, 4) + [0.0] * 30)
    scenes.append(Scene(
        id="S4", name="长按不动（2 秒）",
        profile="20 帧悬停 → 压到 +12mm 保持 60 帧（2.0s）→ 回弹 → 悬停 30 帧",
        expect="两边都只有 1 次",
        taps=1, depths=tuple(long_press), tap_start=20))

    # S5：悬停抖动。5.5±0.8mm 骑在入阈下沿（噪声用固定种子，可复现）。
    rng = np.random.default_rng(20261208)
    jitter = tuple(5.5 + v for v in rng.uniform(-0.8, 0.8, size=150))
    scenes.append(Scene(
        id="S5", name="悬停抖动（骑在入阈下沿）",
        profile="深度恒在 5.5±0.8mm 抖 150 帧，没有任何真实敲击",
        expect="关：可能被抖动顶过 6mm 空响；开：0 次（零点把它压回去）",
        taps=0, depths=tuple(jitter)))

    # S6：快速换姿态。0 → +7mm 只用 3 帧（70mm/s，真人“把手指蜷起来”的常见速度）。
    # 这一组是**零点层的边界**：快换姿态与敲击在深度上长得一模一样，零点会把它当长按
    # 冻住；靠 `max_hold_s=3s` 的超时重建，静置 4 秒后恢复。
    fast = _ramp(0.0, 7.0, 3)
    tail, start = _taps_at(7.0, lead=120)
    depths = [0.0] * 20 + fast + tail
    scenes.append(Scene(
        id="S6", name="快速换姿态 + 敲击",
        profile="20 帧悬停 → +7mm/3 帧（70mm/s）→ 静置 120 帧（4s）→ 10 次敲击",
        expect="关：10 拍全哑（残余 7mm 卡死）；开：靠 3s 超时重建零点后恢复",
        taps=TAPS, depths=tuple(depths), tap_start=23 + start))

    return scenes


# ---------------------------------------------------------------------------
# 跑一条场景
# ---------------------------------------------------------------------------


def _paper_and_camera() -> tuple[dict, Camera]:
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    paper = config["keyboard_paper"]
    camera = Camera.from_pitch(35.0, target=(float(paper["page_mm"][0]) / 2.0,
                                             float(paper["page_mm"][1]) / 2.0, 0.0))
    return config, camera


def run_scene(scene: Scene, config: dict, camera: Camera, calibration, *,
              baseline: bool) -> dict:
    """跑一条场景，返回 `_output/baseline_study.json` 里的一组数字。"""
    cfg = json.loads(json.dumps(config))
    cfg["debug_taps"] = False          # 逐帧日志会盖住表格
    cfg["vision"] = dict(cfg.get("vision") or {},
                         world_depth_baseline=bool(baseline))
    synth = _Synth()
    session = PianoSession(cfg, synth, NoteTrack(), calibration)
    key = ("h0", "index")
    event_frames: list[int] = []
    corrected: list[float] = []
    zeros: list[float] = []
    pressing_frames = 0
    for index, depth in enumerate(scene.depths):
        before = len(synth.played)
        session.process(frame_at(depth, 0.05 + index * DT, camera), WIDTH, HEIGHT)
        if len(synth.played) > before:
            event_frames.append(index)
        value = session.last_depths.get(key)
        corrected.append(float(value) if value is not None else float("nan"))
        tracker = session.detector._trackers.get(key)
        if tracker is not None and getattr(tracker.state, "value", "") == "pressing":
            pressing_frames += 1
        zero = (session.depth_baseline.zero(key, "index")
                if session.depth_baseline is not None else None)
        zeros.append(float("nan") if zero is None else float(zero))
    tracker = session.detector._trackers.get(key)
    state = "" if tracker is None else str(getattr(tracker.state, "value", tracker.state))
    values = [v for v in corrected if not np.isnan(v)]
    zero_values = [v for v in zeros if not np.isnan(v)]
    # 前 1/3 帧都还没开始敲，拿这一段当“悬停期”看校正深度。
    hover_slice = values[:max(1, len(values) // 3)]
    spurious = [f for f in event_frames if f < scene.tap_start]
    taps_hit = [f for f in event_frames if f >= scene.tap_start]
    return {
        "events": len(synth.played),
        "spurious_events": len(spurious),
        "tap_events": len(taps_hit),
        "event_frames": event_frames,
        "keys": sorted({int(k) for k, _ in synth.played}),
        "pressing_frames": int(pressing_frames),
        "final_state": state,
        "zero_at_end_mm": (round(zero_values[-1], 3) if zero_values else None),
        # `tap_start=0` 的场景（S2/S5）没有敲击，这个字段没有意义，写 None。
        "zero_at_first_tap_mm": (
            round(float(zeros[min(scene.tap_start, len(zeros) - 1)]), 3)
            if zero_values and 0 < scene.tap_start < len(zeros) else None),
        "hover_corrected_mm": round(float(np.median(hover_slice)), 3) if hover_slice else None,
        "corrected_p95_mm": round(float(np.percentile(values, 95)), 3) if values else None,
    }


def main() -> int:
    config, camera = _paper_and_camera()
    calibration = paper_calibration(camera, config["keyboard_paper"])
    detector_cfg = config.get("detector") or {}
    rows = []
    print(f"合成手 → PianoSession 全链路（{FPS:.0f}fps，键 {KEY_ID}，无噪声，"
          f"入阈 {detector_cfg.get('press_depth_enter')}mm / "
          f"出阈 {detector_cfg.get('press_depth_exit')}mm / "
          f"最慢 {detector_cfg.get('min_down_velocity')}mm/s）")
    print(f"{'场景':<24}{'空响 关/开':>11}{'真拍 关/开':>11}{'合计 关/开':>11}"
          f"{'卡按帧 关/开':>14}{'零点 关→开':>18}")
    print("-" * 100)
    for scene in build_scenes():
        off = run_scene(scene, config, camera, calibration, baseline=False)
        on = run_scene(scene, config, camera, calibration, baseline=True)
        row = {
            "id": scene.id, "name": scene.name, "profile": scene.profile,
            "expect": scene.expect, "taps": scene.taps,
            "frames": len(scene.depths), "tap_start_frame": scene.tap_start,
            "no_baseline": off, "with_baseline": on,
            "same_events": off["events"] == on["events"],
        }
        rows.append(row)
        print(f"{scene.id + ' ' + scene.name[:18]:<24}"
              f"{str(off['spurious_events']) + '/' + str(on['spurious_events']):>11}"
              f"{str(off['tap_events']) + '/' + str(on['tap_events']):>11}"
              f"{str(off['events']) + '/' + str(on['events']):>11}"
              f"{str(off['pressing_frames']) + '/' + str(on['pressing_frames']):>14}"
              f"{str(off['zero_at_first_tap_mm']) + '→' + str(on['zero_at_first_tap_mm']):>18}")
    OUT.mkdir(exist_ok=True)
    report = {
        "round": 23,
        "topic": "深度自适应零点（vision.world_depth_baseline）",
        "pipeline": "合成手 world → PalmDepthEstimator → PianoSession → TapDetector",
        "fps": FPS, "key_id": KEY_ID, "tap_amp_mm": TAP_AMP_MM,
        "detector": {
            "press_depth_enter": detector_cfg.get("press_depth_enter"),
            "press_depth_exit": detector_cfg.get("press_depth_exit"),
            "min_down_velocity": detector_cfg.get("min_down_velocity"),
            "hold_commit_seconds": detector_cfg.get("hold_commit_seconds"),
            "max_press_duration": detector_cfg.get("max_press_duration"),
            "baseline_alpha": detector_cfg.get("baseline_alpha"),
        },
        "baseline_layer": {
            "window_s": 2.5, "quantile": 0.20,
            "hold_enter_mm": 4.0, "hold_exit_mm": 2.0,
            "deadband_mm": 0.6, "max_step_mm": 0.5, "alpha": 0.10, "min_samples": 8,
        },
        "scenes": rows,
    }
    path = OUT / "baseline_study.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("-" * 104)
    print(f"已写入 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
