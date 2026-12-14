"""Connect A's calibrated frames, B's detector and C's clock, synth and judge."""
import math
from dataclasses import fields, replace

import numpy as np

from src.app.keyboard import MAX_KEY_EDGE_MM, KeyboardLayout
from src.core.config import DETECTOR_CONFIG, DetectorConfig
from src.core.detector_types import FINGERS, TIP_INDEX, Hand, HandFrame, Landmark
from src.core.judge.rules import Judge
from src.core.tap_detector import TapDetector
from src.core.types import TapEvent
from src.core.vision.depth import MAX_PALM_JUMP, STALE_AFTER_S, PalmDepthEstimator
from src.core.vision.depth_baseline import from_config as baseline_from_config
from src.core.vision.half_keyboard import band_from_meta

# 指尖下标 → 手指名，用于给每个指尖单独维护“上一次命中的键”
_TIP_NAMES = {index: finger for finger, index in TIP_INDEX.items()}


def _clamp_edge(value) -> float:
    """`vision.key_edge_mm` 是手改的：坏值退回 0（=改动前的行为），上限 `MAX_KEY_EDGE_MM`。

    配置是系统边界，写错（字符串、null、负数、nan）不该让启动失败；但也不能照单全收——
    容忍开得太大等于“手在键盘前面也响”，所以上界在这里硬夹一次。
    """
    try:
        edge = float(value if value is not None else 0.0)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(edge) or edge <= 0.0:
        return 0.0
    return min(edge, MAX_KEY_EDGE_MM)


class PianoSession:
    def __init__(self, config, synth, track, calibration):
        self.synth = synth
        self.calibration = calibration
        self.layout = KeyboardLayout(config["keyboard_paper"])
        self.hysteresis_mm = float(config.get("vision", {}).get("key_hysteresis_mm", 3.0))
        # 键床边缘容忍（`vision.key_edge_mm`）：指尖差一点点出界时夹回最近的键。
        # 默认 0 = 完全等价于改动前（`key_at_stable` 的边界行为逐位不变）。
        # 上界 `MAX_KEY_EDGE_MM` 见 `src/app/keyboard.py`：3mm 是“1/8 键宽、
        # 有实测支撑、不会把手在键盘前的晃动画成敲键”的那条线。
        self.key_edge_mm = _clamp_edge(config.get("vision", {}).get("key_edge_mm", 0.0))
        # 配置里可以覆盖敲击检测参数，方便现场调阈值而不用改代码。
        # 只接受 DetectorConfig 真正有的字段，防止 config 里多余的键导致崩溃。
        valid_fields = {item.name for item in fields(DetectorConfig)}
        overrides = {
            key: value
            for key, value in (config.get("detector") or {}).items()
            if key in valid_fields
        }
        # 打开 debug_taps 后，检测器与合成器调用都会在控制台打印可读日志，
        # 方便按“帧 → 手指 → 深度越阈 → 事件 → 发声调用”逐环定位断点。
        self.verbose = bool(config.get("debug_taps", False))
        self.detector = TapDetector(replace(DETECTOR_CONFIG, **overrides), calibrated=True,
                                    verbose=self.verbose)
        # 每个 (手, 手指) 记住上一帧命中的键，供键位滞回使用。
        self._last_tip_key: dict[tuple[str, str], int] = {}
        # 手部 3D 世界坐标 → 下压深度。拿不到世界坐标时它会返回空，
        # 检测器随即退回原来的“图像纵坐标 × 毫米缩放”口径。
        vision_cfg = config.get("vision") or {}
        self._depth = PalmDepthEstimator(
            smoothing=float(vision_cfg.get("world_depth_smoothing", 0.55)),
            gap_reset_s=float(vision_cfg.get("world_depth_gap_s", 0.35)),
            stats_window=int(vision_cfg.get("world_depth_stats_window", 240)),
            max_palm_jump=float(vision_cfg.get("world_depth_max_jump", MAX_PALM_JUMP)),
            stale_after_s=float(vision_cfg.get("world_depth_stale_s", STALE_AFTER_S)),
            # 逐指自适应零点：默认关闭（`vision.world_depth_baseline = false`）时这里是
            # None，`PalmDepthEstimator` 走原来的分支、输出逐位不变。
            baseline=baseline_from_config(vision_cfg),
        )
        self.depth_source = str((config.get("detector") or {}).get("depth_source", "auto"))
        # 没有 3D 世界坐标时的替代口径：把“纸面投影位移”按 tan(仰角) 换算回垂直下落。
        # 仰角由标定单应性估计（正俯视 90°、与纸面平行 0°），误差实测 <1°。
        # 增益钳到 [1, 4]：正俯视时 tan 发散，而那种机位下像素位移本身趋近 0。
        try:
            self.elevation_deg = float(calibration.plane_elevation_deg())
        except Exception:  # noqa: BLE001 - 老标定对象没有这个方法时退回不校正
            self.elevation_deg = 60.0
        gain = max(1.0, min(4.0, math.tan(math.radians(self.elevation_deg))))
        # 默认**不做**这项校正：实测（tools/night/measure_session.py）它在俯视机位会把
        # 抖动一起放大（90° 悬停 2 秒从 0 次误触发涨到 6 次），得不偿失。
        # 想复现这个实验时把 detector.image_depth_correction 打开即可。
        correct = bool((config.get("detector") or {}).get("image_depth_correction", False))
        # depth_source="image" 是“回到改动前”的开关，必须用未校正的原始口径。
        self.image_depth_gain = gain if (correct and self.depth_source != "image") else 1.0
        # 最近一帧五指的下压深度（毫米）与所用口径，供界面状态条显示。
        self.last_depths: dict[tuple[str, str], float] = {}
        self.last_depth_channel = "image"
        self.detector.image_depth_gain = self.image_depth_gain
        # 同侧两角标（risky）时只信任靠近角标的那一半键床；正常标定这里是 None，不限制。
        self.trusted_band = band_from_meta(getattr(calibration, "meta", None))
        self.judge = Judge(track, offset_ms=config.get("offset_ms", 0))
        if not synth.clock.started:
            raise RuntimeError("Start the audio clock before opening a session")
        self.epoch = synth.clock.now()
        # 会话自己的时间基（`frame.ts`）下的两个时刻，界面靠它们回答
        # “多久没看到手了 / 多久没敲了”。`process()` 每帧都会被调用（包括无手帧），
        # 所以手离开画面后 `last_hand_ts` 会停在原处，差值自然长起来。
        self.last_hand_ts: float | None = None
        self.last_tap_ts: float | None = None

    def hand_age_s(self, now: float) -> float | None:
        """距最近一次“真的有手”过了多少秒；从未见过手返回 None。

        `now` 必须与会话同一时间基（相机线程用当帧的 `frame.ts`）。从未见过手
        和“刚有手”是两件事，界面要分开提示（前者是“把手抬进来”，后者什么都不说）。
        """
        if self.last_hand_ts is None:
            return None
        return max(0.0, float(now) - self.last_hand_ts)

    def since_last_tap_s(self, now: float) -> float | None:
        """距最近一次敲击事件过了多少秒；还没敲过返回 None。"""
        if self.last_tap_ts is None:
            return None
        return max(0.0, float(now) - self.last_tap_ts)

    def capture_timestamp(self):
        """Read at frame capture, before hand inference."""
        return self.synth.clock.now()

    def set_offset_ms(self, offset_ms: float) -> None:
        """改判定用的系统偏移（"对齐节拍"估出来的值只对本次运行生效）。

        直接改 ``judge.offset_ms`` 而不重建判定器：重建会把这一局已经判过的
        音符全部忘掉（``Judge._judged`` 在其中），用户敲到一半对齐一下不该清空成绩。
        """
        self.judge.offset_ms = float(offset_ms)

    def inject_tap(self, key_id: int | None, velocity: float = .85, finger: int = 1,
                   at: float | None = None):
        """麦克风辅助敲击：不走视觉阈值，直接发声并计入判定。

        ``at`` 是麦克风起音的时刻（与本会话同一个时间基，即 ``frame.ts`` / 墙钟）；
        不传就用"现在"。返回 ``(TapEvent, Judgement)``，与 ``process`` 的输出格式一致，
        这样高亮、谱面判定、成绩统计都走同一条下游链路——麦克风只是**声音的另一个来源**，
        不是另一条判定路径。

        同时调 ``detector.mark_key_tapped``：把这一击记进同键冷却表，视觉稍后结算到
        同一个键时会被去抖挡掉，不会两个来源各响一次。
        """
        if key_id is None:
            return None
        ts = (float(self.synth.clock.now()) - self.epoch) if at is None else (
            float(at) - self.epoch)
        event = TapEvent(ts, int(finger), int(key_id), float(velocity), .9)
        self.synth.play(event.key_id, event.velocity)
        self.detector.mark_key_tapped(event.key_id, ts)
        self.last_tap_ts = self.epoch + ts
        if self.verbose:
            print(f"[session] 麦克风辅助 -> synth.play key={event.key_id} "
                  f"vel={event.velocity:.2f}", flush=True)
        return event, self.judge.submit(event)

    @property
    def depth_stats(self) -> dict[str, int]:
        """3D 深度门控的**滑窗**计数（`calls/used/world_present/window/各拒绝原因`）。

        3D 口径被门控拒掉时检测器会**静默**退回图像口径，现场只看 `last_depth_channel`
        分不出“本来就没世界坐标”和“有世界坐标但被门控拒了”，这里直接把原因摆出来。
        只统计最近 `window` 次调用：整局累计会把开局几帧的误判一直挂在状态带上。
        """
        return self._depth.stats

    @property
    def world_use_rate(self) -> float | None:
        """`used / world_present`：有世界坐标时用上了多少。

        没有世界坐标、或读数已过期（手离开画面超过 `stale_after_s`）时返回 None，
        界面据此显示“—”而不是旧百分比。
        """
        return self._depth.world_use_rate

    @property
    def depth_baseline(self):
        """逐指自适应零点层（`vision.world_depth_baseline` 关着时是 None）。

        只读用途：诊断页/离线评测要读“现在每根手指的零点是多少毫米”，据此判断
        零点有没有在正常工作，而不是再去反推深度。写入口在 `DepthBaseline` 自己身上。
        """
        return self._depth.baseline

    def process(self, frame, width, height, *, mirrored=False):
        """Consume A's frame stamped with capture_timestamp()."""
        if frame.ts < self.epoch:
            return []
        # 每帧推进一次“现在”（哪怕这一帧没有手）：手离开画面时 `depths()` 不会被调用，
        # 不推进的话状态带上的 3D 使用率会一直显示几秒前的读数。
        self._depth.advance(frame.ts)
        # 只有“真的有手”才刷新：无手帧不更新它，界面才能算出“多久没看到手”。
        if frame.hands:
            self.last_hand_ts = frame.ts
        hands = []
        self.last_depths = {}
        for hand in frame.hands:
            # 一次性把 21 个点做单应性，比逐点调用快得多。
            xs = (1.0 - hand.landmarks[:, 0]) if mirrored else hand.landmarks[:, 0]
            pixels = np.column_stack([xs * width, hand.landmarks[:, 1] * height])
            desk = self.calibration.to_desk(pixels)
            side = str(hand.handedness)
            # 槽位（本帧第几只，h0/h1…）：双手被标成同一侧时，它是把两只手的
            # “按手记忆”分开的唯一依据。没有槽位（老调用方构造的 Hand）时退回手别，
            # 键与改动前完全一致。
            slot = getattr(hand, "slot", None)
            state_key = str(slot) if slot else side.lower()
            score = float(getattr(hand, "score", 1.0) or 1.0)
            # 3D 世界坐标 → 五指下压深度（毫米）。与机位角度无关，是主口径；
            # 拿不到（老模型/异常帧/手别置信度过低）时给出空字典，逐点退回图像口径。
            depths = {}
            if self.depth_source != "image" and score >= 0.35:
                depths = self._depth.depths(getattr(hand, "world", None), side, frame.ts,
                                            slot=slot)
            self.last_depths.update({(state_key, finger): value
                                     for finger, value in depths.items()})
            self.last_depth_channel = "world" if depths else "image"
            points = []
            for idx, ((x, y, z), confidence, desk_pt) in enumerate(
                zip(hand.landmarks, hand.visibility, desk)
            ):
                finger = _TIP_NAMES.get(idx)
                key_id = None
                depth_scale = 1.0
                press_mm = None
                if finger is not None:
                    tracker_key = (state_key, finger)
                    last_key = self._last_tip_key.get(tracker_key)
                    # 键位滞回：指尖压在两键交界处时，只要还没离开上一个键
                    # 外扩 hysteresis_mm 的范围，就继续算上一个键，避免左右乱跳。
                    key_id = self._map_key(desk_pt, last_key)
                    if key_id is not None:
                        self._last_tip_key[tracker_key] = key_id
                    # 该指尖处的“归一化 y → 毫米”比例，用于把下压深度换算成毫米。
                    depth_scale = self.calibration.depth_scale_mm(pixels[idx], height)
                    press_mm = depths.get(finger)
                points.append(
                    Landmark(
                        float(x),
                        float(y),
                        float(z),
                        float(confidence),
                        1.0,
                        False,
                        key_id,
                        depth_scale,
                        press_mm,
                    )
                )
            hands.append(Hand(points, side, score=score, slot=slot))
        motion = HandFrame(frame.ts - self.epoch, hands, frame.interpolated)
        results = []
        for tap in self.detector.process(motion):
            # peak_velocity 现在是毫米/秒（旧版是归一化/秒）。合成器要 0~1 的力度，
            # 这里按 600mm/s 视为满力度；不改会把所有音都钉在最大音量。
            velocity = min(1.0, max(0.0, tap.peak_velocity / 600.0))
            event = TapEvent(tap.t_down, FINGERS.index(tap.finger), tap.key,
                             velocity, tap.confidence)
            # 记“最近一次敲击”的时刻：`tap.t_down` 是相对会话起点的秒数，
            # 加上 epoch 就回到 `frame.ts` 那条时间基上。
            self.last_tap_ts = self.epoch + float(tap.t_down)
            self.synth.play(event.key_id, event.velocity)
            if self.verbose:
                print(f"[session] -> synth.play key={event.key_id} "
                      f"vel={event.velocity:.2f} depth={tap.peak_depth:.1f}mm "
                      f"channel={self.last_depth_channel}", flush=True)
            results.append((event, self.judge.submit(event)))
        return results

    def _map_key(self, desk_pt, last_key):
        """桌面毫米坐标 → 键号（带滞回，黑键优先；受限模式下带外返回 None）。"""
        point = (float(desk_pt[0]), float(desk_pt[1]))
        if self.trusted_band is not None:
            y0, y1 = self.trusted_band
            if not (y0 <= point[1] <= y1):
                return None
        return self.layout.key_at_stable(
            point, last_key_id=last_key, hysteresis_mm=self.hysteresis_mm,
            edge_mm=self.key_edge_mm,
        )
