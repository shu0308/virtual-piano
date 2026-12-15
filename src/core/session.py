"""Connect A's calibrated frames, B's detector and C's clock, synth and judge."""
from dataclasses import fields, replace
from math import isfinite

import numpy as np

from src.app.keyboard import KeyboardLayout
from src.core.config import DETECTOR_CONFIG, DetectorConfig
from src.core.detector_types import FINGERS, TIP_INDEX, Hand, HandFrame, Landmark
from src.core.judge.rules import Judge
from src.core.tap_detector import TapDetector
from src.core.stroke_window import StrokeWindow
from src.core.types import TapEvent

# 指尖下标 → 手指名，用于给每个指尖单独维护“上一次命中的键”
_TIP_NAMES = {index: finger for finger, index in TIP_INDEX.items()}


class PianoSession:
    def __init__(self, config, synth, track, calibration, *, start_ts=None, contact_model=None,
                 precision=False, single_note=False):
        self.precision = precision
        self.contact_model = contact_model
        self.synth = synth
        self.calibration = calibration
        self.layout = KeyboardLayout(config["keyboard_paper"])
        self.hysteresis_mm = float(config.get("vision", {}).get("key_hysteresis_mm", 3.0))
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
        detector_cfg = replace(DETECTOR_CONFIG, **overrides)
        self.multi_frame = precision and config.get("multi_frame_confirmation", True)
        if self.multi_frame:
            self.detector = StrokeWindow(detector_cfg, single_note=single_note)
        else:
            self.detector = TapDetector(detector_cfg, calibrated=True, verbose=self.verbose,
                                        precision=precision)
        # 每个 (手, 手指) 记住上一帧命中的键，供键位滞回使用。
        self._last_x = {}
        self._last_tip_key: dict[tuple[str, str], int] = {}
        self.judge = Judge(track, offset_ms=config.get("offset_ms", 0))
        if not synth.clock.started:
            raise RuntimeError("Start the audio clock before opening a session")
        # 标定和切歌在读帧之后执行，当前帧仍是有效的第一帧悬停样本。
        self.epoch = synth.clock.now() if start_ts is None else float(start_ts)

    def capture_timestamp(self):
        """Read at frame capture, before hand inference."""
        return self.synth.clock.now()

    def process(self, frame, width, height, *, mirrored=False, image=None, onsets=()):
        """Consume A's frame stamped with capture_timestamp()."""
        if frame.ts < self.epoch:
            return []
        hands = []
        # 掌心参考点（腕点 + 四个掌指关节）。取中值而不是均值：多指/和弦时
        # 个别关键点会被遮挡或跳动，中值更稳。检测器用它算“相对掌心”的下压量，
        # 这样整只手一起落下时也不会把和弦的行程算少。
        palm_indices = [0, 5, 9, 13, 17]
        for hand in frame.hands:
            # 一次性把 21 个点做单应性，比逐点调用快得多。
            xs = (1.0 - hand.landmarks[:, 0]) if mirrored else hand.landmarks[:, 0]
            pixels = np.column_stack([xs * width, hand.landmarks[:, 1] * height])
            desk = self.calibration.to_desk(pixels)
            palm_y = float(np.median(hand.landmarks[palm_indices, 1]))
            side = str(hand.handedness)
            score = float(getattr(hand, "score", 1.0) or 1.0)
            points = []
            for idx, ((x, y, z), confidence, desk_pt) in enumerate(
                zip(hand.landmarks, hand.visibility, desk)
            ):
                finger = _TIP_NAMES.get(idx)
                key_id = None
                depth_scale = 1.0
                if finger is not None:
                    tracker_key = (side.lower(), finger)
                    last_key = self._last_tip_key.get(tracker_key)
                    # 键位滞回：指尖压在两键交界处时，只要还没离开上一个键
                    # 外扩 hysteresis_mm 的范围，就继续算上一个键，避免左右乱跳。
                    if self.multi_frame:
                        # Keep the key boundary hysteresis only for short same-finger motion.
                        if abs(float(desk_pt[0]) - self._last_x.get(tracker_key, float(desk_pt[0]))) > 10.:
                            last_key = None
                        self._last_x[tracker_key] = float(desk_pt[0])
                    key_id = self._map_key(desk_pt, last_key)
                    if self.precision and self.layout.key_at(tuple(desk_pt[:2])) is None:
                        # 键缝保留滞回，但纸键外沿不吸附手指。
                        key_id = None
                        self._last_tip_key.pop(tracker_key, None)
                    if key_id is not None:
                        self._last_tip_key[tracker_key] = key_id
                    # 该指尖处的“归一化 y → 毫米”比例，用于把下压深度换算成毫米。
                    depth_scale = self.calibration.depth_scale_mm(pixels[idx], height)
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
                        float(y) - palm_y,  # 相对掌心的纵向坐标，供多指/和弦判定
                        desk_x=float(desk_pt[0]),
                    )
                )
            hands.append(Hand(points, side, score=score))
        motion = HandFrame(frame.ts - self.epoch, hands, frame.interpolated)
        results = []
        contact = None
        if image is not None and self.contact_model is not None and not frame.interpolated:
            def contact(finger, tip):
                return self.contact_model.confirms(image, finger, tip, mirrored)
        if self.multi_frame:
            times = [at - self.epoch for at in onsets if at >= self.epoch]
            taps = self.detector.process(motion, contact=contact, onsets=times)
        else:
            taps = self.detector.process(motion, contact=contact)
        for tap in taps:
            # peak_velocity 现在是毫米/秒（旧版是归一化/秒）。合成器要 0~1 的力度，
            # 这里按 600mm/s 视为满力度；不改会把所有音都钉在最大音量。
            velocity = min(1.0, max(0.0, tap.peak_velocity / 600.0))
            event = TapEvent(tap.t_down, FINGERS.index(tap.finger), tap.key,
                             velocity, tap.confidence)
            self.synth.play(event.key_id, event.velocity)
            if self.verbose:
                print(f"[session] -> synth.play key={event.key_id} "
                      f"vel={event.velocity:.2f}", flush=True)
            results.append((event, self.judge.submit(event)))
        return results

    def _map_key(self, desk_pt, last_key):
        """桌面毫米坐标 → 键号（带滞回，黑键优先）。"""
        point = (float(desk_pt[0]), float(desk_pt[1]))
        return self.layout.key_at_stable(
            point, last_key_id=last_key, hysteresis_mm=self.hysteresis_mm
        )

    def mark_tapped(self, key_id: int | None, timestamp: float) -> None:
        """登记“这个键刚刚已经响过”（麦克风辅助通道用）。

        复用检测器的同键冷却表：同一击里视觉链路稍后结算到同一个键时会被去抖掉，
        不会出现“视觉 + 麦克风各响一次”的双击。
        """
        self.detector.mark_key_tapped(key_id, timestamp)

    def inject_tap(self, key_id: int | None, velocity: float = .85,
                   finger: int = 1, *, captured_at: float | None = None):
        """麦克风辅助敲击：不经过视觉阈值，直接发声并计入判定。

        返回 ``(TapEvent, Judgement)``，与 ``process`` 的输出格式一致，
        这样高亮、谱面判定、成绩统计都走同一条下游链路。
        """
        if key_id is None:
            return None
        # 麦克风回调与取帧共用时钟。按采集时刻计分和去重，排除标定或重开前的旧声响。
        now = self.synth.clock.now()
        onset = now if captured_at is None else float(captured_at)
        if not isfinite(onset) or onset < self.epoch or onset > now:
            return None
        ts = onset - self.epoch
        event = TapEvent(ts, int(finger), int(key_id), float(velocity), .9)
        self.synth.play(event.key_id, event.velocity)
        self.detector.mark_key_tapped(event.key_id, ts)
        if self.verbose:
            print(f"[session] 麦克风辅助 -> synth.play key={event.key_id} "
                  f"vel={event.velocity:.2f}", flush=True)
        return event, self.judge.submit(event)
