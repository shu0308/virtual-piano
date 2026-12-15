"""Camera input and timed song play for the desktop app."""
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np

from scripts.vision_demo import (
    FingertipFocus, calibrate_paper_samples, draw_overlay, load_layout,
)
from src.app.keyboard import KeyboardLayout
from src.app.render import put_text as draw_text
from src.core.audio.mic import MicAssist
from src.core.audio.midi import NoteTrack
from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import FINGERS
from src.core.session import PianoSession
from src.core.vision.paper_contact import ContactAssist
from src.core.types import Note, TapEvent
from src.core.vision import CameraCapture, HandTracker, VisionSmoother, detect_markers

BPM = 72
LEAD_IN = 3.0
# Allow late release-only events to be graded by the original downstroke.
RELEASE_GRACE = DETECTOR_CONFIG.max_press_duration + .1

# 游戏界面里摄像头画面的目标尺寸：宽度刚好等于上方键盘的绘制宽度。
# 高度 405 是“各页面都能完整放下”的上限：练习页的成绩条把键盘整体下移
# SCORE_HEIGHT=156px，再高就会把预览挤出舞台。
# CameraPlay 直接输出这个尺寸的俯视预览，GameView 再按同一宽度贴到键盘
# 正下方，左右边框、同列琴键的横向位置都能严格重合。
# 键床在预览里仍占 684px，与 PianoRenderer 的主键盘键床宽度一致。
# 两侧额外各留 32px（当前纸制约 16.5mm、略大于一个白键宽），让 C4 左侧的
# 拇指和最右侧的小指不会因指尖出画面而丢关键点；预览整体贴图时同步向两侧
# 扩展，因此多出来的边距不会改变键床与主键盘的对齐位置。
PREVIEW_KEYBED_WIDTH_PX = 684
PREVIEW_SIDE_PX = 32
CAMERA_PREVIEW_SIZE = (PREVIEW_KEYBED_WIDTH_PX + 2 * PREVIEW_SIDE_PX, 405)
# 标定后预览在键床上/下各保留的纸面与手部区域（毫米）。
# 用户实际是坐在纸的近侧弹奏，手掌、手腕都落在键床下方，所以取景重心整体下移：
# 上方只留 12mm（够看到键床上沿），下方留 118mm（能看到手掌、手腕根部）。
PREVIEW_TOP_MM = 12.0
PREVIEW_BOTTOM_MM = 118.0


def preview_homography(calibration, paper: dict, size=CAMERA_PREVIEW_SIZE,
                       top_mm: float = PREVIEW_TOP_MM,
                       bottom_mm: float = PREVIEW_BOTTOM_MM,
                       side_px: int = PREVIEW_SIDE_PX) -> np.ndarray:
    """相机像素 → 预览画布的单应性。

    横向：键床左右边映射到 ``side_px`` 与 ``画布宽-side_px``，而不是画布边缘。
    贴图时预览框比主键盘向两侧各多 ``side_px``，所以键床左右边和每一列琴键
    仍与主键盘逐像素对齐；两侧新增区域只负责保住拇指/小指的活动空间。
    纵向：取景范围 = 键床 + 上方 ``top_mm`` + 下方 ``bottom_mm``。
    画布高度受界面排版限制（405px），因此纵向 px/mm 会比横向小
    （约 0.745 倍）：琴键矩形稍微扁一点，但横向位置不受影响。
    """
    left, top, right, bottom = (float(v) for v in paper["keybed_mm"])
    width, height = size
    keybed_width_px = width - 2 * side_px
    if keybed_width_px <= 0:
        raise ValueError("预览宽度必须大于左右边距之和")
    scale_x = keybed_width_px / max(1e-6, right - left)  # 毫米 → 预览像素（横向，保证对齐）
    span = (bottom - top) + max(0.0, top_mm) + max(0.0, bottom_mm)  # 纵向要覆盖的总毫米数
    scale_y = height / max(1e-6, span)  # 毫米 → 预览像素（纵向，装下手腕）
    # A：桌面毫米 → 预览画布像素；calibration.homography：相机像素 → 桌面毫米
    a = np.array([[scale_x, 0.0, side_px - scale_x * left],
                  [0.0, scale_y, -scale_y * (top - top_mm)],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    return a @ np.asarray(calibration.homography, dtype=np.float64)


def rectify_preview(cv2_module, frame, calibration, paper: dict,
                    size=CAMERA_PREVIEW_SIZE):
    """把带键位叠加的相机画面重投影成“键盘纸俯视图”。"""
    matrix = preview_homography(calibration, paper, size)
    return cv2_module.warpPerspective(
        frame, matrix, size, flags=cv2_module.INTER_LINEAR,
        borderMode=cv2_module.BORDER_CONSTANT, borderValue=(24, 24, 25),
    )


def fit_preview(cv2_module, frame, size=CAMERA_PREVIEW_SIZE):
    """未标定时把相机画面“铺满”预览框，而不是等比缩放后留黑边。

    旧版用 contain（min 缩放 + 居中黑边），画面比预览框窄很多，看起来是
    一张悬在中间的小图。这里改成 cover（max 缩放 + 居中裁剪）：预览框的
    左右边界始终等于键盘左右边界，视觉上和上方键盘同宽同列。
    裁剪时优先保留画面上方，避免把“未标定”提示条裁掉。
    """
    target_w, target_h = size
    frame_h, frame_w = frame.shape[:2]
    scale = max(target_w / frame_w, target_h / frame_h)
    width = max(target_w, round(frame_w * scale))
    height = max(target_h, round(frame_h * scale))
    resized = cv2_module.resize(frame, (width, height), interpolation=cv2_module.INTER_AREA)
    x = (width - target_w) // 2  # 水平居中裁剪
    y = 0 if height - target_h <= 24 else (height - target_h) // 2  # 优先保留顶部提示条
    return resized[y:y + target_h, x:x + target_w]


def _preview_notice(cv2_module, preview, message: str):
    """在未标定的预览顶部画一条醒目的中文提示。

    画面被 cover 裁剪后，原相机帧里的小字提示会被裁掉/缩得很小，
    所以铺满之后重新按预览画布尺寸画一遍，保证“未标定”始终看得清。
    """
    label = (message or "未标定：请点击「标定琴键」").split("；")[0][:28]
    cv2_module.rectangle(preview, (0, 0), (preview.shape[1], 30), (0, 0, 150),
                         cv2_module.FILLED)
    draw_text(preview, label, 10, 22, .58, (255, 255, 255))
    return preview


class _VisionClock:
    """摄像头模式的时钟：用单调墙钟，不再依赖音频回调。

    旧实现把 ``Synth`` 的音频时钟当作视觉/判定的唯一时间源。一旦声卡打不开
    或音频流异常，整个摄像头线程会连带失败：预览消失、敲击全部没有事件，
    表现就是“完全不发声”。改用墙钟后，视觉链路和音频输出彻底解耦：
    音频只负责“把音符发出去”，即使声音设备异常也不影响识别与预览。
    """

    started = True  # PianoSession 需要这个属性；墙钟永远可用

    def __init__(self) -> None:
        self._t0 = monotonic()

    def now(self) -> float:
        return monotonic() - self._t0


class _NoteSink:
    """PianoSession 需要的“合成器”最小接口：只转发音符，不自己开声卡。

    ``PianoSession`` 只用到 ``clock`` 和 ``play``（以及少量 stop_all）。
    这里把 ``play`` 直接转给界面线程持有的 ``PianoSound``，既沿用已经启动好的
    音频输出，又避免在摄像头线程里再开一条 ``sounddevice`` 流（两条流抢设备
    正是“偶尔有声、经常无声”的常见原因）。
    """

    def __init__(self, clock: _VisionClock, on_note=None, verbose: bool = False) -> None:
        self.clock = clock
        self._on_note = on_note
        self.verbose = verbose
        self.sent = 0  # 已转发的音符数，供诊断日志使用

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.sent += 1
        if self._on_note is None:
            if self.verbose:
                print(f"[audio] note key={key_id} 无输出回调（声音未启动）", flush=True)
            return
        try:
            self._on_note(int(key_id), float(velocity))
        except Exception as exc:  # noqa: BLE001 - 声音异常不能杀死摄像头线程
            print(f"[audio] note key={key_id} 转发失败：{exc}", flush=True)
        if self.verbose:
            print(f"[audio] note key={key_id} vel={velocity:.2f} total={self.sent}",
                  flush=True)

    def stop_all(self) -> None:
        """摄像头模式没有长音，保持接口兼容即可。"""


def song_track(song) -> NoteTrack:
    position = LEAD_IN
    notes = []
    for key, beats in zip(song.pitches, song.beats, strict=True):
        length = beats * 60 / BPM
        notes.append(Note(position, key, length))
        position += length
    return NoteTrack(notes=notes, bpm=BPM, duration=position)


@dataclass(frozen=True)
class CameraSnapshot:
    message: str
    preview: object = None
    calibrated: bool = False
    tap: tuple[int, float] | None = None
    chart: NoteTrack | None = None
    elapsed: float = 0.0
    stats: dict | None = None
    result: str = ""
    finished: bool = False
    fps: float = 0.0
    failed: bool = False
    unmatched: int = 0
    # 悬停只作诊断/麦克风候选，不能当成实际敲击。
    hover: int | None = None
    frame_age_ms: float | None = None
    inference_ms: float | None = None
    decision_ms: float | None = None
    contact_status: str = "待加载"
    contact_ms: float | None = None
    contact_count: int = 0
    confirmation: str = ""


class ExposureGuard:
    """Ignore an abrupt global brightness step, not a moving finger or shadow."""
    def __init__(self):
        self.previous = None

    def changed(self, frame):
        sample = frame[::max(1, frame.shape[0] // 18), ::max(1, frame.shape[1] // 24), 1].astype(np.int16)
        previous, self.previous = self.previous, sample
        if previous is None or previous.shape != sample.shape:
            return False
        delta = sample - previous
        return max(np.mean(delta > 32), np.mean(delta < -32)) >= .65


class CameraPlay:
    def __init__(self, config, model: Path, on_note=None):
        self.config = config
        self.model = model
        # 音符统一交给界面线程已有的 PianoSound 播放，不在摄像头线程里另开声卡。
        self.on_note = on_note
        self.debug = bool(config.get("debug_taps", False))
        self.commands = SimpleQueue()
        self.single_note = False
        self.taps = SimpleQueue()
        self._frame_taps = self.taps
        self.stop_event = Event()
        self.snapshot = CameraSnapshot("正在打开摄像头…")
        self.thread = Thread(target=self._run, daemon=True)

    def set_playing(self, active, *, single_note=None):
        if single_note is not None:
            self.single_note = single_note
        # 每轮独立队列。旧帧即使在切页后才完成，也不能推进新曲目。
        self.taps = SimpleQueue() if active else None

    def _play_current(self, key, velocity):
        if (self.on_note is not None and not self.stop_event.is_set()
                and self._frame_taps is not None and self._frame_taps is self.taps):
            self.on_note(key, velocity)

    @staticmethod
    def _tip_depth_mm(depth_px, pixel, calibration, height: int) -> float:
        """把“指尖相对自身悬停基线的下沉像素”换算成毫米。

        麦克风辅助用它判断“手指确实在往下敲”。换算沿用检测器同一套
        ``depth_scale_mm``，保证两条通道的毫米口径一致。
        """
        try:
            scale = float(calibration.depth_scale_mm(
                np.asarray(pixel, dtype=np.float64), height))
        except Exception:  # noqa: BLE001 - 标定信息不全时用经验值兜底
            scale = 400.0
        return max(0.0, float(depth_px)) * scale / max(1.0, float(height))

    def _run(self):
        try:
            clock = _VisionClock()
            sink = _NoteSink(clock, self._play_current, verbose=self.debug)
            if self.debug:
                print(f"[camera] 视觉时钟=墙钟（不依赖声卡）；音符输出="
                      f"{'已连接' if self.on_note else '未连接'}", flush=True)
            with ExitStack() as resources:
                camera = self.config["camera"]
                source = resources.enter_context(CameraCapture(
                    index=camera["index"], width=camera["width"], height=camera["height"],
                    fps=camera["target_fps"], mirror=False, now=clock.now,
                ))
                # 双人/双手演奏必须让 MediaPipe 同时输出两只手（旧代码固定 1 只，
                # 第二只手会被直接忽略）。阈值也从配置读，方便现场调。
                tracker = resources.enter_context(HandTracker(
                    model_path=self.model,
                    mirror=False,
                    # 手别标签是否交换只由配置决定；图像与关键点坐标保持不镜像
                    swap_handedness=bool(camera.get("swap_handedness", False)),
                    num_hands=int(camera.get("num_hands", 2)),
                    min_hand_detection_confidence=float(
                        camera.get("min_hand_detection_confidence", 0.4)),
                    min_hand_presence_confidence=float(
                        camera.get("min_hand_presence_confidence", 0.4)),
                    min_tracking_confidence=float(
                        camera.get("min_tracking_confidence", 0.55)),
                ))
                # 麦克风辅助敲击：只开输入流，绝不碰界面的输出流。
                # 打开失败也只是降级（没有麦克风照样能用视觉弹），不会影响发声。
                mic = MicAssist(self.config.get("mic") or {}, now=clock.now)
                mic.start()
                if self.debug:
                    print(f"[mic] {mic.status}", flush=True)
                resources.callback(mic.close)
                self._frames(source, tracker, clock, sink, mic)
        except Exception as exc:
            print(f"[camera] 线程退出：{exc}", flush=True)
            self.snapshot = CameraSnapshot(f"无法启动或继续演奏：{exc}", failed=True)

    def _mic_taps(self, mic, session, hand_frame, picked, calibration, height, *, vision_hit):
        if mic is None or not mic.active:
            return []
        # The highlight can follow resting fingers. It is not a strike decision.
        if vision_hit or picked is None or hand_frame.interpolated or not picked[5]:
            mic.poll(None)
            return []
        hand_index, finger, key, pixel, depth_px, _ = picked
        side = str(hand_frame.hands[hand_index].handedness).lower()
        detector = session.detector
        if detector.is_landing(side) or not detector.can_assist(side, finger, key):
            mic.poll(None)
            return []
        depth = self._tip_depth_mm(depth_px, pixel, calibration, height)
        hits = []
        for confirmed_key, onset in mic.poll((key, depth)):
            if confirmed_key != key:
                continue
            hit = session.inject_tap(key, .85, FINGERS.index(finger), captured_at=onset)
            if hit is not None:
                hits.append(hit)
        return hits

    def _frames(self, source, tracker, clock, sink, mic=None):
        paper = self.config["keyboard_paper"]
        layout = load_layout(paper)
        vision_cfg = self.config.get("vision", {})
        smoother = VisionSmoother.from_config(vision_cfg)
        exposure = ExposureGuard() if self.config.get("precision_mode", True) else None
        contact = ContactAssist(self.config.get("paper_contact_ai", True))
        calibration = session = chart = tap = None
        # 高亮跟随当前“实际在敲 / 压得最深”的指尖，而不是固定画在食指上。
        # 传入纸面键位布局：黑键优先用 key_at_stable 判定，避免高亮卡在白键。
        focus = FingertipFocus(self.config.get("detector", {}).get("active_fingers"),
                               layout=KeyboardLayout(paper))
        # 多帧标定：点“标定琴键”后连续采集若干帧再取中值，
        # 单帧标定只要角点抖 1~2px，整张纸的键位映射就会偏。
        calib_samples = None
        marker_error = None  # 最近一次角标检测失败的可读原因
        calib_started = 0.0
        last_frame = monotonic()
        last_log = last_frame
        interval_start, frame_count, fps = last_frame, 0, 0.0
        decision_ms = None
        message = "让纸上四个角标全部入镜，再点击「标定琴键」"
        feedback = ""
        finished = False
        unmatched = 0
        while not self.stop_event.is_set():
            item = source.read(timeout=.05)
            if item is None:
                if monotonic() - last_frame > 3:
                    raise RuntimeError("未收到摄像头画面，请检查连接后重新打开")
                continue
            frame, ts = item
            target = self.taps
            if target is not self._frame_taps:
                was_paused = self._frame_taps is None
                self._frame_taps = target
                # 只保留几何标定，清除手指基线、按键和上一轮计分。
                session = chart = tap = decision_ms = None
                finished, feedback, unmatched = False, "", 0
                smoother.reset()
                focus.reset()
                if mic is not None:
                    if target is None:
                        mic.close()
                    elif was_paused:
                        mic.start()
                        mic.poll(None)
            frame_age_ms = max(0.0, clock.now() - ts) * 1000
            inference_ms = None
            last_frame = monotonic()
            frame_count += 1
            if last_frame - interval_start >= .5:
                fps = frame_count / (last_frame - interval_start)
                frame_count, interval_start = 0, last_frame
            height, width = frame.shape[:2]
            if calibration is not None and calibration.meta["image_size"] != [width, height]:
                calibration = session = chart = tap = None
                focus.reset()
                finished = False
                feedback = ""
                message = "画面尺寸变化，请重新标定"

            while True:
                try:
                    command, song = self.commands.get_nowait()
                except Empty:
                    break
                if command == "note_played":
                    # 键鼠已直接发声，麦克风不应把回放当成新的纸键输入。
                    if mic is not None:
                        mic.note_played(clock.now())
                elif command == "calibrate":
                    calibration = session = chart = tap = None
                    focus.reset()
                    finished = False
                    feedback = ""
                    smoother.reset()
                    sink.stop_all()
                    calib_samples = []
                    marker_error = None
                    calib_started = monotonic()
                    message = "正在多帧采集角标，请保持纸和手不动…"
                elif command == "round" and (calibration is not None or calib_samples is not None):
                    chart = song_track(song) if song is not None else None
                    sink.stop_all()
                    # 标定过程中收到的曲目保留到标定成功，倒计时从首个可用帧算起。
                    session = None
                    tap = None
                    finished, feedback, unmatched = False, "", 0

            # 多帧标定采集：只在点过“标定琴键”后进入这个分支。
            if calib_samples is not None:
                try:
                    found = detect_markers(frame, dictionary=paper["marker_dictionary"])
                except Exception as exc:  # noqa: BLE001 - 保留可读原因，最终回显给用户
                    found = {}
                    marker_error = str(exc)
                needed = tuple(int(k) for k in paper["marker_centers_mm"])
                if all(k in found for k in needed):
                    calib_samples.append(found)
                frames_needed = int(vision_cfg.get("calibrate_frames", 10))
                timeout_s = float(vision_cfg.get("calibrate_timeout_s", 2.0))
                if len(calib_samples) >= frames_needed or monotonic() - calib_started >= timeout_s:
                    samples = calib_samples
                    calib_samples = None
                    if len(samples) < 3:
                        reason = marker_error or "角标没看清"
                        message = f"标定失败：{reason}；请让四个角标全部入镜、压平纸后重试"
                        print(f"[标定] {message}", flush=True)
                    else:
                        try:
                            candidate = calibrate_paper_samples(
                                samples, paper, layout, (width, height))
                            if not isfinite(candidate.reproj_err_px) or not candidate.is_healthy:
                                raise ValueError(
                                    f"角标定位误差过大（重投影 {candidate.reproj_err_px:.2f}px，需 <3px）"
                                )
                            calibration = candidate
                            focus.reset()
                            message = (
                                f"已标定（{len(samples)} 帧平均，重投影 "
                                f"{candidate.reproj_err_px:.2f}px），可以敲击琴键纸；"
                                "移动纸或相机后请重标"
                            )
                            print(f"[标定] {message}", flush=True)
                        except Exception as exc:  # noqa: BLE001 - 失败原因要可读地回显
                            message = f"标定失败：{exc}；请压平纸、避免反光后重试"
                            print(f"[标定] {message}", flush=True)

            # 菜单不推理、不预览、不发声，已开始的多帧标定仍可完成。
            if target is None:
                self.snapshot = CameraSnapshot(message, calibrated=calibration is not None)
                continue
            elapsed, stats = 0.0, None
            hand_frame = None
            hover = None
            focus_tip = None
            triggered_finger = None
            # 本帧要处理的敲击：视觉判定的 + 麦克风补出来的，统一走下游
            # （界面高亮、谱面判定、发声）——两条通道只是来源不同，语义相同。
            tap_results = []
            if calibration is not None:
                if session is None:
                    session = PianoSession(self.config, sink, chart or NoteTrack(), calibration, start_ts=ts,
                                           contact_model=contact, precision=self.config.get("precision_mode", True),
                                           single_note=self.single_note)
                    decision_ms = None
                inference_start = monotonic()
                if exposure is not None and exposure.changed(frame):
                    # Break the motion history without changing the paper homography.
                    smoother.reset()
                    focus.reset()
                    raw_hands = []
                else:
                    raw_hands = tracker.detect(frame, ts)
                inference_ms = (monotonic() - inference_start) * 1000
                if target is not self.taps:
                    continue
                hand_frame = smoother.process(raw_hands, ts)
                # 检测也改用平滑后的点：旧代码把原始抖动用去判定、平滑点只用于预览，
                # 等于"心里想稳、手上却按抖动的键"。新版平滑器对 y 几乎不拖尾，
                # 不会削掉敲击速度，因此可以放心把平滑结果同时用于显示和判定。
                # 先收集声音的时刻。多帧模式只允许一次最终发声，麦克风不单独选键。
                onsets = (mic.supporting_onsets() if session.multi_frame and mic is not None
                          and mic.active else ())
                for event, judgement in session.process(hand_frame, width, height, image=frame, onsets=onsets):
                    # 采集时钟内的越阈→确认等待，不包含模型计算或声卡缓冲。
                    decision_ms = max(0.0, ts - session.epoch - event.ts) * 1000
                    tap_results.append((event, judgement))
                    triggered_finger = FINGERS[event.finger]  # 本帧实际触发的手指
                    if mic is not None:
                        # 视觉已经为这一击发声，麦克风通道在短窗口内不再补第二声
                        mic.vision_tap(clock.now())
                # 高亮：本帧触发者优先，否则跟随相对基线压得最深的指尖
                picked = focus.pick(hand_frame, calibration, width, height, triggered_finger)
                if picked is not None:
                    hover = picked[2]
                    focus_tip = picked[3]
                # 麦克风辅助：只有“视觉上确实有手指压向某个键”时才允许补音。
                # 这样环境噪声、说话声不会被当成敲击；补出的音与视觉音走同一条下游。
                if not session.multi_frame:
                    tap_results.extend(self._mic_taps(
                        mic, session, hand_frame, picked, calibration, height,
                        vision_hit=bool(tap_results),
                    ))
                for event, judgement in tap_results:
                    shown_at = monotonic()
                    tap = (event.key_id, shown_at)
                    if self.debug:
                        print(f"[tap] 事件 key={event.key_id} "
                              f"finger={FINGERS[event.finger]} "
                              f"vel={event.velocity:.2f} conf={event.confidence:.2f}",
                              flush=True)
                    target.put(TapEvent(
                        # 用采集时钟还原落键时刻，避免把本帧推理耗时计入节拍。
                        shown_at - max(0.0, clock.now() - session.epoch - event.ts),
                        event.finger, event.key_id, event.velocity, event.confidence,
                    ))
                    if chart is not None and not finished and event.ts >= LEAD_IN - .2:
                        unmatched += judgement is None
                        feedback = {
                            "PERFECT": "准时", "GREAT": "接近拍点", "GOOD": "已命中",
                        }[judgement.grade] if judgement else "错键或超出时窗"
                    if mic is not None:
                        mic.note_played(clock.now())
                elapsed = max(0.0, ts - session.epoch)
                if chart is not None:
                    if not finished:
                        if session.judge.expire(elapsed - RELEASE_GRACE):
                            feedback = "漏弹"
                        stats = session.judge.stats()
                        finished = stats["judged"] == stats["total"] and elapsed >= chart.duration
                    else:
                        stats = session.judge.stats()
            overlay = draw_overlay(
                cv2, frame.copy(), hand_frame, calibration, layout, hover if self.debug else None, fps,
                source.stats(), hud=False, focus_tip=focus_tip if self.debug else None,
                # 未标定提示改在铺满预览后按画布尺寸重画，这里不再画小横幅。
                banner="" if calibration is None else None, fingertip_rings=True,
            )
            # 已标定：俯视重投影，让键床左右边框落在预览画布左右边缘；
            # 未标定：等比缩放并保留顶部“按 C 标定”的醒目提示条。
            if calibration is not None:
                preview = rectify_preview(cv2, overlay, calibration, paper)
                # 诊断回显：把 A→B 链路的关键状态直接写在放大后的预览左下角，
                # 用户不用猜“到底有没有识别到手指/键位”。
                state = "HOLD" if hand_frame is not None and hand_frame.interpolated else "live"
                label = (f"key {hover if hover is not None else '-'} · "
                         f"hand {len(hand_frame.hands) if hand_frame else 0} · {state}"
                         f" · notes {sink.sent}")
                # 第二行单独给麦克风辅助：环境太吵被自动关闭时用户能立刻看到原因。
                mic_label = mic.status if mic is not None else ""
                # 半透明底条：取景下方现在是手掌/手腕区，不能用不透明色块盖住，
                # 否则看不清手到底按在哪。
                strip = preview[-42:, :420]
                strip[:] = (strip * .38 + np.array([24, 24, 25], dtype=np.float32) * .62
                            ).astype(np.uint8)
                cv2.putText(preview, label, (8, preview.shape[0] - 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
                if mic_label:
                    cv2.putText(preview, mic_label, (8, preview.shape[0] - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 210, 175),
                                1, cv2.LINE_AA)
            else:
                preview = fit_preview(cv2, overlay)
                preview = _preview_notice(cv2, preview, message)
            confirmation = ""
            if session is not None and session.multi_frame:
                confirmation = "多帧确认 · 单音" if self.single_note else "多帧确认 · 和弦"
            self.snapshot = CameraSnapshot(message, preview, calibration is not None,
                                           tap, chart, elapsed, stats, feedback, finished, fps,
                                           unmatched=unmatched, hover=hover,
                                           frame_age_ms=frame_age_ms, inference_ms=inference_ms,
                                           decision_ms=decision_ms if session else None,
                                           contact_status=contact.status, contact_ms=contact.last_ms,
                                           contact_count=contact.count, confirmation=confirmation)
            # 每秒一条链路健康日志：帧率、识别到的手/悬停键、时钟、已发声数。
            if self.debug and last_frame - last_log >= 1.0:
                last_log = last_frame
                print(f"[camera] fps={fps:.1f} hands="
                      f"{len(hand_frame.hands) if hand_frame else 0} "
                      f"hover={hover if hover is not None else '-'} "
                      f"clock={clock.now():.1f}s notes={sink.sent}", flush=True)
