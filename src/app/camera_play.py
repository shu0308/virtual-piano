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
from src.core.vision.half_keyboard import band_from_meta
from src.app.render import put_text as draw_text
from src.core.audio.mic import from_config as mic_from_config
from src.core.audio.midi import NoteTrack
from src.core.config import DETECTOR_CONFIG
from src.core.detector_types import FINGERS
from src.core.session import PianoSession
from src.core.types import Note, TapEvent
from src.core.vision import (
    CameraCapture, CameraOpenError, HandTracker, VisionSmoother, detect_markers,
)
from src.core.vision.contact_model import PaperContactGate
from src.core.vision.quality_grade import grade_from_calibration
from src.core.vision.shadow_veto import ShadowVetoGate

BPM = 72
LEAD_IN = 3.0
# B confirms a press on release, but grades the original downstroke.
RELEASE_GRACE = DETECTOR_CONFIG.max_press_duration + .1

# 游戏界面里摄像头画面的目标尺寸：宽度刚好等于上方键盘的绘制宽度；
# 高度 380px ≈ 684/1.8，接近摄像头 16:9 的实际画面比例，比键床自然高度
# （291px）更“宽松”，上下能多看到一圈纸面/手部，又不会明显裁剪未标定画面。
# CameraPlay 直接输出这个尺寸的俯视预览，GameView 再按同一宽度贴到键盘
# 正下方，左右边框、同列琴键的横向位置都能严格重合。
CAMERA_PREVIEW_SIZE = (684, 380)


def preview_homography(calibration, paper: dict, size=CAMERA_PREVIEW_SIZE) -> np.ndarray:
    """相机像素 → 预览画布的单应性。

    横向仍然把键床左右边映射到画布左右边，保证和上方键盘同宽同列。
    纵向不再拉伸键床，而是**保持同一像素/毫米比例**，把键床垂直居中，
    多出来的高度显示键床上下的纸面。这样预览加高到 380px 后：
    - 键床仍是完整的 684×291，不会变高/变胖；
    - 画布上下各多出约 44px 的纸面，手部活动更宽松；
    - 同列琴键的横向坐标与主键盘完全一致。
    """
    left, top, right, bottom = (float(v) for v in paper["keybed_mm"])
    width, height = size
    scale = width / max(1e-6, right - left)  # 毫米 → 预览像素（横纵同一比例）
    keybed_height = scale * (bottom - top)
    offset_y = (height - keybed_height) / 2.0  # 键床在画布中垂直居中
    # A：桌面毫米 → 预览画布像素；calibration.homography：相机像素 → 桌面毫米
    a = np.array([[scale, 0.0, -scale * left],
                  [0.0, scale, -scale * top + offset_y],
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


def keybed_crop(cv2_module, preview, paper: dict, size=None):
    """从俯视预览里裁出“键床”那一条，供合并视图直接当主键盘用。

    `rectify_preview` 把键床左右铺满画布、上下各留一圈纸面（垂直居中）。这里按
    同一套几何把中间那一条裁出来，再缩放到目标尺寸——缩放后每个琴键的横坐标与
    上方矢量键盘逐列重合，所以合并视图里可以直接把高亮画在拍照画面上。
    """
    left, top, right, bottom = (float(v) for v in paper["keybed_mm"])
    height, width = preview.shape[:2]
    scale = width / max(1e-6, right - left)
    keybed_h = scale * (bottom - top)
    y0 = int(round((height - keybed_h) / 2.0))
    y1 = int(round(y0 + keybed_h))
    y0 = max(0, min(height - 1, y0))
    y1 = max(y0 + 1, min(height, y1))
    crop = preview[y0:y1, 0:width]
    if size is not None and (crop.shape[1], crop.shape[0]) != tuple(size):
        crop = cv2_module.resize(crop, (int(size[0]), int(size[1])),
                                 interpolation=cv2_module.INTER_AREA)
    return crop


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

    为什么要“暂存/放行”（`hold` / `release` / `emit`）：
    `PianoSession.process()` 内部就会调 `synth.play()`，等它把事件返回给我们时
    声音已经出去了。阴影否决层偏偏只能**事后**判断（要拿到这一帧的事件与键号才能
    问“这根手指当时是不是悬空”）。所以进门之前把 sink 切到暂存模式，判决出来之后
    再逐条放行——被否决的那一条永远到不了声卡，而不必去改 `session.py` 的判定链路。
    """

    def __init__(self, clock: _VisionClock, on_note=None, verbose: bool = False) -> None:
        self.clock = clock
        self._on_note = on_note
        self.verbose = verbose
        self.sent = 0  # 已转发的音符数，供诊断日志使用
        self._holding = False
        self._pending: list[tuple[int, float]] = []

    def hold(self) -> None:
        """开始暂存：从现在到 `release()` 之间 `play()` 只入队，不出声。"""
        self._holding = True
        self._pending.clear()

    def release(self) -> list[tuple[int, float]]:
        """结束暂存并取走这一批待放行的音符（按 `play()` 的调用顺序）。"""
        self._holding = False
        pending = self._pending
        self._pending = []
        return pending

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        if self._holding:
            self._pending.append((int(key_id), float(velocity)))
            return
        self.emit(key_id, velocity)

    def emit(self, key_id: int, velocity: float = 1.0) -> None:
        """真正把音符转给声音输出（原 `play` 的逻辑，暂存放行时也走这里）。"""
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


def mic_pending(picked, calibration, height: int):
    """把“当前最像在敲的那根指尖”变成麦克风补音的候选 ``(key_id, depth_mm)``。

    没有候选、或指尖只是悬在键上没沉下去，返回 ``None`` —— 宁可漏，不乱响。
    ``picked`` 是 ``FingertipFocus.pick`` 的五元组，第 5 项是**相对该指尖自身悬停基线**
    往下沉了多少像素；这里用与检测器 image 口径同一把尺子（``Calibration.depth_scale_mm``，
    毫米/单位归一化 y）换算成毫米，所以 ``mic.min_depth_mm`` 和 ``press_depth_enter``
    是同一个量纲，现场看着两个数字就能互相解释。
    """
    if picked is None or picked[2] is None:
        return None
    x, y = picked[3]
    scale = float(calibration.depth_scale_mm(
        np.asarray([[float(x), float(y)]], dtype=np.float64), height))
    depth_mm = float(picked[4]) / max(1.0, float(height)) * scale
    return int(picked[2]), depth_mm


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
    # 当前指尖悬停命中的键号；主界面键盘用它做高亮（旧版只有鼠标悬停，相机链路
    # 算出来的键根本没有传给主键盘，表现就是“标定成功了但键盘不亮”）。
    hover: int | None = None
    # 当前高亮指尖的下压深度（毫米）与所用口径（world/image），给状态条做诊断。
    depth_mm: float | None = None
    depth_channel: str = ""
    # 同侧两角标临时标定：只信任这一段键床（毫米），其余区域界面上会变暗。
    restricted_band: tuple[float, float] | None = None
    # 标定质量读数：残差（毫米）与相机仰角（度），给状态带做诊断。
    reproj_mm: float | None = None
    elevation_deg: float | None = None
    # 标定质量分级（第 15 轮）：`good`/`usable`/`risky`/`poor`，空串表示这一份快照
    # 没有分级（未标定、或老调用点）。状态带据此把"已标定"换成一句可操作的话，
    # 诊断页用它拼"标定质量：xxx（p95 Ymm，N 个角标）"。**只提示、不阻塞**：
    # 能不能弹仍然只看 `calibrated`，分级不改任何判定（见 vision/quality_grade.py）。
    calib_grade: str = ""
    calib_p95_mm: float | None = None
    calib_markers: int = 0
    # 3D 深度口径的实际使用率（used/world_present）。None 表示“没有可显示的读数”：
    # 还没有手进入过门控、或读数已过期（手离开画面超过 stale_after_s）。界面显示“3D —”，
    # 与 0%（有数据但全被拒了）分开。
    world_use_rate: float | None = None
    # 距最近一次“真的有手”过了多少秒（会话时间基）。None = 这一局还从没见过手，
    # 界面据此把“把手抬到镜头前”和“手刚才还在、现在走了”分成两句不同的话。
    hand_age_s: float | None = None
    # 距最近一次敲击过了多少秒；还没敲过为 None（首个音之前不该提示“很久没弹”）。
    since_last_tap_s: float | None = None
    # 本局被阴影否决层丢掉的敲击条数（P2）。只统计**白键上、证据齐全**的那些：
    # 黑键、标定不可用、点越界一律不否决，也就不会进这个数。状态带据此显示“否决 n”，
    # 这是“判定器记过、但用户没听见”的唯一可见处（详见 shadow_veto 模块头）。
    vetoed: int = 0
    # 当前触键策略（P3）：“规则” / “AI” / “AI 不可用”，`contact_note` 是它的中文原因
    # （加载成功的“已加载 …”或失败的那一步缺什么）。诊断页“触键策略”那一行直接显示。
    # 空字符串表示“这一份快照还带着默认值”（老调用点 / 摄像头线程还没跑到第一帧），
    # 此时的显示口径由 `GameView.contact_text()` 按配置兜底。
    contact_source: str = ""
    contact_note: str = ""
    # 麦克风辅助敲击的一行状态（第 30 轮）：`开 · 电平…/底噪…` / `关（…）` /
    # `噪声太大已停 · 底噪…` / `无设备（…）` / `权限失败（…）`。空串 = 这一路没接
    # （配置里没有 `mic` 段或 `mic.enabled=false`），诊断页那一行也整段不画。
    mic_status: str = ""


class CameraPlay:
    def __init__(self, config, model: Path, on_note=None):
        self.config = config
        self.model = model
        # 音符统一交给界面线程已有的 PianoSound 播放，不在摄像头线程里另开声卡。
        self.on_note = on_note
        self.debug = bool(config.get("debug_taps", False))
        self.commands = SimpleQueue()
        self.taps = SimpleQueue()
        self.stop_event = Event()
        self.snapshot = CameraSnapshot("正在打开摄像头…")
        # 现场可切换的深度口径（"auto"/"world"/"image"），F2 键在 App 里切。
        self.depth_source = str((config.get("detector") or {}).get("depth_source", "auto"))
        # P2 阴影否决层：只在白键上、只在“有暗带=没接触”的证据成立时否掉一次敲击。
        # 开关在 config 的 detector.shadow_veto / shadow_veto_live_only（默认开 / 默认不限实时）。
        # 布局与判定链路同一份（KeyboardLayout），所以“白键/黑键”不会两边各算一套。
        paper = config.get("keyboard_paper")
        # 两个否决层共用同一份布局：白键/黑键的说法只能有一个来源。
        veto_layout = KeyboardLayout(paper) if paper else None
        self.veto = ShadowVetoGate.from_config(config, layout=veto_layout)
        # P3 接触 CNN 的接口层（默认关，见 contact_model 模块头）。`from_config` 在开关
        # 为真时会**当场试一次**加载、失败也只记状态不重试；开关为假时一次 I/O 都不做，
        # 所以默认路径的启动耗时与接线前一致。
        self.contact = PaperContactGate.from_config(config, layout=veto_layout)
        # “对齐节拍”估出来的系统偏移。只活在内存里：它是这台机器这一次运行的观测值，
        # 想让它永久生效得由用户自己写进 config/dev.json（界面提示里写了路径）。
        self.offset_ms = float(config.get("offset_ms", 0) or 0.0)
        # 合并视图里主键盘就是这张照片，键床外框不用画（由 GameView 设置）。
        self.show_keybed_outline = True
        self.image_gain = 1.0
        self.thread = Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            clock = _VisionClock()
            sink = _NoteSink(clock, self.on_note, verbose=self.debug)
            if self.debug:
                print(f"[camera] 视觉时钟=墙钟（不依赖声卡）；音符输出="
                      f"{'已连接' if self.on_note else '未连接'}", flush=True)
            with ExitStack() as resources:
                camera = self.config["camera"]
                source = resources.enter_context(CameraCapture(
                    index=camera["index"], width=camera["width"], height=camera["height"],
                    fps=camera["target_fps"], mirror=False, now=clock.now,
                    # 配置里早就有 fallback_width/height，但一直没接线：真机上
                    # “首选分辨率打不开”就直接报错退出。交给采集层自己降级重试。
                    fallback_width=camera.get("fallback_width"),
                    fallback_height=camera.get("fallback_height"),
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
                # 麦克风辅助敲击（第 30 轮）：只开**输入**流，绝不碰界面的输出流。
                # `mic_from_config` 在配置里没有 `mic` 段、或 `mic.enabled=false` 时返回
                # None —— 那时下面一次都不执行，整条链路与接线前逐位相同。
                mic = mic_from_config(self.config, now=clock.now)
                if mic is not None:
                    # 打不开只是降级（没有麦克风照样能用视觉弹），原因留在 `mic.status`
                    # 里给诊断页；成功打开才登记 close，避免关一个没开的东西。
                    if mic.start():
                        resources.callback(mic.close)
                    if self.debug:
                        print(f"[mic] 麦克风辅助：{mic.status}", flush=True)
                self._frames(source, tracker, clock, sink, mic)
        except CameraOpenError as exc:
            print(f"[camera] {exc}", flush=True)
            self.snapshot = CameraSnapshot(self._open_failure_message(exc), failed=True)
        except Exception as exc:
            print(f"[camera] 线程退出：{exc}", flush=True)
            self.snapshot = CameraSnapshot(f"无法启动或继续演奏：{exc}", failed=True)

    def apply_offset(self, offset_ms: float, session=None) -> float:
        """记下“对齐节拍”估出的偏移，并立刻作用到当前会话的判定器。

        单独成方法是为了能脱离摄像头线程验证：``_frames`` 的命令循环只负责
        把队列里的值转进来。新开的会话（``command == "round"``）用
        ``self.offset_ms`` 构造，所以中途切曲不会把对齐结果丢掉。
        """
        self.offset_ms = float(offset_ms)
        if session is not None:
            session.set_offset_ms(self.offset_ms)
        return self.offset_ms

    @staticmethod
    def _open_failure_message(exc: CameraOpenError) -> str:
        """打不开摄像头时给用户看的提示：先说该做什么，再附带原始错误。

        界面上的位置很窄（状态带一行、预览框下方两行各 28 字），所以这里刻意
        **不在前半段留空格**：`textwrap.wrap` 只按空格断行，“摄像头 0 打不开…”
        会平白吃掉一整行，剩下的位置就不够写 ①②③ 了。
        `split("；")[0]` 能直接截出第一句“摄像头0打不开（…原因…）”，正好一行。
        降级尝试的细节和 OpenCV 的英文原文压成第二行，留给现场排查。
        """
        index = int(exc.index)
        next_index = (index + 1) % 10
        detail = " ".join(str(exc.last_error or exc).split())
        if len(detail) > 80:
            detail = detail[:80] + "…"
        return (
            f"摄像头{index}打不开（可能被微信/腾讯会议占用，或序号不对）；"
            f"可以：①关掉占用摄像头的程序；②点「摄像头{index}」换成{next_index}试试；"
            "③检查设备管理器里有没有摄像头\n"
            f"原始错误：{detail}"
        )

    def _partial_calibration(self, samples, paper, layout, image_size, marker_error):
        """缺角标时的兜底标定：把多帧里出现过的角标合起来解一次。

        返回 (calibration | None, 可读消息)。质量判级来自 `partial.calibrate_partial`
        的外部估计（留一 + 误差传播），**不是**标定自己算的残差——两角标子集上
        自报残差恒为 0，那个数字没有意义。
        """
        from src.core.vision.aruco import merge_marker_corners
        from src.core.vision.half_keyboard import trusted_band_mm
        from src.core.vision.partial import calibrate_partial

        ids = tuple(sorted({marker_id for sample in samples for marker_id in sample}))
        merged = merge_marker_corners(samples, ids)
        try:
            result = calibrate_partial(merged, paper, layout)
        except Exception as exc:  # noqa: BLE001 - 失败原因要可读
            reason = marker_error or str(exc)
            return None, f"标定失败：{reason}；请让尽量多的角标入镜、压平纸后重试"
        if result.quality == "unusable":
            detail = getattr(result, "detail", "") or "角标太少或分布太差"
            return None, f"标定失败：{detail}；请让四个角标全部入镜后重试"
        candidate = result.calibration
        candidate.layout = layout
        candidate.meta.setdefault("image_size", [int(image_size[0]), int(image_size[1])])
        candidate.meta["paper"] = paper
        candidate.meta["mirrored"] = False
        # 同侧两角标的误差沿“离角标行”的方向放大：把不可信的那一半琴键关掉，
        # 否则用户会遇到“弹着弹着莫名错键”。四角/三角标定不受影响。
        band = trusted_band_mm(paper, result.used_ids) if result.same_side else None
        candidate.meta["partial"] = {
            "used_ids": list(result.used_ids),
            "missing_ids": list(result.missing_ids),
            "quality": result.quality,
            "trusted_band_mm": list(band) if band else None,
        }
        missing = "、".join(str(i) for i in result.missing_ids) or "无"
        hint = (f"（同侧两角：只认键床 {band[0]:.0f}~{band[1]:.0f}mm 这一段，其余位置请补第三个角标）"
                if result.quality == "risky" and band else
                "（同侧两角，误差偏大；建议再让第三个角标入镜）" if result.quality == "risky" else "")
        message = (f"已用 {len(result.used_ids)} 个角标标定（缺 {missing}；"
                   f"估计键位误差 {result.keybed_error_mm:.1f}mm）{hint}；"
                   "移动纸或相机后请重标")
        return candidate, message

    def _run_events(self, session, sink, *, frame, hand_frame, calibration,
                    width: int, height: int):
        """跑一次 `session.process`，再用两道否决层过滤它产出的事件。

        为什么不把否决写进 `session.py`：判定链路（3D 深度门、键位滞回、按压状态机）
        已经被 611 项测试钉住，否决层按设计是**外部过滤器**——它只决定“这次敲击要不要
        发出去”，不参与“这一次算不算敲击”。因此这里只做三件事：暂存发声、逐条判决、
        放行未被否决的那几条。

        两道否决层的先后（`contact_model` 模块头的叠放规则）：
        ① `self.veto`（阴影，P2，默认开）先算——它是毫米/像素口径、代价低；
        ② 它没否决时，才轮到 `self.contact`（接触 CNN，P3，默认关）作为第二票；
           开关关掉或模型不可用时它一次都不跑（连计数都不动）。
        任一票否决即丢弃，两票都不能把“没判到敲击”变成“判到敲击”。

        返回 `(kept, vetoed)`：`kept` 是继续交给界面的事件（`(event, judgement)` 原样），
        `vetoed` 是本帧被丢掉的条数（两道否决层**合计**，因为对界面来说都是“这次不算”；
        分层明细见 `self.veto.vetoed` / `self.contact.vetoed`）。被丢掉的那条**不发声**、
        **不亮键**、**不计入界面判定**。

        注意边界：`PianoSession.process()` 内部已经 `judge.submit()` 过这一笔，判定器
        自己的计数会把它算进去——不动 `session.py` 是红线，这笔账的可见处是
        `snapshot.vetoed`（状态带上的“否决 n”，仍然只统计阴影层那笔，见模块头 ⑤）。
        """
        sink.hold()
        try:
            results = session.process(hand_frame, width, height)
        finally:
            pending = sink.release()
        kept = []
        vetoed = 0
        for index, item in enumerate(results):
            event = item[0]
            if self.veto.should_veto(event, image=frame, hand_frame=hand_frame,
                                     calibration=calibration, width=width, height=height):
                vetoed += 1
                if self.debug:
                    print(f"[veto] key={event.key_id} finger={FINGERS[event.finger]} "
                          f"阴影显示未接触，丢弃本次敲击（累计 {self.veto.vetoed}）",
                          flush=True)
                continue
            if self.contact.should_veto(event, image=frame, hand_frame=hand_frame,
                                        calibration=calibration, width=width,
                                        height=height):
                vetoed += 1
                if self.debug:
                    probability = self.contact.last[1] if self.contact.last else float("nan")
                    print(f"[contact] key={event.key_id} finger={FINGERS[event.finger]} "
                          f"接触概率 {probability:.2f} < {self.contact.threshold:.2f}，"
                          f"丢弃本次敲击（累计 {self.contact.vetoed}）", flush=True)
                continue
            if index < len(pending):
                sink.emit(*pending[index])
            kept.append(item)
        return kept, vetoed

    def _mic_supplements(self, mic, session, *, picked, calibration, height: int,
                         vision_fired: bool, publish) -> None:
        """麦克风补音：视觉这一帧**没出事件**、且有可信指尖时，补一个敲击。

        三条守卫合起来才允许补音，顺序也就是判断顺序：
        ① `mic is None`（配置关闭）或没打开 → 立刻返回，**一次都不碰**，与接线前逐位相同；
        ② 视觉刚判过这一击（`vision_fired`）→ 记一笔 `vision_tap`，短窗口内不再补；
        ③ 没有落在键床上的指尖 → 不补（环境噪声、说话声不该变成音符）。
        补出来的音符交给 `session.inject_tap`，与视觉事件走同一条下游（发声 + 判定 + 高亮），
        并且会把这一击写进检测器的同键冷却表，视觉稍后结算同一个键时会被去抖挡掉。
        """
        if mic is None or not mic.active:
            return
        if vision_fired:
            mic.vision_tap()
        if picked is None or session is None:
            return
        for key_id, onset in mic.poll(mic_pending(picked, calibration, height)):
            outcome = session.inject_tap(key_id, .85, FINGERS.index(picked[1]), at=onset)
            if outcome is not None:
                publish(*outcome)
                if self.debug:
                    print(f"[mic] 补一个音 key={key_id} finger={picked[1]}"
                          f"（视觉这一帧没出事件；累计补 {mic.accepted} 个）", flush=True)

    def _frames(self, source, tracker, clock, sink, mic=None):
        """逐帧主循环。`mic` 为 None（麦克风辅助关闭）时，下面每一处守卫都不执行。"""
        paper = self.config["keyboard_paper"]
        layout = load_layout(paper)
        vision_cfg = self.config.get("vision", {})
        # 平滑参数从配置来：x 强平滑、y 弱平滑，避免把敲击速度一起抹平。
        smoother = VisionSmoother(
            min_cutoff=float(vision_cfg.get("x_min_cutoff", 2.5)),
            beta=float(vision_cfg.get("x_beta", 8.0)),
            d_cutoff=float(vision_cfg.get("d_cutoff", 1.0)),
            y_min_cutoff=float(vision_cfg.get("y_min_cutoff", 10.0)),
            y_beta=float(vision_cfg.get("y_beta", 20.0)),
            median_window=int(vision_cfg.get("median_window", 1)),
            max_step=float(vision_cfg.get("max_step", 0.18)),
            reset_after_s=float(vision_cfg.get("reset_after_s", 0.5)),
            hold_s=float(vision_cfg.get("hold_s", 0.5)),
            # 拇指（4 号点）横向摆幅大、滤波滞后明显，单独用更“跟手”的参数。
            thumb_min_cutoff=float(vision_cfg.get("thumb_x_min_cutoff", 6.0)),
            thumb_beta=float(vision_cfg.get("thumb_x_beta", 16.0)),
            thumb_y_min_cutoff=float(vision_cfg.get("thumb_y_min_cutoff", 16.0)),
            thumb_y_beta=float(vision_cfg.get("thumb_y_beta", 30.0)),
            thumb_median_window=int(vision_cfg.get("thumb_median_window", 1)),
        )
        calibration = session = chart = tap = None
        # 高亮跟随当前“实际在敲 / 压得最深”的指尖，而不是固定画在食指上。
        # 传入纸面键位布局：黑键优先用 key_at_stable 判定，避免高亮卡在白键。
        focus = FingertipFocus(self.config.get("detector", {}).get("active_fingers"),
                               layout=KeyboardLayout(paper))
        # 多帧标定：点“标定琴键”后连续采集若干帧再取中值，
        # 单帧标定只要角点抖 1~2px，整张纸的键位映射就会偏。
        calib_samples = None
        partial_samples = []  # 只有 2~3 个角标的帧，留给部分角标标定
        marker_error = None  # 最近一次角标检测失败的可读原因
        calib_started = 0.0
        last_frame = monotonic()
        last_log = last_frame
        interval_start, frame_count, fps = last_frame, 0, 0.0
        message = "让纸上四个角标全部入镜，再点击「标定琴键」"
        feedback = ""
        finished = False
        unmatched = 0

        def publish(event, judgement) -> None:
            """一笔敲击的界面侧收尾：高亮、事件队列、谱面判定回显。

            视觉与麦克风是**两个声音来源、一条下游**：两条都从这里出去，所以“麦克风补的
            那个音”和“视觉判到的那个音”在界面上表现完全一致（键亮、进判定、算成绩）。
            """
            nonlocal tap, triggered_finger, unmatched, feedback
            shown_at = monotonic()
            tap = (event.key_id, shown_at)
            triggered_finger = FINGERS[event.finger]  # 本帧实际触发的手指
            if self.debug:
                print(f"[tap] 事件 key={event.key_id} finger={triggered_finger} "
                      f"vel={event.velocity:.2f} conf={event.confidence:.2f}",
                      flush=True)
            self.taps.put(TapEvent(
                shown_at - max(0.0, ts - session.epoch - event.ts),
                event.finger, event.key_id, event.velocity, event.confidence,
            ))
            if chart is not None and not finished and event.ts >= LEAD_IN - .2:
                unmatched += judgement is None
                feedback = {
                    "PERFECT": "准时", "GREAT": "接近拍点", "GOOD": "已命中",
                }[judgement.grade] if judgement else "错键或超出时窗"

        while not self.stop_event.is_set():
            item = source.read(timeout=.05)
            if item is None:
                if monotonic() - last_frame > 3:
                    raise RuntimeError("未收到摄像头画面，请检查连接后重新打开")
                continue
            frame, ts = item
            last_frame = monotonic()
            frame_count += 1
            if last_frame - interval_start >= .5:
                fps = frame_count / (last_frame - interval_start)
                frame_count, interval_start = 0, last_frame
            height, width = frame.shape[:2]
            if (calibration is not None and "image_size" in calibration.meta
                    and calibration.meta["image_size"] != [width, height]):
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
                if command == "play":
                    sink.play(song)
                elif command == "calibrate":
                    calibration = session = chart = tap = None
                    focus.reset()
                    finished = False
                    feedback = ""
                    smoother.reset()
                    sink.stop_all()
                    # 重新标定 = 换了一张纸/一个机位：否决层的计数与旧标定绑在一起，一起清零。
                    self.veto.reset()
                    self.contact.reset()
                    calib_samples = []
                    partial_samples = []
                    marker_error = None
                    calib_started = monotonic()
                    message = "正在多帧采集角标，请保持纸和手不动…"
                elif command == "depth":
                    # 现场 A/B：在 3D 口径与旧口径之间切换，不需要重启摄像头/重新标定。
                    self.depth_source = str(song or "auto")
                    if session is not None:
                        session.depth_source = self.depth_source
                        # 真正生效的是检测器上的增益（session 只在构造时同步一次）
                        gain = 1.0 if self.depth_source == "image" else self.image_gain
                        session.image_depth_gain = gain
                        session.detector.image_depth_gain = gain
                    print(f"[depth] 切换到 {self.depth_source} 口径", flush=True)
                elif command == "offset":
                    # “对齐节拍”的结论：只对本次运行生效，不写回配置。
                    value = self.apply_offset(float(song or 0.0), session)
                    print(f"[latency] 判定偏移 → {value:+.0f}ms（仅本次运行有效）", flush=True)
                elif command == "round" and calibration is not None:
                    chart = song_track(song) if song is not None else None
                    sink.stop_all()
                    session = PianoSession(dict(self.config, offset_ms=self.offset_ms),
                                           sink, chart or NoteTrack(), calibration)
                    session.depth_source = self.depth_source
                    self.image_gain = session.image_depth_gain
                    tap = None
                    finished, feedback, unmatched = False, "", 0
                    self.veto.reset()  # 新一局从 0 开始：状态带上的“否决 n”只算这一局
                    self.contact.reset()

            # 多帧标定采集：只在点过“标定琴键”后进入这个分支。
            if calib_samples is not None:
                try:
                    found = detect_markers(frame, dictionary=paper["marker_dictionary"])
                except Exception as exc:  # noqa: BLE001 - 保留可读原因，最终回显给用户
                    found = {}
                    marker_error = str(exc)
                needed = tuple(int(k) for k in paper["marker_centers_mm"])
                known = {int(k): corners for k, corners in found.items() if int(k) in needed}
                if all(k in known for k in needed):
                    calib_samples.append(known)
                elif len(known) >= 2:
                    # 只看到 2~3 个角标：不再直接判失败，留作“部分角标标定”的样本。
                    # 实验（tools/night/partial_calib_study.py）表明缺角标的代价是
                    # 噪声放大而不是无解：三角标约 1.1mm，同侧两角约 4.8mm。
                    partial_samples.append(known)
                frames_needed = int(vision_cfg.get("calibrate_frames", 10))
                timeout_s = float(vision_cfg.get("calibrate_timeout_s", 2.0))
                if len(calib_samples) >= frames_needed or monotonic() - calib_started >= timeout_s:
                    samples = calib_samples
                    calib_samples = None
                    partial = partial_samples
                    partial_samples = []
                    candidate = None
                    if len(samples) >= 3:
                        try:
                            candidate = calibrate_paper_samples(
                                samples, paper, layout, (width, height))
                            if not isfinite(candidate.reproj_err_px) or not candidate.is_healthy:
                                raise ValueError(
                                    f"角标定位残差过大（重投影 {candidate.reproj_err_px:.2f}mm，"
                                    "需 <3mm）"
                                )
                            message = (
                                f"已标定（{len(samples)} 帧平均，重投影 "
                                f"{candidate.reproj_err_px:.2f}mm），可以敲击琴键纸；"
                                "移动纸或相机后请重标"
                            )
                        except Exception as exc:  # noqa: BLE001 - 失败原因要可读地回显
                            candidate = None
                            message = f"标定失败：{exc}；请压平纸、避免反光后重试"
                    if candidate is None and partial:
                        candidate, message = self._partial_calibration(
                            partial, paper, layout, (width, height), marker_error)
                    if candidate is not None:
                        calibration = candidate
                        focus.reset()
                    print(f"[标定] {message}", flush=True)
            elapsed, stats = 0.0, None
            hand_frame = None
            hover = None
            focus_tip = None
            triggered_finger = None
            depth_mm = None
            depth_channel = ""
            world_use_rate = None
            # “手还在不在”“多久没敲了”：状态带靠这两个数把数字翻译成一句人话。
            # 都取会话自己的时间基（当帧的 `ts`），不用墙钟——否则卡顿/丢帧时
            # 界面上的秒数会和判定用的时间对不上。
            hand_age_s = None
            since_last_tap_s = None
            if calibration is not None:
                if session is None:
                    session = PianoSession(dict(self.config, offset_ms=self.offset_ms),
                                           sink, NoteTrack(), calibration)
                raw_hands = tracker.detect(frame, ts)
                hand_frame = smoother.process(raw_hands, ts)
                # 检测也改用平滑后的点：旧代码把原始抖动用去判定、平滑点只用于预览，
                # 等于"心里想稳、手上却按抖动的键"。新版平滑器对 y 几乎不拖尾，
                # 不会削掉敲击速度，因此可以放心把平滑结果同时用于显示和判定。
                kept, _vetoed = self._run_events(
                    session, sink, frame=frame, hand_frame=hand_frame,
                    calibration=calibration, width=width, height=height)
                for event, judgement in kept:
                    publish(event, judgement)
                # 高亮：本帧触发者优先，否则跟随相对基线压得最深的指尖
                picked = focus.pick(hand_frame, calibration, width, height, triggered_finger)
                if picked is not None:
                    hover = picked[2]
                    focus_tip = picked[3]
                # —— 麦克风辅助敲击（第 30 轮）：视觉是主路，麦克风只补它的漏 ——
                # 规则全部在 `_mic_supplements` 里（关掉时它第一句就返回，零调用）。
                self._mic_supplements(
                    mic, session, picked=picked, calibration=calibration, height=height,
                    vision_fired=bool(kept), publish=publish)
                elapsed = max(0.0, ts - session.epoch)
                # 状态条用的“当前压得最深的那根指尖”的深度与口径：
                # world 表示来自手部 3D 世界坐标（与机位角度无关），image 表示退回旧口径。
                if session is not None:
                    depth_channel = session.last_depth_channel
                    # 3D 口径使用率 = 门控放行数 / **有世界坐标的**门控调用数（滑窗）。
                    # 分母不用 calls：拿不到世界坐标的帧（老模型/置信度过低）本来就用不了
                    # 3D，算进去会把使用率显得比实际乐观。没有世界坐标、或读数已过期
                    # （手离开画面超过 stale_after_s）时保持 None，界面显示“3D —”。
                    world_use_rate = session.world_use_rate
                    hand_age_s = session.hand_age_s(ts)
                    since_last_tap_s = session.since_last_tap_s(ts)
                    values = [value for value in session.last_depths.values()
                              if value is not None]
                    if values:
                        depth_mm = max(values)
                if chart is not None:
                    if not finished:
                        if session.judge.expire(elapsed - RELEASE_GRACE):
                            feedback = "漏弹"
                        stats = session.judge.stats()
                        finished = stats["judged"] == stats["total"] and elapsed >= chart.duration
                    else:
                        stats = session.judge.stats()
            overlay = draw_overlay(
                cv2, frame.copy(), hand_frame, calibration, layout, hover, fps,
                source.stats(), hud=False, focus_tip=focus_tip,
                # 未标定提示改在铺满预览后按画布尺寸重画，这里不再画小横幅。
                banner="" if calibration is None else None,
                keybed_outline=self.show_keybed_outline,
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
                cv2.rectangle(preview, (0, preview.shape[0] - 26),
                              (280, preview.shape[0]), (24, 24, 25), cv2.FILLED)
                cv2.putText(preview, label, (8, preview.shape[0] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
            else:
                preview = fit_preview(cv2, overlay)
                preview = _preview_notice(cv2, preview, message)
            # 标定质量分级（第 15 轮）：只在有标定时算一次。它**只进显示**，
            # 不参与任何判定，也不影响 `calibrated`——分级说"该做什么"，不负责拦人。
            grade = grade_from_calibration(calibration) if calibration is not None else None
            self.snapshot = CameraSnapshot(
                message, preview, calibration is not None,
                tap, chart, elapsed, stats, feedback, finished, fps,
                unmatched=unmatched, hover=hover,
                depth_mm=depth_mm, depth_channel=depth_channel,
                restricted_band=band_from_meta(calibration.meta) if calibration else None,
                reproj_mm=(float(calibration.reproj_err_mm) if calibration else None),
                elevation_deg=(float(calibration.plane_elevation_deg())
                               if calibration else None),
                calib_grade=(grade.grade if grade is not None else ""),
                calib_p95_mm=(grade.p95_mm if grade is not None else None),
                calib_markers=(grade.n_markers if grade is not None else 0),
                world_use_rate=world_use_rate,
                hand_age_s=hand_age_s, since_last_tap_s=since_last_tap_s,
                vetoed=self.veto.vetoed,
                # P3：现在到底是哪一种触键策略。`source` 会顺带把“还没试过加载”变成
                # “试过一次并记住结果”，所以这一行在第一帧之后就不会再变。
                contact_source=self.contact.source,
                contact_note=self.contact.status,
                # 麦克风辅助的一行状态；没接这一路（mic.enabled=false）时是空串，
                # 诊断页那一行也整段不画——关掉时的页面与接线前逐字一致。
                mic_status=mic.status if mic is not None else "",
            )
            # 每秒一条链路健康日志：帧率、识别到的手/悬停键、时钟、已发声数。
            if self.debug and last_frame - last_log >= 1.0:
                last_log = last_frame
                print(f"[camera] fps={fps:.1f} hands="
                      f"{len(hand_frame.hands) if hand_frame else 0} "
                      f"hover={hover if hover is not None else '-'} "
                      f"clock={clock.now():.1f}s notes={sink.sent}", flush=True)
