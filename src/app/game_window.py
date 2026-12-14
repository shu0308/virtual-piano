"""Desktop game shell with a shared aspect-preserving viewport."""

from dataclasses import dataclass
from math import cos, exp, sin, sqrt
import sys
from pathlib import Path
from queue import Empty
from textwrap import wrap
from time import perf_counter
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.app.backdrop import PianoBackdrop
from src.app.camera_play import CAMERA_PREVIEW_SIZE, CameraPlay, keybed_crop
from src.app.diagnostics_page import DiagnosticsPage, describe_file
from src.app.practice import (
    METRONOME_DEFAULT_BPM, METRONOME_STEP_BPM, RED, SCORE_HEIGHT, SCORE_TOP, SONGS, Metronome,
    PracticeRound, beats_per_bar_of, clamp_bpm, practice_frame,
)
from src.app.render import (
    APP_BACKGROUND, DIVIDER, HOVER, MUTED, SURFACE, TAP, TOP, WHITE, WIDTH, put_text,
    text_width, tint_region,
)
from src.app.sound import PianoSound
from src.app.song_library import MIDI_CHARTS, load_midi_songs
from src.app.teaching import TeachingRound, teaching_frame
from src.core import user_settings
from src.core.latency import BeatAlignment, OffsetEstimate, format_estimate
from src.core.types import TapEvent
from src.core.vision.quality_grade import (
    BAND_TEXTS, GOOD, POOR, RISKY, USABLE, CalibrationGrade,
)

# 舞台加高到 1024：摄像头预览加到 684×380 后，练习页仍能完整放下
# “成绩条 + 键盘 + 预览”，上下留白也保持对称，不溢出、不遮挡。
STAGE_WIDTH, STAGE_HEIGHT = 1120, 1024
ROOT = Path(__file__).resolve().parents[2]
PANEL_X = (STAGE_WIDTH - WIDTH) // 2
# 主页在 1024 高的舞台上重新垂直居中（原设计按 820 高排版），上下留白对称。
TEACH_BUTTON = (72, 434, 464, 516)
PLAY_BUTTON = (72, 528, 464, 610)
FREE_BUTTON = (72, 622, 464, 704)
CAMERA_BUTTON = (965, 94, 1093, 141)
CALIBRATE_BUTTON = (965, 149, 1093, 196)
DEVICE_BUTTON = (965, 204, 1093, 251)
PLAY_PAGES = ("free", "practice", "teaching")
HOME_BUTTON = (20, 35, 148, 82)
ROUND_BUTTON = (965, 35, 1093, 82)
SKIP_BUTTON = (20, 94, 148, 141)
# 主页的“诊断”入口（第 17 轮）：放在菜单面板下方的空白带（面板到 y=716 为止，
# 音频错误提示在 y=886），与三个主按钮不重叠，也不抢它们的注意力——报障时才会点。
DIAG_BUTTON = (72, 736, 264, 792)
HOME_BUTTONS = (TEACH_BUTTON, PLAY_BUTTON, FREE_BUTTON, DIAG_BUTTON)
# 诊断页右上角的“重新检查”：与其它页右上角那个动作按钮同一行（y=35~82）。
REFRESH_BUTTON = (940, 35, 1068, 82)
# 设置的两个动作：放在「返回主页」(20~148) 与「重新检查」(940~1068) 之间那条
# 一直是空的顶栏里，不占正文、不挪动任何读数。宽度按 .56 字号的中文标签算
# （96px + 14px 左内边距），留 30px 余量。
SAVE_SETTINGS_BUTTON = (160, 35, 300, 82)
RESET_SETTINGS_BUTTON = (312, 35, 452, 82)
SETTINGS_BUTTONS = (SAVE_SETTINGS_BUTTON, RESET_SETTINGS_BUTTON)
BUILTIN_SONG_BUTTONS = tuple(
    (72 + (i % 2) * 500, 350 + (i // 2) * 112,
     548 + (i % 2) * 500, 447 + (i // 2) * 112) for i in range(len(SONGS)))
# --- MIDI 曲目那一排（第 27 轮）---------------------------------------------
# 8 首内置曲占 2 列 × 4 行（y=350~783），下面是空的。4 首 MIDI 曲排成一排
# 4 个 232px 宽的按钮（y=826~920）：标题行 806 说明这一排是什么，页面最下面
# 原来那行快捷键提示从 846 挪到 966，给这一排让位。
MIDI_SONG_TOP, MIDI_SONG_HEIGHT, MIDI_SONG_WIDTH, MIDI_SONG_GAP = 826, 94, 232, 16
MIDI_SECTION_LABEL_Y = 806
LIBRARY_HINT_Y = 966
LIBRARY_HINT = "方向键选曲   回车开始   Esc 返回"
MIDI_SECTION_LABEL = "MIDI 曲目 · assets/charts（和弦按 key 升序展平）"
MIDI_SONG_BUTTONS = tuple(
    (72 + i * (MIDI_SONG_WIDTH + MIDI_SONG_GAP), MIDI_SONG_TOP,
     72 + i * (MIDI_SONG_WIDTH + MIDI_SONG_GAP) + MIDI_SONG_WIDTH,
     MIDI_SONG_TOP + MIDI_SONG_HEIGHT)
    for i in range(len(MIDI_CHARTS)))
# 曲库页所有曲目按钮（内置在前、MIDI 在后），顺序与 `GameView.songs` 一一对应。
SONG_BUTTONS = BUILTIN_SONG_BUTTONS + MIDI_SONG_BUTTONS
FLASH_SECONDS = .26
# 摄像头画面放在键盘正下方：与键盘同宽，高度取预览画布高度。
CAMERA_PREVIEW_GAP = 10
CAMERA_PREVIEW_HEIGHT = CAMERA_PREVIEW_SIZE[1]
PRESSED_SCALE = .94
SPRING_STIFFNESS = 260
SPRING_DAMPING = 12
SPRING_SETTLE_SECONDS = .80
BUTTON_ACTIVATE_MS = 210
MENU_SURFACE = (30, 30, 31)

# --- 播放页右侧常驻侧边栏 ---------------------------------------------------
# 群里提的两件事都由它解决：
# 1) 选曲/模式不再需要“返回选曲 → 重选曲目 → 又被问一次要不要开摄像头”，
#    摄像头线程常驻，切歌只是换一局；
# 2) 侧边栏在播放页里，翻页不打断识别。
SIDEBAR_LEFT, SIDEBAR_RIGHT = 956, 1104
MODE_LABELS = (("teaching", "跟灯教学"), ("practice", "看谱练习"), ("free", "自由练习"))
MODE_BUTTONS = tuple((SIDEBAR_LEFT, 300 + index * 42, SIDEBAR_RIGHT, 336 + index * 42)
                     for index in range(len(MODE_LABELS)))
# 曲目表行高：8 首内置曲时 40px/行（470~790），加上 4 首 MIDI 曲共 12 行，
# 原来的行距会顶到「视图」按钮（848）上，所以行距收到 30px/行（470~826）。
# 两档都是 12 行里最高的一行结束在 848 之前，按钮顺序与矩形不变。
SIDEBAR_SONG_TOP, SIDEBAR_SONG_STEP, SIDEBAR_SONG_HEIGHT = 470, 30, 26
VIEW_BUTTON = (SIDEBAR_LEFT, 848, SIDEBAR_RIGHT, 884)
# 合并视图下键盘下方只留一条状态带，不再重复显示一整块摄像头画面。
STATUS_STRIP = 46

# --- “系统看到的现状”翻译成一句可操作的话 -------------------------------------
# 前面几轮把诊断做成了数字（落键/下压/帧率/残差/3D 使用率），但真人卡住时看的是
# “屏幕上什么都没变”。这里给两条最常遇到的死路一句话提示。
#
# 阈值：
# - HAND_LOST_S = 2.0s：真人去拿谱子通常是几秒；2s 足够滤掉一两次漏检（30fps 下
#   约 60 帧全空才提示），又不会让人对着空画面猜太久。
# - WORLD_USE_FLOOR = 0.60：与 status_detail 里那条“3D 使用率黄灯”同一条线，
#   避免同一件事在状态带上出现两种判断。
# 级别只有 "info"/"warn"，各配一支颜色：
# - warn → TAP（暖琥珀，与主按钮标题/得分同一个强调色）：提醒“现在该动手”；
# - info → HOVER（冷青，与状态带里那条偏低就变色的“3D xx%”同一个色）：说清原因。
# 两种颜色在 46px 的状态带里一眼能分开，也都不与 MUTED 的读数混在一起。
HAND_LOST_S = 2.0
WORLD_USE_FLOOR = 0.60
HINT_COLORS = {"info": HOVER, "warn": TAP}
HINT_NO_HAND = "把手抬到镜头前，距纸面 20~40cm"
HINT_HAND_LOST = "手离开画面了，把双手放回琴键上方"
HINT_LOW_3D = "3D 跟踪不稳，把手掌摊平正对镜头"

# --- 标定质量分级（第 15 轮）--------------------------------------------------
# 状态带上把“标定残差 x.xxmm”这一个数字换成一句可操作的话（见 quality_grade.py）：
# 残差小 ≠ 不会错键，用户看着 2.4mm 无从判断该重标还是换机位。
# 颜色沿用本文件既有读法：良好=TAP（与“纸键运行中”同一个“正常”色）；
# 其余三档=HOVER（与“3D 使用率偏低”同一个黄灯色，提醒但不判失败）。
GRADE_COLORS = {GOOD: TAP, USABLE: HOVER, RISKY: HOVER, POOR: HOVER}

# --- 练习页的“对齐节拍” -----------------------------------------------------
# 判定器用的 offset_ms 原来是手工填的，而真实系统偏差（帧量化 + 平滑滞后 +
# 声卡输出缓冲）随机器变，手工填只能瞎猜。这里给一个入口：跟着 8 声嘀敲一遍，
# 直接量出这台机器该填多少。按钮放在“跳过此音”同一行（y=94~141）：那一行从
# x=160 到 x=950 都是空的（SKIP 只占 20~148，右侧 956 起是摄像头按钮与侧边栏）。
ALIGN_BUTTON = (160, 94, 300, 141)
# 嘀声用最高那个键（C6）：短促、和旋律音分得开，还能听出“这一拍是不是敲晚了”。
METRONOME_KEY_ID = 24
# 结果在成绩带右侧挂 8 秒：够看清两行字，又不会一直赖在那里挡住练习反馈。
LATENCY_NOTICE_SECONDS = 8.0
# 对齐结果的三种颜色：进行中=冷青（同 HOVER），成功=暖琥珀（同主按钮），
# 失败=红（同练习页“请重试”）。与状态带/练习页既有配色一致，不新增色号。
LATENCY_ACTIVE_COLOR = HOVER

# --- 练习页的“节拍器 / A-B 循环”（第 18 轮）-----------------------------------
# 都放在「跳过此音」「对齐节拍」同一行（y=94~141）里 x=300 往右的空白段。
# 为什么整条挤在 380~728 而不是摊到 944：
#   * 开纸键时面板整体下移（panel_y≈192），这一行在面板上方的黑底里，右边全是空的；
#   * 没开纸键时面板贴顶（panel_y≈20），这一行正好压在面板头部——而“得分”盒在
#     x=736~902、y=59~109。整条止步在 728 就与它留了 8px，两种布局都不打架。
# 按钮宽度是按 .56 字号的中文标签算的最小值（14px 左内边距 + 标签 + 余量），
# 数量多、每个都要点得中，所以不加副标题、不摆第二行。
METRONOME_BUTTON = (326, 94, 404, 141)
TEMPO_DOWN_BUTTON = (410, 94, 440, 141)
TEMPO_UP_BUTTON = (482, 94, 512, 141)
# 速度读数：数字在上、单位在下（两行都塞在按钮这一行的高度里，不占新行）。
TEMPO_VALUE = (448, 122)           # (左端 x, 基线 y)，字号 .56
TEMPO_UNIT = (448, 136)            # "BPM"，字号 .36
LOOP_A_BUTTON = (518, 94, 584, 141)
LOOP_B_BUTTON = (590, 94, 656, 141)
LOOP_TOGGLE_BUTTON = (662, 94, 730, 141)
PRACTICE_TOOL_BUTTONS = (METRONOME_BUTTON, TEMPO_DOWN_BUTTON, TEMPO_UP_BUTTON,
                         LOOP_A_BUTTON, LOOP_B_BUTTON, LOOP_TOGGLE_BUTTON)
# 拍点的“闪”不用额外的点：直接在节拍器按钮上体现（见 draw_practice_tools），
# 所以加这套按钮没有为动效预留任何像素。
BEAT_FLASH_FLOOR = .35             # 拍点亮到多少算“这一拍还在响”
# 弱拍比重音低一个八度（C5）：同一条输出流、同一个包络，只差音高，
# 一耳朵就能分出“这是小节头”。
METRONOME_BEAT_KEY_ID = 12


def sidebar_song_bounds(index):
    top = SIDEBAR_SONG_TOP + index * SIDEBAR_SONG_STEP
    return SIDEBAR_LEFT, top, SIDEBAR_RIGHT, top + SIDEBAR_SONG_HEIGHT


@dataclass
class ButtonMotion:
    bounds: tuple[int, int, int, int]
    trigger: str
    released_at: float | None = None

    def scale_at(self, now: float) -> float:
        if self.released_at is None:
            return PRESSED_SCALE
        elapsed = max(0, now - self.released_at)
        if elapsed >= SPRING_SETTLE_SECONDS:
            return 1.0
        decay = SPRING_DAMPING / 2
        frequency = sqrt(SPRING_STIFFNESS - decay * decay)
        angle = frequency * elapsed
        return 1 + (PRESSED_SCALE - 1) * exp(-decay * elapsed) * (
            cos(angle) + decay / frequency * sin(angle)
        )


@dataclass(frozen=True)
class Viewport:
    x: int
    y: int
    width: int
    height: int

    @classmethod
    def fit(cls, width: int, height: int):
        scale = min(width / STAGE_WIDTH, height / STAGE_HEIGHT)
        fitted_width = max(1, round(STAGE_WIDTH * scale))
        fitted_height = max(1, round(STAGE_HEIGHT * scale))
        return cls((width - fitted_width) // 2, (height - fitted_height) // 2,
                   fitted_width, fitted_height)

    def point(self, x: int, y: int) -> tuple[int, int] | None:
        if not (self.x <= x < self.x + self.width and self.y <= y < self.y + self.height):
            return None
        return ((x - self.x) * STAGE_WIDTH // self.width,
                (y - self.y) * STAGE_HEIGHT // self.height)


# --- 窗口尺寸下限（第 32 轮）--------------------------------------------------
# 舞台固定 1120×1024，`Viewport.fit` 只会等比缩小；窗口小到一定程度，最小的
# .36 档字（练习页的 BPM 单位）在屏幕上只剩三四个像素，整页看过去就是一堆碎片。
# 所以给一个明确下限：低于它就不画整页，只画一句“窗口太小，请放大或全屏”。
#
# 为什么是 900×600 而不是 1000×700：1280×720 的笔记本扣掉标题栏（本机实测
# 31px）后客户区只有 1280×689，定 700 会让这一类机器一开窗就被提示“窗口太小”
# ——而它其实还能画出 0.673 的缩放（最小的字 6.73px）。900×600 把真的没法看的
# 那一档（默认 `minsize` 560×410 → 0.40 → 最小的字 4px）挡在外面，同时
# 1280×720 / 1366×768 / 1440×900 / 1920×1080 四个尺寸都留有余量
# （实测见 `_output/layout_sweep.json` 与 docs §29）。
MIN_VIEWPORT_WIDTH, MIN_VIEWPORT_HEIGHT = 900, 600
MIN_VISIBLE = 32            # 画布还没布局完时也会走到这里，比这更小就什么都不画
TOO_SMALL_HINT = "窗口太小，请放大窗口或按 F11 全屏"
# 开窗时给标题栏与任务栏留的余量（win32 实测标题栏 31px + 默认任务栏 48px）。
CHROME_HEIGHT, CHROME_WIDTH = 90, 24


def layout_guard(width: int, height: int) -> str:
    """当前画布该画什么：``"draw"`` 正常整页 / ``"hint"`` 太小只画提示 / ``"skip"`` 不画。

    抽成纯函数是为了让无头测试直接断言三种分支，而不必真的缩一个 Tk 窗口。
    """
    if min(width, height) < MIN_VISIBLE:
        return "skip"
    if width < MIN_VIEWPORT_WIDTH or height < MIN_VIEWPORT_HEIGHT:
        return "hint"
    return "draw"


def too_small_frame(width: int, height: int) -> np.ndarray:
    """窗口过小那一屏：深底 + 居中的一句中文提示，一个按钮都不画。

    不画按钮是刻意的：这一屏没有布局约束，任何可点区域都是猜的坐标。指针在
    `tick` 里也被清掉，所以不会出现“看不见却能点”的情况。
    """
    frame = np.full((max(1, height), max(1, width), 3), APP_BACKGROUND, dtype=np.uint8)
    size = .72 if width >= 480 else .56
    text = TOO_SMALL_HINT
    box = text_width(text, size, 2)
    if box + 24 < width:
        put_text(frame, text, max(8, (width - box) // 2), height // 2, size, WHITE, 2)
    else:
        for index, line in enumerate(wrap(text, width=14)[:2]):
            box = text_width(line, .56, 2)
            put_text(frame, line, max(8, (width - box) // 2), height // 2 + index * 24,
                     .56, WHITE, 2)
    return frame


def initial_window(screen_width: int, screen_height: int) -> tuple[int, int]:
    """开窗尺寸（客户区像素）：宽度到舞台宽度为止，高度占满屏幕可用区。

    以前是把窗口缩成舞台的 1120:1024 比例（`Viewport.fit(screen-80, screen-100)`），
    于是在 1366×768 这类屏幕上开出来只有 731×668（0.653 的缩放、最小的字 6.53px），
    还白白丢掉半屏宽度。窗口本来就是带黑边的画布，没有理由为了比例让路：
    按屏幕给，`Viewport.fit` 自己会把舞台按比例居中（第 32 轮实测四尺寸见 §29）。
    """
    width = min(STAGE_WIDTH, max(1, int(screen_width) - CHROME_WIDTH))
    height = min(STAGE_HEIGHT, max(1, int(screen_height) - CHROME_HEIGHT))
    return width, height


def contains(bounds: tuple[int, int, int, int], point: tuple[int, int] | None) -> bool:
    return point is not None and bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]


def _beats_per_bar(value) -> int:
    """config 里的 ``ui.metronome_beats_per_bar``：曲子没报拍号时的**回退值**。

    第 30 轮起重音周期跟着曲子走（`Song.beats_per_bar`），这个键退成"兜底"：
    缺省 / 填坏 / 越界都给 4/4（= 第 18 轮的口径）。曲子自己报了拍号就用曲子的
    ——换曲时由 `apply_song_meter` 覆盖。
    """
    return beats_per_bar_of(value)


def grade_band_text(snapshot) -> str:
    """状态带上那一段标定质量短串；没有分级（未标定 / 老快照）时返回空串。

    纯函数：只看快照上的 `calib_grade`，不读 self，所以能脱离渲染直接断言文案
    （无头像素里读不出中文）。返回空串时调用方继续显示原来的“标定残差 x.xxmm”，
    这样接线前后的老快照渲染逐字一致。
    """
    grade = str(getattr(snapshot, "calib_grade", "") or "")
    return BAND_TEXTS.get(grade, "") if grade else ""


def factory_settings(config: dict | None = None) -> dict:
    """出厂值：``config/dev.json`` 里能表达的那几项，其余取设置模块的默认。

    没有 ``config/user.json`` 时界面看到的就应该是这些值——也就是接入设置之前
    的那一套。``last.*`` 没有出厂配置可读，恒为默认（不记得上一次 = 第一次打开）。
    """
    config = config or {}
    ui = config.get("ui") or {}
    values = dict(user_settings.DEFAULTS)
    values["offset_ms"] = float(config.get("offset_ms", 0) or 0.0)
    mode = str(ui.get("view_mode", "merged"))
    values["ui.view_mode"] = mode if mode in user_settings.VIEW_MODES else "merged"
    values["practice.metronome_bpm"] = clamp_bpm(
        ui.get("metronome_bpm", METRONOME_DEFAULT_BPM))
    return values


def escape_action(page: str, *, fullscreen: bool) -> str:
    """Esc 的统一语义：满屏先退出满屏；非主页回上一层；在主页才关窗口。

    抽成纯函数是为了让无头测试能断言"加了诊断页之后 home/library 的 Esc 语义没变"——
    这三种动作原来散在 `key_press` 的闭包里，测不到。
    """
    if fullscreen:
        return "fullscreen"
    return "quit" if page == "home" else "back"


def rounded_fill(frame, bounds, radius, color):
    x, y, right, bottom = bounds
    cv2.rectangle(frame, (x + radius, y), (right - radius, bottom), color, cv2.FILLED)
    cv2.rectangle(frame, (x, y + radius), (right, bottom - radius), color, cv2.FILLED)
    for cx in (x + radius, right - radius):
        for cy in (y + radius, bottom - radius):
            cv2.circle(frame, (cx, cy), radius, color, cv2.FILLED, cv2.LINE_AA)


def draw_button(frame, bounds, title, detail, pointer, primary=False, scale=1.0, *, accent=False):
    x, y, right, bottom = bounds
    hovered = contains(bounds, pointer)
    title_color = TAP if primary or hovered else WHITE
    depth = 1 if scale < .97 else 2
    shadow = (21, 21, 22) if depth == 1 else (15, 15, 16)
    fill = (48, 47, 47) if hovered else (41, 40, 39) if primary else SURFACE
    rounded_fill(frame, (x, y + depth, right, bottom + depth), 8, shadow)
    rounded_fill(frame, bounds, 8, TAP if accent else DIVIDER)
    rounded_fill(frame, (x + 1, y + 1, right - 1, bottom - 1), 7, fill)
    if detail:
        put_text(frame, title, x + 12, y + 33, .84, title_color, 2)
        put_text(frame, detail, x + 12, y + 63, .58, MUTED)
        arrow_x, arrow_y = right - 27, (y + bottom) // 2
        cv2.polylines(frame, [np.array([(arrow_x - 4, arrow_y - 5),
                                      (arrow_x + 1, arrow_y),
                                      (arrow_x - 4, arrow_y + 5)])],
                      False, title_color, 1, cv2.LINE_AA)
    else:
        put_text(frame, title, x + 14, y + 29, .56, title_color)
    if scale != 1:
        # Keep hit targets fixed while the visible button moves around its center.
        padding = 6
        region = frame[y - padding:bottom + padding + 1, x - padding:right + padding + 1]
        center = ((region.shape[1] - 1) / 2, (region.shape[0] - 1) / 2)
        transform = cv2.getRotationMatrix2D(center, 0, scale)
        region[:] = cv2.warpAffine(region, transform, (region.shape[1], region.shape[0]),
                                   borderValue=APP_BACKGROUND)


class GameView:
    def __init__(self, renderer, sound, initial_page: str, *,
                 config: dict | None = None, selfcheck: DiagnosticsPage | None = None,
                 settings: dict | None = None, settings_root=None, midi_dir=None):
        self.renderer = renderer
        self.sound = sound
        self.config = dict(config or {})
        # 诊断页的后台自检：入参可注入，测试用假 collect_checks，不跑 mediapipe。
        self.selfcheck = selfcheck or DiagnosticsPage(
            ROOT, config=self.config or None)
        # 用户设置：出厂值打底、`config/user.json` 覆盖。
        #
        # `settings_root=None` 表示**不落盘**：离屏渲染、测试、以及任何不走
        # `run_game` 的用法都不会因为点了下按钮就在仓库里生成 `config/user.json`
        # （也避免仓库目录只读时每一步都报错）。真正写盘只发生在 `run_game` 里，
        # 那里显式把仓库根传进来。
        self.factory = factory_settings(self.config)
        self.settings_root = Path(settings_root) if settings_root is not None else None
        self.settings = dict(self.factory)
        self.settings.update(user_settings.sanitize(
            {key: value for key, value in (settings or {}).items()
             if key in user_settings.WHITELIST}))
        # `load()` 在文件坏掉时会给一句中文原因，带进诊断页回显（"为什么我的设置没生效"）。
        self.settings_note = str(getattr(settings, "warning", "") or "")
        # 曲库 = 8 首内置曲 + `assets/charts` 的 MIDI 曲（第 27 轮）。MIDI 那一段
        # **单独加载、单独报错**：某个文件缺失或解析失败时，内置曲目原样保留，
        # 曲库页上只多一行中文说明（`midi_error`），不会连带少掉一首内置曲。
        # `midi_dir` 只为测试与离线渲染留一个注入点，默认就是仓库里的 assets/charts。
        self.builtin_songs = tuple(song for song in SONGS
                                  if max(song.pitches) < len(renderer.names))
        self.midi_dir = Path(midi_dir) if midi_dir is not None else ROOT / "assets" / "charts"
        self.midi_songs, self.midi_error = load_midi_songs(
            self.midi_dir, key_count=len(renderer.names))
        self.songs = self.builtin_songs + self.midi_songs
        self.practice: PracticeRound | TeachingRound | None = None
        self.lesson_mode = "practice"
        self.page = initial_page
        self.pointer = None
        self.focus_index = None
        self.button_motion: ButtonMotion | None = None
        self.frame_time = 0.0
        self.last_tap: TapEvent | None = None
        self.score_at: float | None = None
        self.fullscreen = False
        self.camera = None
        self.camera_index = 0
        self.camera_error = ''
        # 这一帧画的是什么：`draw` 整页 / `hint` 窗口太小的提示 / `skip` 不画。
        # `run_game` 每帧按画布尺寸刷新它；离屏渲染（没有窗口）恒为 `draw`。
        self.layout_guard = "draw"
        self.flash_at = 0.0
        self.debug_taps = False  # 由 run_game 按 config.debug_taps 打开链路日志
        # 视图模式："merged" 把摄像头拍到的纸键盘直接当主键盘（不再画两套键盘）；
        # "split" 是改动前的样子（矢量键盘 + 下方俯视画面），留给对照和排查。
        self.view_mode = "merged"
        # 现场 A/B："auto"（3D 口径优先）/ "image"（改动前的旧口径）
        self.depth_ab = "auto"
        self.depth_note_at = 0.0
        # “对齐节拍”：当前这一轮对齐（None = 没有在做），以及要显示的两行结果。
        self.latency: BeatAlignment | None = None
        self.offset_ms = 0.0          # 当前生效的判定偏移（设置里的值，或对齐结果）
        self._notice: tuple[tuple[str, tuple[int, int, int]], ...] = ()
        self._notice_at: float | None = None
        # 节拍器：默认**关**，只发声，不喂判定、不进 attempts。
        # 速度取自设置（没存过就是 config 的 ui.metronome_bpm，再没有就 100）。
        ui = self.config.get("ui") or {}
        self.metronome = Metronome(
            bpm=clamp_bpm(self.settings["practice.metronome_bpm"]),
            beats_per_bar=_beats_per_bar(ui.get("metronome_beats_per_bar")),
        )
        # 曲子没报拍号时用的回退值（第 30 轮）：换曲时 `apply_song_meter` 优先用
        # 曲子自己的拍号，只有它是 `None` 才回到这一格。
        self.meter_fallback = self.metronome.beats_per_bar
        self.background = np.full((STAGE_HEIGHT, STAGE_WIDTH, 3), APP_BACKGROUND, dtype=np.uint8)
        # 初值另走一遍"铺设置"：启动与「恢复默认」共用同一条路，两处不会漂。
        self.apply_settings()

    def button_scale(self, bounds):
        motion = self.button_motion
        return motion.scale_at(self.frame_time) if motion and motion.bounds == bounds else 1.0

    def draw_button(self, frame, bounds, title, detail="", *, primary=False, accent=False):
        draw_button(frame, bounds, title, detail, self.pointer, primary,
                    self.button_scale(bounds), accent=accent)

    # ------------------------------------------------------------------
    # 用户设置：出厂值 / 覆盖层 / 落盘
    # ------------------------------------------------------------------

    def apply_settings(self) -> None:
        """把 `self.settings` 铺到真正生效的地方（启动与「恢复默认」共用这一条路）。

        恢复默认要求"当前会话立刻生效、不必重启"；如果那里另写一份赋值，两处
        迟早会漂，所以只留这一条。
        """
        settings = self.settings
        self.offset_ms = float(settings["offset_ms"])
        self.view_mode = settings["ui.view_mode"]
        self.lesson_mode = settings["last.mode"]
        self.metronome.set_bpm(int(settings["practice.metronome_bpm"]), self.frame_time)
        if settings["practice.metronome_on"]:
            if not self.metronome.running:
                self.metronome.start(self.frame_time)
        else:
            self.metronome.stop()
        if self.camera is not None:
            # 偏移是判定器真正用的那个数：改完要经摄像头线程落到当前会话（见 toggle_camera）。
            self.camera.commands.put(("offset", self.offset_ms))
        practice = self.practice if isinstance(self.practice, PracticeRound) else None
        if practice is not None:
            practice.loop_a = settings["practice.loop_a"]
            practice.loop_b = settings["practice.loop_b"]
            practice.looping = bool(settings["practice.loop_on"])

    def persist(self, patch: dict) -> tuple[bool, str]:
        """改了就存：先更新内存里的 settings，再落盘（`settings_root=None` 时只改内存）。

        为什么是"改了就存"而不是"退出时存"：点 X、任务管理器结束、拔电源都不给
        退出钩子任何机会，用户看到的就是"设置又丢了"；而每改一个值写一次文件的
        代价是一条 <500 字节的 JSON + 一次 rename，比画一帧便宜几个数量级。
        """
        clean = user_settings.sanitize(patch)
        self.settings.update(clean)
        if self.settings_root is None:
            return True, ""
        return user_settings.save(self.settings_root, clean)

    def restore_loop(self) -> None:
        """把存下来的 A-B 区间套到当前这一局上（只有"还是那首歌"时才调用）。

        区间是"这首歌的第几个音"，所以必须按这首歌的音数再验一次：25 键的白名单
        只管住了下标的上界，管不住"A=20 套到 14 个音的曲子上"。
        """
        practice = self.practice
        if not isinstance(practice, PracticeRound):
            return
        first = self.settings["practice.loop_a"]
        last = self.settings["practice.loop_b"]
        if first is None or last is None:
            return
        if not 0 <= int(first) <= int(last) < len(practice.song.pitches):
            return
        practice.loop_a, practice.loop_b = int(first), int(last)
        practice.looping = bool(self.settings["practice.loop_on"])

    def current_settings(self) -> dict:
        """界面上此刻**真的生效**的那组值（「保存当前设置」用的快照）。"""
        values = dict(self.settings)
        values["offset_ms"] = float(self.offset_ms)
        values["ui.view_mode"] = self.view_mode
        values["practice.metronome_bpm"] = int(self.metronome.bpm)
        values["practice.metronome_on"] = bool(self.metronome.running)
        values["last.mode"] = self.lesson_mode
        practice = self.practice if isinstance(self.practice, PracticeRound) else None
        if practice is not None:
            values["practice.loop_a"] = practice.loop_a
            values["practice.loop_b"] = practice.loop_b
            values["practice.loop_on"] = bool(practice.looping)
            values["last.song"] = practice.song.title
        return values

    def save_settings_now(self) -> str:
        """诊断页「保存当前设置」：把这一屏上生效的值写进 user.json。"""
        ok, reason = self.persist(self.current_settings())
        self.settings_note = "已保存当前设置" if ok else f"没能保存：{reason}"
        return "save-settings"

    def reset_settings_now(self) -> str:
        """诊断页「恢复默认设置」：删掉 user.json，并让当前会话立刻回到出厂值。"""
        ok, reason = (True, "")
        if self.settings_root is not None:
            ok, reason = user_settings.reset(self.settings_root)
        self.settings = dict(self.factory)
        self.apply_settings()
        # 即使删不掉文件（只读目录），本次运行也照样回到出厂值：用户点的这一下
        # 必须当场看到效果，落盘失败另行说明。
        self.settings_note = "已恢复出厂设置" if ok else f"已恢复本次运行；{reason}"
        return "reset-settings"

    def settings_summary(self) -> tuple[str, str]:
        """诊断页「用户设置」那一行的两段读数：(文件现场读数, 与出厂值的差异)。

        排版时两段用 ` · ` 合成一行（见 `diagnostics_page.build_layout`）。每画一帧
        现算（一次 stat + 一次字典比对），所以点完「保存」/「恢复默认」那一行立刻
        是新状态，不必等下一次「重新检查」——"回显"能当证据用的前提就是它是现算的。
        不落盘（settings_root=None）时如实写"未接入"。
        """
        root = self.settings_root
        if root is None:
            where = "未接入（本次运行不写盘）"
        else:
            _label, where = describe_file(user_settings.path_for(root), "user.json", base=root)
        changed = [key for key in user_settings.WHITELIST
                   if self.settings.get(key) != self.factory.get(key)]
        if not changed:
            return where, "全部出厂值"
        shown = "、".join(changed[:3]) + ("…" if len(changed) > 3 else "")
        return where, f"覆盖 {len(changed)} 项：{shown}"

    def home(self, width=STAGE_WIDTH, height=STAGE_HEIGHT):
        frame = np.full((height, width, 3), APP_BACKGROUND, dtype=np.uint8)
        sx, sy = width / STAGE_WIDTH, height / STAGE_HEIGHT
        put_text(frame, "虚拟钢琴", round(72 * sx), round(370 * sy), 2.95 * sy, WHITE, serif=True)
        rounded_fill(frame, (round(60 * sx), round(422 * sy), round(476 * sx), round(716 * sy)),
                     max(1, round(18 * sy)), MENU_SURFACE)
        for index, (bounds, title, detail) in enumerate((
            (TEACH_BUTTON, "跟灯教学", "按亮起的琴键练习旋律"),
            (PLAY_BUTTON, "看谱练习", "按谱弹奏，查看得分和节拍"),
            (FREE_BUTTON, "自由练习", "随意弹奏"),
        )):
            left, top, right, bottom = bounds
            cx, cy = (left + right) / 2, (top + bottom) / 2
            scale = self.button_scale(bounds)
            x = round((cx + (left - cx) * scale) * sx)
            y = round((cy + (top - cy) * scale) * sy)
            end_x = round((cx + (right - cx) * scale) * sx)
            end_y = round((cy + (bottom - cy) * scale) * sy)
            unit = sy * scale
            hovered = contains(bounds, self.pointer)
            focused = index == self.focus_index
            radius = max(1, round(12 * unit))
            color = TAP if hovered else WHITE
            rounded_fill(frame, (x, y, end_x, end_y), radius, HOVER if focused else DIVIDER)
            rounded_fill(frame, (x + 1, y + 1, end_x - 1, end_y - 1), radius - 1,
                         (48, 47, 47) if hovered else SURFACE)
            put_text(frame, title, x + round(12 * unit), y + round(33 * unit), .84 * unit, color, 2)
            put_text(frame, detail, x + round(12 * unit), y + round(63 * unit), .58 * unit, MUTED)
            arrow_x, arrow_y = end_x - round(27 * unit), (y + end_y) // 2
            dx, dy = max(1, round(4 * unit)), max(1, round(5 * unit))
            cv2.polylines(frame, [np.array([(arrow_x - dx, arrow_y - dy), (arrow_x + 1, arrow_y),
                                          (arrow_x - dx, arrow_y + dy)])],
                          False, color, 1, cv2.LINE_AA)
        # 诊断入口：只画标题没有副标题的小按钮，压在菜单面板下方的空白带上。
        left, top, right, bottom = DIAG_BUTTON
        cx, cy = (left + right) / 2, (top + bottom) / 2
        scale = self.button_scale(DIAG_BUTTON)
        x = round((cx + (left - cx) * scale) * sx)
        y = round((cy + (top - cy) * scale) * sy)
        end_x = round((cx + (right - cx) * scale) * sx)
        end_y = round((cy + (bottom - cy) * scale) * sy)
        unit = sy * scale
        hovered = contains(DIAG_BUTTON, self.pointer)
        focused = self.focus_index == HOME_BUTTONS.index(DIAG_BUTTON)
        radius = max(1, round(9 * unit))
        rounded_fill(frame, (x, y, end_x, end_y), radius, HOVER if focused else DIVIDER)
        rounded_fill(frame, (x + 1, y + 1, end_x - 1, end_y - 1), max(1, radius - 1),
                     (48, 47, 47) if hovered else SURFACE)
        put_text(frame, "诊断", x + round(14 * unit), y + round(30 * unit), .56 * unit,
                 TAP if hovered else WHITE)
        if self.sound.error:
            put_text(frame, "音频输出不可用，请检查扬声器。", round(72 * sx), round(886 * sy), .58 * sy, TAP)
        return frame

    def enter(self, page):
        self.page = page
        self.focus_index = None
        self.button_motion = None
        self.last_tap = None
        self.score_at = None
        self.practice = None
        # 离开页面就放弃没做完的对齐：不然这一轮剩下的嘀声会在回来时一起响出来。
        self.latency = None
        if page == "diagnostics":
            # 进页面就起一轮自检：不用额外点按钮，慢的那一段在后台线程里跑。
            self.selfcheck.start()

    def back_target(self) -> str:
        """Esc / 「返回」按钮该回哪一页：这一局还在就回选曲，否则回主页。"""
        return "library" if self.practice is not None else "home"

    def choose_song(self, index):
        self.enter(self.lesson_mode)
        song = self.songs[index]
        # 换曲就把重音周期换成这首的拍号（第 30 轮）：3/4 的《小步舞曲》不该再按
        # 每 4 拍落重音。看不见的话——节拍器开着时换曲，第一声一定是重音。
        self.apply_song_meter(song)
        self.practice = TeachingRound(song) if self.lesson_mode == "teaching" else PracticeRound(song)
        if self.settings["last.song"] == song.title:
            # 还是上次那首：把 A-B 区间接回来（"只练那一小段"不该每次重设）。
            self.restore_loop()
            self.persist({"last.mode": self.lesson_mode})
        else:
            # 换了曲子：A/B 是"上一首的第几个音"，套过来会指到别处甚至越界，
            # 所以连同落盘的那份一起清掉，不留一个会误导下一次启动的残值。
            self.persist({"last.song": song.title, "last.mode": self.lesson_mode,
                          "practice.loop_a": None, "practice.loop_b": None,
                          "practice.loop_on": False})

    def open_library(self, mode):
        self.lesson_mode = mode
        self.enter("library")
        # 曲库里把上次弹的那首框住：Tab/回车就从它开始，不必从头再选一遍。
        self.focus_index = self.saved_song_focus()

    def saved_song_focus(self) -> int | None:
        """上次弹的那首在曲库 `controls()` 里的位置（HOME 占 0，所以是下标 +1）。

        存的是**曲名**而不是下标：曲目表增删或重排之后，下标会指到另一首曲子上，
        曲名最多是"找不到了"——那时干脆不框，回到"从头选"的老样子。
        """
        title = self.settings.get("last.song")
        if not title:
            return None
        return next((index + 1 for index, song in enumerate(self.songs)
                     if song.title == title), None)

    def restart_practice(self):
        self.last_tap = None
        self.score_at = None
        self.practice.restart()

    # -- 成绩历史（第 29 轮）------------------------------------------------
    def settle_practice(self) -> bool:
        """这一局结束时记一次成绩，返回"这次真的记了"。

        三条结算入口（弹完最后一个音 / 跳过最后一个音 / 点「结束练习」）都汇到
        这里，所以"同一局记两次"在结构上不可能：`PracticeRound.claim_settlement`
        每局只放行一次，而"怎么记"整段在 `user_settings.record_score`（纯函数）。
        这里只做两件事：取当下、存回去——`persist` 已经负责夹紧与原子写。

        教学页不记：那边没有得分口径（只有"弹对/弹错"），"最好成绩"无从比较。
        """
        practice = self.practice
        if not isinstance(practice, PracticeRound) or not practice.finished:
            return False
        if not practice.claim_settlement():
            return False
        scores = user_settings.record_score(
            self.settings.get("scores"), practice.song.title, practice.score,
            len(practice.song.pitches))
        self.persist({"scores": scores})
        return True

    def score_history(self):
        """结算页要的 ``(最好成绩, 练习次数)``；没有这条纪录时 ``None``。

        只在**结算页**（这一局已经结束）才现算：成绩带那一屏用不到它，而每一帧都给
        50 条纪录过一遍清理函数纯属浪费——`frame()` 每帧都会走到这个调用点。
        """
        practice = self.practice
        if not isinstance(practice, PracticeRound) or not practice.finished:
            return None
        return user_settings.score_summary(self.settings.get("scores"),
                                           practice.song.title,
                                           len(practice.song.pitches))

    def skip_note(self):
        """「跳过此音」：推进一个音；跳完最后一个音就把这一局结算掉。"""
        if isinstance(self.practice, PracticeRound):
            self.practice.skip()
            self.settle_practice()

    def finish_practice(self):
        """「结束练习」：主动收手，立刻进成绩表，并把这半局按现有得分记一次。"""
        if not isinstance(self.practice, PracticeRound):
            return
        self.practice.finish()
        self.settle_practice()

    def library(self):
        frame = self.background.copy()
        self.draw_button(frame, HOME_BUTTON, "返回主页")
        label = "跟灯教学" if self.lesson_mode == "teaching" else "看谱练习"
        put_text(frame, "选择曲目", 72, 275, 1.95, WHITE, serif=True)
        put_text(frame, label, 74, 313, .62, MUTED)
        for bounds, song in zip(SONG_BUTTONS, self.songs):
            self.draw_button(frame, bounds, song.title, f"{len(song.pitches)} 音")
        # MIDI 那一排的标题：正常时说明这一排从哪来，出错时换成中文原因（红）。
        # 只是"少了几首"，不弹模态框——离屏渲染和测试里没有 Tk 窗口，
        # 这条提示必须画得出来（与主页那句"音频输出不可用"同一个做法）。
        put_text(frame, self.midi_error or MIDI_SECTION_LABEL, 74,
                 MIDI_SECTION_LABEL_Y, .52, RED if self.midi_error else MUTED)
        put_text(frame, LIBRARY_HINT, 72, LIBRARY_HINT_Y, .53, MUTED)
        return frame

    def song_at(self, point) -> int | None:
        """曲库页上某个点落在哪首歌的按钮上（下标）；没点中返回 ``None``。

        抽成方法是为了让无头测试能直接断言"点多出来的那一排能选中那一首"，
        与 `click_sidebar` 同一个做法（真正的点击处理在 run_game 里）。
        """
        if self.page != "library" or point is None:
            return None
        for index, bounds in enumerate(SONG_BUTTONS[:len(self.songs)]):
            if contains(bounds, point):
                return index
        return None

    def camera_text(self) -> str:
        """诊断页里的摄像头读数：只读**已经开着**的相机，绝不为了显示去开一次。"""
        camera = self.camera
        if camera is None:
            cfg = self.config.get("camera") or {}
            return f"未开启（配置 {cfg.get('width', '?')}×{cfg.get('height', '?')}）"
        preview = getattr(getattr(camera, "snapshot", None), "preview", None)
        shape = getattr(preview, "shape", None) or ()
        if len(shape) >= 2:
            return f"{shape[1]}×{shape[0]}（实时画面）"
        return "已开启，暂无画面"

    def contact_text(self) -> str:
        """诊断页里的"触键策略"读数：规则 / AI / AI 不可用，后缀是中文原因。

        读数优先取**已经开着**的相机快照（`CameraSnapshot.contact_source` /
        `contact_note`）——那才是真的加载结果，配置只说明"想用哪一个"。
        相机没开时只能读配置：这里如实说是"尚未加载"，不冒充"不可用"
        （没试过和试过失败是两件事）。
        """
        camera = self.camera
        snapshot = getattr(camera, "snapshot", None) if camera is not None else None
        source = str(getattr(snapshot, "contact_source", "") or "")
        note = str(getattr(snapshot, "contact_note", "") or "")
        if source:
            return f"{source} · {note}" if note else source
        detector = self.config.get("detector") or {}
        if bool(detector.get("paper_contact_ai", False)):
            return "AI（摄像头未开启，模型尚未加载）"
        return "规则（开关关闭）"

    def mic_text(self) -> str:
        """诊断页里的"麦克风辅助"读数（画在"摄像头（实时）"右面，不新起一行）。

        优先取**已经开着**的相机快照（`CameraSnapshot.mic_status`）——那才是真的打开结果，
        配置只说明"想用不用"；相机没开时只能读配置，如实说"未启动"，不冒充"无设备"。

        关掉这一路（配置里没有 `mic` 段、或 `mic.enabled=false`）时返回空串：诊断页
        那一行整段不画，整页与接线前逐字一致（`tests/test_mic_assist.py` 钉住这一点）。
        """
        section = self.config.get("mic") or {}
        if not bool(section.get("enabled", False)):
            return ""
        camera = self.camera
        snapshot = getattr(camera, "snapshot", None) if camera is not None else None
        status = str(getattr(snapshot, "mic_status", "") or "")
        return f"麦克风辅助 {status}" if status else "麦克风辅助 未启动（摄像头未开启）"

    def quality_text(self) -> str:
        """诊断页里的"标定质量"读数：`良好（p95 0.79mm，4 个角标）`。

        只读**已经标定过**的相机快照（`CameraSnapshot.calib_grade` 等三项），从不为了
        显示去标一次；没标定（或那一份快照还没跑到第一帧）就返回空串，整行不画——
        没标定时这一行只会写"未知"，白占一行版面。
        """
        camera = self.camera
        snapshot = getattr(camera, "snapshot", None) if camera is not None else None
        grade = str(getattr(snapshot, "calib_grade", "") or "")
        if not grade:
            return ""
        return CalibrationGrade(
            grade,
            int(getattr(snapshot, "calib_markers", 0) or 0),
            getattr(snapshot, "calib_p95_mm", None),
        ).detail_text

    def diagnostics_frame(self):
        """诊断页的一帧：先非阻塞地收一次后台结果，再照着排版画。

        首帧一定是"正在检查…"：自检在后台线程里跑，这里不等它。设置那两行是
        **现算**的（见 `settings_summary`），所以顶栏两个按钮点完当场就能看到回显。
        """
        self.selfcheck.poll()
        stage = self.background.copy()
        for line in self.selfcheck.layout(camera_text=self.camera_text(),
                                          width=STAGE_WIDTH, height=STAGE_HEIGHT,
                                          settings=self.settings_summary(),
                                          settings_note=self.settings_note,
                                          contact_text=self.contact_text(),
                                          mic_text=self.mic_text(),
                                          quality_text=self.quality_text()):
            put_text(stage, line.text, line.x, line.baseline, line.size, line.color,
                     line.thickness, serif=line.serif)
        self.draw_button(stage, HOME_BUTTON, "返回主页")
        self.draw_button(stage, SAVE_SETTINGS_BUTTON, "保存当前设置")
        self.draw_button(stage, RESET_SETTINGS_BUTTON, "恢复默认设置")
        self.draw_button(stage, REFRESH_BUTTON, "重新检查",
                         primary=self.selfcheck.running)
        return stage

    def controls(self):
        if self.page == "home":
            return HOME_BUTTONS
        if self.page == "library":
            return (HOME_BUTTON, *SONG_BUTTONS[:len(self.songs)])
        if self.page == "diagnostics":
            return (HOME_BUTTON, *SETTINGS_BUTTONS, REFRESH_BUTTON)
        sidebar = self.sidebar_controls()
        if self.page == "practice" and self.practice is not None and not self.practice.finished:
            return (HOME_BUTTON, SKIP_BUTTON, ALIGN_BUTTON, ROUND_BUTTON,
                    *PRACTICE_TOOL_BUTTONS, *self.camera_controls(), *sidebar)
        if self.practice is not None:
            return (HOME_BUTTON, ROUND_BUTTON, *self.camera_controls(), *sidebar)
        return (HOME_BUTTON, *self.camera_controls(), *sidebar)

    def camera_controls(self):
        if self.camera is None:
            return CAMERA_BUTTON, DEVICE_BUTTON
        snapshot = self.camera.snapshot
        return (CAMERA_BUTTON, CALIBRATE_BUTTON) if snapshot.preview is not None else (CAMERA_BUTTON,)

    # ------------------------------------------------------------------
    # 合并视图：摄像头拍到的纸键盘直接当主键盘
    # ------------------------------------------------------------------

    @property
    def merged_active(self) -> bool:
        """当前是否用“合并视图”渲染：已标定 + 有预览 + 在演奏页。"""
        if self.view_mode != "merged" or self.camera is None:
            return False
        if self.page not in PLAY_PAGES:
            return False
        snapshot = getattr(self.camera, "snapshot", None)
        # 必须已标定：未标定时 preview 是“原始相机画面铺满框”，把它塞进键床位置
        # 会让人以为键盘就在那儿，反而误导。未标定继续走分屏视图。
        return snapshot is not None and snapshot.preview is not None and snapshot.calibrated

    def keybed_guide(self) -> int:
        """键床在当前画布上的纵向偏移：练习页上方插了成绩带，键盘整体下移。"""
        return SCORE_HEIGHT if self.page == "practice" else 0

    def keybed_rect(self):
        """键床在 stage 上的矩形 (left, top, right, bottom)，单位是 stage 像素。"""
        guide = self.keybed_guide()
        return (PANEL_X + self.renderer.left, self.panel_y + TOP + guide,
                PANEL_X + self.renderer.right, self.panel_y + self.renderer.bottom + guide)

    def toggle_depth_source(self) -> str:
        """F2：在 3D 口径与旧口径之间切换（现场体感对比用）。

        切换不需要重启摄像头、也不需要重新标定：检测器在口径变化时会自动重置基线
        （见 tap_detector._update_tracker 的 channel 分支）。
        """
        self.depth_ab = "image" if self.depth_ab != "image" else "auto"
        if self.camera is not None:
            self.camera.commands.put(("depth", self.depth_ab))
        self.depth_note_at = perf_counter()
        return self.depth_ab

    # ------------------------------------------------------------------
    # 对齐节拍：量出这台机器该填的判定偏移
    # ------------------------------------------------------------------

    def align_blocked_reason(self) -> str:
        """现在不能对齐时返回一句中文原因，可以对齐时返回空串。

        必须在"开着纸键并且已标定"时才允许对齐：没有摄像头时敲击来自鼠标和键盘，
        那条链路几乎没有延迟，量出来的 0ms 会把用户手里原来的偏移冲掉。
        """
        if self.camera is None:
            return "先开启纸键并标定琴键，再对齐节拍"
        snapshot = getattr(self.camera, "snapshot", None)
        if snapshot is None or not getattr(snapshot, "calibrated", False):
            return "琴键还没标定，先点「标定琴键」再对齐"
        return ""

    def start_latency_check(self, now: float) -> bool:
        """开始一轮对齐：排 8 声嘀，并开始收这期间的敲击。返回是否真的开起来了。"""
        blocked = self.align_blocked_reason()
        if blocked:
            self._set_notice(((blocked, RED),), now)
            return False
        self.latency = BeatAlignment(now * 1000.0)
        self._set_notice(((f"对齐中：跟着嘀声敲 {self.latency.clicks} 下",
                           LATENCY_ACTIVE_COLOR),), now)
        return True

    def advance_latency(self, now: float) -> None:
        """推进对齐：响该响的嘀声，收尾时出结论。由 `frame()` 每帧调用。

        不另起线程：界面帧循环本来就是唯一稳定的节拍来源，两个时钟只会让
        "嘀声该响的时刻"和"敲击被记下的时刻"对不上——而那正是这里要量的东西。
        """
        probe = self.latency
        if probe is None:
            return
        for _ in probe.advance(now * 1000.0):
            self.play_click()
        if not probe.done:
            self._set_notice((
                (f"对齐中：跟着嘀声敲 {probe.clicks} 下", LATENCY_ACTIVE_COLOR),
                (f"已收 {len(probe.taps_ms)} 下，还剩 {probe.remaining_s():.0f} 秒", MUTED),
            ), now)
            return
        self.latency = None
        self.apply_estimate(probe.estimate(), now)

    def apply_estimate(self, estimate: OffsetEstimate, now: float) -> None:
        """把估计结果落到状态上：只有可用才改偏移，不可用只报原因。

        失败时**不动**已有偏移：拿一个没把握的数字覆盖用户手里的值，比不校准更糟。
        """
        if estimate.offset_ms is not None:
            self.offset_ms = float(estimate.offset_ms)
            if self.camera is not None:
                # 交给摄像头线程作用到当前会话的 judge。
                self.camera.commands.put(("offset", self.offset_ms))
            # 对齐的成果直接落进用户设置：这个数就是"这台机器该填多少"，
            # 让用户再抄一遍到 dev.json 等于把活推回去。
            saved, _reason = self.persist({"offset_ms": self.offset_ms})
        else:
            saved = True     # 失败路径不改偏移，提示里的那半句也就无从谈起
        color = TAP if estimate.offset_ms is not None else RED
        lines = format_estimate(estimate, current_ms=self.offset_ms, saved=saved)
        self._set_notice(tuple([(lines[0], color)]
                               + [(line, MUTED) for line in lines[1:]]), now)

    def play_click(self) -> None:
        """响一声嘀。走界面已有的 PianoSound，与琴音同一条输出流。

        同一条流是关键：只有输出的缓冲也一起吃进这段延迟，"人对节拍"量到的
        才是游戏里真正生效的那一段。
        """
        if self.sound is None:
            return
        self.sound.play(min(METRONOME_KEY_ID, len(self.renderer.names) - 1))

    def _set_notice(self, pairs, now: float) -> None:
        self._notice = tuple(pairs)
        self._notice_at = float(now)

    def latency_notice(self) -> tuple[tuple[str, tuple[int, int, int]], ...]:
        """当前要显示的对齐提示 `((文本, 颜色), ...)`（最多两行）；没有时为空元组。"""
        return self._notice

    def _expire_notice(self, now: float) -> None:
        if self._notice_at is not None and now - self._notice_at >= LATENCY_NOTICE_SECONDS:
            self._notice, self._notice_at = (), None

    # ------------------------------------------------------------------
    # 节拍器 / A-B 循环（第 18 轮）
    # ------------------------------------------------------------------

    def advance_metronome(self, now: float) -> None:
        """推进节拍器：这一帧该响几拍就响几拍。由 `frame()` 每帧调用。

        只在**练习页、且这一局还没结束**时发声；其余时候只把网格重新锚到当前帧，
        免得切页回来后把这段时间攒成一串嘀声。

        它**只发声**：不喂 `Judge`、不写 `attempts`、不碰分数——节拍器是参考，
        不是输入。默认关的时候这个方法连门都不会进（`running` 为假直接返回），
        这也是"不开就没有任何副作用"的结构性保证。
        """
        metronome = self.metronome
        if not metronome.running:
            return
        if (self.page != "practice" or not isinstance(self.practice, PracticeRound)
                or self.practice.finished):
            metronome.reanchor(now)
            return
        for beat in metronome.advance(now):
            self.play_tick(beat.accent)

    def play_tick(self, accent: bool) -> None:
        """响一声节拍：重音走「对齐节拍」那支嘀声（最高键），弱拍低一个八度。"""
        if self.sound is None:
            return
        key = METRONOME_KEY_ID if accent else METRONOME_BEAT_KEY_ID
        self.sound.play(min(key, len(self.renderer.names) - 1))

    def toggle_metronome(self, now: float) -> bool:
        """开关节拍器，返回开完之后的开关状态。"""
        if self.metronome.running:
            self.metronome.stop()
        else:
            self.metronome.start(now)
        self.persist({"practice.metronome_on": bool(self.metronome.running)})
        return self.metronome.running

    def set_metronome_bpm(self, bpm: int, now: float) -> int:
        """调档（自动夹到 40～200），返回生效的速度。"""
        speed = self.metronome.set_bpm(bpm, now)
        self.persist({"practice.metronome_bpm": int(speed)})
        return speed

    def apply_song_meter(self, song) -> int:
        """把重音周期换成这首歌的拍号（第 30 轮），返回生效的每小节拍数。

        三道取值按顺序：**曲子自己报的拍号**（MIDI 从文件读、内置 8 首标 4）→
        config 的 `ui.metronome_beats_per_bar`（回退值）→ 4/4。只有
        ``song.beats_per_bar is None`` 才会走到第二道，理由见 `beats_per_bar_of`。
        `Metronome` 那边周期一变就把小节头重数，所以换曲后的第一声是重音。
        """
        meter = beats_per_bar_of(song.beats_per_bar, fallback=self.meter_fallback)
        return self.metronome.set_beats_per_bar(meter)

    def set_loop_mark(self, which: str, now: float) -> str:
        """「设A」/「设B」/「循环」三个按钮的共同入口，返回要显示的那行中文。"""
        if not isinstance(self.practice, PracticeRound):
            return ""
        if which == "a":
            line = self.practice.set_loop_a()
        elif which == "b":
            line = self.practice.set_loop_b()
        else:
            line = self.practice.toggle_loop()
        self.persist({"practice.loop_a": self.practice.loop_a,
                      "practice.loop_b": self.practice.loop_b,
                      "practice.loop_on": bool(self.practice.looping)})
        self._set_notice(((line, TAP),), now)
        return line

    def click_practice_tools(self, point, now: float) -> str | None:
        """练习页工具条的点击 → 动作名；没点中返回 None。

        抽成方法（而不是写在 `run_game` 的闭包里）与 `click_sidebar` / `click_home`
        同一个理由：离屏测试能直接断言"点一下会发生什么"。
        """
        if self.page != "practice" or not isinstance(self.practice, PracticeRound):
            return None
        if self.practice.finished:
            return None
        for action, bounds in (("metronome", METRONOME_BUTTON),
                               ("tempo-down", TEMPO_DOWN_BUTTON),
                               ("tempo-up", TEMPO_UP_BUTTON),
                               ("loop-a", LOOP_A_BUTTON),
                               ("loop-b", LOOP_B_BUTTON),
                               ("loop-toggle", LOOP_TOGGLE_BUTTON)):
            if not contains(bounds, point):
                continue
            if action == "metronome":
                self.toggle_metronome(now)
            elif action == "tempo-down":
                self.set_metronome_bpm(self.metronome.bpm - METRONOME_STEP_BPM, now)
            elif action == "tempo-up":
                self.set_metronome_bpm(self.metronome.bpm + METRONOME_STEP_BPM, now)
            elif action == "loop-a":
                self.set_loop_mark("a", now)
            elif action == "loop-b":
                self.set_loop_mark("b", now)
            else:
                self.set_loop_mark("loop", now)
            return action
        return None

    def draw_practice_tools(self, stage, now: float) -> None:
        """练习页工具条：节拍器开关 / −速度+ / 设A / 设B / 循环。

        「开着」的样子沿用「开启纸键」那一套：`primary` + `accent`（暖琥珀标题 +
        琥珀描边），与现有按钮同一个语汇，不新增色号。**拍点就闪在这颗按钮上**：
        这一拍还在响的那几十毫秒里，填充从 SURFACE 提到 button 的 primary 档、
        标题跟着转暖——不用额外的点，也就没有为动效预留任何布局。
        """
        metronome = self.metronome
        lit = metronome.running and metronome.pulse(now) > BEAT_FLASH_FLOOR
        # 两种状态叠在同一颗按钮上：开=琥珀描边（accent），这一拍正响=填充提亮、
        # 标题转暖（primary）。关掉时两者都没有，与其它按钮一模一样。
        self.draw_button(stage, METRONOME_BUTTON, "节拍器",
                         primary=lit, accent=metronome.running)
        self.draw_button(stage, TEMPO_DOWN_BUTTON, "−")
        self.draw_button(stage, TEMPO_UP_BUTTON, "+")
        put_text(stage, str(metronome.bpm), TEMPO_VALUE[0], TEMPO_VALUE[1], .56,
                 TAP if metronome.running else MUTED)
        put_text(stage, "BPM", TEMPO_UNIT[0], TEMPO_UNIT[1], .36, MUTED)
        practice = self.practice
        if not isinstance(practice, PracticeRound):
            return
        first = "—" if practice.loop_a is None else str(practice.loop_a + 1)
        last = "—" if practice.loop_b is None else str(practice.loop_b + 1)
        self.draw_button(stage, LOOP_A_BUTTON, f"设A {first}")
        self.draw_button(stage, LOOP_B_BUTTON, f"设B {last}")
        self.draw_button(stage, LOOP_TOGGLE_BUTTON,
                         "循环中" if practice.looping else "循环",
                         primary=practice.looping, accent=practice.looping)

    def target_key(self) -> int | None:
        """当前这一局要求弹的键（教学/看谱），自由练习没有目标键。"""
        if isinstance(self.practice, TeachingRound):
            return self.practice.target_key
        if isinstance(self.practice, PracticeRound) and not self.practice.finished:
            return self.practice.song.pitches[self.practice.index]
        return None

    def merge_camera(self, panel, hover, active, level):
        """把俯视纸键盘贴进键床位置，并在上面画敲击/目标/悬停反馈。"""
        snapshot = self.camera.snapshot
        left, top, right, bottom = self.keybed_rect()
        width, height = right - left, bottom - top
        layout = self.renderer.layout
        crop = keybed_crop(cv2, snapshot.preview,
                           {"keybed_mm": [layout.left, layout.top,
                                          layout.right, layout.bottom]},
                           size=(width, height))
        panel[top:top + height, left:left + width] = crop
        # 同侧两角标的临时标定只信任一半键床：把不可信的那一半压暗，
        # 让"这里敲不响"变成看得见的事，而不是让人以为程序坏了。
        band = snapshot.restricted_band
        if band:
            y0, y1 = band
            span = max(1e-6, layout.bottom - layout.top)
            trusted_top = top + (y0 - layout.top) / span * height
            trusted_bottom = top + (y1 - layout.top) / span * height
            if trusted_top > top + 1:
                tint_region(panel, (left, top, right, trusted_top), (18, 18, 19), 0.58)
            if trusted_bottom < bottom - 1:
                tint_region(panel, (left, trusted_bottom, right, bottom), (18, 18, 19), 0.58)
        # 预览里的黄色键床外框是调试用的（draw_overlay 画的）；合并视图本来已经不画它，
        # 这里再压一圈 4px 深色边，把可能残留的亮边和界面分隔线统一起来。
        cv2.rectangle(panel, (left, top), (left + width - 1, top + height - 1),
                      DIVIDER, 4)
        target = self.target_key()
        guide = self.keybed_guide()
        for key in (*layout.white_keys, *layout.black_keys):
            x0, y0, x1, y1 = self.renderer.key_rect(key, guide)
            bounds = (x0 + PANEL_X, y0 + self.panel_y, x1 + PANEL_X, y1 + self.panel_y)
            if active is not None and key.key_id == active:
                tint_region(panel, bounds, TAP, 0.30 + 0.40 * level, TAP, 2)
            elif target is not None and key.key_id == target:
                tint_region(panel, bounds, (166, 233, 112), 0.38, (166, 233, 112), 3)
            elif hover is not None and key.key_id == hover:
                tint_region(panel, bounds, HOVER, 0.16, HOVER, 2)
        return panel

    def status_detail(self, snapshot):
        """状态带右侧的分项读数：`[(文本, 颜色)]`，颜色 None 表示默认的 MUTED。

        单独成方法是为了能脱离渲染断言文案——无头像素里读不出字，而这条诊断恰恰是
        最容易被“看起来一直在用 3D”误导的地方。
        """
        if snapshot is None:
            return []
        if snapshot.preview is None:
            # 未标定/标定失败：把可读原因直接写在状态带里，别再让用户去右侧找小字。
            message = (self.camera_error or snapshot.message or "").split("；")[0][:36]
            return [(message, None)]
        key_name = self.renderer.names[snapshot.hover] if snapshot.hover is not None else "—"
        detail = [(f"落键 {key_name}", None)]
        if snapshot.depth_mm is not None:
            channel = "3D" if snapshot.depth_channel == "world" else "图像"
            detail.append((f"下压 {snapshot.depth_mm:.1f}mm（{channel}）", None))
        if snapshot.fps:
            detail.append((f"{snapshot.fps:.0f}fps", None))
        grade_text = grade_band_text(snapshot)
        if grade_text:
            # 第 15 轮：把"标定残差 0.36mm"这一个数字换成一句可操作的话。
            # 换而不是加，是因为状态带 684px 已经只剩 22px 余量（最满的一屏 520px）；
            # 这两条说的是同一件事（这次标定靠不靠谱），留旧的数字反而会误导——
            # 残差小不等于不会错键（同侧两角 p95 0.41mm 却成片错，见 quality_grade.py）。
            detail.append((grade_text, GRADE_COLORS.get(snapshot.calib_grade, None)))
        elif snapshot.reproj_mm is not None:
            detail.append((f"标定残差 {snapshot.reproj_mm:.2f}mm", None))
        # 3D 深度口径的**实际**使用率：门控拒掉就用不上世界坐标，会静默退回图像口径。
        # 低于 60% 说明这局大半时间在走图像口径，用 HOVER 色提醒（不是故障灯，是黄灯）。
        # 状态带总宽 684px，正文从 left+130 起、右侧留 12px，可用约 542px；
        # 机位仰角是一次性的标定事实，让位给这条实时诊断，不再占位。
        rate = snapshot.world_use_rate
        if rate is None:
            # 没有世界坐标，或读数已过期（手离开画面后滑窗停在旧数据上）：
            # 显示“—”而不是旧百分比，否则现场会把几秒前的读数当成此刻的状态。
            detail.append(("3D —", None))
        else:
            detail.append((f"3D {rate:.0%}", HOVER if rate < 0.60 else None))
        if snapshot.restricted_band and getattr(snapshot, "calib_grade", "") != POOR:
            # 宽度预算紧（含 3D 使用率后最坏情况只剩几 px），这里只留短标签：
            # “只认靠角标的一半”的完整解释由标定提示语给出（camera_play 的 message）。
            # `poor` 档的短串已经写着“仅半边”，同一件事不再说第二遍。
            detail.append(("半键盘", None))
        # 阴影否决层丢掉了多少次敲击（P2）。只在真的有否决时出现：0 的时候占位会挤掉
        # 上面几条更该看的读数；一旦出现就说明"你听见的音比判定器记的少"，
        # 这是那笔账唯一的可见处（解释见 src/core/vision/shadow_veto.py 模块头）。
        vetoed = int(getattr(snapshot, "vetoed", 0) or 0)
        if vetoed:
            detail.append((f"否决 {vetoed}", HOVER))
        return detail

    def coach_hint(self, snapshot) -> tuple[str, str] | None:
        """把“系统看到的现状”翻译成一句该做什么的话；没什么可说时返回 None。

        返回 `(文案, 级别)`，级别是 "info"/"warn"。纯函数：只看传入的快照，
        不读 self 的任何状态，所以能脱离渲染直接断言（无头像素里读不出中文）。

        规则按优先级**从“人不在”到“跟踪差”**排：
        1. 未标定 / 没有预览 → None（那种情况已经有标定提示，不抢）；
        2. `hand_age_s is None`：这一局从没见过手 → 让他把手放进画面；
        3. `hand_age_s > HAND_LOST_S`：刚才有手、现在走了 → 告诉他放回来；
        4. `world_use_rate < WORLD_USE_FLOOR`：手在，但 3D 口径大半被门控拒掉，
           真实原因是手掌角度（太侧/太斜）→ 让他摊平手掌；
        5. 其余情况保持沉默：一直弹得好好的，不该被提示打扰。
        第 2、3 条必须压过第 4 条：手都不在画面里，说“3D 不稳”是答非所问。
        """
        if snapshot is None or not snapshot.calibrated or snapshot.preview is None:
            return None
        age = getattr(snapshot, "hand_age_s", None)
        if age is None:
            return HINT_NO_HAND, "warn"
        if age > HAND_LOST_S:
            return HINT_HAND_LOST, "warn"
        rate = snapshot.world_use_rate
        if rate is not None and rate < WORLD_USE_FLOOR:
            return HINT_LOW_3D, "info"
        return None

    def draw_items(self, stage, items, x, baseline, size) -> int:
        """逐项画 `[(文本, 颜色)]`（而不是先 join 成一条），返回结束处的 x。

        逐项画是为了让单项（3D 使用率偏低）能单独换色；返回 x 便于测试断言
        一行文字有没有画出状态带的右边界。
        """
        separator = "   "
        for index, (text, color) in enumerate(items):
            if index:
                put_text(stage, separator, x, baseline, size, MUTED)
                x += text_width(separator, size)
            put_text(stage, text, x, baseline, size, color or MUTED)
            x += text_width(text, size)
        return x

    def draw_status_strip(self, stage):
        """合并视图下键盘下方的一条状态带（替代整块摄像头画面）。

        有 coach_hint 时**第一行只放那句提示**（warn 琥珀 / info 青），原来的数字
        细节整体压成第二行小字——46px 高的带子里两行 12~13px 的字刚好放得下
        （首行 y+4~y+17，次行 y+22~y+33），684px 宽也够（最满的一屏约 470px）。
        """
        left, top, right, bottom = self.keybed_rect()
        y = bottom + 8
        snapshot = self.camera.snapshot if self.camera else None
        cv2.rectangle(stage, (left, y), (right, y + STATUS_STRIP - 8), SURFACE, cv2.FILLED)
        cv2.rectangle(stage, (left, y), (right, y + STATUS_STRIP - 8), DIVIDER, 1)
        label = "纸键运行中"
        if snapshot is None:
            label = "纸键未开启"
        elif snapshot.preview is None:
            label = "等待角标入镜"
        detail = self.status_detail(snapshot)
        ab_active = perf_counter() - self.depth_note_at < 4.0
        if ab_active:
            ab = "图像口径（改动前）" if self.depth_ab == "image" else "3D 口径"
            label = f"F2 → {ab}"
        hint = self.coach_hint(snapshot)
        if hint is None:
            put_text(stage, label, left + 12, y + 25, .50, HOVER if ab_active else
                     TAP if snapshot else MUTED)
            self.draw_items(stage, detail, left + 130, y + 25, .48)
            return
        # 有提示：第一行说“该做什么”，读数让位到第二行。
        text, level = hint
        put_text(stage, text, left + 12, y + 17, .46, HINT_COLORS[level])
        self.draw_items(stage, [(label, None), *detail], left + 12, y + 33, .38)

    def sidebar_song_bounds(self, index):
        return sidebar_song_bounds(index)

    def sidebar_controls(self):
        """侧边栏里所有可点的矩形（模式 + 曲目 + 视图切换）。"""
        if self.page not in PLAY_PAGES:
            return ()
        return (*MODE_BUTTONS, *[sidebar_song_bounds(i) for i in range(len(self.songs))],
                VIEW_BUTTON)

    def click_sidebar(self, point) -> str | None:
        """处理侧边栏点击；返回动作名（方便测试），没点中返回 None。

        只改界面状态（模式/曲目/视图），**不碰摄像头**——切换曲目或模式时
        摄像头线程必须继续跑，这正是群里"回首页就关、重开又慢"的根因。
        """
        if self.page not in PLAY_PAGES or point is None:
            return None
        for bounds, (mode, _label) in zip(MODE_BUTTONS, MODE_LABELS):
            if contains(bounds, point):
                self.switch_mode(mode)
                return f"mode:{mode}"
        for index in range(len(self.songs)):
            if contains(sidebar_song_bounds(index), point):
                self.choose_song(index)
                return f"song:{index}"
        if contains(VIEW_BUTTON, point):
            self.view_mode = "split" if self.view_mode == "merged" else "merged"
            self.persist({"ui.view_mode": self.view_mode})
            return f"view:{self.view_mode}"
        return None

    def click_home(self, point) -> str | None:
        """主页 / 诊断页上的点击 → 动作名；没点中返回 None。

        抽成方法而不是写在 `run_game` 的闭包里，是为了让离屏测试能直接断言
        “点诊断会进页面、点返回会回家”，与 `click_sidebar` 同一个做法。
        """
        if self.page == "home":
            if contains(DIAG_BUTTON, point):
                self.enter("diagnostics")
                return "diagnostics"
            if contains(TEACH_BUTTON, point):
                self.open_library("teaching")
                return "teaching"
            if contains(PLAY_BUTTON, point):
                self.open_library("practice")
                return "practice"
            if contains(FREE_BUTTON, point):
                self.enter("free")
                return "free"
            return None
        if self.page == "diagnostics":
            if contains(HOME_BUTTON, point):
                self.enter("home")
                return "home"
            if contains(SAVE_SETTINGS_BUTTON, point):
                return self.save_settings_now()
            if contains(RESET_SETTINGS_BUTTON, point):
                return self.reset_settings_now()
            if contains(REFRESH_BUTTON, point):
                return "refresh" if self.selfcheck.start() else "busy"
            return None
        return None

    def hint_line_baseline(self) -> int:
        """键盘上方那行提示的基线 y（画在 panel 坐标系里）。

        练习页：成绩带的副标题行（`SCORE_TOP + 51`）右侧是空的——标题行右边有
        反馈文字、再上面一行是得分盒，只有这一行右半边一直空着；
        教学页：标题行（`renderer.frame` 把模式名画在 y=74）右侧同样空着。
        """
        return SCORE_TOP + 51 if self.page == "practice" else 74

    def draw_hint_line(self, panel, hint) -> int:
        """练习/教学页在键盘上方补一行同一句提示，右对齐到键床右边缘。

        状态带在画面最下方，人盯着琴键时容易看不到；键盘上方这一行是同一句话的
        “就近复述”。返回结束处的 x，测试用它断言没有越过键床右边缘。
        """
        text, level = hint
        size = .46
        x = self.renderer.right - text_width(text, size)
        put_text(panel, text, x, self.hint_line_baseline(), size, HINT_COLORS[level])
        return x + text_width(text, size)

    def draw_sidebar(self, stage):
        """播放页右侧常驻侧边栏：模式、曲目、视图切换。"""
        if self.page not in PLAY_PAGES:
            return
        put_text(stage, "模式", SIDEBAR_LEFT + 2, 292, .56, MUTED)
        for bounds, (mode, label) in zip(MODE_BUTTONS, MODE_LABELS):
            current = (mode == self.page) or (mode == self.lesson_mode and self.page != "free")
            hovered = contains(bounds, self.pointer)
            x0, y0, x1, y1 = bounds
            fill = (48, 47, 47) if hovered else (41, 40, 39) if current else SURFACE
            rounded_fill(stage, bounds, 6, DIVIDER)
            rounded_fill(stage, (x0 + 1, y0 + 1, x1 - 1, y1 - 1), 5, fill)
            put_text(stage, label, x0 + 10, y0 + 24, .48, TAP if current else WHITE)
        put_text(stage, "曲目", SIDEBAR_LEFT + 2, 458, .56, MUTED)
        active_title = self.practice.song.title if self.practice is not None else ""
        for index, song in enumerate(self.songs):
            bounds = sidebar_song_bounds(index)
            hovered = contains(bounds, self.pointer)
            current = song.title == active_title
            x0, y0, x1, y1 = bounds
            if hovered or current:
                rounded_fill(stage, bounds, 6, HOVER if hovered else SURFACE)
            put_text(stage, song.title, x0 + 10, y0 + 22, .44,
                     TAP if current else WHITE if hovered else MUTED)
        hovered = contains(VIEW_BUTTON, self.pointer)
        rounded_fill(stage, VIEW_BUTTON, 6, DIVIDER)
        rounded_fill(stage, (VIEW_BUTTON[0] + 1, VIEW_BUTTON[1] + 1,
                            VIEW_BUTTON[2] - 1, VIEW_BUTTON[3] - 1), 5,
                     (48, 47, 47) if hovered else SURFACE)
        label = "视图：合并" if self.view_mode == "merged" else "视图：分屏"
        put_text(stage, label, VIEW_BUTTON[0] + 10, VIEW_BUTTON[1] + 25, .46,
                 TAP if hovered else WHITE)

    def camera_preview_rect(self):
        """摄像头预览在 stage 上的目标矩形 (left, top, width, height)。

        左边界和宽度与键盘图形完全一致。CameraPlay 输出的预览已把键床
        重投影到画布左右边缘，所以两幅图的左右边框、同列琴键的横向位置都会重合。
        """
        left = PANEL_X + self.renderer.left
        width = self.renderer.right - self.renderer.left
        top = self.panel_y + self._content_bottom() + CAMERA_PREVIEW_GAP
        height = min(CAMERA_PREVIEW_HEIGHT, STAGE_HEIGHT - 8 - top)
        return left, top, width, max(1, height)

    def draw_camera(self, stage):
        snapshot = self.camera.snapshot if self.camera else None
        self.draw_button(stage, CAMERA_BUTTON, "关闭纸键" if self.camera else "开启纸键",
                         primary=self.camera is None, accent=self.camera is None)
        if self.camera is None:
            self.draw_button(stage, DEVICE_BUTTON, f"摄像头 {self.camera_index}")
        elif snapshot.preview is not None:
            self.draw_button(stage, CALIBRATE_BUTTON, "标定琴键")
        # 练习/教学结束时会显示成绩表或节拍分析，内容可能延伸到面板下半部，
        # 这时不画预览也不画状态带，避免把结果遮挡住。
        show_result = (self.page in ("practice", "teaching") and self.practice is not None
                       and self.practice.finished)
        if show_result:
            return
        if self.merged_active:
            # 合并视图下键盘本身就是摄像头画面，下方只留一条状态带。
            self.draw_status_strip(stage)
            return
        left, top, width, height = self.camera_preview_rect()
        if snapshot is not None and snapshot.preview is not None:
            # 摄像头画面铺满预留框，宽度与键盘一致
            preview = cv2.resize(snapshot.preview, (width, height),
                                 interpolation=cv2.INTER_AREA)
            stage[top:top+height, left:left+width] = preview
            cv2.rectangle(stage, (left - 1, top - 1), (left + width, top + height),
                          DIVIDER, 1, cv2.LINE_AA)
        else:
            # 未开启纸键时也保留这块位置（占位框），页面布局不会忽高忽低。
            rounded_fill(stage, (left, top, left + width, top + height), 10, (28, 28, 29))
            cv2.rectangle(stage, (left, top), (left + width, top + height),
                          DIVIDER, 1, cv2.LINE_AA)
            put_text(stage, "开启纸键后，这里实时显示琴键纸画面",
                     left + 18, top + 30, .58, MUTED)
        if snapshot is None or snapshot.preview is None:
            # 有预览时画面顶部已经画了红色提示条（_preview_notice），不再重复。
            text = snapshot.message if snapshot else self.camera_error or "A3琴键纸四角入镜"
            if self.camera and self.camera.stop_event.is_set():
                text = "正在关闭摄像头"
            for index, line in enumerate(wrap(text, width=28)[:2]):
                put_text(stage, line, left + 2, top + height + 26 + 22 * index, .46, MUTED)

    def poll_camera(self):
        """取出摄像头线程产出的敲击；页面切换不停线程。"""
        camera = self.camera
        if camera is None:
            return
        if not camera.thread.is_alive():
            self.camera_error = camera.snapshot.message if camera.snapshot.failed else ""
            self.camera = None
            return
        while True:
            try:
                event = camera.taps.get_nowait()
            except Empty:
                break
            if not camera.stop_event.is_set():
                self.accept_tap(event, camera=True)

    def switch_mode(self, mode):
        """侧边栏切模式：不离开播放页，也不重启摄像头。"""
        self.lesson_mode = mode
        self.persist({"last.mode": mode})
        if mode == "free":
            self.enter("free")
            return
        if self.page == mode and self.practice is not None:
            return
        index = 0
        if self.practice is not None:
            index = next((i for i, song in enumerate(self.songs)
                          if song.title == self.practice.song.title), 0)
        self.choose_song(index)

    def move_song_focus(self, direction):
        if not self.songs:
            return
        if self.focus_index is None or self.focus_index == 0:
            self.focus_index = 1
            return
        index = self.focus_index - 1
        if direction == "left" and index % 2:
            index -= 1
        elif direction == "right" and index % 2 == 0 and index + 1 < len(self.songs):
            index += 1
        elif direction == "up" and index >= 2:
            index -= 2
        elif direction == "down" and index + 2 < len(self.songs):
            index += 2
        self.focus_index = index + 1

    def _content_bottom(self) -> int:
        """键盘面板里“真正有内容”的底部，用来决定下方还能放什么。

        renderer.bottom 只是琴键下沿；下面还有进度线/提示文字：
        - 练习页成绩条把键盘整体下移 SCORE_HEIGHT，且提示文字已关闭；
        - 教学页在琴键下方还有一行“弹亮起的 xx”的指引用文字；
        - 自由页只有一行快捷键提示。
        合并视图下键盘下方只留一条状态带，所以内容底部就是键床下沿 + 状态带。
        """
        guide = self.keybed_guide()
        if self.merged_active:
            return self.renderer.bottom + guide + STATUS_STRIP
        if self.page == "practice":
            return self.renderer.bottom + SCORE_HEIGHT
        if self.page == "teaching":
            return self.renderer.bottom + 100
        return self.renderer.bottom + 75

    @property
    def panel_y(self):
        """键盘面板的纵向起点：把“面板内容 + 摄像头预览”作为一个整体居中。

        上下留白对称，避免上半太空、下半挤成一团；预览始终紧贴面板内容
        下方，不再在键盘和画面之间留出一条莫名其妙的空白带。
        """
        visible = self._content_bottom()
        if not self.merged_active:
            visible += CAMERA_PREVIEW_GAP + CAMERA_PREVIEW_HEIGHT
        return max(0, (STAGE_HEIGHT - visible) // 2)

    def key_under_pointer(self):
        if self.pointer is None:
            return None
        x, y = self.pointer
        guide = SCORE_HEIGHT if self.page == "practice" else 0
        return self.renderer.key_at_pixel(x - PANEL_X, y - self.panel_y - guide)

    def hover_key(self):
        """主键盘当前要高亮的键：相机指尖优先，没有手时退回鼠标。

        旧版 frame() 只调用 key_under_pointer()，相机链路算出的 hover 只画在
        145px 的缩略预览里，主键盘永远不亮——这是“标定成功但没有高亮”的直接断点。
        """
        hover = self.key_under_pointer()
        if self.camera is not None:
            snapshot = self.camera.snapshot
            if snapshot is not None and snapshot.hover is not None:
                hover = snapshot.hover
        return hover

    def play_camera_note(self, key_id, velocity=1.0) -> None:
        """摄像头敲击的最终发声入口：统一走界面线程已有的 PianoSound。

        这样摄像头模式不再和界面共用两条 sounddevice 流抢设备；即使音频流
        异常，也只会表现为“没声音”，不会连累识别、预览和事件。
        """
        self.sound.play(int(key_id))
        if self.debug_taps:
            stream = getattr(self.sound, "stream", None)
            print(f"[audio] PianoSound.play key={key_id} "
                  f"stream={'open' if stream is not None else 'CLOSED'} "
                  f"error={getattr(self.sound, 'error', False)}", flush=True)

    def accept_tap(self, event: TapEvent, *, camera=False) -> None:
        if self.page not in ("free", "practice", "teaching"):
            return
        # 对齐进行中只收**摄像头**来的敲击：`event.ts` 是"敲击被系统记下的时刻"，
        # 正是要和嘀声时刻相减的那个数（摄像头线程已把它回推到落指那一帧）。
        # 鼠标/键盘那条链路几乎没有延迟，混进来只会把这个数字冲淡。
        if camera and self.latency is not None:
            self.latency.collect(event.ts * 1000.0)
        if self.practice is not None:
            if self.practice.finished:
                return
            score_before = self.practice.score if isinstance(self.practice, PracticeRound) else None
            self.practice.tap(event)
            if score_before is not None and self.practice.score > score_before:
                self.score_at = perf_counter()
            # 弹对**最后一个音**就是这一局的结算点：成绩历史在这里落地（不是画的时候）。
            self.settle_practice()
        self.last_tap = event
        self.flash_at = perf_counter()
        if not camera:
            if self.camera is None:
                self.sound.play(event.key_id)
            elif self.camera.thread.is_alive() and not self.camera.stop_event.is_set():
                self.camera.commands.put(("play", event.key_id))

    def frame(self, now, viewport=None):
        self.frame_time = now
        if self.page == "home":
            return self.home(viewport.width, viewport.height) if viewport else self.home()
        if self.page == "library":
            return self.library()
        if self.page == "diagnostics":
            return self.diagnostics_frame()

        self._expire_notice(now)
        self.advance_latency(now)
        self.advance_metronome(now)
        panel_y = self.panel_y
        # 相机链路算出的指尖落键要回传给主键盘高亮（见 hover_key）。
        hover = self.hover_key()
        active, level = None, 0.0
        if self.last_tap is not None:
            age = now - self.flash_at
            if 0 <= age < FLASH_SECONDS:
                active = self.last_tap.key_id
                level = (1 - age / FLASH_SECONDS) ** 1.4

        if self.page == "practice":
            score_age = None if self.score_at is None else max(0, now - self.score_at)
            panel = practice_frame(self.renderer, self.practice, hover, active, level,
                                   self.renderer.shortcuts, score_age,
                                   notice=self.latency_notice(),
                                   history=self.score_history())
        elif self.page == "teaching":
            panel = teaching_frame(self.renderer, self.practice, hover, active, level,
                                   hint=not self.merged_active)
        else:
            panel = self.renderer.frame(0, 0, active, hover, level,
                                        shortcuts=self.renderer.shortcuts,
                                        footer=not self.merged_active)

        # 练习/教学页：状态带之外，在键盘上方再复述一次同一句提示。
        # 成绩表/节拍分析整页是另一套排版，那两屏不叠提示；
        # 对齐节拍的结果已经占了同一块位置，这时让位给它（它是有时效的主动操作结果）。
        if (self.page in ("practice", "teaching") and self.practice is not None
                and not self.practice.finished and not self.latency_notice()):
            hint = self.coach_hint(self.camera.snapshot if self.camera else None)
            if hint is not None:
                self.draw_hint_line(panel, hint)

        stage = self.background.copy()
        height = panel.shape[0]
        stage[panel_y:panel_y + height, PANEL_X:PANEL_X + WIDTH] = panel
        show_result = (self.page in ("practice", "teaching") and self.practice is not None
                       and self.practice.finished)
        # 合并视图：把摄像头拍到的纸键盘贴进键床位置，并在上面画反馈。
        # 这样屏幕上只有一套键盘（拍照的那套），不再“上面矢量、下面照片”并排两套。
        if self.merged_active and not show_result:
            self.merge_camera(stage, hover, active, level)
        back_label = "返回选曲" if self.practice is not None else "返回主页"
        self.draw_button(stage, HOME_BUTTON, back_label)
        if self.page == "practice":
            title = "再弹一次" if self.practice.finished else "结束练习"
            self.draw_button(stage, ROUND_BUTTON, title, primary=True)
            if not self.practice.finished:
                self.draw_button(stage, SKIP_BUTTON, "跳过此音")
                self.draw_button(stage, ALIGN_BUTTON, "对齐节拍")
                self.draw_practice_tools(stage, now)
        elif self.page == "teaching":
            title = "再学一次" if self.practice.finished else "从头练习"
            self.draw_button(stage, ROUND_BUTTON, title, primary=True)
        self.draw_camera(stage)
        self.draw_sidebar(stage)
        if self.camera is None and self.sound.error:
            put_text(stage, "音频输出不可用", 20, 777, .52, TAP)
        return stage


def run_game(renderer, initial_page="home", fullscreen=False, *, config,
             headless: bool = False, frames: int | None = None):
    if sys.platform == "win32":
        from ctypes import c_void_p, windll

        # Ask Windows to present our canvas in device pixels on scaled displays.
        set_dpi_context = getattr(windll.user32, "SetProcessDpiAwarenessContext", None)
        if set_dpi_context is not None:
            set_dpi_context(c_void_p(-4))
    root = tk.Tk()
    if headless:
        # 无头自检：窗口不显示，只把真实的 Tk 渲染/贴图/事件循环跑一遍。
        root.withdraw()
    root.title("虚拟钢琴")
    initial_width, initial_height = initial_window(root.winfo_screenwidth(),
                                                   root.winfo_screenheight())
    root.geometry(f"{initial_width}x{initial_height}")
    # 系统级下限只挡"完全没法交互"的尺寸（再小连放大窗口的把手都找不到）；
    # 真正防止"渲染成碎片"的是 `layout_guard`：900×600 以下只画一句提示。
    root.minsize(560, 410)
    canvas = tk.Canvas(root, background="#191818", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)
    backdrop = PianoBackdrop()
    backdrop_id = canvas.create_image(0, 0, anchor="nw", state="disabled")
    image_id = canvas.create_image(0, 0, anchor="nw")
    sound = PianoSound(renderer.names)
    # 用户设置：出厂值（dev.json）打底、config/user.json 覆盖。没有这个文件时
    # 读到的东西与接入设置之前逐位一致——`factory_settings` 就是原来那几个值。
    # 只有这里传 settings_root：其它地方一律不落盘（见 GameView.__init__）。
    settings = user_settings.load(ROOT, defaults=factory_settings(config))
    view = GameView(renderer, sound, initial_page, config=config,
                    settings=settings, settings_root=ROOT)
    view.debug_taps = bool(config.get("debug_taps", False))
    view.fullscreen = fullscreen
    root.attributes("-fullscreen", fullscreen)
    viewport = Viewport.fit(1, 1)
    image = None
    backdrop_image = None
    backdrop_size = None
    next_frame = None
    pressed_keys = set()
    view.camera_index = config["camera"]["index"]
    key_ids = {letter.lower(): index for index, letter in enumerate(renderer.shortcuts)}

    def toggle_fullscreen(_event=None):
        view.fullscreen = not view.fullscreen
        view.pointer = None
        root.attributes("-fullscreen", view.fullscreen)
        return "break"

    def motion(event):
        # 太小（只画提示）或还没布局完时不映射坐标：那一屏没有布局，
        # 映射出来的点会落在旧 viewport 上，变成“看不见却能点”。
        view.pointer = (viewport.point(event.x, event.y)
                        if view.layout_guard == "draw" else None)
        clickable = any(contains(bounds, view.pointer) for bounds in view.controls())
        canvas.configure(cursor="hand2" if clickable else "")

    def leave(_event):
        view.pointer = None

    def press_button(event):
        motion(event)
        view.focus_index = None
        bounds = next((bounds for bounds in view.controls() if contains(bounds, view.pointer)), None)
        if bounds is not None:
            view.button_motion = ButtonMotion(bounds, "mouse")
            return
        view.button_motion = None
        activate_at_pointer()

    def release_button(event):
        motion(event)
        motion_state = view.button_motion
        if motion_state is not None and motion_state.trigger == "mouse":
            release_motion(motion_state, contains(motion_state.bounds, view.pointer))

    def release_motion(motion_state, activate):
        if motion_state.released_at is not None:
            return
        motion_state.released_at = perf_counter()
        if not activate:
            return
        controls = view.controls()

        def activate_after_rebound():
            if view.button_motion is not motion_state or view.controls() != controls:
                return
            left, top, right, bottom = motion_state.bounds
            pointer, page, was_fullscreen = view.pointer, view.page, view.fullscreen
            view.pointer = ((left + right) // 2, (top + bottom) // 2)
            activate_at_pointer()
            if view.page == page and view.fullscreen == was_fullscreen:
                view.pointer = pointer
            else:
                view.pointer = None

        root.after(BUTTON_ACTIVATE_MS, activate_after_rebound)

    def toggle_camera():
        if view.camera is not None:
            view.camera.stop_event.set()
            return
        model = ROOT / "models" / "hand_landmarker.task"
        if not model.is_file():
            view.camera_error = "缺少手部模型，请运行 python -m scripts.fetch_models"
            return
        view.camera_error = ""
        camera_config = dict(config["camera"], index=view.camera_index)
        # 关键：不再关闭界面音频流，也不再在摄像头线程里另开一条声卡流。
        # 摄像头音符通过 on_note 回调复用同一个 PianoSound，避免两条流抢设备
        # 导致“偶尔有声、经常完全无声”。
        if view.debug_taps:
            print(f"[audio] 开启纸键：PianoSound stream="
                  f"{'open' if view.sound.stream is not None else 'CLOSED'} "
                  f"error={view.sound.error}", flush=True)
        view.camera = CameraPlay(dict(config, camera=camera_config), model,
                                 on_note=view.play_camera_note)
        # 关掉纸键再打开不该丢掉刚对齐的结果：新线程按它自己的 offset 建会话。
        view.camera.apply_offset(view.offset_ms)
        # 合并视图下不画调试用的键床外框（那圈亮黄边会顶在主键盘边缘上）。
        view.camera.show_keybed_outline = (view.view_mode == "split")
        view.camera.thread.start()

    def activate_at_pointer():
        now = perf_counter()
        if view.page == "library":
            if contains(HOME_BUTTON, view.pointer):
                view.enter("home")
                return
            index = view.song_at(view.pointer)
            if index is not None:
                view.choose_song(index)
                # 摄像头已经在跑就别再问一次：直接接着用，省掉重开与重识别的等待。
                if view.camera is None and messagebox.askyesno(
                    title="选择演奏方式",
                    message=f"《{view.practice.song.title}》\n\n是否开启摄像头，使用纸键演奏？",
                    detail="选「是」后，请让琴键纸四个角标入镜，再点击「标定琴键」。"
                           "\n选「否」可直接用键盘或鼠标演奏。",
                    default=messagebox.NO,
                    parent=root,
                ):
                    toggle_camera()
            return
        if view.page in PLAY_PAGES:
            # 侧边栏优先：它和其余按钮不重叠。逻辑在 GameView.click_sidebar 里，
            # 这样离屏测试能直接验证"点了侧边栏会发生什么"。
            if view.click_sidebar(view.pointer) is not None:
                return
        if view.page == "diagnostics":
            # 诊断页只有两个按钮（返回主页 / 重新检查），逻辑同样在 GameView 里。
            view.click_home(view.pointer)
            return
        if view.page != "home":
            if contains(HOME_BUTTON, view.pointer):
                view.enter(view.back_target())
            elif contains(CAMERA_BUTTON, view.pointer):
                toggle_camera()
            elif view.camera is not None and contains(CALIBRATE_BUTTON, view.pointer):
                if view.camera.snapshot.preview is not None:
                    view.camera.commands.put(("calibrate", None))
            elif view.camera is None and contains(DEVICE_BUTTON, view.pointer):
                view.camera_index = (view.camera_index + 1) % 10
            elif view.page == "practice" and contains(ROUND_BUTTON, view.pointer):
                if view.practice.finished:
                    view.restart_practice()
                else:
                    view.finish_practice()
            elif view.page == "teaching" and contains(ROUND_BUTTON, view.pointer):
                view.restart_practice()
            elif view.page == "practice" and contains(SKIP_BUTTON, view.pointer):
                view.skip_note()
            elif view.page == "practice" and contains(ALIGN_BUTTON, view.pointer):
                view.start_latency_check(now)
            elif view.click_practice_tools(view.pointer, now) is not None:
                pass
            else:
                key_id = view.key_under_pointer()
                if key_id is not None:
                    view.accept_tap(TapEvent(now, 1, key_id, .65, 1.0))
            return
        view.click_home(view.pointer)

    def key_press(event):
        now = perf_counter()
        key = event.keysym.lower()
        if view.page == "library" and key in ("left", "right", "up", "down"):
            view.move_song_focus(key)
            return "break"
        if key in ("tab", "iso_left_tab"):
            controls = view.controls()
            backwards = key == "iso_left_tab" or bool(event.state & 1)
            if view.focus_index is None:
                view.focus_index = len(controls) - 1 if backwards else 0
            else:
                step = -1 if backwards else 1
                view.focus_index = (view.focus_index + step) % len(controls)
            return "break"
        if key in ("return", "space") and view.focus_index is not None:
            controls = view.controls()
            bounds = controls[view.focus_index % len(controls)]
            if key not in pressed_keys:
                pressed_keys.add(key)
                view.button_motion = ButtonMotion(bounds, key)
            return "break"
        if key == "escape":
            view.button_motion = None
            action = escape_action(view.page, fullscreen=view.fullscreen)
            if action == "fullscreen":
                toggle_fullscreen()
            elif action == "back":
                view.enter(view.back_target())
            else:
                root.destroy()
        elif view.page == "home" and key in ("return", "space"):
            view.open_library("teaching")
        elif view.practice is not None and key == "return" and view.practice.finished:
            view.restart_practice()
        elif key in key_ids and key not in pressed_keys:
            pressed_keys.add(key)
            view.accept_tap(TapEvent(now, 1, key_ids[key], .65, 1.0))

    def key_release(event):
        key = event.keysym.lower()
        pressed_keys.discard(key)
        motion_state = view.button_motion
        if motion_state is not None and motion_state.trigger == key:
            release_motion(motion_state, True)

    def clear_pressed(_event):
        pressed_keys.clear()
        view.button_motion = None

    tick_count = 0

    def tick():
        nonlocal viewport, image, next_frame, backdrop_image, backdrop_size, tick_count
        if frames is not None:
            tick_count += 1
            if tick_count > frames:
                root.destroy()
                return
        view.poll_camera()
        size = canvas.winfo_width(), canvas.winfo_height()
        guard = layout_guard(*size)
        view.layout_guard = guard
        if guard == "skip":
            # 窗口还没布局完（或小到无法绘制）：什么都不画，下一帧再看。
            next_frame = root.after(24, tick)
            return
        viewport = Viewport.fit(*size)
        if size != backdrop_size:
            backdrop_size = size
            background = backdrop.for_size(*size)
            if background is not None:
                backdrop_image = ImageTk.PhotoImage(background)
                canvas.itemconfigure(backdrop_id, image=backdrop_image)
        if guard == "hint":
            # 窗口太小：整页缩下去只会是一堆碎片，所以只画一句提示。
            # 指针也清掉——这一屏没有布局，任何可点区域都是猜的坐标。
            view.pointer = None
            scaled = too_small_frame(*size)
            origin = (0, 0)
        else:
            frame = view.frame(perf_counter(), viewport)
            if view.focus_index is not None and view.page != "home":
                controls = view.controls()
                view.focus_index %= len(controls)
                left, top, right, bottom = controls[view.focus_index]
                cv2.rectangle(frame, (left - 4, top - 4), (right + 4, bottom + 4),
                              HOVER, 2, cv2.LINE_AA)
            if frame.shape[:2] == (viewport.height, viewport.width):
                scaled = frame
            else:
                interpolation = (cv2.INTER_AREA if viewport.width < STAGE_WIDTH
                                 else cv2.INTER_CUBIC)
                scaled = cv2.resize(frame, (viewport.width, viewport.height),
                                    interpolation=interpolation)
            origin = (viewport.x, viewport.y)
        if backdrop_image is None:
            pixels = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)
        else:
            pixels = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGBA)
            pixels[:, :, 3] = cv2.bitwise_not(cv2.inRange(scaled, APP_BACKGROUND, APP_BACKGROUND))
        image = ImageTk.PhotoImage(Image.fromarray(pixels))
        canvas.coords(image_id, *origin)
        canvas.itemconfigure(image_id, image=image)
        next_frame = root.after(24, tick)

    def cancel_frame(event):
        if event.widget is root and next_frame is not None:
            root.after_cancel(next_frame)

    canvas.bind("<Motion>", motion)
    canvas.bind("<Leave>", leave)
    canvas.bind("<ButtonPress-1>", press_button)
    canvas.bind("<ButtonRelease-1>", release_button)
    root.bind("<F11>", toggle_fullscreen)
    root.bind("<F2>", lambda _event: view.toggle_depth_source())
    root.bind("<KeyPress>", key_press)
    root.bind("<KeyRelease>", key_release)
    root.bind("<FocusOut>", clear_pressed)
    root.bind("<Destroy>", cancel_frame)
    next_frame = root.after_idle(tick)
    try:
        root.mainloop()
    finally:
        if view.camera is not None:
            view.camera.stop_event.set()
            view.camera.thread.join(timeout=4.0)
        view.sound.close()
