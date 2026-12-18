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
from src.app.camera_play import CAMERA_PREVIEW_SIZE, PREVIEW_SIDE_PX, CameraPlay
from src.app.print_guide import show_print_guide
from src.app.practice import SCORE_HEIGHT, SONGS, PracticeRound, practice_frame
from src.app.render import (
    APP_BACKGROUND, DIVIDER, HOVER, MUTED, SURFACE, TAP, WHITE, WIDTH, put_text,
)
from src.app.sound import PianoSound
from src.app.teaching import TeachingRound, teaching_frame
from src.core.types import TapEvent

# 舞台加高到 1024：摄像头预览加到 684×405（键床上下各多留 65mm 显示手背）后，
# 练习页仍能完整放下
# “成绩条 + 键盘 + 预览”，上下留白也保持对称，不溢出、不遮挡。
STAGE_WIDTH, STAGE_HEIGHT = 1120, 1024
PANEL_X = (STAGE_WIDTH - WIDTH) // 2
# 主页在 1024 高的舞台上重新垂直居中（原设计按 820 高排版），上下留白对称。
TEACH_BUTTON = (72, 434, 464, 516)
PLAY_BUTTON = (72, 528, 464, 610)
FREE_BUTTON = (72, 622, 464, 704)
MENU_CAMERA = (72, 812, 460, 868)
CAMERA_BUTTON = (965, 94, 1093, 141)
CALIBRATE_BUTTON = (965, 149, 1093, 196)
DEVICE_BUTTON = (965, 204, 1093, 251)
PLAY_PAGES = ("free", "practice", "teaching")
HOME_BUTTON = (20, 35, 148, 82)
ROUND_BUTTON = (965, 35, 1093, 82)
SKIP_BUTTON = (20, 94, 148, 141)
SONG_BUTTONS = tuple((72 + (i % 2) * 500, 350 + (i // 2) * 112,
                      548 + (i % 2) * 500, 447 + (i // 2) * 112) for i in range(len(SONGS)))
FLASH_SECONDS = .38
SHEET = (20, 165, 148, 212)
METRO = (20, 276, 148, 323)
SLOW = (20, 374, 78, 418)
FAST = (90, 374, 148, 418)
TRACK = (462, 832)

# 摄像头画面放在键盘正下方：高度取预览画布高度；宽度还包含左右手部活动边距。
CAMERA_PREVIEW_GAP = 10
CAMERA_PREVIEW_HEIGHT = CAMERA_PREVIEW_SIZE[1]
PRESSED_SCALE = .94
SPRING_STIFFNESS = 260
SPRING_DAMPING = 12
SPRING_SETTLE_SECONDS = .80
BUTTON_ACTIVATE_MS = 210
MENU_SURFACE = (30, 30, 31)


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


def contains(bounds: tuple[int, int, int, int], point: tuple[int, int] | None) -> bool:
    return point is not None and bounds[0] <= point[0] <= bounds[2] and bounds[1] <= point[1] <= bounds[3]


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
    def __init__(self, renderer, sound, initial_page: str):
        self.renderer = renderer
        self.flashes = {}
        self.bpm = 80
        self.ticking = False
        self.dragging = False
        self.sound = sound
        self.songs = tuple(song for song in SONGS if max(song.pitches) < len(renderer.names))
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
        self.flash_at = 0.0
        self.show_latency = False
        self.debug_taps = False  # 由 run_game 按 config.debug_taps 打开链路日志
        self.background = np.full((STAGE_HEIGHT, STAGE_WIDTH, 3), APP_BACKGROUND, dtype=np.uint8)

    def button_scale(self, bounds):
        motion = self.button_motion
        return motion.scale_at(self.frame_time) if motion and motion.bounds == bounds else 1.0

    def draw_button(self, frame, bounds, title, detail="", *, primary=False, accent=False):
        draw_button(frame, bounds, title, detail, self.pointer, primary,
                    self.button_scale(bounds), accent=accent)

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
        put_text(frame, "F1   打印纸键盘", round(72 * sx), round(765 * sy), .66 * sy, WHITE)
        self.draw_menu_camera(frame, sx, sy)
        if self.sound.error:
            put_text(frame, "音频输出不可用，请检查扬声器。", round(72 * sx), round(886 * sy), .58 * sy, TAP)
        return frame

    def draw_menu_camera(self, frame, sx=1, sy=1):
        if self.camera is None:
            return
        x, y, right, bottom = MENU_CAMERA
        hovered = contains(MENU_CAMERA, self.pointer) or self.focus_index == len(self.controls()) - 1
        rounded_fill(frame, (round(x*sx), round(y*sy), round(right*sx), round(bottom*sy)),
                     max(1, round(10*sy)), HOVER if hovered else SURFACE)
        status = "已标定" if self.camera.snapshot.calibrated else "待标定"
        title = "正在关闭摄像头" if self.camera.stop_event.is_set() else f"摄像头已开启 · {status}     关闭纸键"
        put_text(frame, title, round((x+12)*sx), round((y+36)*sy), .62*sy, WHITE)

    def enter(self, page):
        if self.camera is not None:
            self.camera.set_playing(page in PLAY_PAGES, single_note=page in ("teaching", "practice"))
        self.flashes.clear()
        self.ticking = self.dragging = False
        if self.sound is not None:
            self.sound.metro = (0,4)
        self.page = page
        self.focus_index = None
        self.button_motion = None
        self.last_tap = None
        self.score_at = None
        self.practice = None

    def choose_song(self, index):
        self.enter(self.lesson_mode)
        song = self.songs[index]
        self.practice = TeachingRound(song) if self.lesson_mode == "teaching" else PracticeRound(song)

    def open_library(self, mode):
        self.lesson_mode = mode
        self.enter("library")

    def restart_practice(self):
        self.last_tap = None
        self.score_at = None
        self.flashes.clear()
        self.practice.restart()
        if self.camera is not None:
            self.camera.set_playing(True)

    def library(self):
        frame = self.background.copy()
        self.draw_button(frame, HOME_BUTTON, "返回主页")
        label = "跟灯教学" if self.lesson_mode == "teaching" else "看谱练习"
        put_text(frame, "选择曲目", 72, 275, 1.95, WHITE, serif=True)
        put_text(frame, label, 74, 313, .62, MUTED)
        for bounds, song in zip(SONG_BUTTONS, self.songs):
            self.draw_button(frame, bounds, song.title, f"{len(song.pitches)} 音")
        self.draw_menu_camera(frame)
        put_text(frame, "方向键选曲   回车开始   Esc 返回", 72, 915, .53, MUTED)
        return frame

    def controls(self):
        if self.page == "home":
            return (TEACH_BUTTON, PLAY_BUTTON, FREE_BUTTON) + ((MENU_CAMERA,) if self.camera else ())
        if self.page == "library":
            return (HOME_BUTTON, *SONG_BUTTONS[:len(self.songs)]) + ((MENU_CAMERA,) if self.camera else ())
        if self.page == "practice" and not self.practice.finished:
            return (HOME_BUTTON, SKIP_BUTTON, ROUND_BUTTON, *self.camera_controls())
        if self.practice is not None:
            return (HOME_BUTTON, ROUND_BUTTON, *self.camera_controls())
        return (HOME_BUTTON, *self.camera_controls())

    def camera_controls(self):
        extra = (METRO, SLOW, FAST)
        if self.practice is not None:
            if self.practice.finished:
                return (SLOW, FAST) + self._camera_buttons()
            extra += (SHEET,)
        return extra + self._camera_buttons()

    def _camera_buttons(self):
        if self.camera is None:
            return CAMERA_BUTTON, DEVICE_BUTTON
        snapshot = self.camera.snapshot
        return (CAMERA_BUTTON, CALIBRATE_BUTTON) if snapshot.preview is not None else (CAMERA_BUTTON,)

    def camera_preview_rect(self):
        """摄像头预览在 stage 上的目标矩形 (left, top, width, height)。

        预览框比主键盘向左右各多 PREVIEW_SIDE_PX，用来容纳 C4 左侧的拇指和
        最右侧的小指。预览内部的键床从 PREVIEW_SIDE_PX 开始，因此偏移相同
        边距后，键床左右边框和每一列琴键仍与主键盘严格重合。
        """
        left = PANEL_X + self.renderer.left - PREVIEW_SIDE_PX
        width = self.renderer.right - self.renderer.left + 2 * PREVIEW_SIDE_PX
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
            self.draw_button(stage, CALIBRATE_BUTTON, "重新标定" if snapshot.calibrated else "标定琴键")
        # 练习/教学结束时会显示成绩表或节拍分析，内容可能延伸到面板下半部，
        # 这时不画预览，避免把结果遮挡住。
        show_result = (self.page in ("practice", "teaching") and self.practice is not None
                       and self.practice.finished)
        if not show_result:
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
        text = snapshot.message if snapshot else self.camera_error or "A3琴键纸四角入镜"
        if snapshot and snapshot.confirmation:
            put_text(stage, snapshot.confirmation, 959, 395, .46, WHITE)
        if self.camera and self.camera.stop_event.is_set():
            text = "正在关闭摄像头"
        for index, line in enumerate(wrap(text, width=11)[:12]):
            put_text(stage, line, 959, 441 + 22 * index, .44, MUTED)

    def move_song_focus(self, direction):
        if not self.songs:
            return
        if self.focus_index is None or not 1 <= self.focus_index <= len(self.songs):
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
        """键盘面板里“真正有内容”的底部，用来决定预览贴多近。

        renderer.bottom 只是琴键下沿；下面还有进度线/提示文字：
        - 练习页成绩条把键盘整体下移 SCORE_HEIGHT，且提示文字已关闭；
        - 教学页在琴键下方还有一行“弹亮起的 xx”的指引用文字；
        - 自由页只有一行快捷键提示。
        """
        if self.page in ("practice", "teaching"):
            return self.renderer.bottom + SCORE_HEIGHT
        return self.renderer.bottom + 75

    @property
    def panel_y(self):
        """键盘面板的纵向起点：把“面板内容 + 摄像头预览”作为一个整体居中。

        上下留白对称，避免上半太空、下半挤成一团；预览始终紧贴面板内容
        下方，不再在键盘和画面之间留出一条莫名其妙的空白带。
        """
        visible = self._content_bottom() + CAMERA_PREVIEW_GAP + CAMERA_PREVIEW_HEIGHT
        return max(0, (STAGE_HEIGHT - visible) // 2)

    def key_under_pointer(self):
        if self.pointer is None:
            return None
        x, y = self.pointer
        guide = SCORE_HEIGHT if self.page in ("practice","teaching") else 0
        return self.renderer.key_at_pixel(x - PANEL_X, y - self.panel_y - guide)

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
        good = True
        if self.practice is not None:
            if self.practice.finished:
                return
            score_before = self.practice.score if isinstance(self.practice, PracticeRound) else None
            good = event.key_id == self.practice.song.pitches[self.practice.index]
            self.practice.tap(event)
            if score_before is not None and self.practice.score > score_before:
                self.score_at = perf_counter()
        from src.app.sheet import GREEN, RED
        self.flashes[event.key_id] = (perf_counter(), GREEN if good else RED)
        self.last_tap = event
        self.flash_at = perf_counter()
        if not camera:
            # 键鼠不排队等待下一帧摄像头。纸键由 _NoteSink 直接发声，不能再播一次。
            self.sound.play(event.key_id)
            if self.camera is not None:
                self.camera.commands.put(("note_played", None))

    def draw_latency(self, stage):
        """最近一次测量；输出设备的报告值并非麦克风实测延迟。"""
        def ms(value):
            return "—" if value is None else f"{value:.1f} ms"

        rows = [("输出接口", self.sound.backend or "不可用"),
                ("设备报告", ms(self.sound.output_ms)),
                ("等候混音", ms(self.sound.queue_ms))]
        if self.camera is not None:
            snap = self.camera.snapshot
            rows.extend([("每秒帧数", f"{snap.fps:.1f}"),
                         ("取帧等待", ms(snap.frame_age_ms)),
                         ("手部识别", ms(snap.inference_ms)),
                         ("按键确认", ms(snap.decision_ms)),
                         ("触键 CNN", snap.contact_status),
                         (f"推理 {snap.contact_count} 次", ms(snap.contact_ms))])
        for i, (label, value) in enumerate(rows):
            y = 476 + 60 * i
            put_text(stage, label, 22, y, .48, MUTED)
            put_text(stage, value.removeprefix("Windows "), 22, y+25, .54, WHITE)

    def pages(self):
        size = len(self.practice.song.pitches) - int(self.page=="teaching")
        return max(1,(size+15)//16)

    def update_clock(self):
        song = self.practice.song if self.practice else None
        beats = (2 if song.unit == 8 else song.meter) if song else 4
        self.sound.metro = (self.bpm if self.ticking else 0, beats)

    def slider_hit(self):
        if self.page not in PLAY_PAGES or (self.practice and self.practice.finished):
            return False
        y = self.panel_y + 104
        return contains((386,y-15,908,y+15),self.pointer)

    def slide(self):
        if self.pointer is None:
            return
        lo,hi = TRACK
        octave = min(6,max(1,1+round((self.pointer[0]-lo)*5/(hi-lo))))
        if octave != self.renderer.octave:
            self.renderer.octave = octave
            names = [n[:-1]+str(octave+i//12) for i,n in enumerate(self.renderer.names)]
            self.sound.transpose(names)

    def toolbar(self, stage):
        from src.app.sheet import BLUE
        r = self.renderer
        if self.practice:
            self.draw_button(stage,SHEET,"换简谱" if r.staff else "换五线谱")
        self.draw_button(stage,METRO,"停止节拍" if self.ticking else "开节拍器",primary=self.ticking)
        put_text(stage,f"{self.bpm} BPM",29,357,.64,WHITE,2)
        self.draw_button(stage,SLOW,"-")
        self.draw_button(stage,FAST,"+")
        y = self.panel_y+104
        put_text(stage,f"音域  C{r.octave} - C{r.octave+2}",218,y+6,.53,WHITE)
        lo,hi = TRACK
        # Two-octave window sliding over seven keyboard octaves.
        for i in range(49):
            x = lo-74+round(i*74/7)
            selected = 7*(r.octave-1)<=i<7*(r.octave+1)
            cv2.rectangle(stage,(x,y-9),(x+8,y+10), BLUE if selected else MUTED,-1)
            if i%7 in (0,1,3,4,5):
                cv2.rectangle(stage,(x+7,y-9),(x+12,y+2),APP_BACKGROUND,-1)
        x=lo+74*(r.octave-1)
        cv2.rectangle(stage,(x-76,y-12),(x+74,y+13),BLUE,2)

    def frame(self, now, viewport=None):
        self.frame_time = now
        if self.page == "home":
            return self.home(viewport.width, viewport.height) if viewport else self.home()
        if self.page == "library":
            return self.library()

        panel_y = self.panel_y
        hover = None
        self.renderer.flashes = {k:(1-(now-t)/FLASH_SECONDS,c) for k,(t,c) in self.flashes.items()
                                 if 0 <= now-t < FLASH_SECONDS}
        active, level = None, 0.0
        if self.last_tap is not None:
            age = now - self.flash_at
            if 0 <= age < FLASH_SECONDS:
                active = self.last_tap.key_id
                level = (1 - age / FLASH_SECONDS) ** 1.4

        if self.page == "practice":
            score_age = None if self.score_at is None else max(0, now - self.score_at)
            panel = practice_frame(self.renderer, self.practice, hover, active, level,
                                   self.renderer.shortcuts, score_age)
        elif self.page == "teaching":
            panel = teaching_frame(self.renderer, self.practice, hover, active, level)
        else:
            panel = self.renderer.frame(0, 0, active, hover, level,
                                        shortcuts=self.renderer.shortcuts)

        stage = self.background.copy()
        height = panel.shape[0]
        stage[panel_y:panel_y + height, PANEL_X:PANEL_X + WIDTH] = panel
        back_label = "返回选曲" if self.practice is not None else "返回主页"
        self.draw_button(stage, HOME_BUTTON, back_label)
        if self.page == "practice":
            title = "再弹一次" if self.practice.finished else "结束练习"
            self.draw_button(stage, ROUND_BUTTON, title, primary=True)
            if not self.practice.finished:
                self.draw_button(stage, SKIP_BUTTON, "跳过此音")
        elif self.page == "teaching":
            title = "再学一次" if self.practice.finished else "从头练习"
            self.draw_button(stage, ROUND_BUTTON, title, primary=True)
        self.draw_camera(stage)
        if self.practice is None or not self.practice.finished:
            self.toolbar(stage)
        else:
            if self.ticking:
                self.ticking = False
                self.update_clock()
            self.draw_button(stage,SLOW,"<")
            self.draw_button(stage,FAST,">")
            put_text(stage,f"{self.practice.result_page+1} / {self.pages()}",41,354,.61,WHITE)
        if self.show_latency:
            self.draw_latency(stage)
        if self.camera is None and self.sound.error:
            put_text(stage, "音频输出不可用", 20, 777, .52, TAP)
        return stage


def run_game(renderer, initial_page="home", fullscreen=False, *, config):
    if sys.platform == "win32":
        from ctypes import c_void_p, windll

        # Ask Windows to present our canvas in device pixels on scaled displays.
        set_dpi_context = getattr(windll.user32, "SetProcessDpiAwarenessContext", None)
        if set_dpi_context is not None:
            set_dpi_context(c_void_p(-4))
    root = tk.Tk()
    root.title("虚拟钢琴")
    icon = Path(__file__).resolve().parents[2] / "piano.ico"
    if sys.platform == "win32" and icon.is_file():
        root.iconbitmap(default=str(icon))
    initial = Viewport.fit(min(STAGE_WIDTH, root.winfo_screenwidth() - 80),
                           min(STAGE_HEIGHT, root.winfo_screenheight() - 100))
    root.geometry(f"{initial.width}x{initial.height}")
    root.minsize(560, 410)
    canvas = tk.Canvas(root, background="#191818", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)
    backdrop = PianoBackdrop()
    backdrop_id = canvas.create_image(0, 0, anchor="nw", state="disabled")
    image_id = canvas.create_image(0, 0, anchor="nw")
    # 音频配置（audio.master_gain 等）在这里真正生效：0 静音、0.8 为默认响度。
    sound = PianoSound(renderer.names, config)
    view = GameView(renderer, sound, initial_page)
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
        view.pointer = viewport.point(event.x, event.y)
        clickable = any(contains(bounds, view.pointer) for bounds in view.controls())
        if view.dragging:
            view.slide()
        canvas.configure(cursor="hand2" if clickable or view.slider_hit() else "")

    def leave(_event):
        view.pointer = None

    def press_button(event):
        motion(event)
        view.focus_index = None
        if view.slider_hit():
            view.dragging = True
            view.slide()
            view.button_motion = None
            return
        bounds = next((bounds for bounds in view.controls() if contains(bounds, view.pointer)), None)
        if bounds is not None:
            view.button_motion = ButtonMotion(bounds, "mouse")
            return
        view.button_motion = None
        activate_at_pointer()

    def release_button(event):
        motion(event)
        view.dragging = False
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
        model = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"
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
        view.camera.single_note = view.page in ("teaching", "practice")
        view.camera.thread.start()

    def poll_camera():
        camera = view.camera
        if camera is None:
            return
        if not camera.thread.is_alive():
            view.camera_error = camera.snapshot.message if camera.snapshot.failed else ""
            view.camera = None
            # 界面音频流从未关闭，摄像头退出时不需要重建。
            return
        if camera.taps is None or view.page not in PLAY_PAGES:
            return
        while True:
            try:
                event = camera.taps.get_nowait()
            except Empty:
                break
            if not camera.stop_event.is_set():
                view.accept_tap(event, camera=True)

    def activate_at_pointer():
        now = perf_counter()
        if view.page not in PLAY_PAGES and view.camera is not None and contains(MENU_CAMERA, view.pointer):
            toggle_camera()
            return
        if view.page == "library":
            if contains(HOME_BUTTON, view.pointer):
                view.enter("home")
            for index, bounds in enumerate(SONG_BUTTONS[:len(view.songs)]):
                if contains(bounds, view.pointer):
                    view.choose_song(index)
                    if view.camera is None and messagebox.askyesno(
                        title="选择演奏方式",
                        message=f"《{view.practice.song.title}》\n\n是否开启摄像头，使用纸键演奏？",
                        detail="选「是」后，请让琴键纸四个角标入镜，再点击「标定琴键」。"
                               "\n选「否」可直接用键盘或鼠标演奏。",
                        default=messagebox.NO,
                        parent=root,
                    ):
                        toggle_camera()
                    break
            return
        if view.page != "home":
            if contains(HOME_BUTTON, view.pointer):
                view.enter("library" if view.practice is not None else "home")
            elif contains(SHEET, view.pointer) and view.practice and not view.practice.finished:
                renderer.staff = not renderer.staff
            elif view.practice and view.practice.finished and (contains(SLOW,view.pointer) or contains(FAST,view.pointer)):
                step = 1 if contains(FAST,view.pointer) else -1
                view.practice.result_page = (view.practice.result_page+step)%view.pages()
            elif contains(METRO, view.pointer) and (not view.practice or not view.practice.finished):
                view.ticking = not view.ticking
                view.update_clock()
            elif contains(SLOW,view.pointer) or contains(FAST,view.pointer):
                view.bpm = max(40,min(220,view.bpm+(5 if contains(FAST,view.pointer) else -5)))
                view.update_clock()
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
                    view.practice.finish()
            elif view.page == "teaching" and contains(ROUND_BUTTON, view.pointer):
                view.restart_practice()
            elif view.page == "practice" and contains(SKIP_BUTTON, view.pointer):
                view.practice.skip()
            else:
                key_id = view.key_under_pointer()
                if key_id is not None:
                    view.accept_tap(TapEvent(now, 1, key_id, .65, 1.0))
            return
        if contains(TEACH_BUTTON, view.pointer):
            view.open_library("teaching")
        elif contains(PLAY_BUTTON, view.pointer):
            view.open_library("practice")
        elif contains(FREE_BUTTON, view.pointer):
            view.enter("free")

    def key_press(event):
        now = perf_counter()
        key = event.keysym.lower()
        if key == "f1" and view.page == "home":
            show_print_guide(root, manual=True)
            return "break"
        if key == "f3" and view.page in PLAY_PAGES:
            if key not in pressed_keys:
                pressed_keys.add(key)
                view.show_latency = not view.show_latency
            return "break"
        if view.page == "library" and key in ("left", "right", "up", "down"):
            view.move_song_focus(key)
            return "break"
        if view.practice and view.practice.finished and key in ("left","right"):
            view.practice.result_page = (view.practice.result_page+(1 if key=="right" else -1))%view.pages()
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
            if view.fullscreen:
                toggle_fullscreen()
            elif view.page != "home":
                view.enter("library" if view.practice is not None else "home")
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
        view.dragging = False
        motion_state = view.button_motion
        if motion_state is not None and motion_state.trigger == key:
            release_motion(motion_state, True)

    def clear_pressed(_event):
        pressed_keys.clear()
        view.button_motion = None

    def tick():
        nonlocal viewport, image, next_frame, backdrop_image, backdrop_size
        started = perf_counter()
        poll_camera()
        size = canvas.winfo_width(), canvas.winfo_height()
        if min(size) < 32:
            next_frame = root.after(24, tick)
            return
        viewport = Viewport.fit(*size)
        if size != backdrop_size:
            backdrop_size = size
            background = backdrop.for_size(*size)
            if background is not None:
                backdrop_image = ImageTk.PhotoImage(background)
                canvas.itemconfigure(backdrop_id, image=backdrop_image)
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
            interpolation = cv2.INTER_AREA if viewport.width < STAGE_WIDTH else cv2.INTER_CUBIC
            scaled = cv2.resize(frame, (viewport.width, viewport.height), interpolation=interpolation)
        if backdrop_image is None:
            pixels = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)
        else:
            pixels = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGBA)
            pixels[:, :, 3] = cv2.bitwise_not(cv2.inRange(scaled, APP_BACKGROUND, APP_BACKGROUND))
        image = ImageTk.PhotoImage(Image.fromarray(pixels))
        canvas.coords(image_id, viewport.x, viewport.y)
        canvas.itemconfigure(image_id, image=image)
        # 把绘制时间计入刷新间隔，保留 Tk 处理输入和其他事件的时间。
        elapsed_ms = round(1000 * (perf_counter() - started))
        delay = max(4, 24 - elapsed_ms) if view.page in PLAY_PAGES else 24
        next_frame = root.after(delay, tick)

    def cancel_frame(event):
        if event.widget is root and next_frame is not None:
            root.after_cancel(next_frame)

    canvas.bind("<Motion>", motion)
    canvas.bind("<B1-Motion>", motion)
    canvas.bind("<Leave>", leave)
    canvas.bind("<ButtonPress-1>", press_button)
    canvas.bind("<ButtonRelease-1>", release_button)
    root.bind("<F11>", toggle_fullscreen)
    root.bind("<KeyPress>", key_press)
    root.bind("<KeyRelease>", key_release)
    root.bind("<FocusOut>", clear_pressed)
    root.bind("<Destroy>", cancel_frame)
    next_frame = root.after_idle(tick)
    root.after(100, lambda: show_print_guide(root))
    try:
        root.mainloop()
    finally:
        if view.camera is not None:
            view.camera.stop_event.set()
            view.camera.thread.join(timeout=4.0)
        view.sound.close()
