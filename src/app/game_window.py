"""Desktop game shell with a shared aspect-preserving viewport."""

from dataclasses import dataclass
from time import perf_counter
import tkinter as tk

import cv2
import numpy as np
from PIL import Image, ImageTk

from src.app.practice import SCORE_HEIGHT, SONGS, PracticeRound, practice_frame
from src.app.render import (
    APP_BACKGROUND, DIVIDER, HEIGHT, HOVER, MUTED, SURFACE, TAP, WHITE, WIDTH, put_text,
)
from src.app.sound import PianoSound
from src.app.teaching import TeachingRound, teaching_frame
from src.core.types import TapEvent

STAGE_WIDTH, STAGE_HEIGHT = 1120, 820
PANEL_X = (STAGE_WIDTH - WIDTH) // 2
TEACH_BUTTON = (72, 294, 464, 376)
PLAY_BUTTON = (72, 388, 464, 470)
FREE_BUTTON = (72, 482, 464, 564)
FULLSCREEN_BUTTON = (859, 44, 1048, 90)
HOME_BUTTON = (20, 35, 148, 82)
ROUND_BUTTON = (965, 35, 1093, 82)
SKIP_BUTTON = (20, 94, 148, 141)
SONG_BUTTONS = tuple((72 + (i % 2) * 500, 260 + (i // 2) * 112,
                      548 + (i % 2) * 500, 357 + (i // 2) * 112) for i in range(len(SONGS)))
FLASH_SECONDS = .26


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


def draw_button(frame, bounds, title, detail, pointer, primary=False):
    x, y, right, bottom = bounds
    hovered = contains(bounds, pointer)
    title_color = TAP if primary or hovered else WHITE
    if hovered or (primary and not detail):
        cv2.rectangle(frame, (x, y), (right, bottom), SURFACE, cv2.FILLED)
    if detail:
        cv2.line(frame, (x, bottom), (right, bottom), DIVIDER, 1)
        put_text(frame, title, x + 12, y + 33, .83, title_color, 1)
        put_text(frame, detail, x + 12, y + 63, .56, MUTED)
        arrow_x, arrow_y = right - 27, (y + bottom) // 2
        cv2.polylines(frame, [np.array([(arrow_x - 4, arrow_y - 5),
                                      (arrow_x + 1, arrow_y),
                                      (arrow_x - 4, arrow_y + 5)])],
                      False, title_color, 1, cv2.LINE_AA)
    else:
        put_text(frame, title, x + 14, y + 29, .56, title_color)


class GameView:
    def __init__(self, renderer, sound, initial_page: str):
        self.renderer = renderer
        self.sound = sound
        self.songs = tuple(song for song in SONGS if max(song.pitches) < len(renderer.names))
        self.practice: PracticeRound | TeachingRound | None = None
        self.lesson_mode = "practice"
        self.page = initial_page
        self.pointer = None
        self.focus_index = None
        self.last_tap: TapEvent | None = None
        self.fullscreen = False
        self.background = np.full((STAGE_HEIGHT, STAGE_WIDTH, 3), APP_BACKGROUND, dtype=np.uint8)
        preview = self.renderer.frame(0, 0, None)
        instrument = preview[130:renderer.bottom + 20, renderer.left - 15:renderer.right + 16]
        h, w = instrument.shape[:2]
        scale = min(553 / w, 345 / h)
        self.instrument = cv2.resize(
            instrument, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )

    def home(self):
        frame = self.background.copy()
        put_text(frame, "虚拟钢琴", 72, 230, 2.95, WHITE, serif=True)
        draw_button(frame, TEACH_BUTTON, "跟灯教学", "按亮起的琴键练习旋律",
                    self.pointer)
        draw_button(frame, PLAY_BUTTON, "看谱练习", "按谱弹奏，查看得分和节拍",
                    self.pointer)
        draw_button(frame, FREE_BUTTON, "自由练习", "随意弹奏", self.pointer)
        mode_name = "退出全屏 [F11]" if self.fullscreen else "全屏 [F11]"
        draw_button(frame, FULLSCREEN_BUTTON, mode_name, "", self.pointer)
        h, w = self.instrument.shape[:2]
        x, y = (505 + 1065 - w) // 2, (278 + 578 - h) // 2
        frame[y:y + h, x:x + w] = self.instrument
        if self.sound.error:
            put_text(frame, "音频输出不可用，请检查扬声器。", 72, 746, .58, TAP)
        return frame

    def enter(self, page):
        self.page = page
        self.focus_index = None
        self.last_tap = None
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
        self.practice.restart()

    def library(self):
        frame = self.background.copy()
        draw_button(frame, HOME_BUTTON, "返回主页", "", self.pointer)
        label = "跟灯教学" if self.lesson_mode == "teaching" else "看谱练习"
        put_text(frame, "选择曲目", 72, 185, 1.95, WHITE, serif=True)
        put_text(frame, label, 74, 223, .62, MUTED)
        for bounds, song in zip(SONG_BUTTONS, self.songs):
            draw_button(frame, bounds, song.title, f"{len(song.pitches)} 音", self.pointer)
        put_text(frame, "方向键选曲   回车开始   Esc 返回", 72, 756, .53, MUTED)
        return frame

    def controls(self):
        if self.page == "home":
            return (TEACH_BUTTON, PLAY_BUTTON, FREE_BUTTON, FULLSCREEN_BUTTON)
        if self.page == "library":
            return (HOME_BUTTON, *SONG_BUTTONS[:len(self.songs)])
        if self.page == "practice" and not self.practice.finished:
            return (HOME_BUTTON, SKIP_BUTTON, ROUND_BUTTON)
        if self.practice is not None:
            return (HOME_BUTTON, ROUND_BUTTON)
        return (HOME_BUTTON,)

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

    @property
    def panel_y(self):
        height = HEIGHT + SCORE_HEIGHT if self.page == "practice" else HEIGHT
        return (STAGE_HEIGHT - height) // 2

    def key_under_pointer(self):
        if self.pointer is None:
            return None
        x, y = self.pointer
        guide = SCORE_HEIGHT if self.page == "practice" else 0
        return self.renderer.key_at_pixel(x - PANEL_X, y - self.panel_y - guide)

    def accept_tap(self, event: TapEvent) -> None:
        if self.page not in ("free", "practice", "teaching"):
            return
        if self.practice is not None:
            if self.practice.finished:
                return
            self.practice.tap(event)
        self.last_tap = event
        self.sound.play(event.key_id)

    def frame(self, now):
        if self.page == "home":
            return self.home()
        if self.page == "library":
            return self.library()

        panel_y = self.panel_y
        hover = self.key_under_pointer()
        active, level = None, 0.0
        if self.last_tap is not None:
            age = now - self.last_tap.ts
            if 0 <= age < FLASH_SECONDS:
                active = self.last_tap.key_id
                level = (1 - age / FLASH_SECONDS) ** 1.4

        if self.page == "practice":
            panel = practice_frame(self.renderer, self.practice, hover, active, level,
                                   self.renderer.shortcuts)
        elif self.page == "teaching":
            panel = teaching_frame(self.renderer, self.practice, hover, active, level)
        else:
            panel = self.renderer.frame(0, 0, active, hover, level,
                                        shortcuts=self.renderer.shortcuts)

        stage = self.background.copy()
        height = panel.shape[0]
        stage[panel_y:panel_y + height, PANEL_X:PANEL_X + WIDTH] = panel
        back_label = "返回选曲" if self.practice is not None else "返回主页"
        draw_button(stage, HOME_BUTTON, back_label, "", self.pointer)
        if self.page == "practice":
            title = "再弹一次" if self.practice.finished else "结束练习"
            draw_button(stage, ROUND_BUTTON, title, "", self.pointer, primary=True)
            if not self.practice.finished:
                draw_button(stage, SKIP_BUTTON, "跳过此音", "", self.pointer)
        elif self.page == "teaching":
            title = "再学一次" if self.practice.finished else "从头练习"
            draw_button(stage, ROUND_BUTTON, title, "", self.pointer, primary=True)
        if self.sound.error:
            put_text(stage, "音频输出不可用", 20, 777, .52, TAP)
        return stage


def run_game(renderer, initial_page="home", fullscreen=False):
    root = tk.Tk()
    root.title("虚拟钢琴")
    width = min(1060, root.winfo_screenwidth() - 80)
    height = min(776, root.winfo_screenheight() - 100)
    root.geometry(f"{width}x{height}")
    root.minsize(560, 410)
    canvas = tk.Canvas(root, background="#191818", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)
    image_id = canvas.create_image(0, 0, anchor="nw")
    sound = PianoSound(renderer.names)
    view = GameView(renderer, sound, initial_page)
    view.fullscreen = fullscreen
    root.attributes("-fullscreen", fullscreen)
    viewport = Viewport.fit(1, 1)
    image = None
    next_frame = None
    pressed_keys = set()
    key_ids = {letter.lower(): index for index, letter in enumerate(renderer.shortcuts)}

    def toggle_fullscreen(_event=None):
        view.fullscreen = not view.fullscreen
        view.pointer = None
        root.attributes("-fullscreen", view.fullscreen)
        return "break"

    def motion(event):
        view.pointer = viewport.point(event.x, event.y)
        clickable = any(contains(bounds, view.pointer) for bounds in view.controls())
        canvas.configure(cursor="hand2" if clickable else "")

    def leave(_event):
        view.pointer = None

    def click(event):
        motion(event)
        view.focus_index = None
        activate_at_pointer()

    def activate_at_pointer():
        now = perf_counter()
        if view.page == "library":
            if contains(HOME_BUTTON, view.pointer):
                view.enter("home")
            for index, bounds in enumerate(SONG_BUTTONS[:len(view.songs)]):
                if contains(bounds, view.pointer):
                    view.choose_song(index)
                    break
            return
        if view.page != "home":
            if contains(HOME_BUTTON, view.pointer):
                view.enter("library" if view.practice is not None else "home")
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
        elif contains(FULLSCREEN_BUTTON, view.pointer):
            toggle_fullscreen()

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
            view.pointer = ((bounds[0] + bounds[2]) // 2, (bounds[1] + bounds[3]) // 2)
            activate_at_pointer()
            view.pointer = None
            return "break"
        if key == "escape":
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
        pressed_keys.discard(event.keysym.lower())

    def clear_pressed(_event):
        pressed_keys.clear()

    def tick():
        nonlocal viewport, image, next_frame
        viewport = Viewport.fit(canvas.winfo_width(), canvas.winfo_height())
        frame = view.frame(perf_counter())
        if view.focus_index is not None:
            controls = view.controls()
            view.focus_index %= len(controls)
            left, top, right, bottom = controls[view.focus_index]
            cv2.rectangle(frame, (left - 4, top - 4), (right + 4, bottom + 4),
                          HOVER, 2, cv2.LINE_AA)
        scaled = cv2.resize(frame, (viewport.width, viewport.height), interpolation=cv2.INTER_LINEAR)
        image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)))
        canvas.coords(image_id, viewport.x, viewport.y)
        canvas.itemconfigure(image_id, image=image)
        next_frame = root.after(24, tick)

    def cancel_frame(event):
        if event.widget is root and next_frame is not None:
            root.after_cancel(next_frame)

    canvas.bind("<Motion>", motion)
    canvas.bind("<Leave>", leave)
    canvas.bind("<Button-1>", click)
    root.bind("<F11>", toggle_fullscreen)
    root.bind("<KeyPress>", key_press)
    root.bind("<KeyRelease>", key_release)
    root.bind("<FocusOut>", clear_pressed)
    root.bind("<Destroy>", cancel_frame)
    next_frame = root.after_idle(tick)
    try:
        root.mainloop()
    finally:
        sound.close()
