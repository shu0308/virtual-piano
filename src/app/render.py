"""Render the configured piano layout at a uniform display scale."""

from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.app.keyboard import KeyboardLayout, KeyRegion

WIDTH, HEIGHT = 780, 628
TOP = 146
MAX_KEY_WIDTH, MAX_KEY_HEIGHT = 684, 392
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (237, 242, 247)
MUTED = (175, 180, 185)
HOVER = (219, 199, 103)
TAP = (143, 185, 220)
TARGET = (166, 233, 112)
DARK = (25, 26, 28)
APP_BACKGROUND = (24, 24, 25)
SURFACE = (34, 34, 35)
DIVIDER = (58, 58, 60)


@lru_cache(maxsize=16)
def chinese_font(size: int, bold: bool, serif: bool = False):
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    sans = ("msyhbd.ttc" if bold else "msyh.ttc", "NotoSansSC-VF.ttf", "simhei.ttf")
    choices = ("NotoSerifSC-VF.ttf", "simsun.ttc", *sans) if serif else sans
    for filename in choices:
        path = fonts / filename
        if path.is_file():
            font = ImageFont.truetype(str(path), size)
            if filename == "NotoSerifSC-VF.ttf":
                font.set_variation_by_name("Medium")
            return font
    raise RuntimeError("找不到中文字体。请在 Windows 中安装微软雅黑或 Noto Sans SC。")


@lru_cache(maxsize=256)
def text_mask(value: str, size: float, thickness: int, serif: bool = False):
    font = chinese_font(round(size * 29), thickness > 1, serif)
    left, top, right, bottom = font.getbbox(value, anchor="ls")
    mask = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(mask).text((-left, -top), value, font=font, fill=255, anchor="ls")
    return np.asarray(mask, dtype=np.float32)[:, :, None] / 255, left, top


def text_width(value, size, thickness=1):
    if value.isascii():
        return cv2.getTextSize(value, FONT, size, thickness)[0][0]
    mask, left, _ = text_mask(value, size, thickness)
    return left + mask.shape[1]


def put_text(canvas, value, x, baseline, size, color, thickness=1, *, serif=False):
    if value.isascii() and not serif:
        cv2.putText(canvas, value, (x, baseline), FONT, size, color, thickness, cv2.LINE_AA)
        return
    mask, offset_x, offset_y = text_mask(value, size, thickness, serif)
    x, y = x + offset_x, baseline + offset_y
    height, width = mask.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(canvas.shape[1], x + width), min(canvas.shape[0], y + height)
    if left >= right or top >= bottom:
        return
    alpha = mask[top - y:bottom - y, left - x:right - x]
    area = canvas[top:bottom, left:right]
    area[:] = np.rint(area * (1 - alpha) + np.asarray(color) * alpha)


def blend(color, accent, amount):
    return tuple(round(base + (target - base) * amount) for base, target in zip(color, accent))


def tint_region(canvas, bounds, color, alpha, border=None, thickness=2):
    """把一块矩形区域按 alpha 混色，可选描边。

    “合并视图”里把摄像头拍到的纸键盘直接当主键盘用，敲击/目标/悬停的反馈就靠
    在对应琴键上盖这层半透明色——不再另画一套矢量键盘。
    """
    x0, y0, x1, y1 = (int(round(v)) for v in bounds)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(canvas.shape[1], x1), min(canvas.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    region = canvas[y0:y1, x0:x1]
    mix = np.rint(region * (1.0 - alpha) + np.asarray(color, dtype=np.float64) * alpha)
    canvas[y0:y1, x0:x1] = np.clip(mix, 0, 255).astype(np.uint8)
    if border is not None:
        cv2.rectangle(canvas, (x0, y0), (x1 - 1, y1 - 1), border, thickness)


def gradient(top, bottom, height):
    return np.linspace(top, bottom, height).astype(np.uint8)[:, None, :]


class PianoRenderer:
    def __init__(self, config: dict):
        self.names = config["key_names"]
        self.shortcuts = tuple(config.get("keyboard_shortcuts", "AWSEDFTGYHUJ"))
        if len(self.shortcuts) != len(self.names) or len(set(self.shortcuts)) != len(self.names):
            raise ValueError("琴键快捷键必须与音名一一对应，并且不能重复。")
        self.layout = KeyboardLayout(config["keyboard_paper"])
        width = self.layout.right - self.layout.left
        height = self.layout.bottom - self.layout.top
        self.scale = min(MAX_KEY_WIDTH / width, MAX_KEY_HEIGHT / height)
        self.left = (WIDTH - round(width * self.scale)) // 2
        self.right = self.left + round(width * self.scale)
        self.bottom = TOP + round(height * self.scale)
        self.background = np.full((HEIGHT, WIDTH, 3), APP_BACKGROUND, dtype=np.uint8)
        cv2.rectangle(self.background, (self.left - 15, TOP - 16),
                      (self.right + 15, self.bottom + 20), (19, 15, 14), cv2.FILLED)
        cv2.rectangle(self.background, (self.left - 12, TOP - 15),
                      (self.right + 12, self.bottom + 11), DIVIDER, 1)
        cv2.line(self.background, (self.left, TOP - 5),
                 (self.right, TOP - 5), (59, 75, 101), 2)

    def key_at_pixel(self, x: int, y: int) -> int | None:
        point = (
            self.layout.left + (x - self.left) / self.scale,
            self.layout.top + (y - TOP) / self.scale,
        )
        return self.layout.key_at(point)

    def key_rect(self, key: KeyRegion, guide: int = 0):
        """某个琴键在当前画布上的矩形 (left, top, right, bottom)。

        guide：练习页在键盘上方插了一条成绩带，键盘整体下移 SCORE_HEIGHT。
        合并视图要靠这个矩形把摄像头画面裁到与琴键完全重合的位置。
        """
        left = self.left + round((key.left - self.layout.left) * self.scale)
        right = self.left + round((key.right - self.layout.left) * self.scale) - 2
        top = TOP + guide + round((self.layout.top - self.layout.top) * self.scale)
        bottom = TOP + guide + round((key.bottom - self.layout.top) * self.scale)
        return left, top, right, bottom

    def draw_key(self, canvas, key: KeyRegion, press: float, hovered: bool, shortcut: str,
                 target: bool):
        left = self.left + round((key.left - self.layout.left) * self.scale)
        right = self.left + round((key.right - self.layout.left) * self.scale) - 2
        bottom = TOP + round((key.bottom - self.layout.top) * self.scale)
        travel = round((5 if key.black else 6) * press)
        face_top = TOP + travel
        face_bottom = bottom - (8 if key.black else 9) + travel

        if key.black:
            top_color, end_color, front = (63, 65, 55), (29, 30, 25), (15, 17, 13)
            text_color = WHITE
            if right + 4 < WIDTH:
                cv2.rectangle(canvas, (right, TOP), (right + 4, bottom + 3), (47, 52, 44), cv2.FILLED)
        else:
            top_color, end_color, front = (218, 228, 221), WHITE, (169, 182, 174)
            text_color = DARK

        if press > 0:
            top_color = blend(top_color, TAP, 0.72 * press)
            end_color = blend(end_color, TAP, 0.92 * press)
            front = blend(front, TAP, 0.65 * press)
        elif target:
            top_color = blend(top_color, TARGET, .64)
            end_color = blend(end_color, TARGET, .84)
            front = blend(front, TARGET, .50)
            text_color = DARK
        elif hovered:
            top_color = blend(top_color, HOVER, 0.15)
            end_color = blend(end_color, HOVER, 0.2)

        cv2.rectangle(canvas, (left, TOP), (right, bottom), front, cv2.FILLED)
        canvas[face_top:face_bottom + 1, left:right + 1] = gradient(
            top_color, end_color, face_bottom - face_top + 1
        )
        if target or hovered or press > 0:
            border = blend(front, TAP, press) if press > 0 else TARGET if target else HOVER
            cv2.rectangle(canvas, (left + 1, face_top + 1),
                          (right - 1, face_bottom - 1), border, 2, cv2.LINE_AA)
        name = self.names[key.key_id]
        size = 0.48 if key.black else 0.55
        size *= min(1, (right - left - 3) / max(1, text_width(name, size)))
        (width, _), _ = cv2.getTextSize(name, FONT, size, 1)
        put_text(canvas, name, (left + right - width) // 2, face_bottom - 28, size, text_color)
        if shortcut:
            width = text_width(shortcut, .42)
            put_text(canvas, shortcut, (left + right - width) // 2,
                     face_bottom - 10, .42, text_color)

    def frame(self, played: int, total: int, active_key: int | None,
              hovered_key: int | None = None, tap_level: float = 1.0,
              mode: str = "自由练习", shortcuts: tuple[str, ...] = (),
              target_key: int | None = None, *, footer: bool = True) -> np.ndarray:
        """绘制整页键盘。

        footer=False 时不画键盘下方的进度线/提示文字，给“预览紧贴键盘
        正下方”的练习页腾出空白，避免摄像头画面盖住这些文字。
        """
        canvas = self.background.copy()
        put_text(canvas, mode, self.left, 74, 1.32, WHITE, serif=True)
        note = self.names[active_key] if active_key is not None else ""
        progress = "" if total else note
        (width, _), _ = cv2.getTextSize(progress, FONT, 0.7, 2)
        put_text(canvas, progress, self.right - width, 96, 0.7, TAP, 2)

        for key in (*self.layout.white_keys, *self.layout.black_keys):
            press = tap_level if key.key_id == active_key else 0.0
            shortcut = shortcuts[key.key_id] if shortcuts else ""
            self.draw_key(canvas, key, press, key.key_id == hovered_key, shortcut,
                          key.key_id == target_key)

        if footer:
            line_y = self.bottom + 37
            if total:
                cv2.line(canvas, (self.left, line_y), (self.right, line_y), DIVIDER, 2)
                if played:
                    end = self.left + round((self.right - self.left) * played / total)
                    cv2.line(canvas, (self.left, line_y), (end, line_y), TAP, 2, cv2.LINE_AA)
            put_text(canvas, "点击琴键或按标注的快捷键", self.left, line_y + 31, 0.48, MUTED)
            if hovered_key is not None:
                label = f"悬停：{self.names[hovered_key]}"
                width = text_width(label, 0.48)
                put_text(canvas, label, self.right - width, line_y + 31, 0.48, HOVER)
        return canvas
