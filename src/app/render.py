"""Render the configured piano layout at a uniform display scale."""

import cv2
import numpy as np

from src.app.keyboard import KeyboardLayout, KeyRegion

WIDTH, HEIGHT = 780, 628
TOP = 146
MAX_KEY_WIDTH, MAX_KEY_HEIGHT = 514, 392
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (249, 249, 244)
MUTED = (163, 166, 157)
HOVER = (219, 199, 103)
TAP = (105, 193, 245)
DARK = (29, 30, 25)


def put_text(canvas, value, x, baseline, size, color, thickness=1):
    cv2.putText(canvas, value, (x, baseline), FONT, size, color, thickness, cv2.LINE_AA)


def blend(color, accent, amount):
    return tuple(round(base + (target - base) * amount) for base, target in zip(color, accent))


def gradient(top, bottom, height):
    return np.linspace(top, bottom, height).astype(np.uint8)[:, None, :]


class PianoRenderer:
    def __init__(self, config: dict):
        self.names = config["key_names"]
        self.layout = KeyboardLayout(config["keyboard_paper"])
        width = self.layout.right - self.layout.left
        height = self.layout.bottom - self.layout.top
        self.scale = min(MAX_KEY_WIDTH / width, MAX_KEY_HEIGHT / height)
        self.left = (WIDTH - round(width * self.scale)) // 2
        self.right = self.left + round(width * self.scale)
        self.bottom = TOP + round(height * self.scale)
        self.background = np.broadcast_to(
            gradient((38, 42, 33), (21, 23, 19), HEIGHT), (HEIGHT, WIDTH, 3)
        ).copy()
        cv2.rectangle(self.background, (self.left - 15, TOP - 16),
                      (self.right + 15, self.bottom + 20), (14, 16, 13), cv2.FILLED)
        cv2.rectangle(self.background, (self.left - 12, TOP - 15),
                      (self.right + 12, self.bottom + 11), (44, 46, 38), 1)
        cv2.line(self.background, (self.left, TOP - 5),
                 (self.right, TOP - 5), (47, 72, 133), 3)

    def key_at_pixel(self, x: int, y: int) -> int | None:
        point = (
            self.layout.left + (x - self.left) / self.scale,
            self.layout.top + (y - TOP) / self.scale,
        )
        return self.layout.key_at(point)

    def draw_key(self, canvas, key: KeyRegion, press: float, hovered: bool):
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
        elif hovered:
            top_color = blend(top_color, HOVER, 0.15)
            end_color = blend(end_color, HOVER, 0.2)

        cv2.rectangle(canvas, (left, TOP), (right, bottom), front, cv2.FILLED)
        canvas[face_top:face_bottom + 1, left:right + 1] = gradient(
            top_color, end_color, face_bottom - face_top + 1
        )
        if hovered or press > 0:
            border = blend(front, TAP, press) if press > 0 else HOVER
            cv2.rectangle(canvas, (left + 1, face_top + 1),
                          (right - 1, face_bottom - 1), border, 2, cv2.LINE_AA)
        name = self.names[key.key_id]
        size = 0.48 if key.black else 0.55
        (width, _), _ = cv2.getTextSize(name, FONT, size, 1)
        put_text(canvas, name, (left + right - width) // 2, face_bottom - 13, size, text_color)

    def frame(self, status: str, played: int, total: int, active_key: int | None,
              hovered_key: int | None = None, tap_level: float = 1.0) -> np.ndarray:
        canvas = self.background.copy()
        put_text(canvas, "Virtual Piano", self.left, 61, 1.18, WHITE, 2)
        put_text(canvas, f"Tap replay  /  {status}", self.left, 98, 0.59, MUTED)
        note = f"{self.names[active_key]}   " if active_key is not None else ""
        progress = f"{note}{played}/{total}"
        (width, _), _ = cv2.getTextSize(progress, FONT, 0.7, 2)
        put_text(canvas, progress, self.right - width, 96, 0.7, TAP, 2)

        for key in (*self.layout.white_keys, *self.layout.black_keys):
            press = tap_level if key.key_id == active_key else 0.0
            self.draw_key(canvas, key, press, key.key_id == hovered_key)

        line_y = self.bottom + 37
        cv2.line(canvas, (self.left, line_y), (self.right, line_y), (64, 68, 58), 2)
        if total and played:
            end = self.left + round((self.right - self.left) * played / total)
            cv2.line(canvas, (self.left, line_y), (end, line_y), TAP, 2, cv2.LINE_AA)
        put_text(canvas, "Space  Start     R  Replay     Esc  Exit", self.left, line_y + 31, 0.48, MUTED)
        if hovered_key is not None:
            label = f"Hover: {self.names[hovered_key]}"
            (width, _), _ = cv2.getTextSize(label, FONT, 0.48, 1)
            put_text(canvas, label, self.right - width, line_y + 31, 0.48, HOVER)
        return canvas
