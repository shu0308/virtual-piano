"""Render a desktop piano using the layout of the printed keyboard."""

import cv2
import numpy as np

WIDTH, HEIGHT = 940, 536
LEFT, TOP, RIGHT, BOTTOM = 44, 160, 896, 432
FONT = cv2.FONT_HERSHEY_SIMPLEX
BACKGROUND = (33, 27, 23)
WHITE = (248, 245, 239)
INK = (51, 43, 36)
MUTED = (178, 170, 163)
ACCENT = (164, 238, 93)


def put_text(canvas, value, x, baseline, size, color, thickness=1):
    cv2.putText(canvas, value, (x, baseline), FONT, size, color, thickness, cv2.LINE_AA)


class PianoRenderer:
    def __init__(self, config: dict):
        self.names = config["key_names"]
        paper = config["keyboard_paper"]
        white_ids = paper["white_key_ids"]
        step = (RIGHT - LEFT) / len(white_ids)
        self.white_keys = [
            (key_id, round(LEFT + i * step), round(LEFT + (i + 1) * step) - 2)
            for i, key_id in enumerate(white_ids)
        ]
        half_width = step * paper["black_key_width_ratio"] / 2
        self.black_bottom = round(TOP + (BOTTOM - TOP) * paper["black_key_height_ratio"])
        self.black_keys = [
            (key_id, round(LEFT + gap * step - half_width),
             round(LEFT + gap * step + half_width))
            for gap, key_id in enumerate(paper["black_key_ids_by_gap"], 1)
            if key_id is not None
        ]

    def draw_key(self, canvas, key, bottom, fill):
        key_id, left, right = key
        cv2.rectangle(canvas, (left, TOP), (right, bottom), fill, cv2.FILLED)
        name = self.names[key_id]
        (width, _), _ = cv2.getTextSize(name, FONT, 0.55, 1)
        put_text(canvas, name, (left + right - width) // 2, bottom - 18,
                 0.55, WHITE if fill == INK else INK)

    def frame(self, status: str, played: int, total: int,
              active_key: int | None) -> np.ndarray:
        canvas = np.full((HEIGHT, WIDTH, 3), BACKGROUND, dtype=np.uint8)
        put_text(canvas, "Virtual Piano", LEFT, 68, 1.3, WHITE, 2)
        put_text(canvas, f"Tap replay   /   {status}", LEFT, 114, 0.64, MUTED)
        label = f"{self.names[active_key]}    " if active_key is not None else ""
        progress = f"{label}{played}/{total}"
        (width, _), _ = cv2.getTextSize(progress, FONT, 0.8, 2)
        put_text(canvas, progress, RIGHT - width, 113, 0.8, ACCENT, 2)

        for key in self.white_keys:
            self.draw_key(canvas, key, BOTTOM, ACCENT if key[0] == active_key else WHITE)
        for key in self.black_keys:
            self.draw_key(canvas, key, self.black_bottom, ACCENT if key[0] == active_key else INK)

        cv2.rectangle(canvas, (LEFT, 454), (RIGHT, 458), INK, cv2.FILLED)
        if played:
            end = LEFT + round((RIGHT - LEFT) * played / total)
            cv2.rectangle(canvas, (LEFT, 454), (end, 458), ACCENT, cv2.FILLED)
        put_text(canvas, "Space  Start     R  Replay     Esc  Exit", LEFT, 505, 0.57, MUTED)
        return canvas
