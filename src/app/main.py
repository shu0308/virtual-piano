"""Run the desktop piano replay with Space, R, and Esc."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2

from src.app.render import PianoRenderer
from src.app.replay import load_events
from src.core.types import TapEvent

HIGHLIGHT_SECONDS = 0.26
WINDOW = "Virtual Piano"


class ReplaySession:
    def __init__(self, events: list[TapEvent]):
        self.events = sorted(events, key=lambda event: event.ts)
        self.started_at: float | None = None
        self.played = 0
        self.tap_level = 0.0

    def start(self, now: float) -> None:
        self.started_at = now
        self.played = 0

    def update(self, now: float) -> tuple[str, int | None]:
        self.tap_level = 0.0
        if self.started_at is None:
            return "Ready", None

        elapsed = now - self.started_at
        while self.played < len(self.events) and self.events[self.played].ts <= elapsed:
            self.played += 1

        if self.played:
            last = self.events[self.played - 1]
            age = elapsed - last.ts
            if age < HIGHLIGHT_SECONDS:
                self.tap_level = (1 - age / HIGHLIGHT_SECONDS) ** 1.4
                return "Playing", last.key_id

        return ("Complete" if self.played == len(self.events) else "Playing"), None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--config", type=Path, default=root / "config/dev.json")
    parser.add_argument("--input", type=Path, default=root / "fixtures/tap-events.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    session = ReplaySession(load_events(args.input))
    renderer = PianoRenderer(config)
    hovered_key = None

    def on_mouse(event, x, y, _flags, _param):
        nonlocal hovered_key
        if event == cv2.EVENT_MOUSEMOVE:
            hovered_key = renderer.key_at_pixel(x, y)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(WINDOW, on_mouse)
        while True:
            status, active_key = session.update(perf_counter())
            frame = renderer.frame(
                status, session.played, len(session.events), active_key,
                hovered_key, session.tap_level,
            )
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(16) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(
                WINDOW, cv2.WND_PROP_VISIBLE
            ) < 1:
                break
            if key in (ord("r"), ord("R")) or (
                key == ord(" ") and status != "Playing"
            ):
                session.start(perf_counter())
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
