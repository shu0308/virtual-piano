"""启动冒烟：不开窗口、不出声地把 run_game 的初始化与贴图路径走一遍。

`tests/` 里的用例都是离屏渲染，不碰 tkinter；但真实启动还会经过
`PianoBackdrop`、`PianoSound`、`ImageTk.PhotoImage`、画布 scale 这几步，
任何一处炸了都是"双击没反应"。这个脚本用 `root.withdraw()` 把窗口藏起来，
只验证这些环节能跑通，然后立刻销毁。

用法::

    python -m tools.night.smoke_launch
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import tkinter as tk

    from PIL import Image, ImageTk

    from src.app.backdrop import PianoBackdrop
    from src.app.game_window import STAGE_HEIGHT, STAGE_WIDTH, GameView, Viewport
    from src.app.render import PianoRenderer
    from src.app.sound import PianoSound

    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    renderer = PianoRenderer(config)
    root = tk.Tk()
    root.withdraw()
    canvas = tk.Canvas(root, width=960, height=620)
    canvas.pack()
    backdrop = PianoBackdrop()
    image_id = canvas.create_image(0, 0, anchor="nw")
    sound = PianoSound(renderer.names)
    view = GameView(renderer, sound, "home")
    viewport = Viewport.fit(960, 620)

    results = []
    for page in ("home", "library", "free", "practice", "teaching"):
        if page == "library":
            view.open_library("teaching")
        elif page in ("practice", "teaching"):
            view.open_library(page)
            view.choose_song(0)
        else:
            view.enter(page)
        frame = view.frame(perf_counter(), viewport)
        scaled = frame if frame.shape[:2] == (viewport.height, viewport.width) else None
        if scaled is None:
            import cv2
            interpolation = cv2.INTER_AREA if viewport.width < STAGE_WIDTH else cv2.INTER_CUBIC
            scaled = cv2.resize(frame, (viewport.width, viewport.height), interpolation=interpolation)
        pixels = ImageTk.PhotoImage(Image.fromarray(scaled[:, :, ::-1]))
        canvas.itemconfigure(image_id, image=pixels)
        root.update_idletasks()
        results.append({"page": view.page, "frame": list(frame.shape), "ok": True})

    backdrop_image = backdrop.for_size(960, 620)
    root.destroy()
    sound.close()
    print(json.dumps({"pages": results, "backdrop": backdrop_image is not None,
                      "sound_error": bool(getattr(sound, "error", False))},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
