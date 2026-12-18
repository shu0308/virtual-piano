"""Windows desktop entry. All piano logic stays in src.app.main."""
import ctypes
from pathlib import Path
import sys
import tkinter as tk

root = Path(__file__).resolve().parent
ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("PianoTeam.VirtualPiano.V8")
from src.app import main
from src.app.game_window import GameView

if sys.argv[1:] == ["--check"]:
    import json
    from types import SimpleNamespace
    from src.core.vision.paper_contact import ContactAssist
    from src.core.vision.hands import HandTracker
    from src.app.print_guide import show_print_guide
    from src.app.camera_play import CameraPlay
    from src.core.stroke_window import StrokeWindow
    window = tk.Tk()
    window.withdraw()
    window.iconbitmap(default=str(root / "piano.ico"))
    show_print_guide(window, manual=True)
    window.update_idletasks()
    window.destroy()
    cfg = json.loads((root / "config/dev.json").read_text("utf8"))
    assert len(ContactAssist().nets) == 2
    assert cfg["multi_frame_confirmation"] and cfg["precision_mode"]
    view = GameView(main.PianoRenderer(cfg), SimpleNamespace(error=False), "home")
    for mode in ("home", "teaching", "practice", "free"):
        if mode in ("practice", "teaching"):
            view.open_library(mode)
            view.choose_song(0)
        else:
            view.enter(mode)
        assert view.frame(1.).shape == (1024,1120,3)
    print("Desktop check OK")
else:
    main.main()
