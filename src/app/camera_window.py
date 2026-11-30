"""Desktop camera screen with placement, calibration, and song controls."""
from pathlib import Path
from time import monotonic
import tkinter as tk
from tkinter import ttk

import cv2
from PIL import Image, ImageTk

from src.app.camera_play import BPM, CameraPlay
from src.app.practice import SONGS

BACKGROUND = "#191818"
TEXT = "#efedeb"


def open_camera_window(root, renderer, config, *, on_close):
    window = tk.Toplevel(root)
    window.title("虚拟钢琴 · 纸键演奏")
    window.configure(background=BACKGROUND)
    window.minsize(620, 520)
    window.geometry(f"{min(930, window.winfo_screenwidth() - 40)}x"
                    f"{min(820, window.winfo_screenheight() - 90)}")
    model = Path(__file__).resolve().parents[2] / "models" / "hand_landmarker.task"
    player = None
    after_id = None
    photos = []
    songs = tuple(song for song in SONGS if max(song.pitches) < len(renderer.names))

    def label(text, **options):
        widget = tk.Label(window, text=text, fg=TEXT, bg=BACKGROUND, **options)
        widget.pack(anchor="w", fill="x", padx=16, pady=(4, 0))
        return widget

    label("纸键演奏", font=("Microsoft YaHei UI", 16, "bold"))
    label("A3 原尺寸打印琴键纸，固定摄像头，把四个角标放进画面。", anchor="w")
    status = label("", anchor="w", justify="left", wraplength=575)
    bar = ttk.Frame(window, padding=(8, 5))
    bar.pack(fill="x", padx=16, pady=5)
    camera_index = tk.StringVar(value=str(config["camera"]["index"]))
    ttk.Label(bar, text="摄像头").pack(side="left")
    index_box = ttk.Spinbox(bar, from_=0, to=9, width=2, textvariable=camera_index, state="readonly")
    index_box.pack(side="left", padx=(2, 4))
    selector = ttk.Combobox(bar, state="readonly", width=16, values=[song.title for song in songs])
    if songs:
        selector.current(0)

    def start():
        nonlocal player
        if player is None and model.is_file():
            camera_config = dict(config["camera"], index=int(camera_index.get()))
            player = CameraPlay(dict(config, camera=camera_config), model)
            player.thread.start()

    def send(command, song=None):
        if player is not None:
            player.commands.put((command, song))

    def disconnect():
        if player is not None:
            player.stop_event.set()

    def close():
        if after_id is not None:
            window.after_cancel(after_id)
        disconnect()
        window.destroy()
        on_close(player.thread if player is not None else None)

    button_open = ttk.Button(bar, text="打开摄像头", command=start)
    button_calibrate = ttk.Button(bar, text="标定琴键", command=lambda: send("calibrate"))
    button_free = ttk.Button(bar, text="自由弹奏", command=lambda: send("round"))
    button_song = ttk.Button(bar, text="开始 / 重弹",
                             command=lambda: send("round", songs[selector.current()]))
    for widget in (button_open, button_calibrate, button_free, selector, button_song,
                   ttk.Button(bar, text="关闭摄像头", command=disconnect)):
        widget.pack(side="left", padx=2)
    camera = tk.Label(window, bg=BACKGROUND, fg=TEXT, text="摄像头预览")
    camera.pack(fill="both", expand=True, padx=16)
    score = label("", anchor="w")
    piano = tk.Label(window, bg=BACKGROUND)
    piano.pack(fill="x", padx=16, pady=(4, 12))

    def present(widget, bgr, width, height):
        picture = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        picture.thumbnail((width, height), Image.Resampling.BILINEAR)
        photo = ImageTk.PhotoImage(picture)
        photos.append(photo)
        widget.configure(image=photo, text="")

    def tick():
        nonlocal player, after_id
        snapshot = player.snapshot if player else None
        if player and player.stop_event.is_set() and not player.thread.is_alive():
            player = snapshot = None
        ready = bool(snapshot and snapshot.calibrated and not player.stop_event.is_set())
        index_box.configure(state="readonly" if player is None else "disabled")
        button_open.configure(state="normal" if player is None and model.is_file() else "disabled")
        button_calibrate.configure(state="normal" if snapshot and snapshot.preview is not None
                                   and not player.stop_event.is_set() else "disabled")
        button_free.configure(state="normal" if ready else "disabled")
        button_song.configure(state="normal" if ready and songs else "disabled")
        status.configure(text=(
            "缺少手部模型，请在项目目录运行 python -m scripts.fetch_models" if not model.is_file()
            else "选择设备编号，点击「打开摄像头」开始" if snapshot is None
            else "正在关闭摄像头…" if player.stop_event.is_set() else snapshot.message
        ))
        photos.clear()
        width = max(420, window.winfo_width() - 40)
        height = max(100, window.winfo_height())
        active = target = None
        played = total = 0
        level = 0.0
        line = "标定后可自由弹奏，也可选曲进行节拍练习。"
        if snapshot and snapshot.preview is not None:
            present(camera, snapshot.preview, width, max(115, min(330, height * 2 // 5)))
            if snapshot.tap is not None:
                key_id, shown_at = snapshot.tap
                level = max(0.0, 1 - (monotonic() - shown_at) / .28)
                if level:
                    active = key_id
            if snapshot.chart and snapshot.stats:
                values = snapshot.stats
                played, total = values["judged"] - values["miss"], values["total"]
                if snapshot.finished:
                    line = (f"练习结束  ·  命中 {played}/{total}  ·  漏弹 {values['miss']}"
                            f"  ·  未匹配 {snapshot.unmatched}  ·  节拍得分 {values['accuracy']:.0f}/100")
                else:
                    elapsed = snapshot.elapsed
                    target_note = next((note for note in snapshot.chart.notes
                                        if note.ts + .20 >= elapsed), None)
                    if target_note is not None:
                        target = target_note.key_id
                        remaining = target_note.ts - elapsed
                        hint = "现在弹" if remaining <= .10 else f"{remaining:.1f} 秒后弹"
                        line = f"{BPM} BPM  ·  {hint} {renderer.names[target]}  ·  {snapshot.result}"
                    else:
                        line = "正在结算…"
            elif active is not None:
                line = f"识别到 {renderer.names[active]}  ·  {snapshot.fps:.0f} FPS"
        else:
            camera.configure(image="", text="摄像头预览")
        score.configure(text=line)
        frame = renderer.frame(played, total, active, tap_level=level, target_key=target,
                               mode="纸键演奏")
        present(piano, frame, width, max(120, min(290, height // 3)))
        after_id = window.after(45, tick)

    window.protocol("WM_DELETE_WINDOW", close)
    window.bind("<Escape>", lambda _event: close())
    start()
    after_id = window.after_idle(tick)
    return window
