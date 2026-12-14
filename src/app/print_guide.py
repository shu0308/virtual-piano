"""Local, optional printing instructions for the physical keyboard."""
import os
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox
import webbrowser

DOCS = Path(__file__).resolve().parents[2] / "docs"


def preference():
    directory = os.getenv("LOCALAPPDATA") or os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(directory) / "VirtualPiano" / "keyboard-printed"


def open_pdf(size):
    path = DOCS / f"keyboard-{size}.pdf"
    if not path.is_file():
        raise FileNotFoundError(path)
    if sys.platform == "win32":
        os.startfile(str(path))
    elif not webbrowser.open(path.as_uri()):
        raise OSError(path)


def show_print_guide(root, *, manual=False):
    if "print_guide" in root.children:
        root.children["print_guide"].lift()
        return
    marker = preference()
    try:
        printed = marker.is_file()
    except OSError:
        printed = False
    if printed and not manual:
        return

    win = tk.Toplevel(root, name="print_guide")
    win.withdraw()
    win.title("虚拟钢琴  ·  打印纸键盘")
    win.transient(root)
    win.resizable(False, False)
    bg, fg, muted, blue = "#191b20", "#f5f7fa", "#c0c6d1", "#8ac8ff"
    win.configure(bg=bg)
    w = min(478, root.winfo_screenwidth() - 72)
    font = "Microsoft YaHei UI"
    box = tk.Frame(win, bg=bg, padx=24, pady=20)
    box.pack(fill="both", expand=True)
    checked = tk.BooleanVar(win, value=printed)

    def label(text, size, color, gap=0, bold=False):
        tk.Label(box, text=text, bg=bg, fg=color, justify="left", wraplength=w,
                 font=(font, -size, "bold" if bold else "normal"),
                 padx=0, pady=0).pack(anchor="w", pady=(gap, 0))

    def launch(size):
        try:
            open_pdf(size)
        except OSError:
            messagebox.showerror("无法打开 PDF",
                                 f"请确认已完整解压，并用 PDF 阅读器打开以下文件。\n{DOCS / ('keyboard-' + size + '.pdf')}",
                                 parent=win)

    def link(size, text):
        button = tk.Button(box, name=size, text=text, command=lambda: launch(size),
                           font=(font, -16, "bold"), cursor="hand2", anchor="w",
                           bg="#262e3b", fg=blue, activebackground="#303e52",
                           activeforeground="white", relief="flat", bd=0, highlightthickness=1,
                           highlightbackground="#374459", highlightcolor=blue, padx=13, pady=9)
        button.pack(fill="x", pady=(14, 0))

    def finish():
        try:
            if checked.get():
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.touch()
            elif printed:
                marker.unlink(missing_ok=True)
        except OSError:
            messagebox.showwarning("设置未保存", "无法保存提醒设置，仍可正常进入游戏。", parent=win)
        win.destroy()

    label("先打印纸键盘", 25, fg, bold=True)
    label("用摄像头弹奏前，请按实际大小（100%）打印，关闭“适合页面”。", 15, muted, 6)
    link("a3", "打开 A3 琴键 PDF     ·     横向打印 1 张")
    label("推荐用 A3 纸，打印后平铺在桌上即可。", 14, muted, 6)
    link("a4", "打开 A4 琴键 PDF     ·     纵向单面打印 2 张")
    label("没有 A3 纸？把两张 A4 纸左右拼起来也可以。沿第 2 张左侧的上下标线裁边，叠到第 1 张右侧标线上，对齐琴键后用胶带粘牢。", 14, muted, 6)
    label("只用鼠标或电脑键盘可以直接进入。主页按 F1 可再次查看。", 14, muted, 14)
    tk.Frame(box, bg="#383e49", height=1).pack(fill="x", pady=(16, 12))
    row = tk.Frame(box, bg=bg)
    row.pack(fill="x")
    tk.Checkbutton(row, name="printed", text="我已打印，下次不再提醒", variable=checked,
                   font=(font, -15), bg=bg, fg=fg, activebackground=bg,
                   activeforeground=fg, selectcolor="#33445f", cursor="hand2",
                   highlightthickness=0, bd=0).pack(side="left")
    go = tk.Button(row, name="continue", text="进入游戏", command=finish, font=(font, -15, "bold"),
                   fg="#101e2c", bg=blue, activebackground="#b4dcff", relief="flat",
                   cursor="hand2", bd=0, padx=18, pady=8)
    go.pack(side="right")
    win.protocol("WM_DELETE_WINDOW", finish)
    win.bind("<Escape>", lambda _: finish())
    win.bind("<Return>", lambda e: e.widget.invoke() if isinstance(e.widget, tk.Button) else finish())
    win.update_idletasks()
    x = root.winfo_rootx() + (root.winfo_width() - win.winfo_reqwidth()) // 2
    y = root.winfo_rooty() + (root.winfo_height() - win.winfo_reqheight()) // 2
    win.geometry(f"+{max(0, x)}+{max(0, y)}")
    win.deiconify()
    win.grab_set()
    go.focus_set()
    return win
