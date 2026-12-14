import tkinter as tk

import pytest

from src.app import print_guide as guide


def test_bundled_keyboard_files(monkeypatch):
    calls = []
    monkeypatch.setattr(guide.os, "startfile", calls.append, raising=False)
    monkeypatch.setattr(guide.webbrowser, "open", lambda url: calls.append(url) or True)
    for size in ("a3", "a4"):
        path = guide.DOCS / f"keyboard-{size}.pdf"
        assert path.read_bytes().startswith(b"%PDF-")
        guide.open_pdf(size)
        assert calls[-1] in (str(path), path.as_uri())
    assert len(calls) == 2


def test_print_reminder_and_reopening(tmp_path, monkeypatch):
    marker = tmp_path / "prefs" / "printed"
    monkeypatch.setattr(guide, "preference", lambda: marker)
    calls = []
    monkeypatch.setattr(guide, "open_pdf", calls.append)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    try:
        def controls(win):
            box = next(iter(win.children.values()))
            return box, list(box.children.values())[-1].children

        box, actions = controls(guide.show_print_guide(root))
        for key in ("a3", "a4"):
            box.children[key].invoke()
        assert calls == ["a3", "a4"]
        actions["continue"].invoke()
        assert not marker.exists()
        _, actions = controls(guide.show_print_guide(root))
        actions["printed"].invoke()
        actions["continue"].invoke()
        assert marker.is_file()
        assert guide.show_print_guide(root) is None
        _, actions = controls(guide.show_print_guide(root, manual=True))
        actions["printed"].invoke()
        actions["continue"].invoke()
        assert not marker.exists()
    finally:
        root.destroy()
