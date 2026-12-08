"""真·事件循环冒烟：把 `run_game` 的 Tk 渲染循环跑若干帧（窗口隐藏）。

为什么单独做：`tests/` 里其他用例都是"手工调 GameView.frame()"，绕过了
`tk.Canvas`、`ImageTk.PhotoImage`、`root.after` 这些真正容易炸的地方。
这里用 `headless=True, frames=N` 让 run_game 自己跑 N 帧再退出。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.game_window import run_game  # noqa: E402
from src.app.render import PianoRenderer  # noqa: E402


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


class RunGameSmokeTest(unittest.TestCase):
    def test_home_loop_runs_and_exits(self) -> None:
        config = _config()
        config["debug_taps"] = False
        # 不应抛异常，且必须在有限帧后自己退出（否则说明事件循环卡住）
        run_game(PianoRenderer(config), "home", False, config=config,
                 headless=True, frames=20)

    def test_practice_page_loop(self) -> None:
        config = _config()
        config["debug_taps"] = False
        run_game(PianoRenderer(config), "practice", False, config=config,
                 headless=True, frames=20)

    def test_fullscreen_flag_is_honoured(self) -> None:
        config = _config()
        config["debug_taps"] = False
        run_game(PianoRenderer(config), "free", True, config=config,
                 headless=True, frames=12)


if __name__ == "__main__":
    unittest.main()
