"""Launch the desktop piano game."""

import argparse
import json
from pathlib import Path

from src.app.game_window import run_game
from src.app.render import PianoRenderer


def main() -> None:
    parser = argparse.ArgumentParser(description="虚拟钢琴")
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--config", type=Path, default=root / "config/dev.json")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--practice", action="store_true", help="打开看谱练习曲库")
    modes.add_argument("--free", "--replay", action="store_true", help="打开自由练习")
    parser.add_argument("--fullscreen", action="store_true", help="全屏启动")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    page = "library" if args.practice else "free" if args.free else "home"
    run_game(PianoRenderer(config), page, args.fullscreen, config=config)


if __name__ == "__main__":
    main()
