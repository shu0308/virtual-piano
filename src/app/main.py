"""Launch the desktop piano game, or answer "which build is this / will it run here".

三条互斥的启动模式（`--practice` / `--free` / 无参数）都会开窗口、开摄像头；
`--version` 与 `--selfcheck` 则**一行窗口都不开**：它们要在用户报障时立刻能跑，
哪怕这台机器上 GUI 起不来（缺字体、没有摄像头、显卡驱动坏了）。

退出码：`--version` 恒 0；`--selfcheck` 全通过 0、有失败 1。批处理据此决定是否 pause。
"""

import argparse
import json
import sys
from pathlib import Path

from src.app.selfcheck import collect_checks, format_lines, summary
from src.core.build_info import MODEL_REL, describe, read_build_info

ROOT = Path(__file__).resolve().parents[2]


def _mb(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MB"


def print_version(root: Path, config_path: Path) -> int:
    """一行版本摘要 + 三个关键路径。路径都带存在性，用户抄给队友就能定位问题。"""
    print(describe(read_build_info(root)))
    print(f"仓库根：{root}")
    exists = "存在" if config_path.is_file() else "缺失"
    print(f"配置：{config_path}（{exists}）")
    model = Path(root) / MODEL_REL
    if model.is_file():
        print(f"模型：{model}（存在，{_mb(model.stat().st_size)}）")
    else:
        print(f"模型：{model}（缺失：工作副本不含 models/，发布物必须带 runtime/ 与 models/）")
    return 0


def run_selfcheck(root: Path, *, probe_camera: bool = False) -> int:
    print(describe(read_build_info(root)))
    checks = collect_checks(root, probe_camera=probe_camera)
    for line in format_lines(checks):
        print(line)
    passed, total = summary(checks)
    print()
    if passed == total:
        print(f"自检通过：{total} 项全部 OK。")
        return 0
    print(f"自检未通过：{total - passed} 项失败 / 共 {total} 项，逐项见上。")
    if not probe_camera:
        print("摄像头这一项默认跳过；要真探一次加 --camera（会读到一帧就释放，不落盘）。")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="虚拟钢琴")
    root = ROOT
    parser.add_argument("--config", type=Path, default=root / "config/dev.json")
    # 启动模式与"只看信息"的模式互斥：`--selfcheck --practice` 是误用，直接报错。
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--practice", action="store_true", help="打开看谱练习曲库")
    modes.add_argument("--free", "--replay", action="store_true", help="打开自由练习")
    modes.add_argument("--version", action="store_true", help="打印版本与关键路径后退出（不开窗口）")
    modes.add_argument("--selfcheck", action="store_true", help="逐项自检后退出（不开窗口）")
    parser.add_argument("--fullscreen", action="store_true", help="全屏启动")
    parser.add_argument("--camera", action="store_true",
                        help="自检时真探一次摄像头（默认跳过，读到一帧即释放）")
    args = parser.parse_args(argv)

    if args.version:
        return print_version(root, args.config)
    if args.selfcheck:
        return run_selfcheck(root, probe_camera=args.camera)

    # 只有走到这里才会拖起 GUI：--version/--selfcheck 不该为了打印一行字去 import tkinter。
    from src.app.game_window import run_game
    from src.app.render import PianoRenderer

    config = json.loads(args.config.read_text(encoding="utf-8"))
    page = "library" if args.practice else "free" if args.free else "home"
    run_game(PianoRenderer(config), page, args.fullscreen, config=config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
