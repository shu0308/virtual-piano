"""版本与构建信息：一处定义版本号，开发副本与发布目录拿到的是同一套字段。

为什么需要单独一个模块：
    以前"这是哪个版本"只存在于 git 提交和 README 的自然语言里。用户报障时先说
    "我这里是 1.1.0 还是早的包"，而双击启动的便携版**没有 git**——发布目录里
    只有 `build_info.json`。所以读取顺序反过来：先读发布目录的 `build_info.json`，
    读不到才回落到"代码内版本常量 + git 探测"，后者就是开发副本的形态。

为什么 git 探测要吞掉所有异常：
    便携版的 runtime 里没有 git；另外 `git status` 在仓库被标记为 unsafe
    directory 时会直接失败。这两种情况都**不该**让 `--version` 崩掉——版本号
    是排查问题的入口，它自己不能成为新的问题。

字段口径（`build_info.json` 与 dev 兜底完全一致，只差 channel/built_at）：
    version   语义版本号，代码内常量与发布包一致
    channel   `release`（发布包）/ `dev`（工作副本）
    commit    短哈希，取不到为 None
    dirty     工作区是否有未提交改动（无 git 时为 False）
    built_at  UTC ISO8601，仅发布包有
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable

APP_NAME = "纸上虚拟钢琴"
VERSION = "1.1.0"
BUILD_INFO_NAME = "build_info.json"
DEV_CHANNEL = "dev"
RELEASE_CHANNEL = "release"

# 模型/运行时的相对位置，自检与发布工具都从这里取，避免各写一份字符串。
MODEL_REL = Path("models") / "hand_landmarker.task"

# (短哈希, 是否脏)。抽成可注入的参数：测试不该依赖本机装没装 git。
GitProbe = Callable[[Path], "tuple[str | None, bool]"]


def _run_git(root: Path, *args: str) -> str | None:
    """跑一条只读 git 命令，失败统一返回 None。

    `-c safe.directory=<root>`：工作副本是从别处拷来的，owner 常与当前用户不一致，
    不加这一条 `git` 会以 "dubious ownership" 拒绝工作。
    """
    try:
        done = subprocess.run(
            ["git", "-c", f"safe.directory={root}", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=3,
            # 双击启动时不该闪一个黑框出来。
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:  # noqa: BLE001 - 没有 git / 超时 / 权限，一律当作"探测不到"
        return None
    if done.returncode != 0:
        return None
    return done.stdout.strip()


def probe_git(root: Path) -> tuple[str | None, bool]:
    """返回 (短哈希, 是否脏)；取不到哈希时一并返回 (None, False)。"""
    root = Path(root)
    commit = _run_git(root, "rev-parse", "--short", "HEAD")
    if not commit:
        return None, False
    status = _run_git(root, "status", "--porcelain")
    return commit, bool(status)


def _read_json_object(path: Path) -> dict | None:
    """读一个 JSON 对象；文件不存在、内容坏掉、不是对象，都用 None 表示。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def read_build_info(root: Path, *, git_probe: GitProbe | None = None) -> dict:
    """优先读发布目录的 `build_info.json`，读不到就返回开发副本的兜底信息。"""
    root = Path(root)
    payload = _read_json_object(root / BUILD_INFO_NAME)
    if payload is not None:
        info = dict(payload)
        # 手写的 build_info.json 可能缺键；缺的按发布包口径补齐，别让下游 KeyError。
        info.setdefault("version", VERSION)
        info.setdefault("channel", RELEASE_CHANNEL)
        info.setdefault("commit", None)
        info.setdefault("dirty", False)
        info.setdefault("built_at", None)
        return info
    probe = git_probe or probe_git
    try:
        commit, dirty = probe(root)
    except Exception:  # noqa: BLE001 - 注入的探测器也不该让版本信息崩掉
        commit, dirty = None, False
    return {
        "version": VERSION,
        "channel": DEV_CHANNEL,
        "commit": commit or None,
        "dirty": bool(dirty),
        "built_at": None,
    }


def describe(build_info: dict) -> str:
    """一行可读摘要：`纸上虚拟钢琴 1.1.0 (dev, commit f43f666, dirty)`。"""
    parts = [str(build_info.get("channel") or DEV_CHANNEL)]
    commit = build_info.get("commit")
    # 取不到提交号时写"无"而不是 None：这行是要给人看的。
    parts.append(f"commit {commit}" if commit else "commit 无")
    if build_info.get("dirty"):
        parts.append("dirty")
    built_at = build_info.get("built_at")
    if built_at:
        parts.append(f"built {built_at}")
    version = build_info.get("version") or VERSION
    return f"{APP_NAME} {version} ({', '.join(parts)})"
