"""版本与构建信息：一处定义、两种来源（发布包的 json / 开发副本的 git 探测）。

为什么值得钉住：
`--version` 是用户报障时的第一句话，它自己不能出错。三条边界最容易在真机上翻车：

1. **发布目录里没有 git**。`read_build_info` 只能靠 `build_info.json`，取不到不许抛异常；
2. **git 存在但不可用**（dubious ownership、没装 git、超时）。探测失败必须回落成
   `commit 无`，而不是让 `--version` 直接挂掉；
3. **`build_info.json` 可能被改坏**（手改少个逗号、被别的工具覆盖成数组）。
   坏内容要当作"没有"，不能把半个字典喂给下游。

所以这里所有 git 探测都走注入的假探测器——**测试不依赖本机装没装 git**。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 让 python tests/test_build_info.py 不设 PYTHONPATH 也能跑
    sys.path.insert(0, str(ROOT))

from src.core.build_info import (  # noqa: E402
    APP_NAME, BUILD_INFO_NAME, DEV_CHANNEL, RELEASE_CHANNEL, VERSION,
    describe, probe_git, read_build_info,
)


class FakeProbe:
    """记录被调用次数的假探测器：用来证明"读到了 json 就不再问 git"。"""

    def __init__(self, commit=None, dirty=False):
        self.commit = commit
        self.dirty = dirty
        self.calls: list[Path] = []

    def __call__(self, root: Path):
        self.calls.append(Path(root))
        return self.commit, self.dirty


class ReadBuildInfoTest(unittest.TestCase):
    def test_missing_json_falls_back_to_dev_info(self) -> None:
        """开发副本没有 build_info.json：版本取代码常量、channel=dev、built_at 为空。"""
        with tempfile.TemporaryDirectory() as folder:
            probe = FakeProbe("abc1234", dirty=False)
            info = read_build_info(Path(folder), git_probe=probe)
        self.assertEqual(info["version"], VERSION)
        self.assertEqual(info["channel"], DEV_CHANNEL)
        self.assertEqual(info["commit"], "abc1234")
        self.assertFalse(info["dirty"])
        self.assertIsNone(info["built_at"])
        self.assertEqual(len(probe.calls), 1)

    def test_dev_info_marks_dirty_worktree(self) -> None:
        """有未提交改动时 dirty=True——发布包若在脏工作区打出来，这一位必须留着。"""
        with tempfile.TemporaryDirectory() as folder:
            info = read_build_info(Path(folder), git_probe=FakeProbe("abc1234", dirty=True))
        self.assertTrue(info["dirty"])

    def test_gitless_fallback_keeps_commit_empty(self) -> None:
        """没有 git（便携运行时里就是如此）：commit=None、dirty=False，绝不抛异常。"""
        with tempfile.TemporaryDirectory() as folder:
            info = read_build_info(Path(folder), git_probe=lambda root: (None, False))
        self.assertIsNone(info["commit"])
        self.assertFalse(info["dirty"])

    def test_probe_exception_is_contained(self) -> None:
        """注入的探测器自己炸了也不能让版本信息炸——这条曾经是最容易漏的边界。"""
        def boom(root):
            raise RuntimeError("git 没了")

        with tempfile.TemporaryDirectory() as folder:
            info = read_build_info(Path(folder), git_probe=boom)
        self.assertEqual(info["channel"], DEV_CHANNEL)
        self.assertIsNone(info["commit"])

    def test_release_json_wins_and_skips_git(self) -> None:
        """发布目录里以 build_info.json 为准，且**不会**再去调 git（发布包里没有 git）。"""
        payload = {
            "version": "1.2.3", "channel": RELEASE_CHANNEL, "commit": "deadbee",
            "dirty": False, "built_at": "2026-12-09T02:30:00Z",
        }
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / BUILD_INFO_NAME).write_text(
                json.dumps(payload), encoding="utf-8")
            probe = FakeProbe("9999999", dirty=True)
            info = read_build_info(Path(folder), git_probe=probe)
        self.assertEqual(info["version"], "1.2.3")
        self.assertEqual(info["channel"], RELEASE_CHANNEL)
        self.assertEqual(info["commit"], "deadbee")
        self.assertEqual(info["built_at"], "2026-12-09T02:30:00Z")
        self.assertEqual(probe.calls, [])

    def test_partial_json_is_filled_with_defaults(self) -> None:
        """手改过的 json 可能缺键：缺的按发布包口径补齐，别让下游 KeyError。"""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / BUILD_INFO_NAME).write_text('{"version": "9.9.9"}', encoding="utf-8")
            info = read_build_info(Path(folder), git_probe=FakeProbe("abc1234"))
        self.assertEqual(info["version"], "9.9.9")
        self.assertEqual(info["channel"], RELEASE_CHANNEL)
        self.assertIsNone(info["commit"])
        self.assertFalse(info["dirty"])

    def test_broken_json_falls_back_to_dev(self) -> None:
        """内容坏掉（少括号）等价于"没有"：回落 dev，并把 git 探测重新打开。"""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / BUILD_INFO_NAME).write_text('{"version": "1.0.0"', encoding="utf-8")
            probe = FakeProbe("abc1234", dirty=True)
            info = read_build_info(Path(folder), git_probe=probe)
        self.assertEqual(info["channel"], DEV_CHANNEL)
        self.assertEqual(info["version"], VERSION)
        self.assertEqual(info["commit"], "abc1234")
        self.assertEqual(len(probe.calls), 1)

    def test_json_array_is_not_a_build_info(self) -> None:
        """顶层是数组同样当作没有——`["1.0.0"]` 不是构建信息。"""
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / BUILD_INFO_NAME).write_text('["1.0.0"]', encoding="utf-8")
            info = read_build_info(Path(folder), git_probe=FakeProbe())
        self.assertEqual(info["channel"], DEV_CHANNEL)


class DescribeTest(unittest.TestCase):
    def test_dev_line_with_commit_and_dirty(self) -> None:
        """一行摘要的格式（用户会把它抄进群里）。"""
        line = describe({"version": "1.1.0", "channel": "dev", "commit": "f43f666",
                         "dirty": True, "built_at": None})
        self.assertEqual(line, f"{APP_NAME} 1.1.0 (dev, commit f43f666, dirty)")

    def test_missing_commit_never_prints_none(self) -> None:
        """没有 commit 时写"无"——`commit None` 是最容易被截图吐槽的输出。"""
        line = describe({"version": "1.1.0", "channel": "dev", "commit": None, "dirty": False})
        self.assertNotIn("None", line)
        self.assertIn("commit 无", line)
        self.assertEqual(line, f"{APP_NAME} 1.1.0 (dev, commit 无)")

    def test_release_line_carries_built_at(self) -> None:
        """发布包多一段 built_at，方便对照"这个包是哪次组装出来的"。"""
        line = describe({"version": "1.1.0", "channel": "release", "commit": "abc1234",
                         "dirty": False, "built_at": "2026-12-09T02:30:00Z"})
        self.assertIn("release", line)
        self.assertIn("built 2026-12-09T02:30:00Z", line)

    def test_empty_dict_still_readable(self) -> None:
        """全空的字典也不许崩：回落代码内版本 + dev + commit 无。"""
        line = describe({})
        self.assertIn(VERSION, line)
        self.assertIn("commit 无", line)


class ProbeGitTest(unittest.TestCase):
    def test_probe_git_on_plain_folder_does_not_raise(self) -> None:
        """非 git 目录（=发布目录）返回 (None, False)：git 缺失/拒绝工作都不能抛。"""
        with tempfile.TemporaryDirectory() as folder:
            commit, dirty = probe_git(Path(folder))
        self.assertIsNone(commit)
        self.assertFalse(dirty)

    def test_probe_git_on_repo_reports_short_hash(self) -> None:
        """工作副本本身是 git 仓库：能拿到短哈希就顺带证明探测真的连上了 git。

        没装 git 的机器上 commit 为 None —— 这条只在拿得到哈希时断言长度，
        不让"本机有没有 git"变成测试的隐藏依赖。
        """
        commit, dirty = probe_git(ROOT)
        if commit is None:
            self.skipTest("本机没有可用的 git")
        self.assertGreaterEqual(len(commit), 4)
        self.assertIsInstance(dirty, bool)


if __name__ == "__main__":
    unittest.main()
