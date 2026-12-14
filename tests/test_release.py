"""发布物组装 + 启动自检 + 批处理入口：把"能不能发出去"变成可断言的数字。

为什么这三件事放在一个文件里：
用户拿到的不是一个 Python 包，而是**一个双击就能跑的目录**。目录里少了什么、
`build_info.json` 的数字对不对、`.bat` 有没有把参数透传下去、自检能不能在
"开发副本 / 发布目录"两种形态下给出正确结论——这些是同一件事的四个面：
发出去的东西必须自己说得清自己是什么、以及它在这台机器上跑不跑得起来。

三条硬约束（都在这里钉住）：
1. `build_info.json` 里的 file_count/bytes 必须与磁盘实算一致（口径：目录总数减它自己）；
2. 组装失败**不许**留下半成品目录（半成品比没有更糟：用户会拿去双击）；
3. `.bat` 只能是 ASCII + CRLF，且 `Start-Piano.bat` 必须把 `%*` 透传给 Python。

第 17 轮补上交付面的三件事（见文末 `ManifestTest` / `VerifyTest` / `ReleaseNotesTest`）：
`MANIFEST.sha256` 逐文件校验和、`--verify` 的三种结论与退出码、`RELEASE_NOTES.md`
的模板来源与极简回退。四条新约束：
4. 清单必须覆盖"除清单自己以外的每一个文件"，且 sha256/字节数与磁盘逐位一致；
5. `--verify` 的三种不一致（缺失/改动/多余）各能单独报出，退出码 0/1；
6. `build_info.json` 的 `zip_sha256` 必须等于那个 zip 的真实 sha256；
7. 说明文件里的文件数/字节数必须与 `build_info.json` 同名字段逐字相同（互指元数据要收敛）。

摄像头探测一律用注入的假相机：本项目的测试不许点亮真机摄像头。
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 让 python tests/test_release.py 不设 PYTHONPATH 也能跑
    sys.path.insert(0, str(ROOT))

from src.app.main import main as cli_main  # noqa: E402
from src.app.main import run_selfcheck  # noqa: E402
from src.app.selfcheck import (  # noqa: E402
    CAMERA_TIMEOUT_S, DEV_COPY_HINT, Check, collect_checks, format_line, summary,
)
from src.core.build_info import VERSION, describe, read_build_info  # noqa: E402
from tools.night.make_release import (  # noqa: E402
    CHANGELOG_NAME, MANIFEST_NAME, NOTES_NAME, ReleaseError, assemble, find_base,
    format_manifest, format_summary, format_verify, is_base_dir, make_zip, parse_manifest,
    scan_files, sha256_file, verify_release, walk_totals,
)
from tools.night.make_release import main as release_main  # noqa: E402


# ---------------------------------------------------------------- 测试夹具


def make_fake_repo(base: Path) -> Path:
    """造一个"最小工作副本"：含必需条目 + 各种该被排除的残留。"""
    root = base / "repo"
    files = {
        "src/app/main.py": "print('hi')\n",
        "src/core/thing.py": "X = 1\n",
        "config/dev.json": "{}\n",
        "docs/notes.md": "note\n",
        "docs/patches/0001-old.patch": "diff\n",
        "README.txt": "readme\n",
        "_output/junk/x.bin": "x",
        "src/_analysis/diag.py": "print('diag')\n",
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    # 字节码缓存：三种形态（目录里的 .pyc、顶层的 .pyc）都不该进发布物
    (root / "src" / "__pycache__").mkdir(parents=True, exist_ok=True)
    (root / "src" / "__pycache__" / "thing.cpython-313.pyc").write_bytes(b"junk")
    (root / "src" / "legacy.pyc").write_bytes(b"junk")
    for name in ("Start-Piano.bat", "SelfCheck.bat"):
        (root / name).write_bytes(b"@echo off\r\n")
    return root


def make_fake_portable(base: Path) -> Path:
    """造一个"最小原始便携版"：只要 runtime/python.exe 与模型在，就算合格。

    runtime 里特意放一个 `__pycache__/*.pyc`：内嵌 Python 的启动缓存属于运行时自身，
    组装时必须原样带过去（否则每次启动都要从源码重编译）。
    """
    portable = base / "portable"
    (portable / "runtime").mkdir(parents=True)
    (portable / "runtime" / "python.exe").write_bytes(b"MZ fake interpreter")
    (portable / "runtime" / "__pycache__").mkdir()
    (portable / "runtime" / "__pycache__" / "stdlib.cpython-313.pyc").write_bytes(b"cache")
    (portable / "models").mkdir(parents=True)
    (portable / "models" / "hand_landmarker.task").write_bytes(b"t" * 32)
    return portable


def clean_root(base: Path) -> Path:
    """一个"什么都有"的自检根：模型够大、配置能解析、曲谱是真的 .mid。"""
    root = base / "clean"
    (root / "models").mkdir(parents=True)
    (root / "models" / "hand_landmarker.task").write_bytes(b"t" * 1_200_000)
    (root / "config").mkdir(parents=True)
    (root / "config" / "dev.json").write_text(
        (ROOT / "config" / "dev.json").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "assets" / "charts").mkdir(parents=True)
    for chart in sorted((ROOT / "assets" / "charts").glob("*.mid")):
        (root / "assets" / "charts" / chart.name).write_bytes(chart.read_bytes())
    return root


class FakeCamera:
    """假相机：不碰硬件，只回答"读到一帧/读不到/打不开"。"""

    def __init__(self, frame=None, error: Exception | None = None, size=(640, 480)):
        self.error = error
        self.frame = frame
        self.shape = (size[1], size[0], 3) if frame is None else frame.shape
        self.reads = 0
        self.closed = 0

    def read(self, timeout: float = 0.0):
        self.reads += 1
        if self.error is not None:
            raise self.error
        if self.frame is None:
            return None
        return self.frame, 0.0

    def close(self) -> None:
        self.closed += 1


class NumpyFrame:
    """只需要 `.shape` 的最小"帧"替身：自检不做任何像素运算。"""

    def __init__(self, width: int, height: int) -> None:
        self.shape = (height, width, 3)


# ---------------------------------------------------------------- 组装


class AssembleTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.repo = make_fake_repo(self.base)
        self.out_root = self.base / "out"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self, **kwargs) -> dict:
        kwargs.setdefault("with_runtime", False)
        kwargs.setdefault("git_probe", lambda root: ("abc1234", True))
        base = kwargs.pop("base", None)
        return assemble(self.repo, self.out_root, base, **kwargs)

    def test_no_runtime_copies_code_and_writes_build_info(self) -> None:
        """`--no-runtime` 等价路径：目录名带版本与平台，build_info.json 可解析。"""
        report = self._build()
        out_dir = Path(report["out_dir"])
        self.assertEqual(out_dir.name, f"VirtualPiano-{VERSION}-win64")
        self.assertTrue(out_dir.is_dir())
        info = json.loads((out_dir / "build_info.json").read_text(encoding="utf-8"))
        self.assertEqual(info["version"], VERSION)
        self.assertEqual(info["channel"], "release")
        self.assertEqual(info["commit"], "abc1234")
        self.assertTrue(info["dirty"])
        self.assertTrue(info["built_at"].endswith("Z"))
        self.assertFalse(info["with_runtime"])

    def test_build_info_counts_match_disk(self) -> None:
        """file_count/bytes 是载荷口径：目录总数减去 build_info.json 自己。"""
        report = self._build()
        out_dir = Path(report["out_dir"])
        info = report["build_info"]
        files, size = walk_totals(out_dir)
        json_size = (out_dir / "build_info.json").stat().st_size
        self.assertEqual(info["file_count"], files - 1)
        self.assertEqual(info["bytes"], size - json_size)
        self.assertEqual(report["total_files"], files)
        self.assertEqual(report["total_bytes"], size)

    def test_excludes_bytecode_patches_and_output_dirs(self) -> None:
        """`__pycache__`/`*.pyc`/`docs/patches`/嵌套 `_output`/`_analysis` 都不能进包。"""
        report = self._build()
        out_dir = Path(report["out_dir"])
        copied = [item.relative_to(out_dir).as_posix() for item in out_dir.rglob("*")]
        self.assertFalse([name for name in copied if "__pycache__" in name])
        self.assertFalse([name for name in copied if name.endswith(".pyc")])
        self.assertNotIn("docs/patches/0001-old.patch", copied)
        self.assertNotIn("docs/patches", copied)
        self.assertIn("docs/notes.md", copied)  # 排除的是补丁子目录，不是整个 docs/
        self.assertFalse([name for name in copied if name.startswith("_output/")])
        self.assertFalse([name for name in copied if name.startswith("src/_analysis")])

    def test_second_run_refused_without_force(self) -> None:
        """重复运行不许悄悄覆盖：旧目录原封不动，报错要说清加 --force。"""
        report = self._build()
        marker = Path(report["out_dir"]) / "keep.txt"
        marker.write_text("do not touch\n", encoding="utf-8")
        with self.assertRaises(ReleaseError) as caught:
            self._build()
        self.assertIn("--force", str(caught.exception))
        self.assertTrue(marker.is_file())

    def test_force_overwrites_existing_output(self) -> None:
        report = self._build()
        marker = Path(report["out_dir"]) / "stale.txt"
        marker.write_text("old\n", encoding="utf-8")
        fresh = self._build(force=True)
        self.assertEqual(fresh["out_dir"], report["out_dir"])
        self.assertFalse(marker.exists())

    def test_missing_required_source_fails_and_leaves_nothing(self) -> None:
        """缺 `Start-Piano.bat` 时非零退出（抛错），且不许留下半成品目录。"""
        (self.repo / "Start-Piano.bat").unlink()
        with self.assertRaises(ReleaseError) as caught:
            self._build()
        self.assertIn("Start-Piano.bat", str(caught.exception))
        self.assertFalse((self.out_root / f"VirtualPiano-{VERSION}-win64").exists())

    def test_missing_bat_in_output_is_caught_by_verify(self) -> None:
        """校验真的会看关键文件：把 SelfCheck.bat 换成目录（copy 会跳过它）。"""
        (self.repo / "SelfCheck.bat").unlink()
        (self.repo / "SelfCheck.bat").mkdir()  # 存在但不是文件 ⇒ 拷不进去
        with self.assertRaises(ReleaseError) as caught:
            self._build()
        message = str(caught.exception)
        self.assertIn("SelfCheck.bat", message)
        self.assertFalse((self.out_root / f"VirtualPiano-{VERSION}-win64").exists())

    def test_full_build_copies_runtime_and_models(self) -> None:
        """完整组装走 `--base`：runtime/ 与 models/ 来自原始便携版，不是工作副本。"""
        portable = make_fake_portable(self.base)
        self.assertTrue(is_base_dir(portable))
        report = self._build(with_runtime=True, base=portable)
        out_dir = Path(report["out_dir"])
        self.assertTrue((out_dir / "runtime" / "python.exe").is_file())
        self.assertTrue((out_dir / "models" / "hand_landmarker.task").is_file())
        self.assertTrue(report["build_info"]["with_runtime"])

    def test_full_build_keeps_runtime_bytecode(self) -> None:
        """`runtime/**/*.pyc` 不能被当成"仓库垃圾"删掉：那是内嵌 Python 的启动缓存。

        实测（本机，import numpy+cv2+mediapipe）：带缓存 2.04s，清掉后 3.79s，
        且 `-B` 永远不会写回缓存——删了就每次都付这笔钱。
        """
        portable = make_fake_portable(self.base)
        report = self._build(with_runtime=True, base=portable)
        out_dir = Path(report["out_dir"])
        self.assertTrue((out_dir / "runtime" / "__pycache__" / "stdlib.cpython-313.pyc").is_file())
        # 但工作副本自己的字节码照样不许进包
        self.assertFalse((out_dir / "src" / "legacy.pyc").exists())
        self.assertFalse((out_dir / "src" / "__pycache__").exists())

    def test_non_portable_base_is_rejected(self) -> None:
        """`--base` 指到一个没有 runtime/models 的目录时，要给出中文提示而不是半成品。"""
        empty = self.base / "not-portable"
        empty.mkdir()
        with self.assertRaises(ReleaseError) as caught:
            self._build(with_runtime=True, base=empty)
        self.assertIn("便携版", str(caught.exception))
        self.assertFalse((self.out_root / f"VirtualPiano-{VERSION}-win64").exists())

    def test_find_base_ignores_invalid_candidates(self) -> None:
        """自动探测只认"runtime/python.exe + 模型都在"的目录，别的不算数。"""
        self.assertIsNone(find_base([self.base / "nothing-here"]))
        self.assertIsNone(find_base([self.repo]))
        portable = make_fake_portable(self.base)
        self.assertEqual(find_base([self.repo, portable]), portable)

    def test_entry_totals_and_summary_are_measured(self) -> None:
        """摘要里的数字来自实算：每个顶层条目之和 + build_info.json = 目录总占用。"""
        report = self._build()
        out_dir = Path(report["out_dir"])
        json_size = (out_dir / "build_info.json").stat().st_size
        self.assertEqual(sum(entry["files"] for entry in report["entries"]), report["total_files"])
        self.assertEqual(sum(entry["bytes"] for entry in report["entries"]),
                         report["total_bytes"])
        names = {entry["name"] for entry in report["entries"]}
        self.assertTrue({"src", "config", "Start-Piano.bat", "SelfCheck.bat",
                         "build_info.json"} <= names)
        text = format_summary(report)
        self.assertIn(f"{report['payload_files']:,}", text)
        self.assertIn(f"{report['payload_bytes']:,}", text)
        self.assertNotIn("约", text)
        self.assertGreater(json_size, 0)

    def test_zip_contains_the_same_tree(self) -> None:
        """`--zip` 打出来的条目数与目录文件数一致，且解压后仍是同名顶层目录。"""
        report = self._build()
        archive = make_zip(report)
        self.assertTrue(archive.is_file())
        with zipfile.ZipFile(archive) as zipped:
            names = zipped.namelist()
        self.assertEqual(len(names), report["total_files"])
        self.assertIn(f"{report['dir_name']}/src/app/main.py", names)


# ---------------------------------------------------------------- 批处理入口


class BatchLauncherTest(unittest.TestCase):
    """两个 .bat 是用户真正双击的东西：编码/行尾/参数透传都得锁死。"""

    def _bytes(self, name: str) -> bytes:
        return (ROOT / name).read_bytes()

    def test_start_bat_passes_arguments_through(self) -> None:
        """`%*` 丢失时用户加不了 `--selfcheck`；这里把执行行钉成一字不差。"""
        text = self._bytes("Start-Piano.bat").decode("ascii")
        self.assertIn('pushd "%~dp0"', text)
        self.assertIn("if errorlevel 1 pause", text)
        self.assertIn("popd", text)
        # 真正执行 Python 的那一行必须一字不差：参数透传 + 关闭环境推断与字节码缓存
        launch = [line for line in text.splitlines() if "python.exe" in line]
        self.assertEqual(launch, ['"%~dp0runtime\\python.exe" -E -s -B -m src.app.main %*'])

    def test_selfcheck_bat_calls_python_directly(self) -> None:
        """`SelfCheck.bat` 直接调 python：绕开 `Start-Piano.bat` 里那个条件 pause。"""
        text = self._bytes("SelfCheck.bat").decode("ascii")
        self.assertIn("-m src.app.main --selfcheck", text)
        self.assertIn("pause", text)
        self.assertIn('pushd "%~dp0"', text)
        self.assertIn("popd", text)

    def test_bat_files_are_ascii_crlf(self) -> None:
        """只许 ASCII + CRLF：cmd 遇到 UTF-8 中文会乱码，LF 行尾会让 `if errorlevel` 失灵。"""
        for name in ("Start-Piano.bat", "SelfCheck.bat"):
            data = self._bytes(name)
            data.decode("ascii")  # 非 ASCII 会在这里抛
            self.assertEqual(data.count(b"\n"), data.count(b"\r\n"), f"{name} 有裸 LF")
            self.assertNotIn(b"\r\r", data, f"{name} 行尾重复了 CR")


# ---------------------------------------------------------------- 启动自检


class SelfCheckCollectTest(unittest.TestCase):
    def test_clean_root_passes_everything(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = clean_root(Path(folder))
            checks = collect_checks(root)
        failed = [check for check in checks if not check.ok]
        self.assertEqual(failed, [], f"意外失败：{[f.detail for f in failed]}")
        self.assertEqual(summary(checks), (len(checks), len(checks)))
        self.assertNotIn("摄像头", [check.name for check in checks])

    def test_empty_root_fails_model_config_and_charts(self) -> None:
        """空目录（=只有源码的开发副本）：模型/配置/曲谱三项失败，环境项仍通过。"""
        with tempfile.TemporaryDirectory() as folder:
            checks = collect_checks(Path(folder))
        by_name = {check.name: check for check in checks}
        for name in ("手部模型", "配置文件", "曲谱"):
            self.assertFalse(by_name[name].ok, f"{name} 不该通过")
        for name in ("Python 版本", "numpy", "cv2", "mediapipe", "中文字体"):
            self.assertTrue(by_name[name].ok, f"{name} 该通过：{by_name[name].detail}")
        self.assertIn("models", by_name["手部模型"].detail)
        self.assertIn(DEV_COPY_HINT, by_name["手部模型"].detail)

    def test_undersized_model_is_rejected(self) -> None:
        """模型小于 1MB 视为没下载完——比"文件不存在"更常见的现场故障。"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models").mkdir()
            (root / "models" / "hand_landmarker.task").write_bytes(b"t" * 1024)
            by_name = {check.name: check for check in collect_checks(root)}
        self.assertFalse(by_name["手部模型"].ok)
        self.assertIn("fetch_models", by_name["手部模型"].detail)

    def test_broken_config_is_reported_not_raised(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config").mkdir()
            (root / "config" / "dev.json").write_text("{oops", encoding="utf-8")
            by_name = {check.name: check for check in collect_checks(root)}
        self.assertFalse(by_name["配置文件"].ok)
        self.assertIn("解析失败", by_name["配置文件"].detail)

    def test_format_line_marks_ok_and_failure(self) -> None:
        self.assertTrue(format_line(Check("甲", True, "好")).startswith("[OK]"))
        self.assertTrue(format_line(Check("乙", False, "坏")).startswith("[失败]"))
        self.assertIn("——", format_line(Check("丙", True, "x")))


class SelfCheckCameraTest(unittest.TestCase):
    """摄像头探测只用假相机：真机探测留给现场手跑。"""

    def _camera_cfg(self) -> dict:
        return {"index": 0, "width": 640, "height": 480, "target_fps": 30}

    def test_fake_camera_reads_one_frame_and_is_closed(self) -> None:
        camera = FakeCamera(frame=NumpyFrame(1280, 720))
        with tempfile.TemporaryDirectory() as folder:
            checks = collect_checks(Path(folder), probe_camera=True,
                                    open_camera=lambda: camera)
        last = checks[-1]
        self.assertEqual(last.name, "摄像头")
        self.assertTrue(last.ok, last.detail)
        self.assertIn("1280×720", last.detail)
        self.assertEqual(camera.reads, 1)   # 只读一帧，不多读
        self.assertEqual(camera.closed, 1)  # 一定释放

    def test_camera_that_never_delivers_a_frame_fails_with_hint(self) -> None:
        camera = FakeCamera(frame=None)
        with tempfile.TemporaryDirectory() as folder:
            checks = collect_checks(Path(folder), probe_camera=True,
                                    open_camera=lambda: camera)
        self.assertFalse(checks[-1].ok)
        self.assertIn("读不到帧", checks[-1].detail)

    def test_camera_open_error_becomes_a_failed_check(self) -> None:
        def broken():
            raise RuntimeError("打不开设备（isOpened=False）")

        with tempfile.TemporaryDirectory() as folder:
            checks = collect_checks(Path(folder), probe_camera=True, open_camera=broken)
        self.assertFalse(checks[-1].ok)
        self.assertIn("打不开", checks[-1].detail)

    def test_probe_over_timeout_fails_even_if_a_frame_arrives(self) -> None:
        """超过 5s 就算读到了也判失败：卡住的设备会拖死启动。"""
        ticks = iter([0.0, 0.0, CAMERA_TIMEOUT_S + 1.0])

        camera = FakeCamera(frame=NumpyFrame(640, 480))
        with tempfile.TemporaryDirectory() as folder:
            checks = collect_checks(Path(folder), probe_camera=True,
                                    open_camera=lambda: camera,
                                    clock=lambda: next(ticks, CAMERA_TIMEOUT_S + 1.0))
        self.assertFalse(checks[-1].ok)
        self.assertIn("占用", checks[-1].detail)


class CliExitCodeTest(unittest.TestCase):
    def test_selfcheck_returns_zero_when_everything_passes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = clean_root(Path(folder))
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_selfcheck(root)
        self.assertEqual(code, 0)

    def test_selfcheck_returns_one_when_any_check_fails(self) -> None:
        """退出码是批处理判断依据：有失败必须非零，否则 pause 不生效。"""
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_selfcheck(Path(folder))
        self.assertEqual(code, 1)

    def test_version_is_mutually_exclusive_with_launch_modes(self) -> None:
        with self.assertRaises(SystemExit) as caught, \
                contextlib.redirect_stderr(io.StringIO()):
            cli_main(["--version", "--practice"])
        self.assertEqual(caught.exception.code, 2)

    def test_version_prints_describe_line_and_paths(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = cli_main(["--version"])
        self.assertEqual(code, 0)
        lines = buffer.getvalue().splitlines()
        self.assertEqual(lines[0], describe(read_build_info(ROOT)))
        self.assertIn("仓库根", lines[1])
        self.assertTrue(any(line.startswith("配置：") for line in lines))
        self.assertTrue(any(line.startswith("模型：") for line in lines))


# ---------------------------------------------------------------- 清单与校验和


class MetadataFixture(unittest.TestCase):
    """组装一个 `--no-runtime` 的发布目录供子类使用（每个用例一个临时区）。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.repo = make_fake_repo(self.base)
        self.out_root = self.base / "out"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def build(self, *, out_root: Path | None = None, **kwargs) -> dict:
        kwargs.setdefault("with_runtime", False)
        kwargs.setdefault("git_probe", lambda root: ("abc1234", False))
        return assemble(self.repo, out_root or self.out_root, kwargs.pop("base", None), **kwargs)


class ManifestTest(MetadataFixture):
    """清单是"这个目录有没有被动过"的唯一凭据：格式、覆盖面、排序稳定都得钉死。"""

    def test_manifest_covers_every_file_with_hash_and_size(self) -> None:
        """除清单自己以外，每一个文件都要有一行，且 sha256/字节数与磁盘逐位一致。"""
        out_dir = Path(self.build()["out_dir"])
        listed = {entry["path"]: entry
                  for entry in parse_manifest((out_dir / MANIFEST_NAME).read_text(
                      encoding="utf-8"))}
        on_disk = {entry["path"]: entry
                   for entry in scan_files(out_dir, exclude=(MANIFEST_NAME,))}
        self.assertEqual(set(listed), set(on_disk))
        self.assertNotIn(MANIFEST_NAME, listed)  # 清单不记自己：算不出自己的 sha256
        for path, entry in listed.items():
            self.assertEqual(entry["sha256"], sha256_file(out_dir / path), path)
            self.assertEqual(entry["size"], (out_dir / path).stat().st_size, path)
        # 三份元数据里另外两份也在清单里：它们才是"最容易被手改"的文件
        self.assertIn("build_info.json", listed)
        self.assertIn(NOTES_NAME, listed)

    def test_manifest_is_sorted_lf_and_stable(self) -> None:
        """按路径排序、纯 LF、行尾无残留；同一份载荷再组一次，逐行一致。"""
        out_dir = Path(self.build()["out_dir"])
        data = (out_dir / MANIFEST_NAME).read_bytes()
        self.assertNotIn(b"\r", data)
        self.assertTrue(data.endswith(b"\n"))
        paths = [line.split("  ", 2)[2] for line in data.decode("utf-8").splitlines()]
        self.assertEqual(paths, sorted(paths))

        second = Path(self.build(out_root=self.base / "out2")["out_dir"])
        repeat = (second / MANIFEST_NAME).read_text(encoding="utf-8").splitlines()
        first = data.decode("utf-8").splitlines()
        # `built_at` 每次都不同，所以两份清单只在元数据那两行上有差别；
        # 载荷（拷进来的文件）必须逐行相同——否则"同一份源码两条清单"就没法对账。
        unstable = {"build_info.json", NOTES_NAME}
        payload_first = [line for line in first if line.split("  ", 2)[2] not in unstable]
        payload_repeat = [line for line in repeat if line.split("  ", 2)[2] not in unstable]
        self.assertEqual(payload_first, payload_repeat)

    def test_manifest_parser_rejects_duplicates_and_garbage(self) -> None:
        """手改过的清单最容易在重复行/坏行上给出假通过，两种都要报错。"""
        line = "a" * 64 + "  12  src/app/main.py"
        self.assertEqual(parse_manifest(line), [
            {"path": "src/app/main.py", "sha256": "a" * 64, "size": 12}])
        with self.assertRaises(ReleaseError) as caught:
            parse_manifest(f"{line}\n{line}\n")
        self.assertIn("重复", str(caught.exception))
        with self.assertRaises(ReleaseError) as caught:
            parse_manifest("这不是清单\n")
        self.assertIn("第 1 行", str(caught.exception))

    def test_format_manifest_round_trips_through_parser(self) -> None:
        """写出去的三列能被自己的解析器读回来，且顺序永远是路径序。"""
        text = format_manifest([
            {"path": "b/x.py", "sha256": "b" * 64, "size": 3},
            {"path": "a/y.py", "sha256": "a" * 64, "size": 10},
        ])
        self.assertEqual(text.splitlines()[0].split("  "),
                         ["a" * 64, "10", "a/y.py"])
        self.assertEqual([entry["path"] for entry in parse_manifest(text)],
                         ["a/y.py", "b/x.py"])


class VerifyTest(MetadataFixture):
    """`--verify` 是用户手里唯一的"这个包还完整吗"的答案：三种结论 + 退出码。"""

    def test_fresh_build_verifies_with_exit_code_zero(self) -> None:
        out_dir = Path(self.build()["out_dir"])
        report = verify_release(out_dir)
        self.assertTrue(report["ok"], format_verify(report))
        self.assertEqual((report["missing"], report["changed"], report["extra"]), ([], [], []))
        self.assertEqual(report["checked"], len(scan_files(out_dir, exclude=(MANIFEST_NAME,))))
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = release_main(["--verify", str(out_dir)])
        self.assertEqual(code, 0)
        self.assertIn("[通过]", buffer.getvalue())

    def test_changed_file_is_reported_with_exit_code_one(self) -> None:
        out_dir = Path(self.build()["out_dir"])
        (out_dir / "src" / "app" / "main.py").write_text(
            "print('hi')\nprint('extra')\n", encoding="utf-8")
        report = verify_release(out_dir)
        self.assertFalse(report["ok"])
        self.assertEqual([item["path"] for item in report["changed"]], ["src/app/main.py"])
        self.assertEqual((report["missing"], report["extra"]), ([], []))
        item = report["changed"][0]
        self.assertNotEqual(item["sha256"], item["actual_sha256"])
        self.assertGreater(item["actual_size"], item["size"])
        self.assertIn("改动：src/app/main.py", format_verify(report))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(release_main(["--verify", str(out_dir)]), 1)

    def test_missing_file_is_reported(self) -> None:
        """清单里有、磁盘上没有：拷贝或解压漏了文件。"""
        out_dir = Path(self.build()["out_dir"])
        (out_dir / "docs" / "notes.md").unlink()
        report = verify_release(out_dir)
        self.assertFalse(report["ok"])
        self.assertEqual(report["missing"], ["docs/notes.md"])
        self.assertEqual((report["changed"], report["extra"]), ([], []))
        self.assertIn("缺失：docs/notes.md", format_verify(report))

    def test_extra_file_is_reported(self) -> None:
        """磁盘上有、清单里没有：不是这次组装的产物。"""
        out_dir = Path(self.build()["out_dir"])
        (out_dir / "leftover.tmp").write_text("junk\n", encoding="utf-8")
        report = verify_release(out_dir)
        self.assertFalse(report["ok"])
        self.assertEqual(report["extra"], ["leftover.tmp"])
        self.assertIn("多余：leftover.tmp", format_verify(report))

    def test_three_kinds_of_drift_are_reported_together(self) -> None:
        """一次修一处太慢：三类同时出现时各报各的，不互相盖掉。"""
        out_dir = Path(self.build()["out_dir"])
        (out_dir / "README.txt").write_text("changed\n", encoding="utf-8")
        (out_dir / "config" / "dev.json").unlink()
        (out_dir / "extra.py").write_text("x = 1\n", encoding="utf-8")
        report = verify_release(out_dir)
        self.assertEqual(report["missing"], ["config/dev.json"])
        self.assertEqual([item["path"] for item in report["changed"]], ["README.txt"])
        self.assertEqual(report["extra"], ["extra.py"])
        text = format_verify(report)
        self.assertIn("缺失 1 / 改动 1 / 多余 1", text)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(release_main(["--verify", str(out_dir)]), 1)

    def test_missing_manifest_is_a_clean_failure_not_a_crash(self) -> None:
        """空目录（=拿到的不是发布物）：给中文说明 + 退出码 1，不许抛栈。"""
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder)
            report = verify_release(empty)
            with contextlib.redirect_stdout(io.StringIO()) as buffer:
                code = release_main(["--verify", str(empty)])
        self.assertFalse(report["ok"])
        self.assertEqual(report["checked"], 0)
        self.assertIn(MANIFEST_NAME, report["note"])
        self.assertIn("失败", buffer.getvalue())
        self.assertEqual(code, 1)

    def test_missing_directory_is_reported(self) -> None:
        report = verify_release(self.base / "no-such-release")
        self.assertFalse(report["ok"])
        self.assertIn("不存在", report["note"])
        self.assertIn("失败", format_verify(report))

    def test_zip_sha_field_matches_the_zip(self) -> None:
        """`zip_sha256` 记的必须是那个 zip 的真实 sha256，且在目录里可复核。"""
        report = self.build()
        out_dir = Path(report["out_dir"])
        self.assertIsNone(report["build_info"]["zip_sha256"])  # 没打 zip 就没有
        archive = make_zip(report)
        digest = sha256_file(archive)
        self.assertEqual(report["zip_sha256"], digest)
        info = json.loads((out_dir / "build_info.json").read_text(encoding="utf-8"))
        self.assertRegex(digest, r"^[0-9a-f]{64}$")
        self.assertEqual(info["zip_sha256"], digest)
        # 记完 zip 的 sha 之后目录自己仍然自洽（清单得跟着重写）
        self.assertTrue(verify_release(out_dir)["ok"])

    def test_unzipped_copy_verifies_and_is_a_snapshot(self) -> None:
        """解压出来的目录自带配套清单，所以它自己也能验过；它的 build_info 是快照。"""
        report = self.build()
        archive = make_zip(report)
        with tempfile.TemporaryDirectory() as folder:
            with zipfile.ZipFile(archive) as zipped:
                zipped.extractall(folder)
            copy = Path(folder) / report["dir_name"]
            self.assertTrue(verify_release(copy)["ok"])
            inner = json.loads((copy / "build_info.json").read_text(encoding="utf-8"))
            self.assertIsNone(inner["zip_sha256"])  # 快照里没有：自己算不出自己的 sha256


class ReleaseNotesTest(MetadataFixture):
    """说明讲两件用户真会问的事：这一版改了什么、我的包还完整吗。"""

    def test_notes_take_the_section_for_the_current_version(self) -> None:
        (self.repo / "docs" / CHANGELOG_NAME).write_text(
            "# 变更记录\n\n## 1.1.0\n\n- 甲：3D 深度口径\n\n## 1.0.0\n\n- 乙：基线\n",
            encoding="utf-8")
        report = self.build()
        text = (Path(report["out_dir"]) / NOTES_NAME).read_text(encoding="utf-8")
        self.assertIn("甲：3D 深度口径", text)
        self.assertNotIn("乙：基线", text)  # 只抄当前版本那一段
        self.assertIn(f"docs/{CHANGELOG_NAME}", text)
        self.assertIn(f"--verify", text)  # 说明里要告诉人怎么验
        self.assertEqual(report["notes_source"], f"docs/{CHANGELOG_NAME}")

    def test_notes_fall_back_to_minimal_when_changelog_is_missing(self) -> None:
        """没有 CHANGELOG 时退化成极简版：文件数 + 字节数 + commit + 日期，一样不少。"""
        report = self.build()
        info = report["build_info"]
        text = (Path(report["out_dir"]) / NOTES_NAME).read_text(encoding="utf-8")
        self.assertIn("极简版", text)
        self.assertIn(f"{info['file_count']:,} 个文件", text)
        self.assertIn(f"{info['bytes']:,} 字节", text)
        self.assertIn("abc1234", text)
        self.assertIn(report["built_at"], text)
        self.assertIsNone(report["notes_source"])

    def test_notes_and_build_info_numbers_agree(self) -> None:
        """两份文件同时打开时数字必须逐字相同：对不上是最容易被当成"包坏了"的假故障。"""
        report = self.build()
        out_dir = Path(report["out_dir"])
        info = report["build_info"]
        text = (out_dir / NOTES_NAME).read_text(encoding="utf-8")
        self.assertIn(f"{info['file_count']:,}", text)
        self.assertIn(f"{info['bytes']:,}", text)
        total_files, total_bytes = walk_totals(out_dir)
        info_size = (out_dir / "build_info.json").stat().st_size
        self.assertEqual((info["file_count"], info["bytes"]),
                         (total_files - 1, total_bytes - info_size))

    def test_minimal_repo_without_optional_dirs_does_not_crash(self) -> None:
        """只剩必需条目的工作副本（没有 tests/docs/assets…）：照样能组、能验、能出说明。"""
        for name in ("tests", "scripts", "fixtures", "assets", "docs"):
            shutil.rmtree(self.repo / name, ignore_errors=True)
        report = self.build()
        out_dir = Path(report["out_dir"])
        self.assertTrue((out_dir / MANIFEST_NAME).is_file())
        self.assertTrue((out_dir / NOTES_NAME).is_file())
        self.assertTrue(verify_release(out_dir)["ok"])
        self.assertIn("极简版", (out_dir / NOTES_NAME).read_text(encoding="utf-8"))
        self.assertTrue(report["skipped"])  # 跳过的不为空，摘要里看得见
        self.assertTrue(report["manifest_entries"] > 0)


if __name__ == "__main__":
    unittest.main()