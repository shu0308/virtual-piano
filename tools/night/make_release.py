"""把工作副本组装成"解压即可双击运行"的便携发布目录。

为什么必须有这个工具：
    `Start-Piano.bat` 调的是 `%~dp0runtime\\python.exe`，而仓库里**不含** `runtime/`
    与 `models/`（内嵌 Python 与 7.8MB 手部模型都在原始便携版里，`models/` 还被
    .gitignore 排除）。所以"在工作副本里双击"注定失败——发布物必须另外组装。

    V7 之前的发布流程是手工拷目录，没有版本号、没有清单、也没有校验：拷漏 models/
    或漏拷一个 .bat，用户看到的就是"双击没反应"。这里把三件事固化下来：
    ① 从哪儿拷（`--base`，默认自动探测原始便携版）；
    ② 拷了什么（`build_info.json` 里实算的文件数与字节数）；
    ③ 拷完对不对（关键文件 + 无 `__pycache__`/`*.pyc` 残留，任一不满足就删掉半成品）。

数字口径：
    摘要里的文件数/字节数都是**组装完成后重新遍历输出目录实算**的，不是拷贝时的
    累加值；`build_info.json` 自身不计入 `file_count`/`bytes`（它记录的是**载荷**），
    末行会把两者相加与目录总占用对一遍，对不上就报错。

用法::

    python -m tools.night.make_release --no-runtime      # 只组装代码，秒级，给测试/联调用
    python -m tools.night.make_release                    # 完整组装（需 391MB 原始便携版）
    python -m tools.night.make_release --zip --force      # 覆盖旧输出并额外打 zip
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# 直接 `python tools/night/make_release.py` 时 sys.path[0] 是 tools/night，import src 会失败。
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.build_info import (  # noqa: E402
    APP_NAME, BUILD_INFO_NAME, MODEL_REL, RELEASE_CHANNEL, VERSION, probe_git,
)

PLATFORM_TAG = "win64"
APP_DIRS = ("src", "tests", "config", "scripts", "fixtures", "assets", "docs")
APP_FILES = ("README.txt", "README.md", "Start-Piano.bat", "SelfCheck.bat")
RUNTIME_DIRS = ("runtime", "models")

# 仓库自带但**不该**进发布物的东西：字节码缓存、产物目录、补丁目录（纯文本，体积不小），
# 以及本机的用户设置 `config/user.json`——那是"我这台机器量出来的值"，打进发布物
# 等于把自己的偏移/曲目塞给每个下载的人（它也不入库，见 .gitignore）。
SKIP_DIR_NAMES = {"__pycache__", ".git", "_output", "_analysis", ".pytest_cache", ".mypy_cache"}
SKIP_SUFFIXES = (".pyc", ".pyo")
SKIP_SUBTREES = (Path("docs") / "patches", Path("config") / "user.json")

# 自检项：任何一条缺失都说明这次组装不能用。
REQUIRED_SOURCES = ("src", "config", "README.txt", "Start-Piano.bat", "SelfCheck.bat")
OPTIONAL_SOURCES = ("tests", "scripts", "fixtures", "assets", "docs", "README.md")
KEY_FILES = ("src/app/main.py", "Start-Piano.bat", "SelfCheck.bat", BUILD_INFO_NAME)
KEY_FILES_RUNTIME = (str(MODEL_REL).replace("\\", "/"), "runtime/python.exe")

# 原始便携版的探测位置：先看与工作副本同级的工作目录，再看绝对路径。
BASE_CANDIDATES = (
    Path("_v7_extract") / "V2_261202VirtualPiano-Windows-x64-TapFix" / "VirtualPiano",
    Path(r"E:\大二上\pyhton小组作业\_v7_extract\V2_261202VirtualPiano-Windows-x64-TapFix\VirtualPiano"),
)


class ReleaseError(RuntimeError):
    """组装无法继续（缺原始包、拒绝覆盖、校验没过）。消息本身就是给用户看的中文说明。"""


# ---------------------------------------------------------------- 源目录探测


def is_base_dir(path: Path) -> bool:
    """原始便携版的判据：内嵌 Python 与手部模型都在。只认这两样，别的都不算数。"""
    path = Path(path)
    return (path / "runtime" / "python.exe").is_file() and (path / MODEL_REL).is_file()


def find_base(candidates=None) -> Path | None:
    """按候选顺序找第一个可用的原始便携版目录；都不可用返回 None。"""
    if candidates is None:
        candidates = [ROOT.parent / item if not item.is_absolute() else item
                      for item in BASE_CANDIDATES]
    for candidate in candidates:
        if is_base_dir(candidate):
            return Path(candidate)
    return None


# ---------------------------------------------------------------- 拷贝与统计


def _is_skipped(path: Path, root: Path, skip: tuple[Path, ...] = (),
                strip_bytecode: bool = True) -> bool:
    """按相对路径判断某个文件/目录是否该排除。

    `skip` 是**相对于 `root`** 的子树（`docs/patches` 这类只能按路径判，光看名字会误伤
    别处的同名目录），由调用方按"正在拷哪个顶层条目"换算好传进来。

    `strip_bytecode` 只对**本仓库的源码**为真：内嵌 `runtime/` 自带的 `.pyc` 是它自己的
    启动缓存，删了会让每次启动都从源码重编译（实测 import numpy+cv2+mediapipe
    从 2.04s 变 3.79s，且 `-B` 永不写回缓存），所以运行时目录原样拷。
    """
    relative = path.relative_to(root)
    if path.is_dir() and path.name in SKIP_DIR_NAMES:
        return True
    if any(relative == item or item in relative.parents for item in skip):
        return True
    if path.is_dir() or not strip_bytecode:
        return False
    if path.suffix.lower() in SKIP_SUFFIXES:
        return True
    return any(parent.name in SKIP_DIR_NAMES for parent in relative.parents)


def copy_tree(source: Path, target: Path, *, skip: tuple[Path, ...] = (),
              strip_bytecode: bool = True) -> tuple[int, int]:
    """递归拷贝并返回 (文件数, 字节数)。排除项在这里一次性挡掉，下游不用再判。"""
    source, target = Path(source), Path(target)
    files = 0
    size = 0
    if source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        return 1, source.stat().st_size
    for item in sorted(source.rglob("*")):
        if _is_skipped(item, source, skip, strip_bytecode):
            continue
        destination = target / item.relative_to(source)
        if item.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, destination)
        files += 1
        size += item.stat().st_size
    return files, size


def walk_totals(path: Path) -> tuple[int, int]:
    """遍历目录实算 (文件数, 字节数)——摘要与校验都以此为准。"""
    files = 0
    size = 0
    for item in sorted(Path(path).rglob("*")):
        if item.is_file():
            files += 1
            size += item.stat().st_size
    return files, size


def forbidden_artifacts(out_dir: Path, *, skip_roots: tuple[str, ...] = ()) -> list[str]:
    """输出目录里不该出现的残留（字节码缓存）。返回相对路径，便于直接打印。

    `skip_roots` 用来放过 `runtime/`：那是内嵌 Python 自带的启动缓存，属于发布物的
    一部分，不是本仓库漏出来的垃圾。
    """
    bad: list[str] = []
    for item in sorted(Path(out_dir).rglob("*")):
        relative = item.relative_to(out_dir)
        if relative.parts and relative.parts[0] in skip_roots:
            continue
        if item.is_dir() and item.name in SKIP_DIR_NAMES:
            bad.append(relative.as_posix() + "/")
        elif item.is_file() and item.suffix.lower() in SKIP_SUFFIXES:
            bad.append(relative.as_posix())
    return bad


def entry_totals(out_dir: Path) -> list[dict]:
    """每个顶层条目的文件数/字节数——实算，供人核对。"""
    entries = []
    for item in sorted(Path(out_dir).iterdir()):
        files, size = walk_totals(item) if item.is_dir() else (1, item.stat().st_size)
        entries.append({"name": item.name, "files": files, "bytes": size})
    return entries


# ---------------------------------------------------------------- 组装


def _check_out_dir(out_dir: Path, *, root: Path, force: bool) -> None:
    """覆盖策略：默认拒绝，`--force` 才清；顺手挡住"把仓库根当输出"这种手滑。"""
    resolved = out_dir.resolve()
    if resolved == root.resolve() or resolved.parent == resolved:
        raise ReleaseError(f"输出目录 {out_dir} 指向工作副本或盘根，拒绝写入")
    if out_dir.exists():
        if not force:
            raise ReleaseError(f"{out_dir} 已存在；确认要覆盖就加 --force")
        shutil.rmtree(out_dir)


def assemble(
    root: Path | None = None,
    out_root: Path | None = None,
    base: Path | None = None,
    *,
    version: str | None = None,
    with_runtime: bool = True,
    force: bool = False,
    git_probe=None,
    now: datetime | None = None,
) -> dict:
    """组装一次发布目录，返回可打印的摘要字典（所有数字均为实算）。

    失败时抛 :class:`ReleaseError`，且**不会**在磁盘上留下半成品目录。
    """
    root = Path(root) if root is not None else ROOT
    out_root = Path(out_root) if out_root is not None else root / "_output" / "release"
    version = version or VERSION
    dir_name = f"VirtualPiano-{version}-{PLATFORM_TAG}"
    out_dir = out_root / dir_name

    missing = [name for name in REQUIRED_SOURCES if not (root / name).exists()]
    if missing:
        raise ReleaseError(f"工作副本缺必需条目：{'、'.join(missing)}（在 {root} 下）")

    if with_runtime:
        base = Path(base) if base is not None else find_base()
        if base is None:
            raise ReleaseError(
                "找不到原始便携版目录（需要含 runtime/python.exe 与 "
                f"{MODEL_REL.as_posix()}）。用 --base 指过去，例如：\n"
                "    python -m tools.night.make_release --base "
                r"E:\大二上\pyhton小组作业\_v7_extract\V2_261202VirtualPiano-Windows-x64-TapFix\VirtualPiano"
            )
        if not is_base_dir(base):
            raise ReleaseError(f"{base} 不像原始便携版（缺 runtime/python.exe 或 {MODEL_REL.as_posix()}）")

    _check_out_dir(out_dir, root=root, force=force)
    out_root.mkdir(parents=True, exist_ok=True)

    commit, dirty = (git_probe or probe_git)(root)
    skipped: list[str] = []
    try:
        for name in (*(RUNTIME_DIRS if with_runtime else ()), *APP_DIRS):
            source = (base if name in RUNTIME_DIRS else root) / name
            if not source.is_dir():
                if with_runtime and name in RUNTIME_DIRS:
                    raise ReleaseError(f"原始便携版里缺 {name}/（{source}）")
                skipped.append(f"{name}/（不存在）")
                continue
            skip = tuple(item.relative_to(name) for item in SKIP_SUBTREES
                         if item.parts and item.parts[0] == name)
            # 运行时目录原样拷（它自带的 .pyc 是启动缓存，删掉每次启动都要重编译）。
            copy_tree(source, out_dir / name, skip=skip,
                      strip_bytecode=name not in RUNTIME_DIRS)
        for name in APP_FILES:
            source = root / name
            if not source.is_file():
                skipped.append(name)
                continue
            copy_tree(source, out_dir / name)

        payload_files, payload_bytes = walk_totals(out_dir)
        built_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        info = {
            "app": APP_NAME,
            "version": version,
            "channel": RELEASE_CHANNEL,
            "platform": PLATFORM_TAG,
            "commit": commit,
            "dirty": bool(dirty),
            "built_at": built_at.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "file_count": payload_files,
            "bytes": payload_bytes,
            "with_runtime": bool(with_runtime),
        }
        info_path = out_dir / BUILD_INFO_NAME
        info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8", newline="\n")
        _verify(out_dir, with_runtime=with_runtime, payload=(payload_files, payload_bytes))
        # 输出路径统一给绝对路径：摘要要能被直接粘进文档/工单。
        out_dir = out_dir.resolve()
    except BaseException:
        # 半成品比没有更糟：用户会拿它去双击。失败一律清干净再抛（--force 已清过旧目录）。
        shutil.rmtree(out_dir, ignore_errors=True)
        raise

    total_files, total_bytes = walk_totals(out_dir)
    report = {
        "out_dir": str(out_dir),
        "zip": None,
        "dir_name": dir_name,
        "version": version,
        "commit": commit,
        "dirty": bool(dirty),
        "built_at": info["built_at"],
        "with_runtime": bool(with_runtime),
        "payload_files": payload_files,
        "payload_bytes": payload_bytes,
        "total_files": total_files,
        "total_bytes": total_bytes,
        "entries": entry_totals(out_dir),
        "skipped": skipped,
        "key_files": [*KEY_FILES, *(KEY_FILES_RUNTIME if with_runtime else ())],
        "build_info": info,
    }
    return report


def _verify(out_dir: Path, *, with_runtime: bool, payload: tuple[int, int]) -> None:
    """三道校验：关键文件在不在、有没有字节码残留、数字对不对得上。"""
    required = [*KEY_FILES, *(KEY_FILES_RUNTIME if with_runtime else ())]
    missing = [name for name in required if not (out_dir / name).exists()]
    if missing:
        raise ReleaseError(f"组装结果缺关键文件：{'、'.join(missing)}（{out_dir}）")

    bad = forbidden_artifacts(out_dir, skip_roots=RUNTIME_DIRS if with_runtime else ())
    if bad:
        raise ReleaseError("组装结果里有不该出现的残留：" + "、".join(bad[:5]))

    payload_files, payload_bytes = payload
    json_files, json_bytes = 1, (out_dir / BUILD_INFO_NAME).stat().st_size
    total_files, total_bytes = walk_totals(out_dir)
    if (total_files, total_bytes) != (payload_files + json_files, payload_bytes + json_bytes):
        raise ReleaseError(
            "组装结果与统计对不上："
            f"目录实算 {total_files:,} 个文件/{total_bytes:,} 字节，"
            f"而统计是 {payload_files:,}+{json_files:,} 个文件/"
            f"{payload_bytes:,}+{json_bytes:,} 字节"
        )


def make_zip(report: dict, *, out_root: Path | None = None) -> Path:
    """把组装好的目录打成 zip（解压出同名目录，路径与便携版习惯一致）。"""
    out_dir = Path(report["out_dir"])
    target = (Path(out_root) if out_root is not None else out_dir.parent) / f"{report['dir_name']}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in sorted(out_dir.rglob("*")):
            if item.is_file():
                archive.write(item, Path(report["dir_name"]) / item.relative_to(out_dir))
    report["zip"] = str(target)
    return target


# ---------------------------------------------------------------- 打印


def _mib(size: int) -> str:
    return f"{size / (1024 * 1024):.1f} MiB"


def format_summary(report: dict) -> str:
    """一份可逐行核对的摘要：数字全部来自组装后的实算。"""
    lines = [
        f"发布目录：{report['out_dir']}",
        f"版本：{report['version']}（{RELEASE_CHANNEL}，commit "
        f"{report['commit'] or '无'}，{'dirty' if report['dirty'] else 'clean'}，"
        f"built_at {report['built_at']}）",
        f"载荷：{report['payload_files']:,} 个文件，{report['payload_bytes']:,} 字节"
        f"（{_mib(report['payload_bytes'])}；不含 {BUILD_INFO_NAME}）",
        f"目录合计：{report['total_files']:,} 个文件，{report['total_bytes']:,} 字节"
        f"（{_mib(report['total_bytes'])}，含 {BUILD_INFO_NAME}）",
        "顶层条目：",
    ]
    width = max((len(entry["name"]) for entry in report["entries"]), default=8)
    for entry in report["entries"]:
        lines.append(
            f"  {entry['name']:<{width}}  {entry['files']:>6,} 个文件  "
            f"{entry['bytes']:>13,} 字节"
        )
    lines.append("关键文件：" + "、".join(
        name for name in report["key_files"] if name != BUILD_INFO_NAME) + " 全部就位")
    if report["skipped"]:
        lines.append("跳过（不存在）：" + "、".join(report["skipped"]))
    if report.get("zip"):
        size = Path(report["zip"]).stat().st_size
        lines.append(f"zip：{report['zip']}（{size:,} 字节）")
    return "\n".join(lines)


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="组装便携发布目录（代码取工作副本，runtime/models 取原始便携版）")
    parser.add_argument("--base", type=Path, default=None,
                        help="原始便携版目录（含 runtime/ 与 models/），默认自动探测")
    parser.add_argument("--out", type=Path, default=None,
                        help="输出根目录，默认 <工作副本>/_output/release")
    parser.add_argument("--zip", action="store_true", help="额外打一个 zip")
    parser.add_argument("--no-runtime", action="store_true",
                        help="只组装代码（不拷 runtime/models），用于快速验证")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的输出目录")
    parser.add_argument("--version", default=None, help=f"覆盖版本号（默认 {VERSION}）")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    try:
        report = assemble(
            ROOT,
            args.out,
            args.base,
            version=args.version,
            with_runtime=not args.no_runtime,
            force=args.force,
        )
    except ReleaseError as exc:
        print(f"组装失败：{exc}", file=sys.stderr)
        return 2
    if args.zip:
        make_zip(report, out_root=None if args.out is None else args.out)
    print(format_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
