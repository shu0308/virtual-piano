"""把工作副本组装成"解压即可双击运行"的便携发布目录。

为什么必须有这个工具：
    `Start-Piano.bat` 调的是 `%~dp0runtime\\python.exe`，而仓库里**不含** `runtime/`
    与 `models/`（内嵌 Python 与 7.8MB 手部模型都在原始便携版里，`models/` 还被
    .gitignore 排除）。所以"在工作副本里双击"注定失败——发布物必须另外组装。

    V7 之前的发布流程是手工拷目录，没有版本号、没有清单、也没有校验：拷漏 models/
    或漏拷一个 .bat，用户看到的就是"双击没反应"。这里把五件事固化下来：
    ① 从哪儿拷（`--base`，默认自动探测原始便携版）；
    ② 拷了什么（`build_info.json` 里实算的文件数与字节数）；
    ③ 拷完对不对（关键文件 + 无 `__pycache__`/`*.pyc` 残留，任一不满足就删掉半成品）；
    ④ 拿到手的人怎么知道它没坏（`MANIFEST.sha256` 逐文件 sha256 + 字节数，
       配 `--verify <目录>` 复核，退出码 0/1）；
    ⑤ 这一版改了什么（`RELEASE_NOTES.md`，正文摘自 `docs/CHANGELOG.md`，
       没有就退化成"文件数 + 字节数 + commit + 日期"的极简版）。

    `docs/patches` 这类东西进不了包，所以"用哪份源码组装的"只能靠 `build_info.json`
    里的 commit + 清单里的 sha256 反推——这就是 ④ 存在的理由：目录不是可复现产物
    （`built_at` 每次都不同），但**同一个目录**能不能逐位验回去，是可以的。

三份元数据的分工（互不替代）：
    `build_info.json`  给程序读：版本/提交/时间/文件数（`app.main --version` 读它）
    `MANIFEST.sha256`  给校验用：每个文件的 sha256 + 字节数，一行一个，按路径排序
    `RELEASE_NOTES.md` 给人读：这一版是什么、怎么验、改了哪些

数字口径：
    摘要里的文件数/字节数都是**组装完成后重新遍历输出目录实算**的，不是拷贝时的
    累加值；`build_info.json` 自身不计入 `file_count`/`bytes`（口径与
    tests/test_release.py 一致：目录总数减它自己，含清单与说明），末行拿它跟目录
    总占用对一遍，对不上就报错。`payload_*` 是另一回事——只算**拷进来的**文件。

    三份元数据互相指（build_info 记目录合计、说明抄它的数、清单记两者的 sha256），
    而它们自己的字节数又都进"目录合计"，所以先算到不动点再落盘（见
    `_compose_metadata`）：写完再量、量完再写，不收敛就报错，绝不写一份自相矛盾的
    元数据。

用法::

    python -m tools.night.make_release --no-runtime      # 只组装代码，秒级，给测试/联调用
    python -m tools.night.make_release                    # 完整组装（需 391MB 原始便携版）
    python -m tools.night.make_release --zip --force      # 覆盖旧输出并额外打 zip
    python -m tools.night.make_release --verify <发布目录>  # 只读校验，退出码 0/1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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

# 三份由本工具**生成**的元数据（其余文件都是拷进来的载荷）。
MANIFEST_NAME = "MANIFEST.sha256"
NOTES_NAME = "RELEASE_NOTES.md"
CHANGELOG_NAME = "CHANGELOG.md"
GENERATED_FILES = (BUILD_INFO_NAME, MANIFEST_NAME, NOTES_NAME)

# 清单一行：`<sha256>  <字节数>  <相对路径>`。分隔用 `\s+` 而不是固定两个空格：
# 路径里带空格是允许的，反过来靠列数切会切错。刻意不是 `sha256sum` 的两列格式
# （多了一列字节数），所以不能直接喂 `sha256sum -c`——见 §35。
MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})\s+(\d+)\s+(.+)$")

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


# ---------------------------------------------------------------- 校验和


def sha256_file(path: Path, *, chunk: int = 1 << 20) -> str:
    """流式算一个文件的 sha256（不整块读入内存：runtime 里有几十 MB 的 dll）。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _blob_entry(path: str, data: bytes) -> dict:
    """清单里的一个条目：路径 + sha256 + 字节数（三个字段就是清单的三列）。"""
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def scan_files(base: Path, *, exclude: tuple[str, ...] = ()) -> list[dict]:
    """遍历目录实算每个文件的 (相对 POSIX 路径, sha256, 字节数)，按路径排序。

    相对路径一律用 `/` 分隔：清单要能跨平台比对（`as_posix()` 在 Windows 上也给 `/`）。
    """
    base = Path(base)
    skip = set(exclude)
    entries: list[dict] = []
    for item in base.rglob("*"):
        if not item.is_file():
            continue
        path = item.relative_to(base).as_posix()
        if path in skip:
            continue
        entries.append({"path": path, "sha256": sha256_file(item),
                        "size": item.stat().st_size})
    # 自己按 posix 路径排序：`sorted(Path)` 在 Windows 上按小写比较，顺序会跟清单里
    # 写出来的大小写混排对不上（清单要"给出即所见"，不能靠调用方再排一遍）。
    entries.sort(key=lambda entry: entry["path"])
    return entries


def format_manifest(entries: list[dict]) -> str:
    """清单正文：一行一个文件，`<sha256>  <字节数>  <相对路径>`，按路径排序。"""
    ordered = sorted(entries, key=lambda entry: entry["path"])
    return "".join(f"{entry['sha256']}  {entry['size']}  {entry['path']}\n"
                   for entry in ordered)


def parse_manifest(text: str) -> list[dict]:
    """把清单解析成 `[{path, sha256, size}]`；格式坏了抛 :class:`ReleaseError`（带行号）。

    重复路径也当错误：手改过的清单最容易在"同一行出现两次"上给出假通过——其中一份
    对得上就以为整包没事。空行忽略（长度不受行尾差异影响）。
    """
    entries: list[dict] = []
    seen: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        match = MANIFEST_LINE.match(line)
        if match is None:
            raise ReleaseError(
                f"{MANIFEST_NAME} 第 {number} 行不是 `<sha256>  <字节数>  <路径>`：{raw!r}")
        path = match.group(3).strip()
        if path in seen:
            raise ReleaseError(f"{MANIFEST_NAME} 第 {number} 行重复登记了 {path}")
        seen.add(path)
        entries.append({"path": path, "sha256": match.group(1), "size": int(match.group(2))})
    return entries


def verify_release(out_dir: Path) -> dict:
    """逐文件比 sha256 与字节数，返回可断言的报告（`ok` 为真＝完全一致）。

    三种不一致分开记，因为修法不同：
        缺失  清单里有、磁盘上没有 → 拷贝/解压漏了文件
        改动  两边都有但 sha256 或字节数不同 → 文件被改过、或传输截断
        多余  磁盘上有、清单里没有 → 不是这次组装的产物（或清单漏记）
    """
    out_dir = Path(out_dir)
    report: dict = {
        "out_dir": str(out_dir), "ok": False, "manifest": None, "note": "",
        "checked": 0, "bytes": 0, "missing": [], "changed": [], "extra": [],
    }
    if not out_dir.is_dir():
        report["note"] = f"目录不存在：{out_dir}"
        return report
    manifest_path = out_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        report["note"] = (f"缺 {MANIFEST_NAME}：{out_dir} 不是本工具组装的发布目录，"
                          "或者清单被删了")
        return report
    report["manifest"] = str(manifest_path)
    try:
        expected = {entry["path"]: entry
                    for entry in parse_manifest(manifest_path.read_text(encoding="utf-8"))}
    except OSError as exc:
        report["note"] = f"读不了 {MANIFEST_NAME}：{exc}"
        return report
    except ReleaseError as exc:
        report["note"] = str(exc)
        return report

    # 清单自己不进清单（否则要算自己算出来的 hash）；其余文件一个都不能少。
    actual = {entry["path"]: entry for entry in scan_files(out_dir, exclude=(MANIFEST_NAME,))}
    report["checked"] = len(expected)
    report["bytes"] = sum(entry["size"] for entry in expected.values())
    report["missing"] = sorted(set(expected) - set(actual))
    report["extra"] = sorted(set(actual) - set(expected))
    for path in sorted(set(expected) & set(actual)):
        want, got = expected[path], actual[path]
        if (want["sha256"], want["size"]) == (got["sha256"], got["size"]):
            continue
        report["changed"].append({
            "path": path, "sha256": want["sha256"], "size": want["size"],
            "actual_sha256": got["sha256"], "actual_size": got["size"],
        })
    report["ok"] = not (report["missing"] or report["changed"] or report["extra"])
    return report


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


# ---------------------------------------------------------------- 元数据（清单/说明/构建信息）


def changelog_section(text: str, version: str) -> str | None:
    """取 CHANGELOG 里某版本的正文段（`## <版本> …` 到下一个 `## ` 之间）。

    找不到这个版本就退回最新一段（第一个 `## ` 段）——"这一版改了什么"哪怕拿的是
    上一段的正文，也比空着强，缺信息这件事在正文里看得见。连一段都没有返回 None，
    交给调用方去写极简版。
    """
    blocks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        heading = re.match(r"^##\s+(.+?)\s*$", line)
        # `^##\s` 已经排除了 `###`（第三个字符是 `#` 不是空白），不用再单独判。
        if heading:
            blocks.append((heading.group(1), []))
        elif blocks:
            blocks[-1][1].append(line)
    if not blocks:
        return None
    for title, body in blocks:
        if version in title:
            return "\n".join(body).strip() or None
    return "\n".join(blocks[0][1]).strip() or None


def read_changelog(root: Path, out_dir: Path, version: str) -> tuple[str | None, str | None]:
    """找 `docs/CHANGELOG.md`（先看发布目录里的副本，再看工作副本），返回 (正文, 来源)。

    发布目录里的那一份优先：说明要写的是"包里实际带着的变更记录"。读不到、读坏、
    没有对应版本段，一律返回 (None, None) 让调用方退化到极简版——组装不该因为
    一份文档写歪了就失败。
    """
    for base in (Path(out_dir), Path(root)):
        path = base / "docs" / CHANGELOG_NAME
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        section = changelog_section(text, version)
        if section:
            return section, f"docs/{CHANGELOG_NAME}"
    return None, None


def build_notes(ctx: dict, file_count: int, total_bytes: int) -> str:
    """一页发布说明：这是什么、怎么验没坏、这一版改了什么。

    `file_count`/`total_bytes` 由 :func:`_compose_metadata` 迭代到自洽后传进来，
    与 `build_info.json` 里的同名字段**逐字相同**——两个文件同时打开对不上数字，
    是最容易被当成"包坏了"的假故障。
    """
    commit = ctx["commit"] or "无"
    runtime = ("随包（`runtime/` + `models/`）" if ctx["with_runtime"]
               else "未随包（本包只含代码与配置）")
    lines = [
        f"# {APP_NAME} {ctx['version']}（发布说明）",
        "",
        f"- 构建时间（UTC）：{ctx['built_at']}",
        f"- 提交：{commit}（{'有未提交改动' if ctx['dirty'] else 'clean'}）",
        f"- 文件数：{file_count:,} 个；字节数：{total_bytes:,} 字节",
        f"  （口径同 `{BUILD_INFO_NAME}` 的 `file_count`/`bytes`：目录里除 "
        f"`{BUILD_INFO_NAME}` 以外的全部文件，含本说明与 `{MANIFEST_NAME}`）",
        f"- 平台：{PLATFORM_TAG}；运行时：{runtime}",
        "",
        "## 怎么确认这个包没坏",
        "",
        f"1. 包根的 `{MANIFEST_NAME}` 逐行给出 `<sha256>  <字节数>  <相对路径>`"
        "（按路径排序，不含清单自己）。",
        "2. 整包复核（在源码仓库里跑，只读，不改任何文件）：",
        "",
        "   ```",
        "   python -m tools.night.make_release --verify <解压出来的目录>",
        "   ```",
        "",
        "   退出码 0 = 全部一致；1 = 有缺失/改动/多余，逐条列出来。",
        "3. 只看一个文件：`certutil -hashfile src\\app\\main.py SHA256`，与该行的 sha256 对比。",
        f"4. 有 `.zip` 的话，`{BUILD_INFO_NAME}` 的 `zip_sha256` 就是它的 sha256。",
        "",
    ]
    section = ctx.get("changelog")
    if section:
        source = ctx.get("changelog_source") or f"docs/{CHANGELOG_NAME}"
        lines += [f"## 本次变更（摘自 {source}）", "", section, ""]
    else:
        lines += [
            "## 本次变更（极简版）",
            "",
            f"这次构建没有找到可用的 `docs/{CHANGELOG_NAME}`，只留摘要："
            f"{file_count:,} 个文件 / {total_bytes:,} 字节，commit {commit}，"
            f"构建于 {ctx['built_at']}。",
            "",
        ]
    return "\n".join(lines)


def _info_payload(ctx: dict, file_count: int, total_bytes: int) -> dict:
    """`build_info.json` 的字段集合与顺序（顺序固定，diff 才看得懂）。"""
    return {
        "app": APP_NAME,
        "version": ctx["version"],
        "channel": RELEASE_CHANNEL,
        "platform": PLATFORM_TAG,
        "commit": ctx["commit"],
        "dirty": bool(ctx["dirty"]),
        "built_at": ctx["built_at"],
        "file_count": file_count,
        "bytes": total_bytes,
        "with_runtime": bool(ctx["with_runtime"]),
        "zip_sha256": ctx.get("zip_sha256"),
    }


def _compose_metadata(ctx: dict, payload_entries: list[dict]) -> tuple[dict, str, str, str]:
    """算出 (build_info, 说明正文, build_info 文本, 清单文本) 四件，三份文件互指。

    互指关系：`build_info` 记"目录合计减去自己"，说明抄它的这两个数，清单记前两者
    的 sha256 与字节数——而这三份文件自己的字节数又都算进"目录合计"。所以先按一个
    初值算、再用算出来的数重算，直到不变（实测 2 轮收敛）。不收敛就报错：写一份
    自相矛盾的元数据，比不写更糟——用户会照着它验出一堆假故障。
    """
    payload_bytes = sum(entry["size"] for entry in payload_entries)
    # 目录文件数 = 载荷 + build_info + 说明 + 清单；`file_count` 口径要减掉 build_info。
    file_count = len(payload_entries) + len(GENERATED_FILES) - 1
    total_bytes = payload_bytes
    for _ in range(8):
        notes = build_notes(ctx, file_count, total_bytes)
        info_text = json.dumps(_info_payload(ctx, file_count, total_bytes),
                               ensure_ascii=False, indent=2) + "\n"
        notes_blob, info_blob = notes.encode("utf-8"), info_text.encode("utf-8")
        manifest = format_manifest([*payload_entries,
                                    _blob_entry(NOTES_NAME, notes_blob),
                                    _blob_entry(BUILD_INFO_NAME, info_blob)])
        # 目录合计含这三份元数据，`bytes` 的口径是"目录合计减去 build_info 自己"。
        measured = (payload_bytes + len(notes_blob) + len(info_blob)
                    + len(manifest.encode("utf-8")) - len(info_blob))
        if measured == total_bytes:
            return json.loads(info_text), notes, info_text, manifest
        total_bytes = measured
    raise ReleaseError(
        "元数据不收敛：说明/清单/构建信息的字节数与它们记录的数字互相追逐（不该发生）")


def write_metadata(out_dir: Path, *, ctx: dict, payload_entries: list[dict]) -> dict:
    """把三份元数据落盘（先算到自洽再写），返回 build_info 字典。

    一律 `write_bytes`：清单里的 sha256 是按这些字节算的，走 `write_text` 会额外
    做换行翻译，落盘字节与算 hash 时用的字节就未必一致了。
    """
    info, notes, info_text, manifest = _compose_metadata(ctx, payload_entries)
    out_dir = Path(out_dir)
    (out_dir / NOTES_NAME).write_bytes(notes.encode("utf-8"))
    (out_dir / BUILD_INFO_NAME).write_bytes(info_text.encode("utf-8"))
    (out_dir / MANIFEST_NAME).write_bytes(manifest.encode("utf-8"))
    return info


def format_verify(report: dict) -> str:
    """校验报告的可读版：通过就给一行，不通过就逐条列（每类最多 10 条）。"""
    lines = [f"校验目录：{report['out_dir']}"]
    if report["manifest"]:
        lines.append(f"清单：{MANIFEST_NAME}（{report['checked']:,} 条，"
                     f"{report['bytes']:,} 字节）")
    if report["ok"]:
        lines.append(f"[通过] {report['checked']:,} 个文件的 sha256 与字节数全部一致")
        return "\n".join(lines)
    lines.append(f"[失败] 缺失 {len(report['missing'])} / 改动 {len(report['changed'])} / "
                 f"多余 {len(report['extra'])}")
    if report["note"]:
        lines.append(f"  {report['note']}")
    for path in report["missing"][:10]:
        lines.append(f"  缺失：{path}")
    for item in report["changed"][:10]:
        lines.append(f"  改动：{item['path']}（清单 {item['size']:,} 字节/"
                     f"{item['sha256'][:12]}…，实际 {item['actual_size']:,} 字节/"
                     f"{item['actual_sha256'][:12]}…）")
    for path in report["extra"][:10]:
        lines.append(f"  多余：{path}")
    total = len(report["missing"]) + len(report["changed"]) + len(report["extra"])
    if total > 30:
        lines.append(f"  （每类只列前 10 条，合计 {total} 条不一致）")
    return "\n".join(lines)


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

        # 拷进来的这一份就是"载荷"：`payload_*` 只算这些，与元数据里的 `file_count`
        # （目录总数减 build_info.json）不是一回事，摘要里分开写、分别标注口径。
        payload_entries = scan_files(out_dir)
        payload_files = len(payload_entries)
        payload_bytes = sum(entry["size"] for entry in payload_entries)
        built_at = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        section, section_source = read_changelog(root, out_dir, version)
        ctx = {
            "version": version,
            "commit": commit,
            "dirty": bool(dirty),
            "built_at": built_at.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "with_runtime": bool(with_runtime),
            "zip_sha256": None,
            "changelog": section,
            "changelog_source": section_source,
        }
        info = write_metadata(out_dir, ctx=ctx, payload_entries=payload_entries)
        _verify(out_dir, with_runtime=with_runtime)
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
        "zip_sha256": None,
        "dir_name": dir_name,
        "version": version,
        "commit": commit,
        "dirty": bool(dirty),
        "built_at": info["built_at"],
        "with_runtime": bool(with_runtime),
        "payload_files": payload_files,
        "payload_bytes": payload_bytes,
        "manifest_entries": total_files - 1,
        "notes_source": section_source,
        "total_files": total_files,
        "total_bytes": total_bytes,
        "entries": entry_totals(out_dir),
        "skipped": skipped,
        "key_files": [*KEY_FILES, *(KEY_FILES_RUNTIME if with_runtime else ())],
        "build_info": info,
        # make_zip 之后要重写 build_info/清单（它的 sha256 得先有 zip 才有），
        # 载荷清单与 ctx 留着省一次几万文件的重新 hash。
        "_meta": {"ctx": ctx, "payload_entries": payload_entries},
    }
    return report


def _verify(out_dir: Path, *, with_runtime: bool) -> None:
    """四道校验：关键文件在不在、有没有字节码残留、数字自洽、清单自洽。

    最后一道直接用 :func:`verify_release`（就是用户手跑的那条路径）：组装时能过的
    包，用户手里也一定能过——两套逻辑各写一份，迟早会出现"组装说好、校验说坏"。
    """
    required = [*KEY_FILES, MANIFEST_NAME, NOTES_NAME,
                *(KEY_FILES_RUNTIME if with_runtime else ())]
    missing = [name for name in required if not (out_dir / name).is_file()]
    if missing:
        raise ReleaseError(f"组装结果缺关键文件：{'、'.join(missing)}（{out_dir}）")

    bad = forbidden_artifacts(out_dir, skip_roots=RUNTIME_DIRS if with_runtime else ())
    if bad:
        raise ReleaseError("组装结果里有不该出现的残留：" + "、".join(bad[:5]))

    info = json.loads((out_dir / BUILD_INFO_NAME).read_text(encoding="utf-8"))
    info_size = (out_dir / BUILD_INFO_NAME).stat().st_size
    total_files, total_bytes = walk_totals(out_dir)
    if (info["file_count"], info["bytes"]) != (total_files - 1, total_bytes - info_size):
        raise ReleaseError(
            "组装结果与 build_info.json 对不上："
            f"目录实算 {total_files:,} 个文件/{total_bytes:,} 字节，"
            f"而 build_info 记 {info['file_count']:,} 个/{info['bytes']:,} 字节"
            f"（口径：目录总数减去 {BUILD_INFO_NAME} 自己）"
        )

    checked = verify_release(out_dir)
    if not checked["ok"]:
        raise ReleaseError("清单与磁盘对不上（组装阶段）：\n" + format_verify(checked))


def make_zip(report: dict, *, out_root: Path | None = None) -> Path:
    """把组装好的目录打成 zip（解压出同名目录，路径与便携版习惯一致）。

    打完把 zip 的 sha256 记进 `build_info.json`（字段 `zip_sha256`），并重写清单
    让目录里的两份文件继续自洽。

    **zip 是目录的快照**：快照里那份 `build_info.json` 的 `zip_sha256` 还是 null
    ——自己算不出自己的 sha256。解压出来照样能 `--verify` 通过（清单与快照配套），
    只是"zip 的身份"这件事只在目录侧（和摘要）里记着。这是刻意的取舍：要让它也
    自洽就得打两遍 zip（390MB 那档多花约 3 分钟），换一个字段不值得。
    """
    out_dir = Path(report["out_dir"])
    target = (Path(out_root) if out_root is not None else out_dir.parent) / f"{report['dir_name']}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in sorted(out_dir.rglob("*")):
            if item.is_file():
                archive.write(item, Path(report["dir_name"]) / item.relative_to(out_dir))
    report["zip"] = str(target)
    report["zip_sha256"] = _restamp_zip_sha(report, sha256_file(target))
    return target


def _restamp_zip_sha(report: dict, digest: str) -> str:
    """把 zip 的 sha256 写进 build_info.json 并重写清单（目录保持自洽）。"""
    meta = report.get("_meta") or {}
    entries = meta.get("payload_entries")
    if not entries:
        return digest  # 手工拼出来的 report 没有载荷清单：记不上，但 zip 本身没问题
    out_dir = Path(report["out_dir"])
    ctx = dict(meta["ctx"], zip_sha256=digest)
    report["build_info"] = write_metadata(out_dir, ctx=ctx, payload_entries=entries)
    meta["ctx"] = ctx
    report["total_files"], report["total_bytes"] = walk_totals(out_dir)
    report["entries"] = entry_totals(out_dir)
    report["manifest_entries"] = report["total_files"] - 1
    return digest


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
        f"载荷（拷进来的）：{report['payload_files']:,} 个文件，{report['payload_bytes']:,} 字节"
        f"（{_mib(report['payload_bytes'])}）",
        f"生成物：{BUILD_INFO_NAME}、{MANIFEST_NAME}（{report['manifest_entries']:,} 条）、"
        f"{NOTES_NAME}",
        f"目录合计：{report['total_files']:,} 个文件，{report['total_bytes']:,} 字节"
        f"（{_mib(report['total_bytes'])}，含 {BUILD_INFO_NAME}）",
        f"口径：{BUILD_INFO_NAME} 的 file_count/bytes = 目录合计减去它自己"
        f"（{report['manifest_entries']:,} 个文件）；载荷那一行只算拷进来的",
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
    source = report["notes_source"] or f"本次构建摘要（没有可用的 docs/{CHANGELOG_NAME}）"
    lines.append(f"说明：{NOTES_NAME}（来源 {source}）")
    if report["skipped"]:
        lines.append("跳过（不存在）：" + "、".join(report["skipped"]))
    if report.get("zip"):
        size = Path(report["zip"]).stat().st_size
        lines.append(f"zip：{report['zip']}（{size:,} 字节，sha256 "
                     f"{(report.get('zip_sha256') or '未知')[:16]}…）")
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
    parser.add_argument("--verify", type=Path, default=None, metavar="发布目录",
                        help=f"只校验：逐文件比对 {MANIFEST_NAME} 的 sha256 与字节数，"
                             "退出码 0=一致 / 1=有缺失、改动或多余（不写任何文件）")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.verify is not None:
        # 校验是只读操作：目录不存在、清单缺了、清单坏了都走到这里，一律给中文说明 + 退出码 1，
        # 不抛栈——用户手上拿到的可能就是一个已经不完整的目录。
        report = verify_release(args.verify)
        print(format_verify(report))
        return 0 if report["ok"] else 1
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
