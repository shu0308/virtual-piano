"""启动自检：不开窗口、不初始化摄像头，先把"这台机器能不能跑起来"逐项判死。

为什么需要它：
    便携版最常见的失败是"双击没反应"或"起来了但黑屏"，原因分散在
    Python 版本、依赖缺失、模型文件没拷全、配置被改坏、系统缺中文字体
    这几处，而程序原来的表现是一句 traceback 或干脆什么都不显示。
    用户看不懂 traceback，但看得懂 `[失败] 手部模型 —— ...`。

设计上刻意分成两半：
    纯函数 `collect_checks()` 只产出 `Check(name, ok, detail)` 列表，
    `src/app/main.py` 只负责打印与设置退出码。这样测试不需要起子进程，
    也不需要真的去探测摄像头（把 opener/clock 传进来即可）。

摄像头为什么默认不探：
    自检大多在"用户就在机器旁边"的场景跑，开一次摄像头会亮灯、会独占设备。
    默认跳过并写明"要探就加 --camera"，加 `--camera` 也只读到一帧就释放，
    不落盘、不推理。

为什么模型缺失要单独说明：
    `models/` 体积大且被 .gitignore 排除，所以**全新克隆的仓库里没有这一项**，
    而 `make_release` 默认会从原始便携版把模型拷进发布目录。提示语必须点明
    "发布目录里才有 models/"，否则用户会以为是包坏了、去重装依赖。
    （注意：当前开发副本 `vp-night/models` 里其实是有模型的——"克隆缺模型"
    不等于"开发副本缺模型"，这个区别只有实测能分清。）
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.core.build_info import MODEL_REL

MIN_PYTHON = (3, 10)
MODEL_MIN_BYTES = 1_000_000  # 真实模型 7.8MB；小于 1MB 基本是没下完或被占位
CAMERA_TIMEOUT_S = 5.0
MODULES = ("numpy", "cv2", "mediapipe")

DEV_COPY_HINT = (
    "目录里没有 models/hand_landmarker.task：全新克隆的仓库不含它（.gitignore 排除 models/），"
    "用 make_release --no-runtime 组装的目录也没有；先跑 scripts/fetch_models.py，"
    "或直接用 make_release 从原始便携版拷贝模型"
)


@dataclass(frozen=True)
class Check:
    """一条自检结果。`detail` 里放"用户看到这句话就知道下一步干什么"的信息。"""

    name: str
    ok: bool
    detail: str


def format_line(check: Check) -> str:
    """一条 `[OK]/[失败] 项目 —— 说明`。失败用两个字而不是符号：Windows 控制台里稳定。"""
    mark = "[OK]  " if check.ok else "[失败]"
    return f"{mark} {check.name} —— {check.detail}"


def format_lines(checks: list[Check]) -> list[str]:
    return [format_line(check) for check in checks]


def _check_python() -> Check:
    version = sys.version_info
    text = f"{version.major}.{version.minor}.{version.micro}"
    need = ".".join(str(part) for part in MIN_PYTHON)
    ok = (version.major, version.minor) >= MIN_PYTHON
    detail = f"{text}（需要 ≥{need}）" if ok else f"{text} 低于 {need}，请换内置运行时"
    return Check("Python 版本", ok, detail)


def _check_module(name: str) -> Check:
    """import 一遍并取 `__version__`。取不到版本号也算通过（有的包不提供）。"""
    try:
        module = __import__(name)
    except Exception as exc:  # noqa: BLE001 - 缺依赖/二进制不兼容都是这里炸
        return Check(name, False, f"import 失败：{type(exc).__name__}: {exc}")
    version = getattr(module, "__version__", None) or "版本号未提供"
    return Check(name, True, str(version))


def _check_model(root: Path) -> Check:
    path = Path(root) / MODEL_REL
    if not path.is_file():
        return Check("手部模型", False, f"{MODEL_REL} 缺失。{DEV_COPY_HINT}")
    size = path.stat().st_size
    if size < MODEL_MIN_BYTES:
        return Check("手部模型", False,
                     f"{MODEL_REL} 只有 {size:,} 字节（<{MODEL_MIN_BYTES:,}），"
                     "像是没下载完，删掉重跑 scripts/fetch_models.py")
    return Check("手部模型", True, f"{MODEL_REL} {size:,} 字节")


def _read_config(root: Path) -> tuple[dict | None, Check]:
    path = Path(root) / "config" / "dev.json"
    if not path.is_file():
        return None, Check("配置文件", False, "config/dev.json 缺失")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, Check("配置文件", False, f"config/dev.json 解析失败：{exc}")
    if not isinstance(payload, dict):
        return None, Check("配置文件", False, "config/dev.json 顶层不是对象")
    return payload, Check("配置文件", True, f"config/dev.json {len(payload)} 个顶层键")


def _check_charts(root: Path) -> Check:
    """用项目自己的 `midi.load` 试载每份 .mid。

    不自己解析 MIDI：载入逻辑里有一堆坑（velocity 0 的 note_on、变速点、伴奏轨），
    自检要验证的正是"项目这套载入代码在这台机器上能不能跑"。
    """
    folder = Path(root) / "assets" / "charts"
    charts = sorted(folder.glob("*.mid")) if folder.is_dir() else []
    if not charts:
        return Check("曲谱", False, f"{folder.name}/ 下没有 .mid（{folder}）")
    from src.core.audio import midi  # 延迟到用时才导：--version 不需要 mido

    broken: list[str] = []
    total = 0
    for chart in charts:
        try:
            track = midi.load(chart)
        except Exception as exc:  # noqa: BLE001 - 坏谱子是数据问题，不是代码问题
            broken.append(f"{chart.name}（{type(exc).__name__}: {exc}）")
            continue
        if not len(track):
            broken.append(f"{chart.name}（0 个音符）")
            continue
        total += len(track)
    if broken:
        return Check("曲谱", False, f"{len(broken)}/{len(charts)} 份载入失败：" + "；".join(broken))
    return Check("曲谱", True, f"{len(charts)} 份 .mid 全部载入，共 {total:,} 个音符")


def _check_font() -> Check:
    """中文字体走 `render.chinese_font` 那一套路径——渲染用它，自检就该验它。"""
    try:
        from src.app.render import chinese_font
    except Exception as exc:  # noqa: BLE001 - cv2/PIL 缺失时连渲染模块都导不进来
        return Check("中文字体", False, f"渲染模块导入失败：{type(exc).__name__}: {exc}")
    try:
        font = chinese_font(24, False)
    except Exception as exc:  # noqa: BLE001 - 找不到字体时 render 抛 RuntimeError
        return Check("中文字体", False, f"{exc}")
    source = getattr(font, "path", "") or "（字体对象没给出路径）"
    return Check("中文字体", True, Path(str(source)).name)


def check_camera(
    camera_cfg: dict | None = None,
    *,
    open_camera: Callable[[], object] | None = None,
    timeout_s: float = CAMERA_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
) -> Check:
    """打开摄像头 → 读一帧 → 立刻释放。**不落盘、不推理、不建线程池之外的资源。**

    `open_camera`/`clock` 可注入：单元测试用假相机与假时钟，避免测试时真的点亮摄像头。
    超时判失败（驱动"打开了却读不出帧"是常见故障，不能无限等）。
    """
    camera_cfg = dict(camera_cfg or {})
    index = int(camera_cfg.get("index", 0))
    opener = open_camera
    if opener is None:
        from src.core.vision.capture import CameraCapture

        def opener() -> object:  # noqa: F811 - 默认实现：与 App 同一套打开逻辑
            return CameraCapture(
                index=index,
                width=int(camera_cfg.get("width", 640)),
                height=int(camera_cfg.get("height", 480)),
                fps=int(camera_cfg.get("target_fps", 30)),
                mirror=False,  # 与 src/app/camera_play.py 一致：镜像只在推理前翻
                fallback_width=camera_cfg.get("fallback_width"),
                fallback_height=camera_cfg.get("fallback_height"),
            ).start()

    started = clock()
    camera = None
    try:
        camera = opener()
        item = camera.read(timeout=max(0.0, timeout_s - (clock() - started)))
    except Exception as exc:  # noqa: BLE001 - CameraOpenError 之外也要兜住
        return Check("摄像头", False, f"摄像头 {index} 打不开：{exc}")
    finally:
        if camera is not None:
            try:
                camera.close()
            except Exception:  # noqa: BLE001 - 关闭失败不影响结论
                pass
    elapsed = clock() - started
    if elapsed > timeout_s:
        return Check("摄像头", False,
                     f"摄像头 {index} 探测用了 {elapsed:.1f}s（上限 {timeout_s:.0f}s）："
                     "设备可能被别的程序占用，或被驱动卡住")
    if item is None:
        return Check("摄像头", False,
                     f"摄像头 {index} 打开了但 {timeout_s:.0f}s 内读不到帧："
                     "换一个 USB 口，或关掉占用摄像头的软件（会议/直播）后重试")
    frame = item[0] if isinstance(item, tuple) else item
    shape = getattr(frame, "shape", None) or ()
    size = f"{shape[1]}×{shape[0]}" if len(shape) >= 2 else "尺寸未知"
    return Check("摄像头", True, f"摄像头 {index} 读到一帧 {size}，用时 {elapsed:.2f}s（未落盘）")


def collect_checks(
    root: Path,
    *,
    probe_camera: bool = False,
    open_camera: Callable[[], object] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> list[Check]:
    """按"由外到内"的顺序给出整张自检表：环境 → 依赖 → 数据 → 界面依赖 → 可选硬件。

    顺序有意如此：前一项失败时后面的项仍有参考价值（例如模型缺失时，
    还想知道配置和字体是否正常），所以这里**不做短路**，一次把话说全。
    """
    root = Path(root)
    checks = [_check_python()]
    checks.extend(_check_module(name) for name in MODULES)
    checks.append(_check_model(root))
    config, config_check = _read_config(root)
    checks.append(config_check)
    checks.append(_check_charts(root))
    checks.append(_check_font())
    if probe_camera:
        checks.append(check_camera(
            (config or {}).get("camera"), open_camera=open_camera, clock=clock))
    return checks


def summary(checks: list[Check]) -> tuple[int, int]:
    """(通过数, 总数)。"""
    return sum(1 for check in checks if check.ok), len(checks)


__all__ = [
    "CAMERA_TIMEOUT_S", "Check", "DEV_COPY_HINT", "MIN_PYTHON", "MODEL_MIN_BYTES",
    "check_camera", "collect_checks", "format_line", "format_lines", "summary",
]
