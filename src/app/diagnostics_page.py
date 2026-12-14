"""应用内诊断页的数据、排版与后台自检（第 17 轮）。

为什么需要这一页：
    §6 做了 `build_info`（版本/channel/commit/dirty）与 `selfcheck`（逐项自检），
    但两者只活在命令行里（`--version` / `--selfcheck`）。用户报障时发的是一张截图，
    截图里没有版本号、没有 commit、也没有"到底哪一项坏了"，于是第一轮问答永远是
    "你装的是哪个包 / 你这台机器缺什么"。把这两样搬进窗口，截图就自带证据。

为什么慢的那一段必须离开界面线程：
    `collect_checks` 要 import cv2/mediapipe 并试载 4 份曲谱，本机实测 2.71s
    （见 docs §14）。界面每 24ms 画一帧，同步跑它等于把窗口冻住 2.7 秒——用户会
    以为程序死了。所以进页面先画"正在检查…"，自检在后台线程里跑、结果用队列回传，
    界面线程每帧只做一次 `get_nowait()`。版本行要读 git（两次子进程，本机 30~120ms），
    也跟着一起放后台，否则首帧同样会顿一下。

摄像头为什么写死 `probe_camera=False`：
    自检万一真开了摄像头，指示灯会亮、设备会被独占，而用户点"诊断"时并没有
    这个预期。要探必须是**显式按钮 + 中文提示会点亮指示灯**，本轮不做。

这个模块只管"数字与字"（读文件、造行、折行），像素由
`src/app/game_window.py` 的 `GameView.diagnostics_frame()` 负责画——它那边才有
`put_text` / `draw_button` 那套笔刷。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from time import perf_counter
from typing import Callable

from src.app.practice import RED
from src.app.render import HOVER, MUTED, TAP, WHITE, text_width
from src.app.selfcheck import Check, collect_checks, summary
from src.core.build_info import MODEL_REL, describe, read_build_info

CONFIG_REL = Path("config") / "dev.json"
MISSING = "未设置"

# 版面（stage 像素）：与其它页面同一套左边距与字号档位。
MARGIN = 72
SECTION_STEP = 28          # 小节标题 → 第一行正文
ROW_STEP = 26              # 正文行距
WRAP_STEP = 21             # 同一行的续行
ROW_GAP = 6                # 两条自检项之间
MAX_CHECK_LINES = 14       # 自检表最多画几行（超出写成"另 N 项"，避免溢出画布）
# 自检表的硬下界。底部那行用途说明的基线在 `height - 44`（1024 → 980），
# `.46` 档字高约 13px，所以它的字顶在 967；表里最后一行压到 940 还剩 27px。
# 原先是 900（更保守 40px），第 32 轮实测发现"写完最后一项之后 y 已经越线"，
# 那句"另有 N 项"会落到 936——越过了名义下界却仍然画得下。现在改成按"这一项
# 画完之后会走到哪一行"判据（见 `build_layout`），下界本身放到真正压到提示行
# 之前的 940：既让这条界成立，也不白丢一行自检结果。
TABLE_MAX_Y = 940

TITLE = "诊断 / 关于"
# 这一屏的读数全是只读的；唯一会写盘的是顶栏那两个设置按钮，所以副标题把这件事
# 说清楚，而不是继续声称"不会改动任何配置"（那句话已经不成立了）。
SUBTITLE = "读数只读：版本、路径、运行参数、自检结果；只有顶栏两个设置按钮会改动 config/user.json"
FOOTNOTE = "自检在后台线程里跑，不开摄像头（probe_camera=False）"
PURPOSE = "报障时把这一屏发出来：版本、commit、路径与自检结果就都在里面了"

BREAKS = "；。，、/ "       # 折行时优先在这些字符后面断开


@dataclass(frozen=True)
class Line:
    """一行要画的字。`color` 直接给 BGR，绘制侧只管照着画。"""

    text: str
    x: int
    baseline: int
    size: float
    color: tuple[int, int, int]
    thickness: int = 1
    serif: bool = False

    def right(self) -> float:
        return self.x + text_width(self.text, self.size)


@dataclass(frozen=True)
class Environment:
    """页面的静态部分：版本行 + 三个路径 + 四个运行参数（进页面时读一次）。"""

    version_line: str
    files: tuple[tuple[str, str], ...]
    params: tuple[tuple[str, str], ...]


# ---------------------------------------------------------------------------
# 折行：一行长文案在给定宽度里最多折两行，末行用"…"收口
# ---------------------------------------------------------------------------

def cut_index(text: str, size: float, max_width: float,
              measure: Callable[[str, float], float] = text_width) -> int:
    """能放下的最长前缀长度（二分），并尽量落在分隔符后面。"""
    if measure(text, size) <= max_width:
        return len(text)
    low, high = 1, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if measure(text[:middle], size) <= max_width:
            low = middle
        else:
            high = middle - 1
    for index in range(low, max(1, low - 12), -1):
        if text[index - 1] in BREAKS:
            return index
    return max(1, low)


def elide(text: str, size: float, max_width: float,
          measure: Callable[[str, float], float] = text_width) -> str:
    """把放不下的部分截断并以"…"结尾（二分找最长能放下的前缀）。"""
    if measure(text, size) <= max_width:
        return text
    low, high, best = 1, max(1, len(text) - 1), ""
    while low <= high:
        middle = (low + high) // 2
        candidate = text[:middle] + "…"
        if measure(candidate, size) <= max_width:
            best, low = candidate, middle + 1
        else:
            high = middle - 1
    return best or "…"


def wrap_text(text: str, size: float, max_width: float, *,
              max_lines: int = 2,
              measure: Callable[[str, float], float] = text_width) -> tuple[str, ...]:
    """折行：够宽就原样一行；否则在分隔符处断开，末行截断加"…"。"""
    if max_width <= 0:
        return (text,)
    if measure(text, size) <= max_width:
        return (text,)
    lines: list[str] = []
    rest = text
    while rest and len(lines) < max_lines:
        if measure(rest, size) <= max_width:
            lines.append(rest)
            break
        if len(lines) == max_lines - 1:
            lines.append(elide(rest, size, max_width, measure))
            break
        cut = cut_index(rest, size, max_width, measure)
        lines.append(rest[:cut].rstrip(BREAKS))
        rest = rest[cut:].lstrip(BREAKS)
    return tuple(lines)


# ---------------------------------------------------------------------------
# 读环境：版本 / 路径 / 运行参数（全部只读）
# ---------------------------------------------------------------------------

def describe_file(path: Path, label: str, *, base: Path | None = None) -> tuple[str, str]:
    """`(标签, 说明)`：存在就给字节数，缺失就写缺失（不抛异常）。"""
    try:
        if path.is_file():
            text = str(path.relative_to(base)) if base is not None else str(path)
            return label, f"{text}  {path.stat().st_size:,} 字节"
    except (OSError, ValueError):
        return label, f"{path.name} 读不到（权限或路径异常）"
    text = str(path.relative_to(base)) if base is not None else str(path)
    return label, f"{text}  缺失"


def read_params(config: dict | None) -> tuple[tuple[str, str], ...]:
    """四个运行参数。标签直接写成配置路径，免得没人知道这数字从哪来。"""
    config = config or {}
    detector = config.get("detector") or {}
    vision = config.get("vision") or {}
    ui = config.get("ui") or {}
    judge = config.get("judge") or {}

    offset = judge.get("offset_ms")
    if offset is None:
        offset_text = MISSING
        top = config.get("offset_ms")
        if top is not None:
            offset_text = f"{MISSING}（顶层 offset_ms = {top} 生效）"
    else:
        offset_text = f"{offset} ms"
    return (
        ("检测口径 detector.depth_source", str(detector.get("depth_source", MISSING))),
        ("视图模式 ui.view_mode", str(ui.get("view_mode", MISSING))),
        ("中值窗口 vision.median_window", str(vision.get("median_window", MISSING))),
        ("判定偏移 judge.offset_ms", offset_text),
    )


def load_config(root: Path) -> dict:
    """只读地取一份配置；读不到就是空表（页面会如实写"未设置"）。"""
    try:
        payload = json.loads((Path(root) / CONFIG_REL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def read_environment(root: Path, config: dict | None) -> Environment:
    root = Path(root)
    return Environment(
        version_line=describe(read_build_info(root)),
        files=(
            ("仓库根", str(root)),
            describe_file(root / CONFIG_REL, "配置文件", base=root),
            describe_file(root / MODEL_REL, "模型文件", base=root),
        ),
        params=read_params(config),
    )


# ---------------------------------------------------------------------------
# 后台自检：线程只往队列里放结果，界面线程只做非阻塞读取
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Outcome:
    environment: Environment | None
    checks: tuple[Check, ...]
    elapsed_s: float
    error: str


class SelfCheckRunner:
    """在后台线程里跑自检 + 读环境，结果经队列回传。

    `collect` / `environment` 都可注入——测试用假函数，绝不真的去 import mediapipe，
    也绝不真的开摄像头。默认实现把 `probe_camera=False` **写死**（见模块头）。
    """

    def __init__(self, root: Path, *, config: dict | None = None,
                 collect: Callable[..., list[Check]] | None = None,
                 environment: Callable[[], Environment] | None = None,
                 clock: Callable[[], float] = perf_counter) -> None:
        self.root = Path(root)
        self.config = config
        self._collect = collect or collect_checks
        self._environment = environment
        self._clock = clock
        self._queue: SimpleQueue = SimpleQueue()
        self._thread: Thread | None = None
        self.environment: Environment | None = None
        self.checks: tuple[Check, ...] = ()
        self.elapsed_s: float | None = None
        self.error = ""
        self.running = False

    # -- 界面侧 ---------------------------------------------------------

    def start(self) -> bool:
        """起一轮自检；已经在跑就返回 False（不叠线程）。"""
        if self._thread is not None and self._thread.is_alive():
            return False
        self._drain()          # 丢掉上一轮还没被取走的旧结果，免得盖掉这一轮
        self.running = True
        self.environment = None
        self.checks = ()
        self.elapsed_s = None
        self.error = ""
        self._thread = Thread(target=self._work, name="diagnostics-selfcheck", daemon=True)
        self._thread.start()
        return True

    def poll(self) -> bool:
        """非阻塞地取结果：取到返回 True。每帧调一次，代价是一次队列判空。"""
        try:
            outcome = self._queue.get_nowait()
        except Empty:
            return False
        self.environment = outcome.environment
        self.checks = outcome.checks
        self.elapsed_s = outcome.elapsed_s
        self.error = outcome.error
        self.running = False
        return True

    def wait(self, timeout: float = 20.0) -> bool:
        """等后台线程结束并把结果收进来（只有测试与脚本用，界面不用等）。"""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        self.poll()
        return not self.running

    # -- 工作线程 -------------------------------------------------------

    def _drain(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return

    def _work(self) -> None:
        started = self._clock()
        environment, error = None, ""
        try:
            environment = self._environment() if self._environment else read_environment(
                self.root, self.config if self.config is not None else load_config(self.root))
        except Exception as exc:  # noqa: BLE001 - 版本取不到不该把自检一起带走
            error = f"读环境失败：{type(exc).__name__}: {exc}"
        checks: tuple[Check, ...] = ()
        try:
            checks = tuple(self._collect(self.root, probe_camera=False))
        except Exception as exc:  # noqa: BLE001 - 自检自己炸了要显示原因，不是让页面空着
            error = (error + "；" if error else "") + \
                f"自检失败：{type(exc).__name__}: {exc}"
        self._queue.put(Outcome(environment, checks, self._clock() - started, error))


class DiagnosticsPage:
    """把 runner 与"本页要显示什么"绑在一起：进页面 → 起自检 → 每帧取结果。"""

    def __init__(self, root: Path, *, config: dict | None = None,
                 collect: Callable[..., list[Check]] | None = None,
                 environment: Callable[[], Environment] | None = None,
                 clock: Callable[[], float] = perf_counter) -> None:
        self.runner = SelfCheckRunner(root, config=config, collect=collect,
                                      environment=environment, clock=clock)
        # 排版只在状态变化时重算：一帧要摆二十多行字，逐帧重建徒增开销。
        self._layout_key: tuple | None = None
        self._layout: tuple[Line, ...] = ()

    def start(self) -> bool:
        return self.runner.start()

    def poll(self) -> bool:
        return self.runner.poll()

    def wait(self, timeout: float = 20.0) -> bool:
        return self.runner.wait(timeout)

    @property
    def running(self) -> bool:
        return self.runner.running

    @property
    def environment(self) -> Environment | None:
        return self.runner.environment

    @property
    def checks(self) -> tuple[Check, ...]:
        return self.runner.checks

    def layout(self, *, camera_text: str, width: int, height: int,
               settings: tuple[str, str] = (), settings_note: str = "",
               contact_text: str = "", mic_text: str = "",
               quality_text: str = "") -> tuple[Line, ...]:
        key = (self.runner.checks, self.runner.environment, self.runner.running,
               self.runner.elapsed_s, self.runner.error, camera_text, width, height,
               tuple(settings), settings_note, contact_text, mic_text, quality_text)
        if key != self._layout_key:
            self._layout_key = key
            self._layout = build_layout(
                self.runner.environment, self.runner.checks,
                running=self.runner.running, elapsed_s=self.runner.elapsed_s,
                error=self.runner.error, camera_text=camera_text,
                width=width, height=height, settings=settings,
                settings_note=settings_note, contact_text=contact_text,
                mic_text=mic_text, quality_text=quality_text)
        return self._layout


# ---------------------------------------------------------------------------
# 排版：把上面那些数字变成一串"要画在哪儿的字"
# ---------------------------------------------------------------------------

def summary_line(checks: tuple[Check, ...], *, running: bool,
                 elapsed_s: float | None, error: str) -> tuple[str, tuple[int, int, int]]:
    """自检小节右上角那一行：(文本, 颜色)。"""
    if running:
        return "正在检查…", MUTED
    if not checks:
        return (f"没跑起来：{error}" if error else "还没有结果"), RED if error else MUTED
    passed, total = summary(list(checks))
    text = f"{passed}/{total} 通过"
    if elapsed_s is not None:
        text += f" · 用时 {elapsed_s:.2f}s"
    if passed < total:
        text += f" · {total - passed} 项未通过"
    if error:
        text += "（有步骤失败）"
    return text, TAP if passed == total and not error else RED


# 麦克风辅助那一行按状态上色（按文案前缀判，和"AI 不可用 → MUTED"同一套读法）：
# 红 = 这条路真的坏了；灰 = 按设计关着（配置关闭 / 环境太吵自动停 / 未启动）；白 = 在跑。
MIC_BROKEN = ("无设备", "权限失败", "打不开")
MIC_IDLE = ("关", "噪声太大已停", "未启动")


def _mic_color(text: str) -> tuple[int, int, int]:
    """麦克风辅助读数该用什么颜色（只看状态词，不看数字）。"""
    state = text.split(" ", 1)[-1] if " " in text else text
    if state.startswith(MIC_BROKEN):
        return RED
    if state.startswith(MIC_IDLE):
        return MUTED
    return WHITE


# 标定质量那一行的读法：良好=蓝（与诊断页“有结果”同一个“正常”色）、
# 未知=灰（没标定过，不是故障）、其余三档=黄（提醒该重标/补角标，但不判失败）。
QUALITY_BAD = ("可用", "有风险", "仅半边")


def _quality_color(text: str) -> tuple[int, int, int]:
    """标定质量读数该用什么颜色（只看档名，不看数字）。"""
    if text.startswith(QUALITY_BAD):
        return HOVER
    if text.startswith("未知"):
        return MUTED
    return TAP


def build_layout(environment: Environment | None, checks: tuple[Check, ...], *,
                 running: bool, camera_text: str, width: int, height: int,
                 elapsed_s: float | None = None, error: str = "",
                 settings: tuple[str, str] = (), settings_note: str = "",
                 contact_text: str = "", mic_text: str = "",
                 quality_text: str = "") -> tuple[Line, ...]:
    """整页的排版。纯函数：同输入同输出，测试不用起窗口也能断言每行的位置与颜色。

    纵向是从上往下累加的游标（`y`），因为自检项可能折成两行，总高度事先不可知；
    折行与条数上限一起保证最坏情况也落在 `TABLE_MAX_Y` 以上。

    `settings` / `settings_note` 是"user.json 现场读数"和"上一次点了什么"，
    不传就整段不画（老的调用点版面与之前逐字一致）。

    `contact_text` 是 P3 的"现在用的是哪一种触键策略"（规则 / AI / AI 不可用）。
    不传就整行不画——同样是为了让老的调用点版面逐字不变；传了就紧跟在
    "摄像头（实时）"下面多一行，因为这两件事必须并排看：摄像头开着但 AI 没加载起来，
    用户要能一眼看到。

    `mic_text` 是第 30 轮的"麦克风辅助"读数。它**不新起一行**，而是接在
    "摄像头（实时）"那条读数的右面：整页纵向只剩约 4px 余量（自检表已经压到
    `TABLE_MAX_Y`，再加一行就会把最后一项挤成"另有 N 项"），而这两路都是
    "现场输入通不通"的读数，同一行反而更好对照。不传就一行都不加。

    `quality_text` 是第 15 轮的"标定质量"分级读数（`良好（p95 0.79mm，4 个角标）`）。
    它**自己占一行**（紧跟"摄像头（实时）"之后）：这一条要跟上面的摄像头读数对着看
    （标定是这一路输入的质量），而且它带两个数字，挤进右半截会被 `elide` 截掉。
    代价是自检表少画一行——这是有意的取舍：自检永远能从 `--selfcheck` 重跑，
    现场"该不该重标"却只有这一屏能说清。不传就整段不画，与接线前逐字一致。
    """
    right = width - MARGIN
    lines: list[Line] = []

    def add(text: str, x: int, baseline: int, size: float,
            color: tuple[int, int, int], **kwargs) -> None:
        lines.append(Line(text, x, baseline, size, color, **kwargs))

    add(TITLE, MARGIN, 150, 1.4, WHITE, serif=True)
    add(SUBTITLE, MARGIN, 184, .52, MUTED)
    add(FOOTNOTE, MARGIN, 208, .46, MUTED)

    # -- 版本 -----------------------------------------------------------
    y = 240
    add("版本", MARGIN, y, .5, HOVER)
    y += SECTION_STEP
    if environment is None:
        add("读取中…", MARGIN, y, .56, MUTED)
    else:
        add(environment.version_line, MARGIN, y, .58, WHITE)
    y += 38

    # -- 路径 -----------------------------------------------------------
    add("路径", MARGIN, y, .5, HOVER)
    y += SECTION_STEP
    rows = environment.files if environment is not None else (("仓库根", "读取中…"),)
    for label, text in rows:
        add(label, MARGIN, y, .5, MUTED)
        add(text, MARGIN + 110, y, .5, WHITE)
        y += ROW_STEP
    y += 12

    # -- 运行参数 -------------------------------------------------------
    add("运行参数（前三项与判定偏移取自 config）", MARGIN, y, .5, HOVER)
    y += SECTION_STEP
    rows = environment.params if environment is not None else ()
    for label, text in rows:
        add(label, MARGIN, y, .5, MUTED)
        add(text, MARGIN + 320, y, .5, WHITE)
        y += ROW_STEP
    add("摄像头（实时）", MARGIN, y, .5, MUTED)
    add(camera_text, MARGIN + 320, y, .5, WHITE)
    if mic_text:
        # 第 30 轮：麦克风辅助紧跟在摄像头读数右面（同一基线，见 build_layout 文档）。
        # 颜色沿用本页的读法：红=这条路真的坏了（无设备/权限失败），灰=关着（按设计
        # 停用，就像"AI 不可用"），白=正常在跑。
        after = MARGIN + 320 + text_width(camera_text, .5) + 24
        add(elide(mic_text, .5, right - after), after, y, .5, _mic_color(mic_text))
    y += ROW_STEP
    if quality_text:
        # 第 15 轮：标定质量分级。自己占一行（要带 p95 与角标数两个数字，挤右半截会被截断），
        # 颜色沿用本页读法：良好=蓝、黄=该动手、灰=还不知道（没标定过）。
        add("标定质量（角标数 + 残差 p95）", MARGIN, y, .5, MUTED)
        column = right - MARGIN - 320
        add(elide(quality_text, .5, column), MARGIN + 320, y, .5,
            _quality_color(quality_text))
        y += ROW_STEP
    if contact_text:
        # P3：触键策略。灰标签 + 白值，与上面几行同一套读法；降级时值用 MUTED，
        # 让"AI 不可用"看起来是"这台机器没开这条链路"而不是"出错了"。
        add("触键策略 detector.paper_contact_ai", MARGIN, y, .5, MUTED)
        column = right - MARGIN - 320
        add(elide(contact_text, .5, column), MARGIN + 320, y, .5,
            MUTED if contact_text.startswith("AI 不可用") else WHITE)
        y += ROW_STEP
    y += 14

    # -- 用户设置（只有调用方给了内容才画）-------------------------------
    # 挤成一行是刻意的：这一屏的下半截是自检表，版面多占一行，最下面那一两项
    # 自检就会掉进"另有 N 项"。一行足够说清"文件在哪、和出厂值差几项"。
    if any(settings) or settings_note:
        add("用户设置（自动生成、不入库；顶栏可保存 / 恢复默认）", MARGIN, y, .5, HOVER)
        y += SECTION_STEP
        where, items = settings if settings else ("", "")
        column = right - MARGIN - 320
        add("文件", MARGIN, y, .5, MUTED)
        summary = " · ".join(part for part in (where, items) if part)
        add(elide(summary, .5, column), MARGIN + 320, y, .5, WHITE if summary else MUTED)
        y += ROW_STEP
        if settings_note:
            # 刚点完「保存」/「恢复默认」的那一句：TAP 是"做成了"，RED 是"没做成"。
            add(elide(settings_note, .5, right - MARGIN), MARGIN, y, .5,
                RED if "没能" in settings_note else TAP)
            y += ROW_STEP
        y += 12

    # -- 自检 -----------------------------------------------------------
    add("自检", MARGIN, y, .5, HOVER)
    text, color = summary_line(checks, running=running, elapsed_s=elapsed_s, error=error)
    add(text, right - text_width(text, .5), y, .5, color)
    y += SECTION_STEP

    if running and not checks:
        add("正在检查…（后台线程进行中，界面照常响应）", MARGIN, y, .52, MUTED)
        y += ROW_STEP
    elif not checks:
        add(elide(f"没有自检结果：{error}" if error else "没有自检结果", .52, right - MARGIN),
            MARGIN, y, .52, RED)
        y += ROW_STEP
    else:
        drawn = 0
        limit = min(TABLE_MAX_Y, height - 84)
        for index, check in enumerate(checks):
            mark = "[OK]  " if check.ok else "[失败]"
            head = f"{mark} {check.name} —— "
            parts = wrap_text(head + check.detail, .5, right - MARGIN)
            # 这一项画完之后会走到哪一行：最后那行"另有 N 项"也要占一行，所以
            # 判据用"下一行的起点"而不是"当前起点"——否则写完最后一项时 y 已经
            # 越过 `limit`，那句收口语自己就落到 `TABLE_MAX_Y` 之外（第 32 轮实测
            # 最坏情况落在 936，比名义硬下界低 36px）。
            after = y + ROW_GAP + (ROW_STEP if len(parts) == 1
                                   else ROW_STEP + WRAP_STEP + 2)
            if drawn + len(parts) > MAX_CHECK_LINES or after > limit:
                # 画不下的部分不硬塞：明说还有几项，别让页面把画布撑破。
                add(f"…另有 {len(checks) - index} 项（见 --selfcheck / SelfCheck.bat）",
                    MARGIN, min(y, limit), .5, MUTED)
                break
            for offset, part in enumerate(parts):
                add(part, MARGIN, y + offset * WRAP_STEP, .5,
                    (WHITE if check.ok else RED) if offset == 0 else MUTED)
            drawn += len(parts)
            y += ROW_STEP if len(parts) == 1 else ROW_STEP + WRAP_STEP + 2
            y += ROW_GAP

    add(PURPOSE, MARGIN, height - 44, .46, MUTED)
    return tuple(lines)


__all__ = [
    "CONFIG_REL", "DiagnosticsPage", "Environment", "FOOTNOTE", "Line", "MAX_CHECK_LINES",
    "MIC_BROKEN", "MIC_IDLE", "MARGIN", "MISSING", "Outcome", "PURPOSE", "ROW_STEP",
    "SelfCheckRunner", "SUBTITLE",
    "TABLE_MAX_Y", "TITLE", "build_layout", "cut_index", "describe_file", "elide",
    "load_config", "read_environment", "read_params", "summary_line", "wrap_text",
]
