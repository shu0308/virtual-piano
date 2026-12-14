"""多分辨率 / 窗口尺寸适配的版面扫描（第 32 轮）：一次跑完四个尺寸。

不开窗口、不点摄像头、不开麦、不出声。做的事分三层，每层都是**能独立核对**的口径：

1. 出图：对每个窗口尺寸调一次 `render_pages.main`（真的合成相机画面、真的标定、
   真的跑自检），图落在 `_output/pages_<W>x<H>/`。这一层回答"这个尺寸下真的画成
   什么样"，同时给出每张图的亮度与墨迹外框（像素口径）。
2. 量矩形：用 `GameView` 自己的几何（`panel_y` / `keybed_rect` /
   `camera_preview_rect`，不是从图里猜），把每页"必须留在舞台里、必须互不重叠"的
   矩形列出来（矩形口径）。舞台是固定的 1120×1024，`Viewport.fit` 只做等比缩放，
   所以**任何越界都是 stage 坐标里的事实**，与窗口大小无关；窗口大小只决定缩放比、
   黑边、以及最小的字在屏幕上还剩几个像素——这三件事分开量，才说得清"某个尺寸下
   到底坏在哪"。
3. 汇总：每尺寸 × 每页面的溢出像素（stage px 与 viewport px）、关键矩形的重叠与
   余量、最小字号在屏幕上的实际像素、以及 `layout_guard` 在该尺寸（含扣掉标题栏的
   真实客户区）下的判定。结果写 `_output/layout_sweep.json`。

`render_pages` 只出 16 张常规图；本工具另补两张它没有的页面（分屏视图、长曲目
结算页）到同一个目录，好让"溢出"这条结论也有像素证据。

用法（仓库根目录，PYTHONPATH 已指向仓库根）::

    & $py -X utf8 tools\\night\\layout_sweep.py
    & $py -X utf8 tools\\night\\layout_sweep.py --no-render          # 复用已有图，只算数
    & $py -X utf8 tools\\night\\layout_sweep.py --json _output/x.json
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(ROOT), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import fake_camera  # noqa: E402 - 同目录模块，路径要先就位
import render_pages as rp  # noqa: E402 - 页面状态的唯一来源：扫描与截图必然是同一套
from src.app.game_window import (  # noqa: E402
    CALIBRATE_BUTTON, CAMERA_BUTTON, HOME_BUTTON, LOOP_TOGGLE_BUTTON, MIN_VIEWPORT_HEIGHT,
    MIN_VIEWPORT_WIDTH, PANEL_X, REFRESH_BUTTON, ROUND_BUTTON, SIDEBAR_LEFT, SIDEBAR_RIGHT,
    SKIP_BUTTON, SONG_BUTTONS, STAGE_HEIGHT, STAGE_WIDTH, VIEW_BUTTON, WIDTH, GameView,
    Viewport, initial_window, layout_guard,
)
from src.app.practice import (  # noqa: E402
    RESULT_ROWS, RESULT_ROW_STEP, RESULT_ROW_STEP_LONG, SCORE_HEIGHT, SCORE_TOP,
)
from src.app.render import APP_BACKGROUND, PianoRenderer, text_width  # noqa: E402

SIZES = ((1280, 720), (1366, 768), (1440, 900), (1920, 1080))
# 本机实测：win32 标题栏 31px（1440×960 屏，`root.winfo_rooty() - root.winfo_y()`）。
# 出图那一步沿用既有约定（把 `--window` 的值当画布尺寸），所以"真实客户区"要另算：
# 一个 1280×720 的窗口，画布只有约 1280×689。
TITLE_BAR_PX = 31
# render_pages 里没有、但这一轮必须看的两页：分屏视图（预览框与键盘的关系）与
# 长曲目结算页（逐音表 18 行 + "其余未列出"那行）。
EXTRA_PAGES = ("06_practice_split", "17_result_long")
# 各页上最小的字号（em）。数字直接对应绘制点的调用，改字号必须同步改这里，
# 否则“最小的字还剩几个像素”会算错——它是这一轮唯一随窗口大小变化的指标。
PAGE_MIN_TEXT_EM = {
    "01_home": .56,          # DIAG_BUTTON 的标题（home() 里 .56 * unit）
    "16_library_midi": .52,  # MIDI 那一排的标题行（曲库页脚提示 .53）
    "06_practice": .36,      # 节拍器的 "BPM" 单位（TEMPO_UNIT）
    "06_practice_split": .36,
    "15_practice_metronome": .36,
    "17_result_long": .5,    # 逐音表末尾那行"… 其余 N 个音未逐条列出"
    "07_teaching": .42,      # 琴键上的快捷键标注（render.draw_key 里 .42）
    "04_free_未标定": .42,
    "13_diagnostics": .46,   # FOOTNOTE / 底部那行用途说明
}


# --------------------------------------------------------------------------
# 出图与像素量测
# --------------------------------------------------------------------------


def pages_dir(size) -> Path:
    return ROOT / "_output" / f"pages_{size[0]}x{size[1]}"


def load_png(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # 中文路径走文件接口
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"读不回来：{path}")
    return image


def ink_bounds(image: np.ndarray):
    """非背景像素的外框 `(left, top, right, bottom)`；整张都是背景时返回 None。"""
    mask = np.any(image != np.asarray(APP_BACKGROUND, dtype=np.uint8), axis=2)
    rows, columns = np.nonzero(mask)
    if rows.size == 0:
        return None
    return int(columns.min()), int(rows.min()), int(columns.max()), int(rows.max())


def pixel_entry(image: np.ndarray, std: float | None = None) -> dict:
    """一张成图的像素读数：是不是空白、墨迹外框、墨迹到四条边的余量。"""
    height, width = image.shape[:2]
    bounds = ink_bounds(image)
    value = round(float(image.std()), 2) if std is None else round(float(std), 2)
    return {
        "size": [int(width), int(height)],
        "std": value,
        "non_blank": bool(value > 5),
        "ink": list(bounds) if bounds else None,
        # 0 表示这一页有内容正贴在（或压在）边上，被裁的风险
        "ink_margin": ([bounds[0], bounds[1], width - 1 - bounds[2], height - 1 - bounds[3]]
                       if bounds else None),
        "ink_touches_edge": (min(bounds[0], bounds[1], width - 1 - bounds[2],
                                 height - 1 - bounds[3]) <= 0 if bounds else False),
    }


def pixel_report(summary: dict) -> dict:
    return {Path(record["file"]).stem: pixel_entry(load_png(Path(record["file"])),
                                                   std=record["std"])
            for record in summary["images"]}


def render_size(size, extras: dict) -> tuple[dict, dict, float]:
    """渲一整个尺寸（16 张常规图 + 2 张补充图），返回 (summary, 像素读数, 耗时秒)。"""
    out = pages_dir(size)
    out.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with redirect_stdout(StringIO()):
        rp.main(["--window", f"{size[0]}x{size[1]}", "--out", str(out)])
    elapsed = perf_counter() - started
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    pixels = pixel_report(summary)
    viewport = Viewport.fit(*size)
    for name in EXTRA_PAGES:
        image, _native = rp.render_page(extras[name], viewport, perf_counter())
        path = out / f"{name}.png"
        rp.save_png(path, image)
        pixels[name] = pixel_entry(image)
    return summary, pixels, elapsed


# --------------------------------------------------------------------------
# 页面状态：与 render_pages 完全同一套（同一批快照、同一条点击路径）
# --------------------------------------------------------------------------


def long_result_page(renderer, sound) -> GameView:
    """结算页的最坏情况：曲库里最长的那首（MIDI 曲 66~107 音）弹完进逐音表。

    内置 8 首最多 17 个音，逐音表连 `RESULT_ROWS` 都用不满；长曲目才会用上
    26px 的行距与“其余 N 个音未逐条列出”那一行，所以溢出风险只在这一页。
    """
    view = GameView(renderer, sound, "home")
    view.open_library("practice")
    longest = max(range(len(view.songs)), key=lambda index: len(view.songs[index].pitches))
    view.choose_song(longest)
    for _ in range(len(view.practice.song.pitches)):
        view.practice.skip()
    view.practice.finish()
    return view


def build_views(config: dict, renderer: PianoRenderer, sound,
                collect=None) -> dict[str, GameView]:
    """把要扫的页都建出来。诊断页默认用**真**自检（本机实测 1.6~2.7s），只用一次；
    传 `collect` 就换成假自检（测试用：要最坏情况的版面，不想真跑一遍自检）。"""
    paper = config["keyboard_paper"]
    frame, calibration = fake_camera.synthetic_camera(
        size=rp.CAMERA_FRAME_SIZE, tilt_deg=rp.DEFAULT_TILT)
    snapshot = fake_camera.fake_snapshot(
        calibration, paper, frame, calibrated=True, hover=12,
        message=f"已标定（重投影 {float(calibration.reproj_err_px):.2f}px），可以敲击琴键纸")
    raw = fake_camera.fake_snapshot(
        calibration, paper, frame, calibrated=False, hover=None, message=rp.UNINITIALISED)
    split = rp.practice_page(renderer, sound, snapshot)[0]
    split.view_mode = "split"
    return {
        "01_home": rp.home_page(renderer, sound)[0],
        "16_library_midi": rp.library_midi_page(renderer, sound)[0],
        "06_practice": rp.practice_page(renderer, sound, snapshot)[0],
        "06_practice_split": split,
        "15_practice_metronome": rp.metronome_page(renderer, sound, snapshot)[0],
        "17_result_long": long_result_page(renderer, sound),
        "07_teaching": rp.teaching_page(renderer, sound, snapshot)[0],
        "04_free_未标定": rp.free_page(renderer, sound, raw)[0],
        "13_diagnostics": rp.diagnostics_page_view(renderer, sound, config, collect=collect)[0],
    }


# --------------------------------------------------------------------------
# 矩形：每页"必须留在舞台里 / 必须互不重叠"的那些框（stage 像素）
# --------------------------------------------------------------------------


def panel_rect(view: GameView, renderer: PianoRenderer) -> tuple[int, int, int, int]:
    """面板矩形：练习页比其它页多插一条成绩带（`practice_frame` 把它拼进画布）。"""
    height = renderer.background.shape[0]
    if view.page == "practice" and view.practice is not None:
        height += SCORE_HEIGHT
    return (PANEL_X, view.panel_y, PANEL_X + WIDTH, view.panel_y + height)


def score_box_rect(view: GameView, renderer: PianoRenderer) -> tuple[int, int, int, int]:
    """「得分」盒：`draw_score_counter` 里写死的 `(right-166, 39)~(right, 89)`。"""
    right = PANEL_X + renderer.right
    return (right - 166, view.panel_y + 39, right, view.panel_y + 89)


def score_band_rect(view: GameView) -> tuple[int, int, int, int]:
    top = view.panel_y + SCORE_TOP
    return (PANEL_X, top, PANEL_X + WIDTH, top + SCORE_HEIGHT)


def tool_row_rect() -> tuple[int, int, int, int]:
    """练习页那一行：跳过 / 对齐节拍 / 节拍器 − + / 设A 设B 循环（x=20~730）。"""
    return (SKIP_BUTTON[0], SKIP_BUTTON[1], LOOP_TOGGLE_BUTTON[2], LOOP_TOGGLE_BUTTON[3])


def right_column_rect() -> tuple[int, int, int, int]:
    """右上角那一列：这一局的动作按钮 + 纸键 / 标定（y=35~196）。"""
    return (CAMERA_BUTTON[0], ROUND_BUTTON[1], CAMERA_BUTTON[2], CALIBRATE_BUTTON[3])


def preview_rect(view: GameView) -> tuple[int, int, int, int]:
    left, top, width, height = view.camera_preview_rect()
    return (left, top, left + width, top + height)


def result_table_rect(view: GameView) -> tuple[int, int, int, int]:
    """结算页逐音表：表头 192~225，行从 243 起（见 `result_frame`）。"""
    total = len(view.practice.song.pitches)
    rows = min(total, RESULT_ROWS)
    step = RESULT_ROW_STEP if total <= RESULT_ROWS else RESULT_ROW_STEP_LONG
    bottom = 243 + (rows - 1) * step + 10
    if total > rows:
        bottom = max(bottom, 243 + rows * step + 8)     # “… 其余 N 个音”那一行
    return (PANEL_X + 36, view.panel_y + 192, PANEL_X + WIDTH - 36, view.panel_y + bottom)


def library_grid_rect() -> tuple[int, int, int, int]:
    """曲库页 8 首内置曲的 2 列 × 4 行。"""
    first, last = SONG_BUTTONS[0], SONG_BUTTONS[7]
    return (first[0], first[1], last[2], last[3])


def library_midi_rect() -> tuple[int, int, int, int]:
    """曲库页 MIDI 那一排（第 27 轮加的 4 个按钮）。"""
    first, last = SONG_BUTTONS[-4], SONG_BUTTONS[-1]
    return (first[0], first[1], last[2], last[3])


def text_rect(value: str, x: int, baseline: int, size: float) -> tuple[int, int, int, int]:
    """一行字的外框（按 `text_width` 量宽、按字号估高）：只看有没有钻到别的东西底下。"""
    pixel = round(size * 29)
    return (x, baseline - pixel, x + int(ceil(text_width(value, size))),
            baseline + max(1, round(pixel * .3)))


def diagnostics_rects(view: GameView) -> dict[str, tuple[int, int, int, int]]:
    """诊断页：顶栏四个按钮 + 整张自检表 + 底部那行说明（行由 `build_layout` 现算）。"""
    lines = view.selfcheck.layout(camera_text=view.camera_text(),
                                  width=STAGE_WIDTH, height=STAGE_HEIGHT,
                                  settings=view.settings_summary(),
                                  settings_note=view.settings_note,
                                  contact_text=view.contact_text(),
                                  mic_text=view.mic_text())
    left = min(line.x for line in lines)
    right = max(int(ceil(line.right())) for line in lines)
    top = min(line.baseline for line in lines) - 42      # 标题是 1.4 档（≈40px 高）
    bottom = max(line.baseline for line in lines) + 8
    last = lines[-1]
    return {
        "顶栏": (HOME_BUTTON[0], HOME_BUTTON[1], REFRESH_BUTTON[2], REFRESH_BUTTON[3]),
        "表格": (left, top, right, bottom),
        "底部说明": text_rect(last.text, last.x, last.baseline, last.size),
    }


def rects_for(view: GameView, renderer: PianoRenderer) -> dict[str, tuple[int, int, int, int]]:
    """一页上必须留在舞台里的矩形。名字就是文档与测试里用的名字。"""
    if view.page == "home":
        return {"主页": (0, 0, STAGE_WIDTH, STAGE_HEIGHT)}
    if view.page == "library":
        return {
            "顶栏": HOME_BUTTON,
            "曲目网格": library_grid_rect(),
            "MIDI 一排": library_midi_rect(),
            "页脚提示": text_rect("方向键选曲   回车开始   Esc 返回", 72, 966, .53),
        }
    if view.page == "diagnostics":
        return diagnostics_rects(view)
    rects = {
        "键盘": view.keybed_rect(),
        "侧边栏": (SIDEBAR_LEFT, 292, SIDEBAR_RIGHT, VIEW_BUTTON[3]),
        "顶栏": HOME_BUTTON,
        "右上列": right_column_rect(),
    }
    finished = (view.page == "practice" and view.practice is not None
                and view.practice.finished)
    if finished:
        # 结算页：整页是逐音表，键盘与预览都不画（`draw_camera` 提前 return）。
        rects["逐音表"] = result_table_rect(view)
        return rects
    if view.page == "practice" and view.practice is not None:
        rects["按钮行"] = tool_row_rect()
        rects["得分盒"] = score_box_rect(view, renderer)
        rects["成绩带"] = score_band_rect(view)
        rects["面板"] = panel_rect(view, renderer)
    if not view.merged_active:
        rects["预览"] = preview_rect(view)
    return rects


# 必须互不重叠的关键矩形。只列"重叠了就是 bug"的那些：成绩带与按钮行那 2px 的
# 接触是排版上刻意的（按钮画在成绩带空白上沿之上），面板当然包含键盘，都不列。
MUST_CLEAR = {
    "practice": (("按钮行", "得分盒"), ("按钮行", "键盘"), ("按钮行", "右上列"),
                 ("按钮行", "侧边栏"), ("得分盒", "侧边栏"), ("得分盒", "键盘"),
                 ("键盘", "侧边栏"), ("键盘", "预览"), ("预览", "侧边栏")),
    "teaching": (("键盘", "侧边栏"), ("键盘", "预览"), ("预览", "侧边栏")),
    "free": (("键盘", "侧边栏"), ("键盘", "预览"), ("预览", "侧边栏")),
    "result": (("逐音表", "侧边栏"), ("逐音表", "右上列"), ("逐音表", "顶栏")),
    "library": (("曲目网格", "MIDI 一排"), ("MIDI 一排", "页脚提示")),
    "diagnostics": (("表格", "顶栏"), ("底部说明", "顶栏")),
    "home": (),
}


def page_kind(view: GameView) -> str:
    if view.page == "practice" and view.practice is not None and view.practice.finished:
        return "result"
    return view.page


def overlap(a, b) -> tuple[int, int]:
    """两个矩形的重叠量 `(x, y)`：0 表示这一轴上不重叠。"""
    return (max(0, min(a[2], b[2]) - max(a[0], b[0])),
            max(0, min(a[3], b[3]) - max(a[1], b[1])))


def gap(a, b) -> tuple[int, int]:
    """两个矩形的最近距离 `(x, y)`：都是正数才是真空隙。"""
    return (max(0, max(a[0], b[0]) - min(a[2], b[2])),
            max(0, max(a[1], b[1]) - min(a[3], b[3])))


def overflow(rect, width: int = STAGE_WIDTH, height: int = STAGE_HEIGHT) -> dict:
    """矩形越出 `width × height` 的四条边各多少像素（stage 像素，恒 ≥ 0）。"""
    left, top, right, bottom = rect
    return {
        "left": max(0, -left), "top": max(0, -top),
        "right": max(0, right - width), "bottom": max(0, bottom - height),
    }


def clash_report(view: GameView, rects: dict) -> list[dict]:
    """关键矩形的重叠与余量（stage px）：`overlap_px` 两轴都 > 0 才是真的打起来了。"""
    rows = []
    for first, second in MUST_CLEAR.get(page_kind(view), ()):
        if first not in rects or second not in rects:
            continue
        hit, slack = overlap(rects[first], rects[second]), gap(rects[first], rects[second])
        rows.append({"a": first, "b": second, "overlap_px": list(hit), "gap_px": list(slack)})
    return rows


def measure_page(name: str, view: GameView, renderer: PianoRenderer, size) -> dict:
    """一个页面在一个窗口尺寸下的矩形量测（像素读数由 `render_size` 另外给）。"""
    rects = rects_for(view, renderer)
    viewport = Viewport.fit(*size)
    scale = viewport.width / STAGE_WIDTH
    overflow_stage = {key: overflow(rect) for key, rect in rects.items()}
    worst = max(max(edge.values()) for edge in overflow_stage.values())
    em = PAGE_MIN_TEXT_EM.get(name, .5)
    clashes = clash_report(view, rects)
    return {
        "page": view.page,
        "keybed_guide": view.keybed_guide(),
        "panel_y": view.panel_y,
        "merged": bool(view.merged_active),
        "rects": {key: list(rect) for key, rect in rects.items()},
        # 溢出：stage 像素是"几何事实"（与窗口无关），viewport 像素是"用户在屏幕上
        # 会看到多少"——两者都报，免得把 ceil 的舍入当成版面在随尺寸变
        "overflow_stage_px": {key: edge for key, edge in overflow_stage.items()
                              if any(edge.values())},
        "overflow_stage_max": worst,
        "overflow_viewport_px": int(ceil(worst * scale)),
        "text": {"min_em": em, "stage_px": round(em * 29),
                 "viewport_px": round(em * 29 * scale, 1)},
        "clash": clashes,
        "clash_failures": [row for row in clashes
                           if row["overlap_px"][0] > 0 and row["overlap_px"][1] > 0],
    }


def measure_size(size, views: dict[str, GameView], renderer: PianoRenderer,
                 pixels: dict) -> dict:
    """一个窗口尺寸下的汇总：所有页 + 缩放/黑边/守卫判定。"""
    viewport = Viewport.fit(*size)
    client = (size[0], max(1, size[1] - TITLE_BAR_PX))
    client_viewport = Viewport.fit(*client)
    pages = {}
    for name, view in views.items():
        record = measure_page(name, view, renderer, size)
        record["pixels"] = pixels.get(name)
        # 真实客户区（扣掉标题栏）下的最小字号：这才是笔记本上看到的那个数
        record["text"]["client_px"] = round(record["text"]["stage_px"]
                                            * (client_viewport.width / STAGE_WIDTH), 1)
        pages[name] = record
    return {
        "window": list(size),
        "client": list(client),
        "viewport": [viewport.x, viewport.y, viewport.width, viewport.height],
        "viewport_client": [client_viewport.x, client_viewport.y,
                            client_viewport.width, client_viewport.height],
        "scale": round(viewport.width / STAGE_WIDTH, 4),
        "scale_client": round(client_viewport.width / STAGE_WIDTH, 4),
        "letterbox_px": [viewport.x, viewport.y],
        "dead_area_ratio": round(1 - (viewport.width * viewport.height) / (size[0] * size[1]), 4),
        "guard": layout_guard(*size),
        "guard_client": layout_guard(*client),
        "initial_window_on_screen": list(initial_window(*size)),
        "pages": pages,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="多分辨率版面扫描（四尺寸）")
    parser.add_argument("--sizes", default="",
                        help="覆盖尺寸列表，如 1280x720,1920x1080（默认四个）")
    parser.add_argument("--json", type=Path, default=ROOT / "_output" / "layout_sweep.json")
    parser.add_argument("--no-render", action="store_true",
                        help="不重新出图，复用 _output/pages_<W>x<H>/summary.json")
    args = parser.parse_args(argv)

    sizes = SIZES
    if args.sizes:
        sizes = tuple((int(part.split("x")[0]), int(part.split("x")[1]))
                      for part in args.sizes.split(",") if part.strip())

    started = perf_counter()
    config = fake_camera.load_config()
    renderer = PianoRenderer(config)
    sound = rp.StubSound()

    print("[layout] 建页面状态（诊断页跑真自检，不开摄像头）…", flush=True)
    views = build_views(config, renderer, sound)

    size_reports, render_s, pixel_maps = {}, {}, {}
    for size in sizes:
        key = f"{size[0]}x{size[1]}"
        summary_path = pages_dir(size) / "summary.json"
        if args.no_render and summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            elapsed = 0.0
            pixels = pixel_report(summary)
            for name in EXTRA_PAGES:
                path = pages_dir(size) / f"{name}.png"
                if path.is_file():
                    pixels[name] = pixel_entry(load_png(path))
            print(f"[render] {key} 复用 {pages_dir(size)}", flush=True)
        else:
            summary, pixels, elapsed = render_size(size, views)
            print(f"[render] {key} {len(summary['images'])} 张常规图 + "
                  f"{len(EXTRA_PAGES)} 张补充图 {elapsed:.1f}s → {pages_dir(size)}",
                  flush=True)
        render_s[key] = round(elapsed, 2)
        pixel_maps[size] = pixels
        size_reports[key] = measure_size(size, views, renderer, pixels)

    report = {
        "stage": {"width": STAGE_WIDTH, "height": STAGE_HEIGHT},
        "min_viewport": [MIN_VIEWPORT_WIDTH, MIN_VIEWPORT_HEIGHT],
        "title_bar_px": TITLE_BAR_PX,
        "sizes": [list(size) for size in sizes],
        "render_seconds": render_s,
        "pages": list(views),
        "measures": size_reports,
        "checks": {
            # 每页每尺寸都不许有矩形越出舞台
            "no_overflow": all(page["overflow_stage_max"] == 0
                               for record in size_reports.values()
                               for page in record["pages"].values()),
            "no_clash": all(not page["clash_failures"]
                            for record in size_reports.values()
                            for page in record["pages"].values()),
            "all_non_blank": all((page["pixels"] or {}).get("non_blank", True)
                                 for record in size_reports.values()
                                 for page in record["pages"].values()),
            "no_ink_on_edge": all(not (page["pixels"] or {}).get("ink_touches_edge", False)
                                  for record in size_reports.values()
                                  for page in record["pages"].values()),
            "every_size_draws": all(record["guard"] == "draw"
                                    for record in size_reports.values()),
            "every_size_draws_client": all(record["guard_client"] == "draw"
                                           for record in size_reports.values()),
        },
        "elapsed_s": round(perf_counter() - started, 2),
    }

    print_table(report)
    target = args.json if args.json.is_absolute() else ROOT / args.json
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {target}  ({report['elapsed_s']}s)", flush=True)
    return 0 if all(report["checks"].values()) else 1


def print_table(report: dict) -> None:
    """一屏能看完的四尺寸表：视口 / 缩放 / 黑边 / 最小字号 / 溢出 / 重叠 / 守卫。"""
    header = (f"{'窗口':>10} {'视口':>11} {'缩放':>6} {'黑边 x,y':>11} "
              f"{'最小字px':>9} {'溢出px':>7} {'重叠':>4} {'守卫':>5}")
    print(header, flush=True)
    print("-" * len(header), flush=True)
    for name, record in report["measures"].items():
        smallest = min(page["text"]["client_px"] for page in record["pages"].values())
        overflow_max = max(page["overflow_stage_max"] for page in record["pages"].values())
        clashes = sum(len(page["clash_failures"]) for page in record["pages"].values())
        viewport = record["viewport"]
        print(f"{name:>10} {viewport[2]:>5}x{viewport[3]:<5} {record['scale']:>6.3f} "
              f"{viewport[0]:>5},{viewport[1]:<5} {smallest:>9.1f} {overflow_max:>7d} "
              f"{clashes:>4d} {record['guard_client']:>5}", flush=True)
    print("最小字px 按真实客户区（扣标题栏）折算，取各页最小字号里最小的那个。", flush=True)
    print("checks: " + json.dumps(report["checks"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
