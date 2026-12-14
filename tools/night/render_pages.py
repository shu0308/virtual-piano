"""无头渲染各页面到 _output/pages/：不开窗口、不开声卡、不接摄像头。

页面状态全部靠改 GameView 的属性驱动（page / practice / camera / focus_index），
不需要真的起 tkinter 或摄像头线程。渲染路径与 App 的 tick() 一致：
GameView.frame() 出图 → 需要时缩放到 Viewport 尺寸 → cv2.imwrite。

用法（仓库根目录，PYTHONPATH 已指向仓库根）::

    & $py -X utf8 tools\\night\\render_pages.py
    & $py -X utf8 tools\\night\\render_pages.py --window 1440x900 --tilt 35 --out _output/pages
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from queue import SimpleQueue
import sys
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(ROOT), str(Path(__file__).resolve().parent)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import fake_camera  # noqa: E402 - 同目录模块，路径要先就位
from src.app import diagnostics_page as diagnostics  # noqa: E402
from src.app import selfcheck  # noqa: E402
from src.app.game_window import (  # noqa: E402
    LOOP_A_BUTTON, LOOP_B_BUTTON, LOOP_TOGGLE_BUTTON, METRONOME_BUTTON, MIDI_SONG_BUTTONS,
    PANEL_X, STAGE_HEIGHT, STAGE_WIDTH, GameView, Viewport,
)
from src.app.practice import SCORE_HEIGHT  # noqa: E402
from src.app.render import TOP as KEYBED_TOP, PianoRenderer  # noqa: E402
from src.core.types import TapEvent  # noqa: E402

DEFAULT_WINDOW = (1440, 900)
DEFAULT_OUT = ROOT / "_output" / "pages"
CAMERA_FRAME_SIZE = (1280, 720)
DEFAULT_TILT = 35.0
BORDER_BGR = (60, 200, 255)  # draw_overlay 画键床外框的颜色，量对齐就靠它
UNINITIALISED = "让纸上四个角标全部入镜，再点击「标定琴键」"
# 对齐节拍的假时钟步长（与 App 的 root.after(24, tick) 一致）与“敲在别的键上”的
# 那个键：对齐只关心时刻，键号随便取一个不在练习曲里的即可。
FRAME_STEP_S = 0.024
TAP_KEY = 11


# --------------------------------------------------------------------------
# 假对象：声卡 / 摄像头线程
# --------------------------------------------------------------------------


class StubSound:
    """PianoSound 的最小替身：不打开声卡，只记录被弹了哪些键。"""

    def __init__(self) -> None:
        self.stream = None
        self.error = False
        self.played: list[int] = []

    def play(self, key_id: int, *_args, **_kwargs) -> None:
        self.played.append(int(key_id))

    def close(self) -> None:
        self.stream = None


def _center(bounds: tuple[int, int, int, int]) -> tuple[int, int]:
    """按钮矩形中心（点击路径都按这个点命中，与真鼠标同一套 `contains`）。"""
    left, top, right, bottom = bounds
    return (left + right) // 2, (top + bottom) // 2


def fake_camera_state(snapshot, *, alive: bool = True, stopping: bool = False):
    """GameView.draw_camera 用到的字段都齐了：snapshot / stop_event / commands / thread。"""
    return SimpleNamespace(
        snapshot=snapshot,
        stop_event=SimpleNamespace(is_set=lambda: stopping),
        commands=SimpleQueue(),
        thread=SimpleNamespace(is_alive=lambda: alive),
    )


# --------------------------------------------------------------------------
# 渲染与量测
# --------------------------------------------------------------------------


def render_page(view: GameView, viewport: Viewport, now: float):
    """渲染整页，返回 (贴到 viewport 尺寸的成图, 缩放前的原生舞台)。

    GameView.frame() 只有 home 页会按 viewport 出图；library 与各演奏页返回的是
    1120×1024 的舞台，缩放这一步在 App 里由 tick() 做，这里照抄。
    """
    stage = view.frame(now=now, viewport=viewport)
    native = stage
    if stage.shape[:2] != (viewport.height, viewport.width):
        interpolation = cv2.INTER_AREA if viewport.width < STAGE_WIDTH else cv2.INTER_CUBIC
        stage = cv2.resize(stage, (viewport.width, viewport.height),
                           interpolation=interpolation)
    return stage, native


def border_columns(image: np.ndarray):
    """图里键床外框颜色的像素横坐标范围（draw_overlay 画的黄色外框）。"""
    blue = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    red = image[:, :, 2].astype(np.int16)
    mask = ((np.abs(blue - BORDER_BGR[0]) <= 25)
            & (np.abs(green - BORDER_BGR[1]) <= 25) & (red >= 230))
    columns = np.nonzero(mask)[1]
    if columns.size == 0:
        return None
    return int(columns.min()), int(columns.max())


def save_png(path: Path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{path}")
    buffer.tofile(str(path))  # tofile 走 Python 文件接口，中文路径没问题


def page_metrics(name: str, path: Path, view: GameView, renderer: PianoRenderer,
                 image: np.ndarray, native: np.ndarray, *, drawn: bool) -> dict:
    height, width = image.shape[:2]
    left, top, rect_width, rect_height = view.camera_preview_rect()
    snapshot = view.camera.snapshot if view.camera is not None else None
    keyboard = [PANEL_X + renderer.left, PANEL_X + renderer.right]
    detected = border_columns(native)
    return {
        "file": str(path),
        "page": view.page,
        "size": [int(width), int(height)],
        "std": round(float(image.std()), 2),
        "non_blank": bool(image.std() > 5),
        "camera": view.camera is not None,
        "calibrated": None if snapshot is None else bool(snapshot.calibrated),
        "camera_preview_drawn": bool(drawn),
        "camera_preview_rect": [int(left), int(top), int(rect_width), int(rect_height)],
        "renderer_box": {
            "left": int(renderer.left), "right": int(renderer.right),
            "top": int(KEYBED_TOP), "bottom": int(renderer.bottom),
        },
        # 预览矩形与键盘左右边界（按相机预览矩形的定义直接算，恒为 0）
        "rect_vs_keyboard_px": [int(left - keyboard[0]), int(left + rect_width - keyboard[1])],
        # 真正的像素量测：图里黄框的实际列范围 vs 键盘左右边界
        "preview_border_px": {
            "detected": list(detected) if detected else None,
            "keyboard": keyboard,
            "diff": ([detected[0] - keyboard[0], detected[1] - keyboard[1]]
                     if detected else None),
        },
    }


# --------------------------------------------------------------------------
# 各页面状态
# --------------------------------------------------------------------------


def home_page(renderer, sound):
    view = GameView(renderer, sound, "home")
    view.focus_index = 0  # 键盘 Tab 焦点停在“跟灯教学”，和刚启动时一致
    return view, perf_counter(), False


def library_page(renderer, sound, mode: str):
    view = GameView(renderer, sound, "home")
    view.open_library(mode)  # lesson_mode = mode; page = "library"
    return view, perf_counter(), False


def library_midi_page(renderer, sound):
    """曲库页的 MIDI 曲目那一排（第 27 轮）：真读 `assets/charts/*.mid`。

    每首按钮的副标题是**真的待弹音数**（和弦展平之后），标题行是加没加成功；
    鼠标停在第一首上，图上就能看出这一排是可点的。
    """
    view = GameView(renderer, sound, "home")
    view.open_library("practice")
    view.pointer = _center(MIDI_SONG_BUTTONS[0])
    return view, perf_counter(), False


def free_page(renderer, sound, snapshot, *, drawn: bool = True):
    view = GameView(renderer, sound, "free")
    view.camera = fake_camera_state(snapshot)
    return view, perf_counter(), drawn


def practice_page(renderer, sound, snapshot):
    view = GameView(renderer, sound, "home")
    view.open_library("practice")
    view.choose_song(0)  # 小星星：page="practice"，practice=PracticeRound
    view.camera = fake_camera_state(snapshot)
    # 真弹对 3 个音，成绩条与乐谱进度都是真状态；最后一音留在“按下中”，
    # now 取 flash_at+0.06 让高亮定在可复现的亮度上（FLASH_SECONDS=0.26）。
    for index in range(3):
        view.accept_tap(TapEvent(0.0, 1, view.practice.song.pitches[index], .8, 1.0))
    return view, view.flash_at + 0.06, True


def teaching_page(renderer, sound, snapshot):
    view = GameView(renderer, sound, "home")
    view.open_library("teaching")
    view.choose_song(0)
    view.camera = fake_camera_state(snapshot)
    # 弹对第 1 个音 → index=1，目标音与前一个相同，页面会显示“再弹一次亮起的 C4”
    view.accept_tap(TapEvent(0.0, 1, view.practice.song.pitches[0], .8, 1.0))
    return view, view.flash_at + 1.0, True  # 1s > FLASH_SECONDS，画面里不留闪光


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------


def practice_hint_page(renderer, sound, snapshot):
    """练习页 + 一条“手离开画面”的提示：同时展示状态带首行与键盘上方那行小字。"""
    return practice_page(renderer, sound, snapshot)


# --------------------------------------------------------------------------
# 诊断页（第 17 轮）：真跑一次自检，再把结果摆到页面上
# --------------------------------------------------------------------------


def with_injected_failure(checks: tuple) -> tuple:
    """把“手部模型”这一项换成失败（带真实提示语），用来展示失败行与折行。

    注入的是**页面上的一条结果**，不改任何文件、不动自检本身的判定。
    """
    broken = selfcheck.Check(
        "手部模型", False,
        f"{diagnostics.MODEL_REL} 缺失。{selfcheck.DEV_COPY_HINT}")
    return tuple(broken if check.name == "手部模型" else check for check in checks)


def diagnostics_page_view(renderer, sound, config, *, inject_failure: bool = False,
                         collect=None):
    """进诊断页并等后台自检落地。

    `collect` 默认走**真的** `selfcheck.collect_checks(root, probe_camera=False)`，
    所以图上的"用时"和每一项结果都是本机实测——13 号图因此同时是一份证据；
    14 号图在真结果上注入一条失败项，只为了看失败行长什么样。传 `collect` 就换成
    调用方给的假自检（`layout_sweep` / 测试用：要的是**最坏情况**的版面，不是本机数字）。

    `settings_root=ROOT`：这一屏要显示"用户设置在哪儿、覆盖了几项"，指向临时目录
    只会画出一条没人认得的路。这里**只读不写**（两个设置按钮不点），所以不会在本机
    留下 `config/user.json`。
    """

    if collect is None:
        def collect(check_root, **_kwargs):
            checks = tuple(selfcheck.collect_checks(check_root, probe_camera=False))
            return with_injected_failure(checks) if inject_failure else checks

    page = diagnostics.DiagnosticsPage(ROOT, config=config, collect=collect)
    view = GameView(renderer, sound, "home", config=config, selfcheck=page,
                    settings_root=ROOT)
    view.enter("diagnostics")
    page.wait(60)  # 等后台那一轮落地（真自检本机实测 1.6~2.7s）
    return view, perf_counter(), False


def latency_page(renderer, sound, snapshot, *, taps: int, delay_ms: float):
    """练习页 + “对齐节拍”的结果：驱动真实的对齐流程，不手工拼提示语。

    假时钟按界面帧间隔（24ms）推进，嘀声该响的时刻由 BeatAlignment 自己排；
    每出现一声新的嘀，就在它之后 delay_ms + 抖动 处补一个敲击（走 `accept_tap`，
    与真机同一个入口）。抖动用固定序列而不是 0：结果是 0 抖动的图会显示
    “抖动 0ms”，那不像真人，也看不出这个读数在界面上是什么样子。
    `taps` 限制补几下标——给 3 下就是“样本不足”的那张图。
    """
    jitter = (0.0, 7.0, -4.0, 12.0, 3.0, -8.0, 5.0, 1.0)
    view = GameView(renderer, sound, "home")
    view.open_library("practice")
    view.choose_song(0)
    view.camera = fake_camera_state(snapshot)
    view.offset_ms = 0.0
    now = 1000.0
    view.start_latency_check(now)
    fed = 0
    for _ in range(1000):
        now += FRAME_STEP_S
        view.advance_latency(now)
        probe = view.latency
        if probe is None:
            break
        while fed < taps and fed < len(probe.expected_ms):
            click = probe.expected_ms[fed]
            offset = delay_ms + jitter[fed % len(jitter)]
            view.accept_tap(TapEvent((click + offset) / 1000.0, 1, TAP_KEY, .8, 1.0),
                            camera=True)
            fed += 1
    # 收尾后 0.1 秒：结果刚出现在成绩带右侧，还没到 8 秒过期的时刻。
    return view, now + 0.1, True


def metronome_page(renderer, sound, snapshot):
    """练习页 + 节拍器（100 拍/分，开）+ A-B 循环（第 4~7 音，已经在第 2 轮）。

    全部用按钮走过来，图上每一个字都是真状态：先弹对前 3 个音（得分非零），
    点「节拍器」开嘀声，点「设A」把 A 定在第 4 音，再弹到第 7 音点「设B」，
    点「循环」开区间，然后弹完第 7 音——advance 自己回到 A，`loop_count` 变成 1。
    之后按界面帧间隔（24ms）推进 9 秒：节拍器真的响过一串嘀声，"第 2 轮"也留得住，
    同时越过对齐提示的 8 秒时效，图上不会挂一条已经过期的确认语。
    最后一帧停在某一拍刚响过（点正亮着），`pulse > .85` 才收手——同样是真状态。
    """
    view = GameView(renderer, sound, "home")
    view.open_library("practice")
    view.choose_song(0)
    view.camera = fake_camera_state(snapshot)
    song = view.practice.song
    # 时间基取真时钟（`accept_tap` 记的是 perf_counter），这样"得分 +1"的弹跳动画
    # 会按真实时间走完，图上不会永远停在 age=0 那一帧（粒子盖住"得分"两个字）。
    now = started = perf_counter()
    for index in range(3):
        view.accept_tap(TapEvent(now, 1, song.pitches[index], .8, 1.0))
    view.click_practice_tools(_center(METRONOME_BUTTON), now)
    view.click_practice_tools(_center(LOOP_A_BUTTON), now)       # A = 第 4 音（下标 3）
    for index in range(3, 6):
        view.accept_tap(TapEvent(now, 1, song.pitches[index], .8, 1.0))
    view.click_practice_tools(_center(LOOP_B_BUTTON), now)       # B = 第 7 音（下标 6）
    view.click_practice_tools(_center(LOOP_TOGGLE_BUTTON), now)
    view.accept_tap(TapEvent(now, 1, song.pitches[6], .8, 1.0))  # 弹完 B → 回到 A
    for _ in range(600):
        now += FRAME_STEP_S
        view.advance_metronome(now)
        if now > started + 9.0 and view.metronome.pulse(now) > .85:
            break
    return view, now, True


def parse_window(value: str) -> tuple[int, int]:
    width, _, height = value.lower().partition("x")
    return int(width), int(height)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="无头渲染虚拟钢琴各页面")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--window", default=f"{DEFAULT_WINDOW[0]}x{DEFAULT_WINDOW[1]}",
                        help="窗口尺寸，决定 Viewport（默认 1440x900）")
    parser.add_argument("--tilt", type=float, default=DEFAULT_TILT, help="合成纸面倾斜角")
    parser.add_argument("--only", default="",
                        help="只渲染名字前缀匹配的页面（逗号分隔，如 08,09）；"
                             "此时不写 summary.json，避免覆盖全量摘要")
    args = parser.parse_args(argv)

    started = perf_counter()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    config = fake_camera.load_config()
    paper = config["keyboard_paper"]
    renderer = PianoRenderer(config)
    sound = StubSound()
    viewport = Viewport.fit(*parse_window(args.window))

    # 合成相机 + 真实检测标定（reproj_err_px 不达标会在 synthetic_camera 里断言失败）
    frame, calibration = fake_camera.synthetic_camera(
        size=CAMERA_FRAME_SIZE, tilt_deg=args.tilt)
    error = float(calibration.reproj_err_px)
    print(f"[calib] 合成相机 tilt={args.tilt}° 重投影={error:.3f}px "
          f"markers={len(calibration.meta['marker_ids'])}", flush=True)

    calibrated_snapshot = fake_camera.fake_snapshot(
        calibration, paper, frame, calibrated=True, hover=12,
        message=f"已标定（重投影 {error:.2f}px），可以敲击琴键纸",
    )
    raw_snapshot = fake_camera.fake_snapshot(
        calibration, paper, frame, calibrated=False, hover=None, message=UNINITIALISED,
    )
    # 教练提示三种状态：从未见手 / 手离开 2.4s / 手在但 3D 口径只有 30% 用上。
    no_hand_snapshot = fake_camera.fake_snapshot(
        calibration, paper, frame, calibrated=True, hover=None,
        message="已标定，还没有看到手", hand_age_s=None,
    )
    hand_lost_snapshot = fake_camera.fake_snapshot(
        calibration, paper, frame, calibrated=True, hover=None,
        message="已标定", hand_age_s=2.4, since_last_tap_s=9.0,
    )
    low_3d_snapshot = fake_camera.fake_snapshot(
        calibration, paper, frame, calibrated=True, hover=12,
        message="已标定", hand_age_s=0.3, since_last_tap_s=6.0, world_use_rate=0.3,
    )

    jobs = (
        ("01_home", lambda: home_page(renderer, sound)),
        ("02_library_practice", lambda: library_page(renderer, sound, "practice")),
        ("03_library_teaching", lambda: library_page(renderer, sound, "teaching")),
        ("04_free_未标定", lambda: free_page(renderer, sound, raw_snapshot)),
        ("05_free_已标定", lambda: free_page(renderer, sound, calibrated_snapshot)),
        ("06_practice", lambda: practice_page(renderer, sound, calibrated_snapshot)),
        ("07_teaching", lambda: teaching_page(renderer, sound, calibrated_snapshot)),
        ("08_hint_nohand", lambda: free_page(renderer, sound, no_hand_snapshot)),
        ("09_hint_handlost", lambda: practice_hint_page(renderer, sound,
                                                        hand_lost_snapshot)),
        ("10_hint_low3d", lambda: free_page(renderer, sound, low_3d_snapshot)),
        # 对齐节拍的两张证据图：成功（8 下都跟上、系统晚 38ms）与失败（只敲 3 下）。
        ("11_latency_ok", lambda: latency_page(renderer, sound, calibrated_snapshot,
                                               taps=8, delay_ms=38.0)),
        ("12_latency_fail", lambda: latency_page(renderer, sound, calibrated_snapshot,
                                                 taps=3, delay_ms=38.0)),
        # 诊断页：13 是**本机真实自检**的全绿状态，14 在真结果上注入一条失败项。
        ("13_diagnostics", lambda: diagnostics_page_view(renderer, sound, config)),
        ("14_diagnostics_fail", lambda: diagnostics_page_view(renderer, sound, config,
                                                              inject_failure=True)),
        # 节拍器 + A-B 循环：100 拍/分开着，循环区间第 4~7 音、已经在第 2 轮。
        ("15_practice_metronome", lambda: metronome_page(renderer, sound,
                                                         calibrated_snapshot)),
        # 曲库页的 MIDI 曲目那一排：4 首真 MIDI 的音数、和弦展平后的按钮都在这张图上。
        ("16_library_midi", lambda: library_midi_page(renderer, sound)),
    )
    only = tuple(part.strip() for part in args.only.split(",") if part.strip())
    if only:
        jobs = tuple((name, build) for name, build in jobs
                     if any(name.startswith(prefix) for prefix in only))

    records = []
    for name, build in jobs:
        view, now, drawn = build()
        image, native = render_page(view, viewport, now)
        path = out / f"{name}.png"
        save_png(path, image)
        records.append(page_metrics(name, path, view, renderer, image, native, drawn=drawn))
        print(f"[page] {name}.png {image.shape[1]}x{image.shape[0]} "
              f"std={records[-1]['std']:.1f} camera={records[-1]['camera']}", flush=True)

    if only:
        # 局部重渲（比如只补几张新页面）：只报这一批的尺寸与亮度，不动 summary.json，
        # 免得全量摘要被一份残缺清单覆盖。
        for record in records:
            print(json.dumps(record, ensure_ascii=False), flush=True)
        print(f"[done] {len(records)} 张图 → {out}（--only，未写 summary.json）", flush=True)
        return 0

    summary = {
        "python": sys.executable,
        "viewport": {"x": viewport.x, "y": viewport.y,
                     "width": viewport.width, "height": viewport.height},
        "stage": {"width": STAGE_WIDTH, "height": STAGE_HEIGHT},
        "resize_scale": round(viewport.width / STAGE_WIDTH, 4),
        "score_band_height": SCORE_HEIGHT,
        "camera": {
            "frame_size": list(CAMERA_FRAME_SIZE),
            "tilt_deg": float(args.tilt),
            "reproj_err_px": round(error, 4),
            "markers": sorted(int(k) for k in calibration.meta["marker_ids"]),
            "healthy": bool(calibration.is_healthy),
            "message_calibrated": calibrated_snapshot.message,
            "message_raw": raw_snapshot.message,
        },
        "checks": {
            "images": len(records),
            "all_viewport_sized": all(
                tuple(record["size"]) == (viewport.width, viewport.height)
                for record in records),
            "min_std": min(record["std"] for record in records),
            "reproj_err_px": round(error, 4),
            "reproj_ok": bool(error < fake_camera.MAX_REPROJ_ERR_PX),
        },
        "images": records,
        "elapsed_s": round(perf_counter() - started, 2),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] {len(records)} 张图 → {out}  ({summary['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
