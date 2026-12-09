"""合成“手机拍到的 A3 键盘纸”画面，供无头渲染 / 截图验证使用。

不打开摄像头、不打开窗口、不碰声卡：只读 config/ 里的键盘纸参数，
画出一张带透视、带桌面背景、带噪声的 BGR 图，再用真实检测链路
（``src.core.vision.detect_markers`` + ``calibration_from_marker_corners``）
把角标检测回来，验收“合成图够真、标定够准”。

对外三个入口：
    paper_frame(size, tilt, noise)      -> BGR 图（只有像素，没有真相）
    synthetic_camera(size, tilt_deg)    -> (BGR 图, 真实检测出的 Calibration)
    fake_snapshot(calibration, ...)     -> 与 App 同路径生成的 CameraSnapshot
"""

from __future__ import annotations

import json
from math import cos, radians, sin
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.vision_demo import draw_overlay, load_layout  # noqa: E402 - 路径要先就位
from src.app.camera_play import (  # noqa: E402
    CameraSnapshot, _preview_notice, fit_preview, rectify_preview,
)
from src.app.keyboard import KeyboardLayout  # noqa: E402
from src.app.render import put_text  # noqa: E402
from src.core.vision import (  # noqa: E402
    calibration_from_marker_corners, detect_markers,
)

# 合成纸面图的放大倍数：1mm = 6px。放大后再做透视，角标边缘锯齿更少，
# ArUco 的亚像素角点细化才稳得住（重投影误差才压得到 1px 以内）。
PAPER_SCALE = 6.0
PAPER_BASE = (250, 251, 252)  # BGR，略带冷调的纸白
PAPER_EDGE = (203, 206, 209)
DESK_TOP = (46, 42, 37)  # 深色桌面（近处略亮）
DESK_BOTTOM = (28, 26, 24)
WHITE_KEY_FACE = (252, 253, 253)
WHITE_KEY_LINE = (118, 122, 126)
BLACK_KEY_FACE = (37, 38, 41)
KEYBED_FRAME = (68, 70, 74)
INK_MUTED = (152, 155, 159)

DEFAULT_SIZE = (1280, 720)  # 与 config["camera"]["width"/"height"] 一致
DEFAULT_TILT = 35.0
DEFAULT_NOISE = 4.0
DEFAULT_SEED = 7
MAX_REPROJ_ERR_PX = 2.0

_CONFIG: dict | None = None


def load_config(path: str | Path | None = None) -> dict:
    """读 config/dev.json（带缓存）。只读，不写回。"""
    global _CONFIG
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    if _CONFIG is None:
        _CONFIG = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    return _CONFIG


# --------------------------------------------------------------------------
# 纸面（正面、毫米坐标 → 像素）
# --------------------------------------------------------------------------


def _px(x_mm: float, y_mm: float) -> tuple[int, int]:
    return int(round(x_mm * PAPER_SCALE)), int(round(y_mm * PAPER_SCALE))


def _draw_markers(image: np.ndarray, paper: dict) -> None:
    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, paper["marker_dictionary"])
    )
    size = int(round(paper["marker_size_mm"] * PAPER_SCALE))
    for key, center in paper["marker_centers_mm"].items():
        marker = cv2.aruco.generateImageMarker(dictionary, int(key), size)
        cx, cy = center[0] * PAPER_SCALE, center[1] * PAPER_SCALE
        x0, y0 = int(round(cx - size / 2)), int(round(cy - size / 2))
        image[y0:y0 + size, x0:x0 + size] = marker[:, :, None]


def _draw_keybed(image: np.ndarray, paper: dict) -> None:
    layout = KeyboardLayout(paper)
    top = layout.top
    cv2.rectangle(image, _px(layout.left, top), _px(layout.right, layout.bottom),
                  WHITE_KEY_FACE, cv2.FILLED)
    for key in layout.white_keys:
        body = (_px(key.left, top), _px(key.right, key.bottom))
        cv2.rectangle(image, body[0], body[1], WHITE_KEY_FACE, cv2.FILLED)
        cv2.rectangle(image, body[0], body[1], WHITE_KEY_LINE, 2)
    for key in layout.black_keys:
        body = (_px(key.left, top), _px(key.right, key.bottom))
        cv2.rectangle(image, body[0], body[1], BLACK_KEY_FACE, cv2.FILLED)
        # 黑键顶面的一条高光，让“凸起”看起来像真的
        cv2.line(image, (body[0][0] + 2, body[0][1] + 3),
                 (body[1][0] - 2, body[0][1] + 3), (72, 74, 78), 2)
    cv2.rectangle(image, _px(layout.left, top), _px(layout.right, layout.bottom),
                  KEYBED_FRAME, 3)


def _draw_labels(image: np.ndarray, paper: dict) -> None:
    layout = KeyboardLayout(paper)
    put_text(image, f"虚拟钢琴 · A3 琴键纸 · {len(layout.white_keys)} 白键",
             int(60 * PAPER_SCALE), int(262 * PAPER_SCALE), .62, INK_MUTED)
    put_text(image, "把四个角标全部放进画面，再点「标定琴键」",
             int(60 * PAPER_SCALE), int(279 * PAPER_SCALE), .52, INK_MUTED)


def paper_image(paper: dict) -> np.ndarray:
    """按 config 画一张正面、俯视、无透视的 A3 琴键纸（BGR）。"""
    page_w, page_h = paper["page_mm"]
    width = int(round(page_w * PAPER_SCALE))
    height = int(round(page_h * PAPER_SCALE))
    image = np.full((height, width, 3), PAPER_BASE, dtype=np.uint8)
    cv2.rectangle(image, (2, 2), (width - 3, height - 3), PAPER_EDGE, 2)
    _draw_markers(image, paper)
    _draw_keybed(image, paper)
    _draw_labels(image, paper)
    return image


# --------------------------------------------------------------------------
# 透视：把正面纸图投影成“斜着拍”的画面
# --------------------------------------------------------------------------


def paper_quad(page_mm, size=DEFAULT_SIZE, tilt_deg=DEFAULT_TILT, *,
               focal: float = 900.0, distance: float = 900.0,
               margin: float = 0.055) -> np.ndarray:
    """纸的四个角在画面里的像素位置（左上、右上、右下、左下）。

    用一个简化的针孔模型：纸绕水平轴倾斜 ``tilt_deg`` 度，纸的上沿（毫米
    y=0，也就是角标 0/1 那一侧）离相机更远，所以它在画面里更靠上、更窄。
    tilt_deg=0 得到规规矩矩的矩形，tilt 越大梯形越明显——倾斜实实在在影响成像。
    """
    page_w, page_h = (float(v) for v in page_mm)
    theta = radians(max(0.0, min(75.0, float(tilt_deg))))
    projected = []
    for x_mm, y_mm in ((0.0, 0.0), (page_w, 0.0), (page_w, page_h), (0.0, page_h)):
        u = x_mm - page_w / 2.0
        v = page_h / 2.0 - y_mm  # +v = 远边（纸的上沿）
        z = distance + v * sin(theta)
        projected.append((focal * u / z, -focal * v * cos(theta) / z))
    quad = np.asarray(projected, dtype=np.float64)

    # 整体缩放平移，让纸恰好铺进画面留白内：保持梯形不变，只改大小和位置。
    low, high = quad.min(axis=0), quad.max(axis=0)
    span = np.maximum(high - low, 1e-9)
    available = np.array([size[0] * (1 - 2 * margin), size[1] * (1 - 2 * margin)])
    scale = float(np.min(available / span))
    return (quad - low) * scale + (np.array([size[0], size[1]]) - span * scale) / 2.0


def _desk(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """深色桌面：上暗下亮的竖向渐变 + 一点木纹感低频噪声。"""
    ramp = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top = np.asarray(DESK_TOP, dtype=np.float32)
    bottom = np.asarray(DESK_BOTTOM, dtype=np.float32)
    desk = np.broadcast_to(top + (bottom - top) * ramp, (height, width, 3)).astype(np.float32)
    grain = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
    grain = cv2.GaussianBlur(grain, (0, 0), 18)[..., None] * 26.0
    return desk + grain


def _project_paper(desk: np.ndarray, paper_bgr: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """把正面纸图按 quad 透视贴到桌面上，并补一条软阴影。"""
    height, width = desk.shape[:2]
    page_h, page_w = paper_bgr.shape[:2]
    src = np.array([[0, 0], [page_w, 0], [page_w, page_h], [0, page_h]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, quad.astype(np.float32))

    mask = cv2.warpPerspective(np.full((page_h, page_w), 255, dtype=np.uint8), matrix,
                               (width, height), flags=cv2.INTER_LINEAR)
    shifted = np.roll(mask, (18, 14), axis=(0, 1)).astype(np.float32) / 255.0
    shadow = cv2.GaussianBlur(shifted, (0, 0), 26)[..., None]
    canvas = desk * (1.0 - 0.55 * shadow)

    warped = cv2.warpPerspective(paper_bgr, matrix, (width, height),
                                 flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    alpha = cv2.GaussianBlur(mask, (0, 0), 0.7).astype(np.float32)[..., None] / 255.0
    return canvas * (1.0 - alpha) + warped.astype(np.float32) * alpha


def _phone_look(frame: np.ndarray, noise: float, rng: np.random.Generator) -> np.ndarray:
    """手机摄像头的味道：轻微失焦、镜头暗角、传感器噪声、略偏暖的白平衡。"""
    frame = cv2.GaussianBlur(frame, (0, 0), 0.65)
    height, width = frame.shape[:2]
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    radius = np.sqrt(xs ** 2 + ys ** 2) / np.sqrt(2.0)
    frame = frame * (1.0 - 0.22 * radius ** 1.8)[..., None]
    frame = frame * np.array([0.98, 1.00, 1.02], dtype=np.float32)
    if noise > 0:
        frame = frame + rng.normal(0.0, float(noise), frame.shape).astype(np.float32)
    return np.clip(frame, 0, 255).astype(np.uint8)


def paper_frame(size=DEFAULT_SIZE, tilt=DEFAULT_TILT, noise=DEFAULT_NOISE, *,
                seed: int = DEFAULT_SEED) -> np.ndarray:
    """造一张“摄像头拍到的 A3 键盘纸”BGR 图。

    size  输出画幅，默认与 camera.width/height 一致（1280×720）
    tilt  纸面倾斜角（度）；越大，纸的远边越窄越靠上，梯形越明显
    noise 高斯噪声标准差；0 表示不加噪
    seed  固定随机种子，保证同样的参数出同样的图（截图可复现）
    """
    config = load_config()
    paper = config["keyboard_paper"]
    rng = np.random.default_rng(seed)
    paper_bgr = paper_image(paper)
    quad = paper_quad(paper["page_mm"], size=size, tilt_deg=tilt)
    desk = _desk(int(size[0]), int(size[1]), rng)
    frame = _project_paper(desk, paper_bgr, quad)
    return _phone_look(frame, noise, rng)


# --------------------------------------------------------------------------
# 真实检测出来的标定
# --------------------------------------------------------------------------


def calibrate_frame(frame: np.ndarray, paper: dict | None = None, *,
                    tilt_deg: float | None = None):
    """对一张合成/真实画面做标定（走 App 同一条检测链路）。"""
    paper = load_config()["keyboard_paper"] if paper is None else paper
    centers = {int(key): list(value) for key, value in paper["marker_centers_mm"].items()}
    markers = detect_markers(frame, dictionary=paper["marker_dictionary"])
    extra_meta = {
        "paper": paper,
        "image_size": [int(frame.shape[1]), int(frame.shape[0])],
        "mirrored": False,
        "synthetic": True,
    }
    if tilt_deg is not None:
        extra_meta["synthetic_tilt_deg"] = float(tilt_deg)
    return calibration_from_marker_corners(
        markers,
        paper_size_mm=paper["page_mm"],
        marker_size_mm=paper["marker_size_mm"],
        marker_ids=tuple(sorted(centers)),
        marker_centers_mm=centers,
        layout=load_layout(paper),
        extra_meta=extra_meta,
    )


def synthetic_camera(size=DEFAULT_SIZE, tilt_deg=DEFAULT_TILT, *,
                     noise=DEFAULT_NOISE, seed: int = DEFAULT_SEED):
    """返回 (合成画面, 真实检测出的 Calibration)。

    重投影误差必须 < 2px：这条断言就是“合成图够不够真”的验收标准。
    合成图画歪了、角标糊了、透视做假了，检测回来误差都会明显变大。
    """
    frame = paper_frame(size=size, tilt=tilt_deg, noise=noise, seed=seed)
    calibration = calibrate_frame(frame, tilt_deg=tilt_deg)
    error = float(calibration.reproj_err_px)
    assert error < MAX_REPROJ_ERR_PX, (
        f"合成图不够真：重投影误差 {error:.2f}px ≥ {MAX_REPROJ_ERR_PX}px"
        f"（tilt={tilt_deg}）。请检查纸面分辨率/角标清晰度/透视是否可信。"
    )
    return frame, calibration


# --------------------------------------------------------------------------
# 与 App 同路径的预览图
# --------------------------------------------------------------------------


def fake_snapshot(calibration, paper: dict, frame: np.ndarray, *,
                  calibrated: bool = True, hover: int | None = 12,
                  message: str = "已标定",
                  keybed_outline: bool = False,
                  hand_age_s: float | None = 0.4,
                  since_last_tap_s: float | None = 3.0,
                  world_use_rate: float | None = None) -> CameraSnapshot:
    """按 CameraPlay._frames 的写法生成预览图，返回 CameraSnapshot。

    已标定：draw_overlay → rectify_preview（俯视重投影，和 App 完全一致）；
    未标定：draw_overlay → fit_preview → _preview_notice（铺满 + 顶部提示条）。

    `hand_age_s` 默认 0.4s（“手刚才还在”）：截图里 hover=12 表示有手在画面上，
    默认给个新鲜的时间戳，页面不会平白多出一条“把手抬到镜头前”的提示——
    要截提示态的画面时显式传 `hand_age_s=None`（从未见手）或 >2s（手走了）。
    """
    layout = load_layout(paper)
    active = hover if calibrated else None
    overlay = draw_overlay(
        cv2, frame.copy(), None, calibration if calibrated else None, layout, active,
        0.0, {"dropped": 0}, hud=False, banner="" if not calibrated else None,
        # App 默认是合并视图，那里不画调试用的键床外框，截图要跟它一致。
        keybed_outline=keybed_outline,
    )
    if calibrated:
        preview = rectify_preview(cv2, overlay, calibration, paper)
    else:
        preview = _preview_notice(cv2, fit_preview(cv2, overlay), message)
    return CameraSnapshot(
        message=message,
        preview=preview,
        calibrated=bool(calibrated),
        hover=active,
        hand_age_s=hand_age_s,
        since_last_tap_s=since_last_tap_s,
        world_use_rate=world_use_rate,
    )


# --------------------------------------------------------------------------
# 自检：单独跑本文件时，验一遍“合成图够真 + 标定够准”
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="合成摄像头自检（不开窗口/声卡）")
    parser.add_argument("--out", type=Path, default=ROOT / "_output" / "fake_camera_probe.png")
    parser.add_argument("--tilt", type=float, default=DEFAULT_TILT)
    parser.add_argument("--size", default=f"{DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}")
    args = parser.parse_args(argv)
    width, _, height = args.size.lower().partition("x")
    size = (int(width), int(height))

    frame, calibration = synthetic_camera(size=size, tilt_deg=args.tilt)
    preview = fake_snapshot(calibration, load_config()["keyboard_paper"], frame).preview
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    buffer.tofile(str(out))

    # tilt 必须真的改变成像：比较 0° 与给定角度下纸的四角位置
    flat = paper_quad(load_config()["keyboard_paper"]["page_mm"], size, 0.0)
    tilted = paper_quad(load_config()["keyboard_paper"]["page_mm"], size, args.tilt)
    far_shift = float(np.abs(flat[0] - tilted[0]).max())
    report = {
        "frame": [int(size[0]), int(size[1])],
        "tilt_deg": float(args.tilt),
        "reproj_err_px": round(float(calibration.reproj_err_px), 4),
        "markers": sorted(int(k) for k in calibration.meta["marker_ids"]),
        "healthy": bool(calibration.is_healthy),
        "preview_size": [int(preview.shape[1]), int(preview.shape[0])],
        "frame_std": round(float(frame.std()), 2),
        "far_corner_shift_px_vs_flat": round(far_shift, 2),
        "saved": str(out),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    assert calibration.reproj_err_px < MAX_REPROJ_ERR_PX, "重投影误差超标"
    assert frame.std() > 5, "合成画面几乎全黑"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

