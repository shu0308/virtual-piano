"""真机敲击采集：按空格标注"我真的敲了一下"，其余全部由管线自动判定，落盘成 JSON。

为什么要它
----------
课程报告里 B 角色（判定引擎）的硬指标是**真阳性率 / 误触率 / 混淆矩阵**，这些必须有真机
标注数据，合成数据替代不了。这个脚本把"标注"压到最低成本：你只管敲，敲的同时按一下空格
（或干脆只在响的那一下按，事后用 `--auto-label` 按事件自标）；

用法::

    # 真机：敲的同时按空格标注
    python -m tools.night.collect_taps --camera 0 --seconds 60

    # 离线（用录屏里的摄像头区域当输入，验证链路是否跑通）
    python -m tools.night.collect_taps --video <录屏.mp4> --crop 400,420,860,672

按键：
    空格   标注一次"真实敲击"（时间点即可，键位由管线判）
    f      切换深度口径（3D / 图像）
    q/ESC  结束并落盘

输出：`_output/taps_<时间戳>.json`，交给 `python -m tools.night.tap_metrics` 出指标。
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import cv2

from scripts.vision_demo import draw_overlay, load_layout
from src.core.audio.midi import NoteTrack
from src.core.detector_types import FINGERS
from src.core.session import PianoSession
from src.core.vision import CameraCapture, HandTracker, VisionSmoother
from src.core.vision.aruco import calibration_from_marker_corners, detect_markers

ROOT = Path(__file__).resolve().parents[2]


class _NullClock:
    started = True

    def __init__(self) -> None:
        self._t0 = time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self._t0


class _NullSink:
    """PianoSession 只要求 clock + play + stop_all；这里不发声，只记账。"""

    def __init__(self) -> None:
        self.clock = _NullClock()
        self.notes: list[tuple[float, int, float]] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.notes.append((self.clock.now(), int(key_id), float(velocity)))

    def stop_all(self) -> None:
        """无长音，保持接口兼容。"""


def _calibrate_first_frame(frame, paper, layout):
    centers = {int(k): v for k, v in paper["marker_centers_mm"].items()}
    markers = detect_markers(frame, dictionary=paper["marker_dictionary"])
    return calibration_from_marker_corners(
        markers,
        paper_size_mm=paper["page_mm"],
        marker_size_mm=paper["marker_size_mm"],
        marker_ids=tuple(centers),
        marker_centers_mm=centers,
        layout=layout,
        extra_meta={"image_size": [frame.shape[1], frame.shape[0]], "paper": paper,
                    "mirrored": False},
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=None, help="摄像头序号")
    parser.add_argument("--video", type=Path, default=None, help="用视频文件代替摄像头")
    parser.add_argument("--crop", default=None, help="视频模式下裁剪区域 x0,y0,x1,y1")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "dev.json")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "hand_landmarker.task")
    parser.add_argument("--out", type=Path, default=ROOT / "_output")
    parser.add_argument("--save-video", action="store_true",
                        help="把输入帧也录下来（之后可用 --video 回放，离线反复调参）")
    parser.add_argument("--debug", action="store_true", help="打开逐帧判定日志")
    parser.add_argument("--no-window", action="store_true",
                        help="不开窗口（批量/自检用，不接收按键）")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not args.debug:
        config["debug_taps"] = False   # 采集时不需要逐帧日志，刷屏会盖住标注提示
    paper = config["keyboard_paper"]
    layout = load_layout(paper)
    crop = None
    if args.crop:
        crop = tuple(int(v) for v in args.crop.split(","))

    records: list[dict] = []
    writer = None
    video_path = None
    with ExitStack() as stack:
        if args.video:
            source = _VideoSource(args.video, crop)
            stack.callback(lambda: None)
        else:
            camera = config["camera"]
            source = CameraCapture(index=args.camera if args.camera is not None else camera["index"],
                                   width=camera["width"], height=camera["height"],
                                   fps=camera["target_fps"], mirror=False,
                                   now=time.monotonic)
            stack.callback(source.close if hasattr(source, "close") else lambda: None)
        tracker = stack.enter_context(HandTracker(
            model_path=args.model, num_hands=int(config["camera"].get("num_hands", 2)),
            mirror=False,
            swap_handedness=bool(config["camera"].get("swap_handedness", False))))
        vcfg = config.get("vision", {})
        smoother = VisionSmoother(
            min_cutoff=float(vcfg.get("x_min_cutoff", 2.5)), beta=float(vcfg.get("x_beta", 8.0)),
            d_cutoff=float(vcfg.get("d_cutoff", 1.0)),
            y_min_cutoff=float(vcfg.get("y_min_cutoff", 10.0)),
            y_beta=float(vcfg.get("y_beta", 20.0)),
            median_window=int(vcfg.get("median_window", 1)),
            max_step=float(vcfg.get("max_step", 0.18)),
            reset_after_s=float(vcfg.get("reset_after_s", 0.5)),
            hold_s=float(vcfg.get("hold_s", 0.5)))

        sink = _NullSink()
        session = None
        calibration = None
        depth_ab = "auto"
        started = time.monotonic()
        print("空格=标注一次真实敲击  f=切口径  q=结束", flush=True)
        while time.monotonic() - started < args.seconds:
            item = source.read(timeout=0.05)
            if item is None:
                continue
            frame, ts = item
            height, width = frame.shape[:2]
            if args.save_video:
                if writer is None:
                    args.out.mkdir(parents=True, exist_ok=True)
                    video_path = args.out / f"taps_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
                    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                              30.0, (width, height))
                writer.write(frame)
            if calibration is None:
                # 单帧标定可能正好撞上角点抖动：残差超 3mm 就别用，等下一帧再试。
                try:
                    candidate = _calibrate_first_frame(frame, paper, layout)
                    if not candidate.is_healthy:
                        raise ValueError(
                            f"残差 {candidate.reproj_err_mm:.2f}mm 超过 3mm，等下一帧")
                    calibration = candidate
                    session = PianoSession(dict(config, detector=dict(
                        config.get("detector") or {}, depth_source=depth_ab)), sink,
                        NoteTrack(), calibration)
                    print(f"[标定] 残差 {calibration.reproj_err_mm:.2f}mm，"
                          f"仰角 {calibration.plane_elevation_deg():.1f}°", flush=True)
                except Exception as exc:  # noqa: BLE001 - 首帧没角标很正常
                    calibration = None
                    cv2.putText(frame, f"wait markers: {exc}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            hover = None
            if session is not None:
                hand_frame = smoother.process(tracker.detect(frame, ts), ts)
                for event, _judgement in session.process(hand_frame, width, height):
                    records.append({
                        "kind": "event",
                        "t": round(float(event.ts), 4),
                        "key_id": int(event.key_id),
                        "finger": FINGERS[event.finger],
                        "velocity": round(float(event.velocity), 3),
                        "depth_channel": session.last_depth_channel,
                        "depth_mm": round(float(max(session.last_depths.values(), default=0.0)), 1),
                    })
                    print(f"  [event] {FINGERS[event.finger]:>6} key={event.key_id}", flush=True)
            preview = frame.copy() if calibration is None else draw_overlay(
                cv2, frame.copy(), None, calibration, layout, hover if hover is not None else None,
                0.0, {}, hud=False)
            cv2.putText(preview, f"labels={sum(1 for r in records if r['kind'] == 'label')} "
                                 f"events={sum(1 for r in records if r['kind'] == 'event')} "
                                 f"depth={depth_ab}", (10, height - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1)
            if args.no_window:
                key = 0xFF
                if time.monotonic() - started > args.seconds:
                    break
            else:
                cv2.imshow("collect taps", preview)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                records.append({"kind": "label", "t": round(float(ts), 4),
                                "depth_channel": depth_ab})
                print(f"  [label] t={ts:.3f}", flush=True)
            if key == ord("f"):
                depth_ab = "image" if depth_ab == "auto" else "auto"
                if session is not None:
                    session.depth_source = depth_ab
                print(f"[口径] -> {depth_ab}", flush=True)
    if writer is not None:
        writer.release()
    if not args.no_window:
        cv2.destroyAllWindows()

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = args.out / f"taps_{stamp}.json"
    payload = {
        "created": stamp,
        "source": str(args.video) if args.video else f"camera {args.camera}",
        "crop": crop,
        "video": str(video_path) if video_path else None,
        "config_depth_source": (config.get("detector") or {}).get("depth_source", "auto"),
        "records": records,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {path}（标注 "
          f"{sum(1 for r in records if r['kind'] == 'label')} 次，事件 "
          f"{sum(1 for r in records if r['kind'] == 'event')} 个）")
    return 0


class _VideoSource:
    """把视频文件当成"摄像头"：按帧号推进，返回 (frame, ts)。"""

    def __init__(self, path: Path, crop=None) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise SystemExit(f"打不开视频：{path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.crop = crop
        self.index = 0

    def read(self, timeout: float = 0.05):
        ok, frame = self.cap.read()
        if not ok:
            return None
        if self.crop:
            x0, y0, x1, y1 = self.crop
            frame = frame[y0:y1, x0:x1]
        ts = self.index / self.fps
        self.index += 1
        return frame, ts

    def close(self) -> None:
        self.cap.release()


if __name__ == "__main__":
    raise SystemExit(main())
