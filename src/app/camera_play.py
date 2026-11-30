"""Camera input and timed song play for the desktop app."""
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

import cv2

from scripts.vision_demo import calibrate_paper, draw_overlay, load_layout
from src.core.audio.midi import NoteTrack
from src.core.audio.synth import Synth
from src.core.config import DETECTOR_CONFIG
from src.core.session import PianoSession
from src.core.types import Note, TapEvent
from src.core.vision import CameraCapture, HandFrame, HandTracker, VisionSmoother

BPM = 72
LEAD_IN = 3.0
# B confirms a press on release, but grades the original downstroke.
RELEASE_GRACE = DETECTOR_CONFIG.max_press_duration + .1


def song_track(song) -> NoteTrack:
    position = LEAD_IN
    notes = []
    for key, beats in zip(song.pitches, song.beats, strict=True):
        length = beats * 60 / BPM
        notes.append(Note(position, key, length))
        position += length
    return NoteTrack(notes=notes, bpm=BPM, duration=position)


@dataclass(frozen=True)
class CameraSnapshot:
    message: str
    preview: object = None
    calibrated: bool = False
    tap: tuple[int, float] | None = None
    chart: NoteTrack | None = None
    elapsed: float = 0.0
    stats: dict | None = None
    result: str = ""
    finished: bool = False
    fps: float = 0.0
    failed: bool = False
    unmatched: int = 0


class CameraPlay:
    def __init__(self, config, model: Path):
        self.config = config
        self.model = model
        self.commands = SimpleQueue()
        self.taps = SimpleQueue()
        self.stop_event = Event()
        self.snapshot = CameraSnapshot("正在打开摄像头和音频设备…")
        self.thread = Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            with ExitStack() as resources:
                synth = resources.enter_context(Synth(config=self.config))
                camera = self.config["camera"]
                source = resources.enter_context(CameraCapture(
                    index=camera["index"], width=camera["width"], height=camera["height"],
                    fps=camera["target_fps"], mirror=False, now=synth.clock.now,
                ))
                tracker = resources.enter_context(HandTracker(model_path=self.model, mirror=False))
                self._frames(source, tracker, synth)
        except Exception as exc:
            self.snapshot = CameraSnapshot(f"无法启动或继续演奏：{exc}", failed=True)

    def _frames(self, source, tracker, synth):
        paper = self.config["keyboard_paper"]
        layout = load_layout(paper)
        smoother = VisionSmoother()
        calibration = session = chart = tap = None
        last_frame = monotonic()
        interval_start, frame_count, fps = last_frame, 0, 0.0
        message = "让纸上四个角标全部入镜，再点击「标定琴键」"
        feedback = ""
        finished = False
        unmatched = 0
        while not self.stop_event.is_set():
            item = source.read(timeout=.05)
            if item is None:
                if monotonic() - last_frame > 3:
                    raise RuntimeError("未收到摄像头画面，请检查连接后重新打开")
                continue
            frame, ts = item
            last_frame = monotonic()
            frame_count += 1
            if last_frame - interval_start >= .5:
                fps = frame_count / (last_frame - interval_start)
                frame_count, interval_start = 0, last_frame
            height, width = frame.shape[:2]
            if calibration is not None and calibration.meta["image_size"] != [width, height]:
                calibration = session = chart = tap = None
                finished = False
                feedback = ""
                message = "画面尺寸变化，请重新标定"

            while True:
                try:
                    command, song = self.commands.get_nowait()
                except Empty:
                    break
                if command == "play":
                    synth.play(song)
                elif command == "calibrate":
                    calibration = session = chart = tap = None
                    finished = False
                    feedback = ""
                    smoother.reset()
                    synth.stop_all()
                    try:
                        candidate = calibrate_paper(frame, paper, layout)
                        if not isfinite(candidate.reproj_err_px) or not candidate.is_healthy:
                            raise ValueError("角标定位误差过大")
                        calibration = candidate
                        message = "已标定，可以敲击琴键纸。移动纸或相机后请重标"
                    except ValueError:
                        message = "标定失败。请展开琴键纸，让四个角标清晰入镜后再试"
                elif command == "round" and calibration is not None and synth.clock.started:
                    chart = song_track(song) if song is not None else None
                    synth.stop_all()
                    session = PianoSession(self.config, synth, chart or NoteTrack(), calibration)
                    tap = None
                    finished, feedback, unmatched = False, "", 0

            elapsed, stats = 0.0, None
            hand_frame = None
            hover = None
            if calibration is not None and synth.clock.started:
                if session is None:
                    session = PianoSession(self.config, synth, NoteTrack(), calibration)
                raw_hands = tracker.detect(frame, ts)
                hand_frame = smoother.process(raw_hands, ts)
                tip = hand_frame.tip("index") if not hand_frame.interpolated else None
                if tip is not None:
                    hover = calibration.key_at((tip[0] * width, tip[1] * height))
                # Smoothing helps the preview but attenuates B's downstroke velocity.
                detection_frame = HandFrame(ts, raw_hands)
                for event, judgement in session.process(detection_frame, width, height):
                    shown_at = monotonic()
                    tap = (event.key_id, shown_at)
                    self.taps.put(TapEvent(
                        shown_at - max(0.0, ts - session.epoch - event.ts),
                        event.finger, event.key_id, event.velocity, event.confidence,
                    ))
                    if chart is not None and not finished and event.ts >= LEAD_IN - .2:
                        unmatched += judgement is None
                        feedback = {
                            "PERFECT": "准时", "GREAT": "接近拍点", "GOOD": "已命中",
                        }[judgement.grade] if judgement else "错键或超出时窗"
                elapsed = max(0.0, ts - session.epoch)
                if chart is not None:
                    if not finished:
                        if session.judge.expire(elapsed - RELEASE_GRACE):
                            feedback = "漏弹"
                        stats = session.judge.stats()
                        finished = stats["judged"] == stats["total"] and elapsed >= chart.duration
                    else:
                        stats = session.judge.stats()
            preview = draw_overlay(cv2, frame.copy(), hand_frame, calibration, layout, hover, fps, source.stats())
            self.snapshot = CameraSnapshot(message, preview, calibration is not None and synth.clock.started,
                                           tap, chart, elapsed, stats, feedback, finished, fps,
                                           unmatched=unmatched)
