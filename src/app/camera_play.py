"""Camera input and timed song play for the desktop app."""
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

import cv2
import numpy as np

from scripts.vision_demo import calibrate_paper, draw_overlay, load_layout
from src.core.audio.midi import NoteTrack
from src.core.audio.synth import Synth
from src.core.config import DETECTOR_CONFIG
from src.core.session import PianoSession
from src.core.types import Note, TapEvent
from src.core.vision import CameraCapture, HandFrame, HandTracker, VisionSmoother, detect_markers
from src.core.vision.paper_contact import MODEL_PATH, PaperContactClassifier

BPM = 72
LEAD_IN = 3.0
# B confirms a press on release, but grades the original downstroke.
RELEASE_GRACE = DETECTOR_CONFIG.max_press_duration + .1
MARKER_CHECK_INTERVAL = .25
MARKER_DRIFT_MM = 6.0


def near_marker_status(frame, paper, calibration):
    pair = calibration.meta.get("near_marker_ids", ())
    if len(pair) != 2:
        return ""
    markers = detect_markers(frame, dictionary=paper["marker_dictionary"])
    if any(marker_id not in markers for marker_id in pair):
        return "近端角标暂不可见，沿用标定"
    for marker_id in pair:
        center = calibration.to_desk(markers[marker_id]).mean(axis=0)
        expected = paper["marker_centers_mm"][str(marker_id)]
        if np.linalg.norm(center - expected) > MARKER_DRIFT_MM:
            return "角标位置变化，请重新标定"
    return "近端角标 2/2"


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
    held_keys: frozenset[int] = frozenset()
    hovered_key: int | None = None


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
            contact_model = None
            model_status = "规则触键（待训练 AI）"
            weights = self.model.with_name(MODEL_PATH.name)
            if not self.config.get("paper_contact_ai", True):
                model_status = "规则触键"
            elif weights.is_file():
                try:
                    contact_model = PaperContactClassifier.load(weights)
                    model_status = "AI 触键"
                except Exception as exc:
                    print(f"Paper-Piano model unavailable: {exc}")
                    model_status = "AI 加载失败，使用规则触键"
            with ExitStack() as resources:
                synth = resources.enter_context(Synth(config=self.config))
                camera = self.config["camera"]
                source = resources.enter_context(CameraCapture(
                    index=camera["index"], width=camera["width"], height=camera["height"],
                    fps=camera["target_fps"], mirror=False, now=synth.clock.now,
                ))
                tracker = resources.enter_context(HandTracker(model_path=self.model, num_hands=2, mirror=False))
                self._frames(source, tracker, synth, contact_model, model_status)
        except Exception as exc:
            self.snapshot = CameraSnapshot(f"无法启动或继续演奏：{exc}", failed=True)

    def _frames(self, source, tracker, synth, contact_model=None, model_status=""):
        paper = self.config["keyboard_paper"]
        layout = load_layout(paper)
        # Keep the red overlay close to the raw fingertip during fast passages.
        smoother = VisionSmoother(min_cutoff=7., beta=2., hold_s=.10)
        calibration = session = chart = tap = None
        last_frame = monotonic()
        interval_start, frame_count, fps = last_frame, 0, 0.0
        message = "让纸上四个角标全部入镜，再点击「标定琴键」"
        feedback = ""
        finished = False
        unmatched = 0
        input_enabled = True
        marker_status = ""
        next_marker_check = 0.0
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
                synth.stop_all()
                calibration = session = chart = tap = None
                marker_status = ""
                finished = False
                feedback = ""
                message = "画面尺寸变化，请重新标定"

            while True:
                try:
                    command, song = self.commands.get_nowait()
                except Empty:
                    break
                if command == "input":
                    input_enabled = bool(song)
                    # Reset held notes and stale motion, but keep the calibration.
                    synth.stop_all()
                    smoother.reset()
                    session = chart = tap = None
                    finished, feedback, unmatched = False, "", 0
                elif command == "play":
                    synth.play(song)
                elif command == "calibrate":
                    synth.stop_all()
                    smoother.reset()
                    calibration = session = chart = tap = None
                    marker_status = ""
                    next_marker_check = 0.0
                    finished = False
                    feedback = ""
                    try:
                        candidate = calibrate_paper(frame, paper, layout)
                        if not isfinite(candidate.reproj_err_px) or not candidate.is_healthy:
                            raise ValueError("角标定位误差过大")
                        calibration = candidate
                        message = "已标定，演奏时只检查近端两个角标"
                    except ValueError:
                        message = "标定失败。请展开琴键纸，让四个角标清晰入镜后再试"
                elif command == "round" and calibration is not None and synth.clock.started:
                    chart = song_track(song) if song is not None else None
                    synth.stop_all()
                    session = PianoSession(self.config, synth, chart or NoteTrack(), calibration,
                                           live=True, contact_model=contact_model)
                    tap = None
                    finished, feedback, unmatched = False, "", 0

            elapsed, stats = 0.0, None
            hand_frame = None
            hover = None
            if input_enabled and calibration is not None and synth.clock.started:
                if ts >= next_marker_check:
                    marker_status = near_marker_status(frame, paper, calibration)
                    next_marker_check = ts + MARKER_CHECK_INTERVAL
                if session is None:
                    session = PianoSession(self.config, synth, NoteTrack(), calibration,
                                           live=True, contact_model=contact_model)
                raw_hands = tracker.detect(frame, ts)
                detection_frame = HandFrame(ts, raw_hands)
                events = session.process(detection_frame, width, height, image=frame)
                # Use the same hand identities for display and sound. Smoothing
                # the preview must not attenuate the downstroke velocity.
                hand_frame = smoother.process(session.motion.tracked_hands, ts)
                tip = hand_frame.tip("index") if not hand_frame.interpolated else None
                if tip is not None:
                    hover = calibration.key_at((tip[0] * width, tip[1] * height))
                for event, judgement in events:
                    shown_at = monotonic()
                    tap = (event.key_id, shown_at)
                    self.taps.put(TapEvent(
                        shown_at - max(0.0, synth.clock.now() - session.epoch - event.ts),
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
            status = "\n".join(filter(None, (marker_status or message, model_status)))
            self.snapshot = CameraSnapshot(status, preview,
                                           calibration is not None and synth.clock.started,
                                           tap, chart, elapsed, stats, feedback, finished, fps,
                                           unmatched=unmatched,
                                           held_keys=session.held_keys if session else frozenset(),
                                           hovered_key=hover)
