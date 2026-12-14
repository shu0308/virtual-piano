"""长时浸泡的"为什么不会泄漏"：每个容器都有界，且换局不叠加。

`tests/test_soak.py` 守的是"跑 50 秒不崩不乱响"，`tools/night/soak.py` 守的是
"跑 10 分钟不涨"。这一组用例守第三条：**涨不起来是有原因的**——每一处会长大的结构
都有一条代码级上限，而它之所以到顶就停，是因为 key 的取值域是有限的，或者 deque
自带 `maxlen`，或者它是按时间裁剪的。

为什么用弱引用计数而不是"精确对象数"：
`gc.get_objects()` 的绝对值取决于解释器版本、numpy/mediapipe 的缓存、甚至 pytest
自己分配了什么，把它写成断言等于把机器绑进测试。这里断言的是**关系**：
每局新建的 session / smoother / 标定，旧的那一个必须已经不可达（`weakref()` 返回
None）——这条在 5000 帧、20 次重标定之后仍然成立，就等于"没有越积越多"。

全程离屏：合成关键点（不接摄像头）、假时钟与只记账的合成器（不出声、不开声卡）。
"""

from __future__ import annotations

import gc
import json
import threading
import unittest
import weakref
from collections import deque
from pathlib import Path

import numpy as np

from src.core.audio.midi import NoteTrack
from src.core.audio.synth import PENDING_CAP, Synth
from src.core.detector_types import Landmark, Hand as DetectorHand, HandFrame as DetectorFrame
from src.core.judge.rules import Judge
from src.core.session import PianoSession
from src.core.tap_detector import TapDetector
from src.core.vision.aruco import Calibration, apply_homography
from src.core.vision.depth import PalmDepthEstimator
from src.core.vision.depth_baseline import DepthBaseline
from src.core.vision.schema import Hand as VisionHand, HandFrame as VisionHandFrame
from src.core.vision.smooth import VisionSmoother
from src.core.types import Note, TapEvent
from tools.night.soak import _fit, _trend

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 1280, 720


def _config() -> dict:
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    config["debug_taps"] = False
    return config


class _StubClock:
    """`PianoSession` 只要求 `clock.started` 与 `clock.now()`。"""

    started = True

    def __init__(self) -> None:
        self.value = 0.0

    def now(self) -> float:
        return self.value


class _StubSynth:
    """只记账、不开声卡：浸泡相关的用例一个音都不该真的响。"""

    def __init__(self) -> None:
        self.clock = _StubClock()
        self.keys: list[int] = []

    def play(self, key_id: int, velocity: float = 1.0) -> None:
        self.keys.append(int(key_id))

    def stop_all(self) -> None:
        pass


def _calibration(scale: float = 0.5) -> Calibration:
    """一份"正俯视"的合成标定：桌面毫米 = 图像像素 × scale。

    不建相机/角标就能给 `PianoSession` 一份可用的单应性。键床
    `[33.75, 73.5, 386.25, 223.5]`mm 于是落在像素 (67,147)~(772,447) 里，
    归一化后正好在画面中间——指尖落在键床上，`_last_tip_key` 才会被写到。
    """
    homography = np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]])
    return Calibration(homography, meta={"image_size": [WIDTH, HEIGHT]})


def _desk_to_normalized(desk_mm: tuple[float, float], scale: float = 0.5) -> tuple[float, float]:
    pixels = apply_homography(np.linalg.inv(
        np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]])),
        [desk_mm])[0]
    return float(pixels[0] / WIDTH), float(pixels[1] / HEIGHT)


def _vision_frame(ts: float, *, depth: float = 0.0, slot: str | None = "h0",
                  side: str = "Right", world: bool = True) -> VisionHandFrame:
    """一只手的合成帧：掌心附近 21 点，整体随 `depth` 上下沉。

    `depth` 直接作用在归一化 y 上（0.02 ≈ 该处的 7mm，`depth_scale_mm` 实测
    ≈360mm/单位），所以 0 → 0.03 的一次变化足够让检测器走完一次"按下→回弹"。
    """
    x0, y0 = _desk_to_normalized((210.0, 148.0))
    landmarks = np.zeros((21, 3), dtype=np.float32)
    landmarks[:, 0] = x0 + np.linspace(-0.04, 0.04, 21)
    landmarks[:, 1] = y0 + depth + np.linspace(-0.02, 0.02, 21)
    landmarks[:, 2] = 0.0
    hand_world = None
    if world:
        hand_world = np.zeros((21, 3), dtype=np.float32)
        hand_world[:, 2] = -float(depth) * 360.0
    return VisionHandFrame(ts=float(ts), hands=[
        VisionHand(landmarks, side, score=0.95, world=hand_world, slot=slot)])


def _detector_frame(ts: float, *, depth_mm: float, side: str = "Right",
                    slot: str | None = "h0") -> DetectorFrame:
    """检测器口径的合成帧（`Landmark.press_mm` 直接给深度，绕开 3D）。"""
    points = []
    for index in range(21):
        finger_tip = index in (4, 8, 12)
        points.append(Landmark(
            x=0.25 + 0.01 * index, y=0.45, z=0.0, visibility=1.0, presence=1.0,
            interpolated=False, key_id=3,
            depth_scale_mm=360.0,
            press_mm=float(depth_mm) if finger_tip else None))
    return DetectorFrame(timestamp=float(ts), hands=[
        DetectorHand(points, side, score=0.95, slot=slot)])


class ContainerBoundsTest(unittest.TestCase):
    """每个容器"到顶就停"的那条上限。"""

    def test_depth_gate_window_is_a_fixed_maxlen_deque(self) -> None:
        """门控滑窗：`deque(maxlen=stats_window)`，3000 次调用后仍是 240。"""
        estimator = PalmDepthEstimator(stats_window=240)
        world = np.zeros((21, 3), dtype=np.float32)
        world[:, 0] = np.linspace(0.0, 0.09, 21)          # 掌长 ~90mm，过门控
        for index in range(3000):
            estimator.depths(world, "Right", index / 60.0)
            estimator.advance(index / 60.0)
        self.assertEqual(estimator._window.maxlen, 240)
        self.assertEqual(len(estimator._window), 240)
        stats = estimator.stats
        self.assertEqual(stats["window"], 240)
        # 三项计数是"窗口内"的计数，不是累计：永远不会超过窗口长度
        self.assertLessEqual(stats["calls"], 240)
        self.assertLessEqual(stats["world_present"], stats["calls"])

    def test_depth_state_tables_stay_at_ten_entries(self) -> None:
        """深度状态按 (手, 指) 记账，两只手五根手指 = 10 个 key，跑多久都是 10。"""
        estimator = PalmDepthEstimator(stats_window=64)
        world = np.zeros((21, 3), dtype=np.float32)
        world[:, 0] = np.linspace(0.0, 0.09, 21)
        # 故意换着写法喂两只手：槽位、手别、大小写混用，key 的取值域仍然有限
        names = ("h0", "h1", "Left", "Right")
        for index in range(2000):
            estimator.depths(world, names[index % len(names)], index / 60.0,
                             slot=names[(index // 7) % len(names)])
            estimator.advance(index / 60.0)
        for attribute in ("_state", "_last_t", "_palm_ok", "_seen_at", "_last_palm"):
            table = getattr(estimator, attribute)
            self.assertLessEqual(len(table), 10,
                                 msg=f"{attribute} 长到 {len(table)}，超过 2 手 × 5 指")
        self.assertLessEqual(len(estimator.sign), len(names))

    def test_depth_baseline_trims_samples_by_time(self) -> None:
        """逐指零点是**按时间**裁剪的：窗口 2.5 秒外的样本必须被丢掉。"""
        baseline = DepthBaseline(window_s=2.5, min_samples=4)
        for index in range(5000):                    # 100 秒、60fps
            baseline.apply("h0", "index", 1.0 + (index % 3) * 0.1, index / 60.0)
        state = baseline._fingers[("h0", "index")]
        self.assertLessEqual(len(baseline._fingers), 10)
        # 2.5s × 60fps = 150 帧；允许边界上多留一两帧
        self.assertLessEqual(len(state.samples), 152)
        self.assertGreater(len(state.samples), 100, msg="窗口被清空过，裁剪逻辑可能不对")

    def test_smoother_keeps_one_filter_set_per_hand_key(self) -> None:
        """平滑器按 `hand_key` 记忆：h0/h1/Left/Right 四个 key，中值窗口有 maxlen。"""
        smoother = VisionSmoother(median_window=3)
        keys = [("h0", "Right"), ("h1", "Left"), ("h0", "Left"), ("h1", "Right")]
        for index in range(3000):
            slot, side = keys[index % len(keys)]
            if index % 4 == 3:                       # 每四帧"丢手"一次，逼它走 reset
                smoother.process([], index / 60.0)
                continue
            smoother.process(list(_vision_frame(index / 60.0, slot=slot, side=side).hands),
                             index / 60.0)
        inner = smoother.smoother
        for attribute in ("_filters", "_history", "_prev", "_last_t"):
            self.assertLessEqual(len(getattr(inner, attribute)), 4,
                                 msg=f"{attribute} 超过了 hand_key 的取值域")
        for table in inner._history.values():
            for history in table:
                # 拇指的窗口是 thumb_median_window（默认 1），其余点是 median_window。
                self.assertIn(history.maxlen, (3, inner.thumb_median_window))
                self.assertLessEqual(len(history), history.maxlen)

    def test_detector_trackers_bounded_by_slots_and_fingers(self) -> None:
        """检测器跟踪器 = 手数 × 启用指；双手交替 3000 帧后是 6 个，不是 3000 个。"""
        detector = TapDetector(calibrated=True)
        active = len(detector._config.active_fingers)
        for index in range(3000):
            slot = "h0" if index % 2 else "h1"
            detector.process(_detector_frame(index / 60.0,
                                             depth_mm=0.0 if index % 30 else 8.0,
                                             slot=slot))
        self.assertLessEqual(len(detector._trackers), 2 * active)
        self.assertGreaterEqual(len(detector._trackers), 1)
        self.assertEqual(set(key[0] for key in detector._trackers), {"h0", "h1"})

    def test_detector_debounce_table_bounded_by_keys(self) -> None:
        """同键冷却表按琴键号记账：25 个键，敲一万次也只有 25 条。"""
        detector = TapDetector(calibrated=True)
        for index in range(10000):
            detector.mark_key_tapped(index % 25, index / 60.0)
        self.assertEqual(len(detector._last_tap_time), 25)

    def test_session_tip_memory_bounded(self) -> None:
        """`last_tip_key` 的 key 是 (手 key, 指)，5000 帧后 ≤ 10；判定表 ≤ 谱面音符数。"""
        config = _config()
        synth = _StubSynth()
        session = PianoSession(config, synth, NoteTrack(), _calibration())
        smoother = VisionSmoother(median_window=1)
        notes = NoteTrack(notes=[Note(3.0 + i * 0.5, 3, 0.4) for i in range(20)],
                          bpm=120.0, duration=12.0)
        session.judge = Judge(notes)
        for index in range(5000):
            ts = index / 60.0
            depth = 0.03 if (index % 90) < 6 else 0.0
            frame = smoother.process(list(_vision_frame(ts, depth=depth).hands), ts)
            session.process(frame, WIDTH, HEIGHT)
        # 判定表的上限是"这一局的谱面音符数"：按谱面时刻补 40 击（多于音符数），
        # 已判集合只会停在音符数上，不会因为敲得多而变长。
        for index in range(20):
            session.inject_tap(3, 0.8, at=3.0 + 0.5 * index)
        for index in range(20):
            session.inject_tap(3, 0.8, at=3.0 + 0.5 * index)
        self.assertLessEqual(len(session._last_tip_key), 10)
        self.assertLessEqual(len(session.judge._judged), len(notes.notes))
        # 这一局的判定表不是空的（否则上面的"有界"毫无意义）
        self.assertEqual(len(session.judge._judged), len(notes.notes))

    def test_judge_table_is_cleared_by_reset(self) -> None:
        """换曲/重开一局走 `reset()`：已判集合回到 0（不是留着上一局的 id）。"""
        notes = NoteTrack(notes=[Note(0.5 * i, 3, 0.4) for i in range(30)],
                          bpm=120.0, duration=15.0)
        judge = Judge(notes)
        for index in range(500):
            judge.submit(TapEvent(0.5 * (index % 30), 1, 3, 1.0, 0.9))
        self.assertGreater(len(judge._judged), 0)
        self.assertLessEqual(len(judge._judged), 30)
        judge.reset()
        self.assertEqual(len(judge._judged), 0)

    def test_synth_pending_queue_is_capped(self) -> None:
        """没有回调在跑时（声卡被拔/离线管线），`pending` 停在上限而不是无界增长。"""
        synth = Synth(samplerate=22050, block=256, backend="null", config=_config())
        for index in range(5000):
            synth.play(index % 25, 0.8)
        self.assertEqual(len(synth.pending), PENDING_CAP)
        self.assertEqual(synth.dropped_pending, 5000 - PENDING_CAP)

    def test_synth_pending_drains_and_accepts_again(self) -> None:
        """排空之后照样能收新音：上限只挡"没人取"的那种堆积。"""
        synth = Synth(samplerate=22050, block=256, backend="null", config=_config())
        for index in range(PENDING_CAP + 50):
            synth.play(index % 25, 0.8)
        self.assertEqual(len(synth.pending), PENDING_CAP)
        synth.render_block(256)                      # 回调等价物：把队列取走
        self.assertEqual(len(synth.pending), 0)
        for index in range(10):
            synth.play(index % 25, 0.8)
        self.assertEqual(len(synth.pending), 10)
        self.assertEqual(synth.dropped_pending, 50)


class NoAccumulationTest(unittest.TestCase):
    """多轮之后不叠加：旧的对象真的不可达，新的不继承旧状态。"""

    def test_five_thousand_frames_leave_no_retained_objects(self) -> None:
        """5000 帧跑完，中途造的两局 session/smoother/标定全部可回收（弱引用为空）。"""

        def _round(index: int):
            config = _config()
            synth = _StubSynth()
            calibration = _calibration(scale=0.5 + 0.001 * index)
            session = PianoSession(config, synth, NoteTrack(), calibration)
            smoother = VisionSmoother(median_window=1)
            return (weakref.ref(session), weakref.ref(smoother),
                    weakref.ref(calibration), session, smoother)

        refs = []
        for index in range(2):
            session_ref, smoother_ref, calibration_ref, session, smoother = _round(index)
            refs.append((session_ref, smoother_ref, calibration_ref))
            for frame_index in range(2500):          # 两局共 5000 帧
                ts = frame_index / 60.0
                depth = 0.03 if (frame_index % 90) < 6 else 0.0
                frame = smoother.process(list(_vision_frame(ts, depth=depth).hands), ts)
                session.process(frame, WIDTH, HEIGHT)
            del session, smoother, calibration_ref
        del session_ref, smoother_ref
        gc.collect()
        for session_ref, smoother_ref, calibration_ref in refs:
            self.assertIsNone(session_ref(), msg="旧的 session 没有被回收")
            self.assertIsNone(smoother_ref(), msg="旧的 smoother 没有被回收")
            self.assertIsNone(calibration_ref(), msg="旧的标定没有被回收")

    def test_twenty_recalibrations_do_not_accumulate(self) -> None:
        """20 次重标定：每局状态表大小由"这一局的配置"决定，不随轮次增长。"""
        config = _config()
        synth = _StubSynth()
        sizes = []
        refs = []
        for index in range(20):
            calibration = _calibration(scale=0.5)
            session = PianoSession(config, synth, NoteTrack(), calibration)
            refs.append(weakref.ref(session))
            for frame_index in range(60):            # 每局 1 秒
                ts = frame_index / 60.0
                depth = 0.03 if (frame_index % 30) < 4 else 0.0
                session.process(_vision_frame(ts, depth=depth), WIDTH, HEIGHT)
            sizes.append((len(session._last_tip_key), len(session.detector._trackers),
                          len(session._depth._window), len(session._depth._state)))
            del session, calibration
        gc.collect()
        # 20 局的 session 全部不可达：换局只是换一个对象，不是往上叠一层
        self.assertTrue(all(ref() is None for ref in refs),
                        msg="旧 session 有残留引用")
        first, last = sizes[0], sizes[-1]
        self.assertEqual(first[1], last[1], msg="跟踪器数量随轮次变了")
        self.assertLessEqual(max(size[0] for size in sizes), 10)
        self.assertLessEqual(max(size[1] for size in sizes), 2 * 5)
        self.assertLessEqual(max(size[2] for size in sizes), 240)

    def test_diagnostics_runner_reuses_a_single_thread(self) -> None:
        """诊断页自检：连点 20 次，同一时刻只有一条工作线程，结束后线程数回到基线。"""
        from src.app.diagnostics_page import SelfCheckRunner

        baseline = threading.active_count()
        runner = SelfCheckRunner(ROOT, config=_config(), collect=lambda *_a, **_k: [],
                                 environment=lambda: None)
        for _ in range(20):
            runner.start()
            runner.start()                          # 第二次必须被"已在跑"挡掉
            runner.wait(timeout=20.0)
            alive = [item for item in threading.enumerate()
                     if item.name == "diagnostics-selfcheck"]
            self.assertLessEqual(len(alive), 1)
        gc.collect()
        self.assertLessEqual(threading.active_count(), baseline + 1)


class HandleTest(unittest.TestCase):
    """句柄：开/关录屏 30 次，进程句柄数不该一次一次往上加。"""

    def test_video_capture_open_close_releases_handles(self) -> None:
        from src.core.vision.capture import VideoFileCapture
        from tools.night.soak import _ProcessMetrics

        videos = sorted((ROOT / "_output").glob("taps_*.mp4"),
                        key=lambda path: path.stat().st_size, reverse=True)
        if not videos:
            self.skipTest("_output 下没有录屏，无法验句柄开关")
        metrics = _ProcessMetrics()
        if not metrics.available or metrics.sample()["handles"] is None:
            self.skipTest("这台机器取不到句柄数")
        capture = VideoFileCapture(str(videos[0]), mirror=False).start()
        capture.read()
        capture.close()
        gc.collect()
        before = metrics.sample()["handles"]
        for _ in range(30):
            capture = VideoFileCapture(str(videos[0]), mirror=False).start()
            capture.read()
            capture.close()
        gc.collect()
        after = metrics.sample()["handles"]
        # 泄漏的话 30 次会多 30 个以上；这里留 15 个余量给解释器/后端的惰性分配。
        self.assertLessEqual(after - before, 15,
                             msg=f"开/关 30 次句柄从 {before} 涨到 {after}")


class ToolJudgementTest(unittest.TestCase):
    """浸泡工具的判据本身也要有断言：别把抖动说成泄漏，也别把泄漏说成抖动。"""

    @staticmethod
    def _samples(values: list[float], interval_min: float = 0.5) -> list[dict]:
        return [{"minutes": round(index * interval_min, 3), "value": float(value)}
                for index, value in enumerate(values)]

    def test_trend_flags_monotone_growth(self) -> None:
        """每分钟 +1MB、单调、抖动很小 → 判为无界增长。"""
        values = [10.0 + 1.0 * (index * 0.5) + 0.02 * (index % 3) for index in range(20)]
        trend = _trend(self._samples(values), ("value",), unit="MB", margin=1.0)
        self.assertTrue(trend["monotone"])
        self.assertTrue(trend["significant"])
        self.assertTrue(trend["unbounded"])
        self.assertAlmostEqual(trend["slope_per_min"], 1.0, places=1)

    def test_trend_ignores_a_sawtooth(self) -> None:
        """同样的正斜率，但每三点回落一次（GC 锯齿/分配器复用）→ 不算泄漏。"""
        values = [10.0 + 0.5 * index - (0.8 if index % 3 == 0 else 0.0)
                  for index in range(20)]
        trend = _trend(self._samples(values), ("value",), unit="MB", margin=1.0)
        self.assertFalse(trend["monotone"])
        self.assertFalse(trend["unbounded"])

    def test_trend_ignores_sub_margin_drift(self) -> None:
        """单调但只涨了 0.05MB（低于门槛）→ 不算泄漏；t 值也可能很显著。"""
        values = [10.0 + 0.0025 * index for index in range(20)]
        trend = _trend(self._samples(values), ("value",), unit="MB", margin=1.0)
        self.assertFalse(trend["unbounded"])
        self.assertLess(trend["growth"], 1.0)

    def test_fit_handles_too_few_points(self) -> None:
        """少于 3 个点时不给 t 值（那一刻判断不了），不能编出一个显著性。"""
        fit = _fit([0.0, 1.0], [1.0, 2.0])
        self.assertIsNone(fit["t"])
        self.assertEqual(fit["n"], 2)


class SofaSpecTest(unittest.TestCase):
    """工具自身的口径：容器清单里有上限的项必须真的都有 cap。"""

    def test_every_state_table_has_a_cap_or_an_explicit_reason(self) -> None:
        from tools.night.soak import _Recorder, _state_tables

        config = _config()
        synth = _StubSynth()
        recorder = _Recorder()
        session = PianoSession(config, synth, NoteTrack(), _calibration())
        smoother = VisionSmoother(median_window=1)
        recorder.note_session(session)
        recorder.note_smoother(smoother)
        session.process(_vision_frame(0.0), WIDTH, HEIGHT)
        smoother.process([], 0.0)

        class _Camera:
            class taps:
                @staticmethod
                def qsize() -> int:
                    return 0

        tables = _state_tables(recorder, _Camera(), 0)
        self.assertGreaterEqual(len(tables), 15, msg="状态表清单不全")
        for name, entry in tables.items():
            self.assertIn("n", entry, msg=f"{name} 缺 n")
            self.assertIn("cap_why", entry, msg=f"{name} 缺上限理由")
            if entry["cap"] is not None:
                self.assertLessEqual(entry["n"], entry["cap"],
                                     msg=f"{name} 一开始就越界（上限写错了）")
        self.assertEqual(tables["depth.window"]["cap"], 240)


if __name__ == "__main__":
    unittest.main()
