"""P3 接触 CNN 的接口层：加载降级、概率映射、两道否决层的叠放、诊断页那一行。

为什么这组测试值得单独写
------------------------
本轮**不能**启用这条链路：本机没有 TensorFlow，也没有 `models/touch_detection_model.h5`。
所以这里钉的不是"AI 判得准不准"（本机没法验），而是四件"接线不出事"的事：

1. **加载永不抛异常**：缺文件 / 缺 TensorFlow / 权重格式不对，都只返回一句中文说明。
   这条链路的默认状态就是"加载失败"，失败还抛异常等于每次启动都崩。
2. **TF 是可选依赖**：`import tensorflow` 不许出现在模块顶层（拿源码结构断言），
   而且"缺权重"时连试都不试（先看文件、再碰 TF）。
3. **默认路径逐字节不变**：`detector.paper_contact_ai=false` 时一次 I/O、一次推理都不做
   （拿 spy 钉住：不是"结果等于 False"，而是"根本没被调用"）。
4. **启用后只是多一票否决**：概率低才否决，概率高照常发声；阴影层先算、先否决，
   AI 层不许抢在它前面花 CPU。

合成场景（与 `tests/test_shadow_veto.py` 同一套思路，但帧要够宽）
------------------------------------------------------------------
帧 640×360，标定 `mm = 0.5 × px + (−115, 0)`：
- 指尖像素 (320, 260) → 桌面 (45, 130)mm → 白键 **0 号**（`keyboard_paper.white_key_ids` 首位）；
- 640 ≥ `MIN_FRAME_WIDTH`（460），所以分辨率闸放行；换成 300 宽就是"素材太糊"的那条路。
假模型按**裁切图平均亮度**给概率：亮纸（235）→ 0.05（像接触），暗纸（40）→ 0.90（不像）。
这个映射本身没有物理意义，它只用来证明"像素进得去、概率出得来、阈值判得对"。
"""

from __future__ import annotations

import ast
import builtins
import inspect
import json
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.camera_play import CameraPlay, CameraSnapshot, _NoteSink, _VisionClock  # noqa: E402
from src.app import diagnostics_page as dp  # noqa: E402
from src.app.game_window import STAGE_HEIGHT, STAGE_WIDTH, GameView, Viewport  # noqa: E402
from src.app.keyboard import KeyboardLayout  # noqa: E402
from src.app.render import APP_BACKGROUND, PianoRenderer  # noqa: E402
from src.app.selfcheck import Check  # noqa: E402
from src.core.types import TapEvent  # noqa: E402
from src.core.vision import contact_model  # noqa: E402
from src.core.vision import paper_contact  # noqa: E402
from src.core.vision.aruco import Calibration  # noqa: E402
from src.core.vision.contact_model import (  # noqa: E402
    DEFAULT_ENABLED, DEFAULT_THRESHOLD, MIN_FRAME_WIDTH, PaperContactGate, SOURCE_AI,
    SOURCE_AI_UNAVAILABLE, SOURCE_RULE, contact_probs, load_contact_model,
)
from src.core.vision.schema import Hand, HandFrame  # noqa: E402
from src.core.vision.shadow_veto import TIPS  # noqa: E402
from tools.night.render_pages import render_page  # noqa: E402

WIDTH, HEIGHT = 640, 360
TIP_PX = (320.0, 260.0)
JOINT_PX = (320.0, 200.0)
WHITE_KEY = 0
BRIGHT, DARK = 235, 40
EDGE = 8


# ---------------------------------------------------------------------------
# 假对象：模型 / 会话 / 声卡
# ---------------------------------------------------------------------------

class BrightnessModel:
    """纯 Python 假分类器：亮裁切图 → 低接触概率，暗裁切图 → 高接触概率。

    不碰 TensorFlow，签名与队友的 `PaperContactClassifier` 一致（收一批裁切图）。
    调用次数也记下来——"开关关掉时一次都不许跑"靠它证明。
    """

    def __init__(self, bright_prob: float = 0.05, dark_prob: float = 0.90) -> None:
        self.bright_prob = bright_prob
        self.dark_prob = dark_prob
        self.calls: list[int] = []

    def touch_probabilities(self, crops):
        self.calls.append(len(crops))
        return [self.bright_prob if float(np.mean(crop)) > 128.0 else self.dark_prob
                for crop in crops]


class ExplodingModel:
    def __init__(self) -> None:
        self.calls = 0

    def touch_probabilities(self, crops):
        self.calls += 1
        raise RuntimeError("keras 在这次调用里炸了")


class WrongLengthModel:
    def touch_probabilities(self, crops):
        return [0.5]  # 有意少给一个


class _FakeSession:
    """只会产生既定事件序列的假会话：先 `synth.play()`，再返回事件。"""

    def __init__(self, sink, keys) -> None:
        self.sink = sink
        self.keys = list(keys)
        self.epoch = 0.0

    def process(self, hand_frame, width, height, *, mirrored=False):
        out = []
        for key in self.keys:
            self.sink.play(key, 0.5)
            out.append((TapEvent(1.0, 1, key, 0.5, 0.8), None))
        return out


def config(**overrides) -> dict:
    payload = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    payload["debug_taps"] = False
    payload["detector"].update(overrides)
    return payload


def calibration() -> Calibration:
    """像素 → 桌面毫米：把 (320,260) 送进白键 0 的键床中间（见文件头）。"""
    matrix = np.array([[0.5, 0.0, -115.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
    return Calibration(homography=matrix, reproj_err_px=0.5,
                       meta={"image_size": [WIDTH, HEIGHT]})


def layout() -> KeyboardLayout:
    return KeyboardLayout(config()["keyboard_paper"])


def paper(level: int = BRIGHT) -> np.ndarray:
    return np.full((HEIGHT, WIDTH, 3), level, dtype=np.uint8)


def shadowed_paper() -> np.ndarray:
    """亮纸 + 指尖前方（+y）8px 亮缝 + 8px 独立暗带：阴影层该判"悬空"。"""
    image = paper()
    image[268:276, 280:361] = 190
    return image


def hand_frame() -> HandFrame:
    marks = np.tile(np.array([0.5, 0.5, 0.0], dtype=np.float32), (21, 1))
    marks[TIPS["index"], :2] = (np.asarray(TIP_PX, dtype=np.float32) /
                                np.array([WIDTH, HEIGHT], dtype=np.float32))
    return HandFrame(ts=1.0, hands=[Hand(marks, "Right", score=0.95, slot="h0")])


def event(key_id: int = WHITE_KEY) -> SimpleNamespace:
    return SimpleNamespace(key_id=key_id, finger=1, ts=1.0, velocity=0.5, confidence=0.8)


# ---------------------------------------------------------------------------
# ① 加载：三条降级路径都要"只说话，不出事"
# ---------------------------------------------------------------------------

class LoadTest(unittest.TestCase):
    def test_missing_weights_returns_chinese_status(self) -> None:
        model, status = load_contact_model(ROOT / "models" / "不存在的模型.h5")
        self.assertIsNone(model)
        self.assertIn("缺权重", status)
        self.assertIn("不入库", status, msg="得说清“没有文件是正常状态”，否则下次还要查一遍")

    def test_missing_tensorflow_degrades_quietly(self) -> None:
        """伪造"装了权重、没装 TF"：不抛、状态点明缺的是 TensorFlow。"""
        target = ROOT / "_output" / "_t_fake_model.h5"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"not really an h5")
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "tensorflow" or name.startswith("tensorflow."):
                raise ImportError("No module named 'tensorflow'")
            return real_import(name, *args, **kwargs)

        try:
            with mock.patch.object(builtins, "__import__", fake_import):
                model, status = load_contact_model(target)
        finally:
            target.unlink(missing_ok=True)
        self.assertIsNone(model)
        self.assertIn("TensorFlow", status)

    def test_broken_weights_are_reported_not_raised(self) -> None:
        """TF 在、权重坏了：`load_model` 抛什么都只变成一句说明。"""
        target = ROOT / "_output" / "_t_broken_model.h5"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"broken")
        fake_tf = types.ModuleType("tensorflow")
        try:
            with mock.patch.dict(sys.modules, {"tensorflow": fake_tf}):
                with mock.patch.object(paper_contact.PaperContactClassifier, "load",
                                       side_effect=ValueError("Expecting file format")):
                    model, status = load_contact_model(target)
        finally:
            target.unlink(missing_ok=True)
        self.assertIsNone(model)
        self.assertIn("权重格式不符", status)
        self.assertIn("ValueError", status)

    def test_loaded_model_is_reported(self) -> None:
        target = ROOT / "_output" / "_t_good_model.h5"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"whatever")
        fake_tf = types.ModuleType("tensorflow")
        sentinel = BrightnessModel()
        try:
            with mock.patch.dict(sys.modules, {"tensorflow": fake_tf}):
                with mock.patch.object(paper_contact.PaperContactClassifier, "load",
                                       return_value=sentinel):
                    model, status = load_contact_model(target)
        finally:
            target.unlink(missing_ok=True)
        self.assertIs(model, sentinel)
        self.assertIn("已加载", status)

    def test_tensorflow_is_never_imported_at_module_level(self) -> None:
        """`import tensorflow` 只许出现在函数体里，否则每次启动都要多付几秒。"""
        tree = ast.parse(inspect.getsource(contact_model))

        def top_level_imports(node):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef, ast.Lambda)):
                    continue  # 函数/类体里的导入不算"模块级"
                if isinstance(child, ast.Import):
                    if any(alias.name.split(".")[0] == "tensorflow" for alias in child.names):
                        yield child.lineno
                elif isinstance(child, ast.ImportFrom):
                    if (child.module or "").split(".")[0] == "tensorflow":
                        yield child.lineno
                yield from top_level_imports(child)

        self.assertEqual(list(top_level_imports(tree)), [],
                         msg="模块顶层出现了 TF 导入，启动耗时会跟着 TF 走")
        self.assertNotIn("tensorflow", sys.modules,
                         msg="import 本模块不该把 TensorFlow 带进来")

    def test_switch_off_never_touches_the_disk(self) -> None:
        with mock.patch.object(contact_model, "load_contact_model",
                               side_effect=AssertionError("开关关着不该去加载")):
            gate = PaperContactGate.from_config(config(paper_contact_ai=False))
        self.assertIsNone(gate.model)
        self.assertEqual(gate.attempts, 0, msg="没试过就是没试过，别记成一笔失败的尝试")


# ---------------------------------------------------------------------------
# ② 推理：坐标进、概率出，算不出来的地方是 nan 而不是 0
# ---------------------------------------------------------------------------

class ProbsTest(unittest.TestCase):
    def test_probability_follows_the_crop(self) -> None:
        model = BrightnessModel()
        bright = contact_probs(model, paper(BRIGHT), [(0.5, 0.72)])
        dark = contact_probs(model, paper(DARK), [(0.5, 0.72)])
        self.assertEqual(len(bright), 1)
        self.assertAlmostEqual(bright[0], model.bright_prob, places=6,
                               msg="亮纸（像接触）该拿到低接触概率")
        self.assertAlmostEqual(dark[0], model.dark_prob, places=6)
        self.assertEqual(model.calls, [1, 1])

    def test_empty_points_give_empty_list(self) -> None:
        self.assertEqual(contact_probs(BrightnessModel(), paper(), []), [])

    def test_missing_model_gives_empty_list(self) -> None:
        self.assertEqual(contact_probs(None, paper(), [(0.5, 0.72)]), [])

    def test_unusable_image_gives_empty_list(self) -> None:
        self.assertEqual(contact_probs(BrightnessModel(), None, [(0.5, 0.72)]), [])
        self.assertEqual(contact_probs(BrightnessModel(), np.zeros((0,), np.uint8),
                                       [(0.5, 0.72)]), [])

    def test_out_of_frame_point_is_nan_not_zero(self) -> None:
        """越界点的概率必须是"算不出来"（nan），不能是 0——0 会被阈值当成"没接触"。"""
        values = contact_probs(BrightnessModel(), paper(), [(0.01, 0.01), (0.5, 0.72)])
        self.assertEqual(len(values), 2)
        self.assertTrue(np.isnan(values[0]), msg="越界点应该是 nan")
        self.assertFalse(np.isnan(values[1]), msg="正常点不该被连累")
        self.assertGreaterEqual(values[1], 0.0)

    def test_model_exception_gives_empty_list(self) -> None:
        self.assertEqual(contact_probs(ExplodingModel(), paper(), [(0.5, 0.72)]), [])

    def test_wrong_output_length_is_ignored(self) -> None:
        values = contact_probs(WrongLengthModel(), paper(), [(0.5, 0.72), (0.4, 0.6)])
        self.assertEqual(values, [], msg="模型少给一个概率时不能硬凑对位")


# ---------------------------------------------------------------------------
# ③ 门：开关、分辨率、与阴影层的先后
# ---------------------------------------------------------------------------

class GateTest(unittest.TestCase):
    def _gate(self, model, **kwargs) -> PaperContactGate:
        gate = PaperContactGate(enabled=True, layout=layout(), **kwargs)
        gate.model = model
        gate.attempts = 1
        gate.status = "已加载 假模型"
        return gate

    def _run(self, gate, image, *, width=WIDTH, height=HEIGHT, key_id=WHITE_KEY):
        return gate.should_veto(event(key_id), image=image, hand_frame=hand_frame(),
                                calibration=calibration(), width=width, height=height)

    def test_low_probability_vetoes(self) -> None:
        gate = self._gate(BrightnessModel())
        self.assertTrue(self._run(gate, paper(BRIGHT)))
        self.assertEqual((gate.checked, gate.ai_checks, gate.vetoed), (1, 1, 1))
        self.assertEqual(gate.last[0], WHITE_KEY)

    def test_high_probability_keeps_the_tap(self) -> None:
        gate = self._gate(BrightnessModel())
        self.assertFalse(self._run(gate, paper(DARK)))
        self.assertEqual((gate.checked, gate.ai_checks, gate.vetoed), (1, 1, 0))

    def test_narrow_frame_is_not_inferred(self) -> None:
        model = BrightnessModel()
        gate = self._gate(model)
        self.assertFalse(self._run(gate, paper(BRIGHT), width=MIN_FRAME_WIDTH - 1),
                         msg="太窄的帧裁出来的 40×40 不是训练尺度，一律放行")
        self.assertEqual((gate.low_res, gate.ai_checks), (1, 0))
        self.assertEqual(model.calls, [], msg="放行时连推理都不该跑")

    def test_missing_hand_or_calibration_is_counted_as_no_finger(self) -> None:
        gate = self._gate(BrightnessModel())
        self.assertFalse(gate.should_veto(event(), image=paper(), hand_frame=None,
                                          calibration=calibration(),
                                          width=WIDTH, height=HEIGHT))
        self.assertEqual((gate.checked, gate.no_finger, gate.vetoed), (1, 1, 0))

    def test_unavailable_model_is_silent_and_counts_nothing(self) -> None:
        gate = PaperContactGate(enabled=True, layout=layout())
        gate.model, gate.attempts = None, 1  # 已经试过一次且失败
        self.assertFalse(self._run(gate, paper(BRIGHT)))
        self.assertEqual((gate.checked, gate.vetoed), (0, 0))

    def test_disabled_gate_never_calls_the_model(self) -> None:
        gate = PaperContactGate(enabled=False, layout=layout())
        with mock.patch.object(contact_model, "contact_probs",
                               side_effect=AssertionError("关掉的闸不该推理")):
            self.assertFalse(self._run(gate, paper(BRIGHT)))
        self.assertEqual((gate.checked, gate.vetoed), (0, 0))

    def test_source_wording(self) -> None:
        self.assertEqual(PaperContactGate(enabled=False).source, SOURCE_RULE)
        ready = self._gate(BrightnessModel())
        self.assertEqual(ready.source, SOURCE_AI)
        broken = PaperContactGate(enabled=True, layout=layout())
        broken.attempts, broken.model = 1, None
        self.assertEqual(broken.source, SOURCE_AI_UNAVAILABLE)

    def test_reset_clears_every_counter(self) -> None:
        gate = self._gate(BrightnessModel())
        self._run(gate, paper(BRIGHT))
        gate.reset()
        self.assertEqual((gate.checked, gate.low_res, gate.no_finger, gate.no_reading,
                          gate.ai_checks, gate.vetoed, gate.last), (0, 0, 0, 0, 0, 0, None))


# ---------------------------------------------------------------------------
# ④ 接线：默认路径不变、启用只多一票、诊断页看得见
# ---------------------------------------------------------------------------

class WiringTest(unittest.TestCase):
    def _play(self, *, ai: bool = False, model=None, shadow: bool = False) -> CameraPlay:
        payload = config(paper_contact_ai=ai, shadow_veto=shadow)
        status = ("已加载 假模型" if model is not None
                  else "缺权重 models/touch_detection_model.h5（不入库，需队友单独提供 .h5）")
        with mock.patch.object(contact_model, "load_contact_model",
                               return_value=(model, status)):
            return CameraPlay(payload, ROOT / "models" / "hand_landmarker.task")

    def _run(self, play: CameraPlay, image, keys=(WHITE_KEY,), width=WIDTH):
        played: list = []
        sink = _NoteSink(_VisionClock(), on_note=lambda key, vel: played.append(key))
        session = _FakeSession(sink, keys)
        kept, vetoed = play._run_events(session, sink, frame=image, hand_frame=hand_frame(),
                                        calibration=calibration(), width=width, height=HEIGHT)
        return kept, vetoed, played, sink

    def test_switch_off_keeps_the_default_path(self) -> None:
        play = self._play(ai=False)
        self.assertEqual(play.contact.source, SOURCE_RULE)
        self.assertEqual(play.contact.attempts, 0)
        with mock.patch.object(contact_model, "contact_probs",
                               side_effect=AssertionError("开关关掉时不该推理")):
            kept, vetoed, played, _sink = self._run(play, paper(BRIGHT))
        self.assertEqual((vetoed, len(kept), played), (0, 1, [WHITE_KEY]))

    def test_switch_on_without_model_still_starts(self) -> None:
        """开关开、模型不可用：启动不失败，快照里的文案是「AI 不可用」。"""
        play = self._play(ai=True, model=None)
        self.assertEqual(play.contact.source, SOURCE_AI_UNAVAILABLE)
        self.assertIn("缺权重", play.contact.status)
        self.assertFalse(play.snapshot.failed)
        kept, vetoed, played, _sink = self._run(play, paper(BRIGHT))
        self.assertEqual((vetoed, len(kept), played), (0, 1, [WHITE_KEY]),
                         msg="模型不可用时这一层必须完全沉默")

    def test_switch_on_with_model_vetoes_and_silences_the_note(self) -> None:
        model = BrightnessModel()
        play = self._play(ai=True, model=model)
        self.assertEqual(play.contact.source, SOURCE_AI)
        kept, vetoed, played, sink = self._run(play, paper(BRIGHT))
        self.assertEqual(vetoed, 1)
        self.assertEqual(kept, [], msg="被 CNN 否决的事件不该交给界面（否则会亮键）")
        self.assertEqual(played, [], msg="被否决的敲击必须完全不发声")
        self.assertEqual(sink.sent, 0)
        self.assertEqual(play.contact.vetoed, 1)
        self.assertEqual(play.veto.vetoed, 0, msg="阴影层的账不该被 CNN 的否决污染")

    def test_switch_on_with_confident_contact_keeps_the_tap(self) -> None:
        play = self._play(ai=True, model=BrightnessModel())
        kept, vetoed, played, _sink = self._run(play, paper(DARK))
        self.assertEqual((vetoed, len(kept), played), (0, 1, [WHITE_KEY]),
                         msg="概率 ≥ 阈值时必须与改动前逐字节一致")

    def test_shadow_layer_gets_the_first_vote(self) -> None:
        """阴影层先否决：AI 层连 `checked` 都不该加（不花那份 CPU）。"""
        model = BrightnessModel()
        play = self._play(ai=True, model=model, shadow=True)
        kept, vetoed, played, _sink = self._run(play, shadowed_paper())
        self.assertEqual((vetoed, len(kept), played), (1, 0, []))
        self.assertEqual(play.veto.vetoed, 1)
        self.assertEqual(play.contact.checked, 0, msg="AI 层抢在阴影层前面了")
        self.assertEqual(model.calls, [])

    def test_snapshot_carries_the_strategy(self) -> None:
        play = self._play(ai=True, model=None)
        snapshot = CameraSnapshot("已标定", contact_source=play.contact.source,
                                  contact_note=play.contact.status)
        self.assertEqual(snapshot.contact_source, SOURCE_AI_UNAVAILABLE)
        self.assertTrue(snapshot.contact_note.strip(), msg="降级要给一句中文原因")
        self.assertEqual(CameraSnapshot("旧的调用点").contact_source, "",
                         msg="新字段必须有默认值，老的位置参数不受影响")


class DiagnosticsRowTest(unittest.TestCase):
    """诊断页那一行：文案进得去、像素不出界。"""

    def _view(self, *, snapshot=None, **overrides) -> GameView:
        payload = config(**overrides)
        panel = dp.DiagnosticsPage(
            ROOT, config=payload, collect=lambda root, **kw: [Check("Python 版本", True, "3.13")],
            environment=lambda: dp.Environment(
                version_line="纸上虚拟钢琴 1.1.0 (dev)", files=(),
                params=dp.read_params(payload)))
        view = GameView(PianoRenderer(payload), None, "home", config=payload, selfcheck=panel)
        view.camera = SimpleNamespace(snapshot=snapshot) if snapshot is not None else None
        view.enter("diagnostics")
        panel.wait(10)
        return view

    def test_row_shows_the_live_strategy(self) -> None:
        view = self._view(snapshot=CameraSnapshot(
            "已标定", contact_source=SOURCE_AI_UNAVAILABLE,
            contact_note="缺 TensorFlow（可选依赖）"))
        texts = [line.text for line in
                 view.selfcheck.layout(camera_text=view.camera_text(),
                                       width=STAGE_WIDTH, height=STAGE_HEIGHT,
                                       contact_text=view.contact_text())]
        joined = "\n".join(texts)
        self.assertIn("触键策略", joined)
        self.assertIn("AI 不可用", joined)
        self.assertIn("缺 TensorFlow", joined)
        self.assertIn("detector.paper_contact_ai", joined, msg="得写清开关在哪")

    def test_row_falls_back_to_config_without_a_camera(self) -> None:
        view = self._view(paper_contact_ai=False)
        self.assertIn("规则", view.contact_text())
        view.enter("home")
        enabled = self._view(paper_contact_ai=True)
        self.assertIn("AI", enabled.contact_text())
        self.assertIn("尚未加载", enabled.contact_text(),
                      msg="没开摄像头时只能说“还没试过”，不能冒充“不可用”")

    def test_row_is_inside_the_canvas(self) -> None:
        view = self._view(snapshot=CameraSnapshot(
            "已标定", contact_source=SOURCE_AI_UNAVAILABLE,
            contact_note="缺权重 models/touch_detection_model.h5（不入库，需队友单独提供 .h5）"))
        lines = view.selfcheck.layout(camera_text=view.camera_text(),
                                      width=STAGE_WIDTH, height=STAGE_HEIGHT,
                                      contact_text=view.contact_text())
        row = [line for line in lines if "触键策略" in line.text]
        self.assertEqual(len(row), 1)
        self.assertGreaterEqual(row[0].x, EDGE)
        values = [line for line in lines if line.baseline == row[0].baseline
                  and "触键策略" not in line.text]
        self.assertTrue(values, msg="触键策略只有标签没有值")
        self.assertLessEqual(values[0].right(), STAGE_WIDTH - EDGE,
                             msg=f"值越界：{values[0].text}")

        viewport = Viewport.fit(1440, 900)
        image, _native = render_page(view, viewport, now=1.0)
        diff = np.abs(image.astype(np.int16) - np.asarray(APP_BACKGROUND, np.int16))
        columns = np.nonzero((diff.max(axis=2) > 16).any(axis=0))[0]
        self.assertTrue(columns.size, msg="诊断页什么都没画")
        self.assertGreaterEqual(int(columns.min()), EDGE)
        self.assertLessEqual(int(columns.max()), viewport.width - EDGE)


class DefaultsTest(unittest.TestCase):
    def test_config_matches_the_code_defaults(self) -> None:
        detector = json.loads((ROOT / "config" / "dev.json").read_text(
            encoding="utf-8"))["detector"]
        self.assertEqual(detector["paper_contact_ai"], DEFAULT_ENABLED,
                         msg="默认值只许有一个来源：config/dev.json 才是线上生效的那份")
        self.assertEqual(detector["paper_contact_threshold"], DEFAULT_THRESHOLD)

    def test_threshold_defaults_to_the_conservative_side(self) -> None:
        self.assertLess(DEFAULT_THRESHOLD, 0.5,
                        msg="否决层的阈值必须偏保守（低于 0.5 才不会把“说不清”当没接触）")

    def test_bad_threshold_in_config_falls_back_instead_of_crashing(self) -> None:
        """dev.json 是手改的：阈值写成字符串/越界时退回默认值，别把启动带走。"""
        with mock.patch.object(contact_model, "load_contact_model",
                               return_value=(None, "桩")):
            for broken in ("abc", None, 0.0, 1.5, float("nan")):
                gate = PaperContactGate.from_config(
                    config(paper_contact_ai=True, paper_contact_threshold=broken))
                self.assertEqual(gate.threshold, DEFAULT_THRESHOLD,
                                 msg=f"阈值 {broken!r} 应该退回默认值")


if __name__ == "__main__":
    unittest.main()
