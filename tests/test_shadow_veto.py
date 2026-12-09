"""P2 阴影否决层：适配层、白键/坐标守卫、开关与接线。

为什么要有这组测试
------------------
`src/core/vision/fingertip_shadow.py` 是队友 B 的原样成果（逻辑未改），它给出的是一条
**单向证据**：看到"指尖前方有亮缝 + 紧接着一条独立暗带"就说明**手指悬空没接触**；
看不到则不说明任何事。本轮把它接成**否决层**（`shadow_veto.py`），因此下面五件事
必须各自被钉住，任何一件松动都会变成"真敲的音被吞掉"：

1. **证据本身**：合成图（白纸 + 指尖 + 亮缝 + 暗带）必须判"悬空"；纯白无阴影不能；
2. **只认白键**：黑键上判据不成立 → 永远不否决（哪怕阴影证据本身说 True）；
3. **宁放过不错杀**：标定 / 布局 / 图像 / 坐标任何一环不可用、或点越界 → 不否决；
4. **开关**：`detector.shadow_veto` 关掉时不否决、**且不调用**底层函数（拿 spy 钉住，
   否则"关掉"只是把结果改写成 False，CPU 照样在烧、异常照样能抛）；
5. **接线**：`camera_play` 里被否决的事件**不发声、不亮键**，计数进 `CameraSnapshot.vetoed`
   并由状态带显示。

坐标约定（看懂下面的数字先看这里）
----------------------------------
合成图统一 300×200 像素，标定是 `mm = 0.5 × px + (−4.5, 40)`：
- 像素 (100,100) → 桌面 (45.5, 90)mm → 白键 **0 号**（`keyboard_paper.white_key_ids` 首位）；
- 像素 (100,100) 换成 `mm = 0.5 × px + (7, 50)` → (57,100)mm → 黑键 **1 号**；
两把标定配同一张合成图，就能证明"否决与否"取决于键的黑白，而不是取决于有没有暗带。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app.camera_play import CameraPlay, CameraSnapshot, _NoteSink, _VisionClock  # noqa: E402
from src.app.game_window import STATUS_STRIP, STAGE_HEIGHT, STAGE_WIDTH, GameView  # noqa: E402
from src.app.keyboard import KeyboardLayout  # noqa: E402
from src.app.render import SURFACE, PianoRenderer  # noqa: E402
from src.core.types import TapEvent  # noqa: E402
from src.core.vision import shadow_veto  # noqa: E402
from src.core.vision.aruco import Calibration  # noqa: E402
from src.core.vision.schema import Hand, HandFrame  # noqa: E402
from src.core.vision.shadow_veto import (  # noqa: E402
    DEFAULT_ENABLED, DEFAULT_LIVE_ONLY, JOINTS, TIPS, ShadowVetoGate, is_white_key_id,
    key_ids_at, locate_finger, make_same_key_predicate, shadow_separates, should_veto,
)

WIDTH, HEIGHT = 300, 200
WHITE_KEY = 0   # 像素 (100,140) 在白键标定下命中的键号（见文件头）
BLACK_KEY = 1   # 同一张合成图，换成黑键标定后命中的键号
# 指尖在上、指节在下（手指朝 -y 方向）；指尖落在白键 0 的键床上
TIP_PX = (100.0, 130.0)
JOINT_PX = (100.0, 90.0)


def config() -> dict:
    payload = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    payload["debug_taps"] = False  # 逐事件日志会盖住断言失败时的输出
    return payload


def white_calibration() -> Calibration:
    """像素 → 桌面毫米：把 (100,130) 送进白键 0 的键床中间（见文件头）。"""
    matrix = np.array([[0.5, 0.0, -4.5], [0.0, 0.5, 25.0], [0.0, 0.0, 1.0]])
    return Calibration(homography=matrix, reproj_err_px=0.5, meta={"image_size": [WIDTH, HEIGHT]})


def black_calibration() -> Calibration:
    """同一张合成图、同一个像素 → 黑键 1 号的键床。"""
    matrix = np.array([[0.5, 0.0, 7.0], [0.0, 0.5, 25.0], [0.0, 0.0, 1.0]])
    return Calibration(homography=matrix, reproj_err_px=0.5, meta={"image_size": [WIDTH, HEIGHT]})


def layout() -> KeyboardLayout:
    return KeyboardLayout(config()["keyboard_paper"])


def blank_paper() -> np.ndarray:
    """纯白纸：没有任何阴影可看。"""
    return np.full((HEIGHT, WIDTH, 3), 235, dtype=np.uint8)


def shadowed_paper() -> np.ndarray:
    """白纸 + 指尖前方的亮缝 + 独立暗带：指尖在 y=130，暗带从 y=138 起（亮缝 8px）。"""
    image = blank_paper()
    image[138:146, 60:141] = 190
    return image


def event(key_id: int = WHITE_KEY, finger: int = 1) -> SimpleNamespace:
    """一条"会话产出的事件"：否决层只用到 `key_id` 与 `finger` 两个字段。"""
    return SimpleNamespace(key_id=key_id, finger=finger, ts=1.0, velocity=0.5, confidence=0.8)


def hand_frame(tip_px=TIP_PX, joint_px=JOINT_PX, mirror_width: int | None = None) -> HandFrame:
    """一只合成手：只有食指的指尖(8)/近端指节(6) 有意义，其余点放在画面中心。"""
    marks = np.tile(np.array([0.5, 0.5, 0.0], dtype=np.float32), (21, 1))
    marks[TIPS["index"], :2] = (np.asarray(tip_px, dtype=np.float32) /
                                np.array([mirror_width or WIDTH, HEIGHT], dtype=np.float32))
    marks[JOINTS["index"], :2] = (np.asarray(joint_px, dtype=np.float32) /
                                  np.array([mirror_width or WIDTH, HEIGHT], dtype=np.float32))
    return HandFrame(ts=1.0, hands=[Hand(marks, "Right", score=0.95, slot="h0")])


# ---------------------------------------------------------------------------
# ① 证据本身：亮缝 + 暗带 ⇒ 否决；纯白纸 ⇒ 不否决
# ---------------------------------------------------------------------------

class EvidenceTest(unittest.TestCase):
    def test_bright_gap_and_band_is_vetoed(self) -> None:
        veto = should_veto(event(), TIP_PX, JOINT_PX, image=shadowed_paper(),
                           layout=layout(), calibration=white_calibration())
        self.assertTrue(veto, msg="合成图上有亮缝+暗带，阴影证据应该否掉这次敲击")

    def test_plain_paper_is_not_vetoed(self) -> None:
        veto = should_veto(event(), TIP_PX, JOINT_PX, image=blank_paper(),
                           layout=layout(), calibration=white_calibration())
        self.assertFalse(veto, msg="纯白纸上没有暗带，不能凭空否决")

    def test_band_without_a_bright_gap_is_not_vetoed(self) -> None:
        """暗带直接压到指尖下方（没有亮缝）：这更像“真按住了”，不能否决。"""
        image = blank_paper()
        image[133:141, 60:141] = 120   # 比判据要求的亮缝（≥155）还暗，凑不出“纸”
        self.assertFalse(should_veto(event(), TIP_PX, JOINT_PX, image=image,
                                     layout=layout(), calibration=white_calibration()))

    def test_shadow_separates_is_the_only_thing_that_changes(self) -> None:
        """直接调适配层：同一个指尖，有没有暗带是唯一变量。"""
        args = (TIP_PX, JOINT_PX)
        self.assertTrue(shadow_separates(shadowed_paper(), *args, layout=layout(),
                                        calibration=white_calibration(), key_id=WHITE_KEY))
        self.assertFalse(shadow_separates(blank_paper(), *args, layout=layout(),
                                         calibration=white_calibration(), key_id=WHITE_KEY))


# ---------------------------------------------------------------------------
# ② 只认白键：黑键一律不否决
# ---------------------------------------------------------------------------

class WhiteKeyOnlyTest(unittest.TestCase):
    def test_black_key_is_released_even_with_evidence(self) -> None:
        """同一张合成图、同一个位置：阴影证据成立（True），但键是黑的 → 不否决。

        "证据成立"这里用一个宽谓词（不看键）来证明：花纹和几何都没问题，
        挡住这次否决的**只有**"黑键"这一条规则。
        """
        image = shadowed_paper()
        evidence = shadow_separates(image, TIP_PX, JOINT_PX, lambda _px: True,
                                    layout=layout(), calibration=black_calibration(),
                                    key_id=BLACK_KEY)
        self.assertTrue(evidence, msg="造的场景没让阴影证据成立，这条测试就没意义了")
        self.assertFalse(is_white_key_id(layout(), BLACK_KEY))
        self.assertFalse(should_veto(event(key_id=BLACK_KEY), TIP_PX, JOINT_PX, image=image,
                                     layout=layout(), calibration=black_calibration()))
        # 白键谓词本身也不接受黑键键号：所以哪怕绕开 should_veto 直接调适配层，
        # 走默认谓词的那条路同样不会给黑键开否决票。
        predicate = make_same_key_predicate(layout(), black_calibration(), BLACK_KEY)
        self.assertFalse(predicate(np.array([[100, 140], [100, 145]], dtype=int)))

    def test_black_key_short_circuits_before_the_shadow_call(self) -> None:
        """黑键不仅要返回 False，还要**不算**：否则每一下黑键都在白烧 CPU。"""
        with mock.patch.object(shadow_veto, "has_separated_shadow",
                               side_effect=AssertionError("黑键不该调用阴影函数")):
            self.assertFalse(should_veto(event(key_id=BLACK_KEY), TIP_PX, JOINT_PX,
                                         image=shadowed_paper(), layout=layout(),
                                         calibration=black_calibration()))


# ---------------------------------------------------------------------------
# ③ 宁放过不错杀：任何一环不可用都不否决
# ---------------------------------------------------------------------------

class FailOpenTest(unittest.TestCase):
    def test_no_calibration(self) -> None:
        self.assertFalse(should_veto(event(), TIP_PX, JOINT_PX, image=shadowed_paper(),
                                     layout=layout(), calibration=None))

    def test_no_layout(self) -> None:
        self.assertFalse(should_veto(event(), TIP_PX, JOINT_PX, image=shadowed_paper(),
                                     layout=None, calibration=white_calibration()))

    def test_no_image(self) -> None:
        self.assertFalse(should_veto(event(), TIP_PX, JOINT_PX, image=None,
                                     layout=layout(), calibration=white_calibration()))

    def test_empty_image(self) -> None:
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        self.assertFalse(should_veto(event(), TIP_PX, JOINT_PX, image=empty,
                                     layout=layout(), calibration=white_calibration()))

    def test_tip_out_of_bounds(self) -> None:
        for tip in ((-5.0, 130.0), (WIDTH + 1, 130.0), (100.0, HEIGHT + 0.5)):
            self.assertFalse(should_veto(event(), tip, JOINT_PX, image=shadowed_paper(),
                                         layout=layout(), calibration=white_calibration()),
                             msg=f"指尖在画面外（{tip}）还能否决，说明越界守卫没生效")

    def test_non_finite_tip(self) -> None:
        self.assertFalse(should_veto(event(), (float("nan"), 130.0), JOINT_PX,
                                     image=shadowed_paper(), layout=layout(),
                                     calibration=white_calibration()))

    def test_finger_too_short_for_a_direction(self) -> None:
        """指尖与指节只隔 3px：手指方向是噪声，不能拿它当"前方"。"""
        self.assertFalse(should_veto(event(), TIP_PX, (100.0, 127.0), image=shadowed_paper(),
                                     layout=layout(), calibration=white_calibration()))

    def test_predicate_requires_one_single_key(self) -> None:
        """采样点跨到邻键 ⇒ 证据不足放过（保守是这一层的设计取向）。"""
        predicate = make_same_key_predicate(layout(), white_calibration(), WHITE_KEY)
        one_key = np.array([[100, 140], [100, 145], [101, 150]], dtype=int)
        self.assertTrue(predicate(one_key))
        across = np.array([[100, 140], [100, 145], [190, 150]], dtype=int)  # 190px ≈ 6 号键
        self.assertFalse(predicate(across), msg="跨了两把键还说“同一把”，会误杀键缝上的敲击")
        self.assertFalse(predicate(np.array([[190, 150]], dtype=int)),
                         msg="键号对不上（另一个人按的键）也不能算证据")


# ---------------------------------------------------------------------------
# ④ 开关：关掉就不否决，而且不调用底层函数
# ---------------------------------------------------------------------------

class SwitchTest(unittest.TestCase):
    def test_disabled_never_vetoes_and_never_calls_the_evidence(self) -> None:
        with mock.patch.object(shadow_veto, "has_separated_shadow",
                               side_effect=AssertionError("开关关掉时不该调用阴影函数")):
            self.assertFalse(should_veto(event(), TIP_PX, JOINT_PX, image=shadowed_paper(),
                                         layout=layout(), calibration=white_calibration(),
                                         enabled=False))

    def test_live_only_blocks_replay(self) -> None:
        """`shadow_veto_live_only=true` 时，回放（live=False）这一侧完全不否决。"""
        args = dict(image=shadowed_paper(), layout=layout(),
                    calibration=white_calibration(), live_only=True)
        self.assertFalse(should_veto(event(), TIP_PX, JOINT_PX, live=False, **args))
        self.assertTrue(should_veto(event(), TIP_PX, JOINT_PX, live=True, **args))

    def test_config_keys_match_module_defaults(self) -> None:
        """`config/dev.json` 才是线上真正生效的那一份，默认值漂移了这里就红。"""
        detector = config()["detector"]
        self.assertEqual(detector["shadow_veto"], DEFAULT_ENABLED)
        self.assertEqual(detector["shadow_veto_live_only"], DEFAULT_LIVE_ONLY)
        gate = ShadowVetoGate.from_config({"detector": {"shadow_veto": False}})
        self.assertFalse(gate.enabled, msg="配置关掉开关时建出来的门还是开的")
        self.assertEqual(ShadowVetoGate.from_config({}).enabled, DEFAULT_ENABLED)


# ---------------------------------------------------------------------------
# ⑤ 镜像：同一组像素坐标，mirrored 开关必须给出不同的结论
# ---------------------------------------------------------------------------

class MirrorTest(unittest.TestCase):
    def test_mirrored_coordinates_are_folded_back_once(self) -> None:
        image = shadowed_paper()
        mirrored_tip = (WIDTH - TIP_PX[0], TIP_PX[1])
        mirrored_joint = (WIDTH - JOINT_PX[0], JOINT_PX[1])
        key_args = dict(layout=layout(), calibration=white_calibration(), key_id=WHITE_KEY)
        self.assertTrue(shadow_separates(image, mirrored_tip, mirrored_joint, mirrored=True,
                                        **key_args),
                        msg="镜像空间里的指尖折回真实坐标后，暗带就在它前方")
        self.assertFalse(shadow_separates(image, mirrored_tip, mirrored_joint, mirrored=False,
                                         **key_args),
                         msg="不折不镜像时，程序会去画面另一侧找阴影（那里是白纸）")

    def test_mirrored_event_is_vetoed_end_to_end(self) -> None:
        """同一个事件，`mirrored=True` 时有证据；`mirrored=False` 时找不到 → 放过。"""
        mirrored = hand_frame((WIDTH - TIP_PX[0], TIP_PX[1]),
                              (WIDTH - JOINT_PX[0], JOINT_PX[1]))
        gate = ShadowVetoGate(layout=layout())
        common = dict(image=shadowed_paper(), calibration=white_calibration(),
                      width=WIDTH, height=HEIGHT)
        self.assertTrue(gate.should_veto(event(), hand_frame=mirrored, mirrored=True, **common))
        self.assertFalse(gate.should_veto(event(), hand_frame=mirrored, mirrored=False, **common))


# ---------------------------------------------------------------------------
# ⑥ 门：计数分工与"哪只手的那根手指"
# ---------------------------------------------------------------------------

class GateTest(unittest.TestCase):
    def _gate(self) -> ShadowVetoGate:
        return ShadowVetoGate(layout=layout())

    def test_white_key_event_vetoed_and_counted(self) -> None:
        gate = self._gate()
        self.assertTrue(gate.should_veto(event(), image=shadowed_paper(), hand_frame=hand_frame(),
                                         calibration=white_calibration(),
                                         width=WIDTH, height=HEIGHT))
        self.assertEqual((gate.checked, gate.shadow_checks, gate.vetoed), (1, 1, 1))
        self.assertEqual(gate.last, (WHITE_KEY, "index"))

    def test_plain_paper_counts_a_check_but_no_veto(self) -> None:
        gate = self._gate()
        self.assertFalse(gate.should_veto(event(), image=blank_paper(), hand_frame=hand_frame(),
                                          calibration=white_calibration(),
                                          width=WIDTH, height=HEIGHT))
        self.assertEqual((gate.checked, gate.shadow_checks, gate.vetoed), (1, 1, 0))

    def test_black_key_is_counted_separately_and_not_checked(self) -> None:
        gate = self._gate()
        self.assertFalse(gate.should_veto(event(key_id=BLACK_KEY), image=shadowed_paper(),
                                          hand_frame=hand_frame(),
                                          calibration=black_calibration(),
                                          width=WIDTH, height=HEIGHT))
        self.assertEqual((gate.checked, gate.black_key, gate.shadow_checks, gate.vetoed),
                         (1, 1, 0, 0))

    def test_hand_not_matching_the_event_key_is_counted_as_no_finger(self) -> None:
        """合成手的指尖在白键 0 上，而事件说 12 号键：认不出"产生事件的那根手指" → 放过。"""
        gate = self._gate()
        self.assertFalse(gate.should_veto(event(key_id=12), image=shadowed_paper(),
                                          hand_frame=hand_frame(),
                                          calibration=white_calibration(),
                                          width=WIDTH, height=HEIGHT))
        self.assertEqual((gate.checked, gate.no_finger, gate.vetoed), (1, 1, 0))

    def test_missing_hand_frame_is_counted_as_no_finger(self) -> None:
        gate = self._gate()
        self.assertFalse(gate.should_veto(event(), image=shadowed_paper(), hand_frame=None,
                                          calibration=white_calibration(),
                                          width=WIDTH, height=HEIGHT))
        self.assertEqual((gate.checked, gate.no_finger), (1, 1))

    def test_disabled_gate_counts_nothing(self) -> None:
        gate = ShadowVetoGate(layout=layout(), enabled=False)
        with mock.patch.object(shadow_veto, "has_separated_shadow",
                               side_effect=AssertionError("关掉的闸不该算阴影")):
            self.assertFalse(gate.should_veto(event(), image=shadowed_paper(),
                                              hand_frame=hand_frame(),
                                              calibration=white_calibration(),
                                              width=WIDTH, height=HEIGHT))
        self.assertEqual((gate.checked, gate.vetoed), (0, 0), msg="关掉的闸连计数都不该动")

    def test_reset_clears_every_counter(self) -> None:
        gate = self._gate()
        gate.should_veto(event(), image=shadowed_paper(), hand_frame=hand_frame(),
                         calibration=white_calibration(), width=WIDTH, height=HEIGHT)
        gate.reset()
        self.assertEqual((gate.checked, gate.vetoed, gate.shadow_checks,
                          gate.no_finger, gate.black_key, gate.last), (0, 0, 0, 0, 0, None))

    def test_locate_finger_needs_the_tip_on_the_event_key(self) -> None:
        layout_obj = layout()
        self.assertIsNotNone(locate_finger(hand_frame(), event(), layout_obj,
                                           white_calibration(), WIDTH, HEIGHT))
        self.assertIsNone(locate_finger(hand_frame(), event(key_id=12), layout_obj,
                                       white_calibration(), WIDTH, HEIGHT))

    def test_key_ids_at_maps_pixels_through_the_calibration(self) -> None:
        self.assertEqual(key_ids_at([[100, 140]], layout(), white_calibration()), [WHITE_KEY])
        self.assertEqual(key_ids_at([[100, 140]], layout(), black_calibration()), [BLACK_KEY])
        self.assertEqual(key_ids_at([[5, 5]], layout(), white_calibration()), [None],
                         msg="键床外应该是 None，不能硬凑一个键号")


# ---------------------------------------------------------------------------
# ⑦ 接线：不发声、不亮键、计数进快照、状态带看得见
# ---------------------------------------------------------------------------

class _FakeSession:
    """只会产生既定事件序列的假会话：模拟 `PianoSession.process()` 的两件事——
    先 `synth.play()`（所以否决层必须在**放行之前**把声音截住），再返回事件列表。"""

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


class WiringTest(unittest.TestCase):
    def _play(self, *, shadow: bool = True) -> CameraPlay:
        payload = config()
        payload["detector"]["shadow_veto"] = shadow
        return CameraPlay(payload, ROOT / "models" / "hand_landmarker.task")

    def _run(self, play: CameraPlay, image, keys=(WHITE_KEY,)):
        played: list = []
        sink = _NoteSink(_VisionClock(), on_note=lambda key, vel: played.append(key))
        session = _FakeSession(sink, keys)
        kept, vetoed = play._run_events(session, sink, frame=image, hand_frame=hand_frame(),
                                        calibration=white_calibration(),
                                        width=WIDTH, height=HEIGHT)
        return kept, vetoed, played, sink

    def test_vetoed_event_makes_no_sound_and_is_not_forwarded(self) -> None:
        play = self._play()
        kept, vetoed, played, sink = self._run(play, shadowed_paper())
        self.assertEqual(vetoed, 1)
        self.assertEqual(kept, [], msg="被否决的事件不该交给界面（否则会亮键/进判定）")
        self.assertEqual(played, [], msg="被否决的事件必须完全不发声")
        self.assertEqual(sink.sent, 0, msg="sink 计到 1 说明声音已经出去了")
        self.assertEqual(play.veto.vetoed, 1, msg="CameraSnapshot.vetoed 的来源就是这个计数")

    def test_kept_event_still_sounds(self) -> None:
        play = self._play()
        kept, vetoed, played, sink = self._run(play, blank_paper())
        self.assertEqual((vetoed, len(kept), played, sink.sent), (0, 1, [WHITE_KEY], 1),
                         msg="没有证据时这条链路不能被改动")

    def test_switch_off_keeps_the_sound(self) -> None:
        play = self._play(shadow=False)
        kept, vetoed, played, sink = self._run(play, shadowed_paper())
        self.assertEqual((vetoed, len(kept), played), (0, 1, [WHITE_KEY]),
                         msg="detector.shadow_veto=false 时必须与改动前逐字节一致")

    def test_snapshot_counter_reaches_the_status_band(self) -> None:
        play = self._play()
        self._run(play, shadowed_paper())
        snapshot = CameraSnapshot("已标定", preview=np.zeros((16, 16, 3), dtype=np.uint8),
                                  calibrated=True, hover=WHITE_KEY, depth_mm=18.4,
                                  depth_channel="world", fps=29.7, world_use_rate=1.0,
                                  hand_age_s=0.2, vetoed=play.veto.vetoed)
        view = GameView(PianoRenderer(config()), None, "free")
        view.page = "free"
        view.camera = SimpleNamespace(snapshot=snapshot)
        detail = view.status_detail(snapshot)
        self.assertEqual(detail[-1][0], "否决 1", msg=f"否决计数没排在最后：{detail}")

        left, _top, right, bottom = view.keybed_rect()
        stage = np.zeros((STAGE_HEIGHT, STAGE_WIDTH, 3), dtype=np.uint8)
        view.draw_status_strip(stage)
        band = stage[bottom + 8 + 2:bottom + 8 + STATUS_STRIP - 8 - 1, left + 2:right - 2]
        diff = np.abs(band.astype(np.int16) - np.asarray(SURFACE, dtype=np.int16))
        columns = np.nonzero((diff.max(axis=2) > 16).any(axis=0))[0]
        self.assertTrue(columns.size, msg="状态带没画出内容")
        self.assertLess(int(columns.max()), right - left - 4,
                        msg=f"多出一条“否决 n”后状态带溢出了 684px 预算：{int(columns.max())}")

    def test_snapshot_default_keeps_every_old_caller_working(self) -> None:
        """`vetoed` 必须是带默认值的**新字段**：老的 `CameraSnapshot(...)` 位置参数不受影响。"""
        snapshot = CameraSnapshot("已标定")
        self.assertEqual(snapshot.vetoed, 0)
        view = GameView(PianoRenderer(config()), None, "free")
        view.page = "free"
        self.assertNotIn("否决", [text for text, _ in
                                  view.status_detail(CameraSnapshot(
                                      "已标定", preview=np.zeros((4, 4, 3), dtype=np.uint8),
                                      calibrated=True, vetoed=0))],
                         msg="没有否决时不该占位挤掉别的读数")


if __name__ == "__main__":
    unittest.main()
