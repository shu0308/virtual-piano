"""麦克风辅助敲击（第 30 轮）：判据、融合规则、自激闸、噪声停用、状态文案、开关零调用。

为什么值得单独钉：
    这一路是**唯一会在演奏时采集房间声音**的代码。它一旦判错，用户听到的不是“漏了一个音”，
    而是“没人碰纸它自己响/我弹一下响两下”。而它的判据又是从队友那套已经跑通的实现里搬来的，
    参数看起来很随意（14dB / -34dBFS / 90ms…），所以每一条都需要有据可查的断言。

四条断言边界：
    ① `OnsetAnalyzer`（纯 numpy）的判据：SNR + 攻击量 + 绝对下限 + 同键冷却 + 噪声停用/恢复；
    ② `MicAssist` 的融合规则：视觉没出事件、有可信指尖、不与视觉重复、不自激、一次只补一个；
    ③ 状态文案：关 / 开 / 噪声太大已停 / 无设备 / 权限失败 都能出现，且**分类不靠猜**；
    ④ **绝不碰声卡**：全文件不调用 `MicCapture.start()` 的真开麦分支——用 `VP_NO_MIC=1`
       与「假 capture」两种方式注入，并断言关闭时整条链路零调用。
"""

from __future__ import annotations

import builtins
import importlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # 让 python tests/test_mic_assist.py 不设 PYTHONPATH 也能跑
    sys.path.insert(0, str(ROOT))

from src.app import diagnostics_page as dp  # noqa: E402
from src.app.camera_play import CameraSnapshot, mic_pending  # noqa: E402
from src.app.game_window import STAGE_HEIGHT, STAGE_WIDTH, GameView, Viewport  # noqa: E402
from src.app.render import PianoRenderer  # noqa: E402
from src.core.audio import mic as mic_module  # noqa: E402
from src.core.audio.mic import (  # noqa: E402
    DEFAULTS, NO_MIC_ENV, MicAssist, MicCapture, OnsetAnalyzer, classify_open_error, from_config,
)

SR = 44100
BLOCK = 512


# ---------------------------------------------------------------------------
# 假对象：假 capture（记录每一次调用）/ 假声卡 / 假标定
# ---------------------------------------------------------------------------

class SpyCapture:
    """记录调用次数的假 capture：证明“关掉时一次都不碰”。"""

    def __init__(self, *, enabled: bool = True, status: str = "开") -> None:
        self.enabled = enabled
        self.status = status
        self.calls: list[str] = []
        self.pending: list[float] = []

    def start(self) -> bool:
        self.calls.append("start")
        return self.enabled

    def close(self) -> None:
        self.calls.append("close")

    def poll(self) -> list[float]:
        self.calls.append("poll")
        items = list(self.pending)
        self.pending.clear()
        return items


class Clock:
    """可手动拨的假时钟（单调、可控）。"""

    def __init__(self, t: float = 100.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t


class StubCalibration:
    """只有 `depth_scale_mm` 的假标定：`mic_pending` 只需要这一把尺子。"""

    def __init__(self, mm_per_unit: float = 400.0) -> None:
        self.mm_per_unit = float(mm_per_unit)
        self.calls = 0

    def depth_scale_mm(self, pt_px, image_height: int) -> float:
        self.calls += 1
        return self.mm_per_unit


class StubSound:
    error = False

    def play(self, *_args, **_kwargs) -> None:
        pass


def _config() -> dict:
    return json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))


def _assist(clock: Clock, capture: SpyCapture, **overrides) -> MicAssist:
    cfg = dict(DEFAULTS)
    cfg.update(overrides)
    cfg["enabled"] = True
    return MicAssist(cfg, now=clock, capture=capture)


def _quiet(n: int, floor_db: float = -70.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(n) * 10 ** (floor_db / 20)).astype(np.float32)


def _tap(n: int, tap_db: float = -30.0, floor_db: float = -70.0, seed: int = 2) -> np.ndarray:
    """一块“敲击”：底噪 + 4ms 指数包络的噪声瞬态，整块 RMS = ``tap_db``。

    默认取 -30dBFS（轻敲桌面的量级）——`min_peak_db` 是**绝对**门限（-34dBFS），
    电平压到它以下时无论 SNR 多高都不会触发，那是另一件事（见绝对值那条用例）。
    """
    rng = np.random.default_rng(seed)
    floor = rng.standard_normal(n) * 10 ** (floor_db / 20)
    env = np.exp(-np.arange(n) / (0.004 * SR))
    burst = rng.standard_normal(n) * env
    target = 10 ** (tap_db / 20)
    scale = float(np.sqrt(max(1e-12, target ** 2 - np.mean(floor ** 2))
                          / max(1e-12, np.mean(burst ** 2))))
    return (floor + scale * burst).astype(np.float32)


class AnalyzerTest(unittest.TestCase):
    """① 判据本身（纯 numpy，可喂合成块）。"""

    def _warm(self, an: OnsetAnalyzer, blocks: int = 25, floor_db: float = -70.0) -> None:
        for index in range(blocks):
            an.push(_quiet(BLOCK, floor_db, seed=index), index * 0.0116)

    def test_onset_needs_the_absolute_floor_not_only_snr(self) -> None:
        """SNR 再高，绝对电平低于 `min_peak_db` 也不算敲击（手机远场的底噪就在这一档）。"""
        an = OnsetAnalyzer(SR, min_peak_db=-34.0, min_snr_db=14.0)
        self._warm(an)
        quiet_tap = _tap(BLOCK, tap_db=-40.0, floor_db=-70.0, seed=3)  # 整块 -40dBFS
        self.assertLess(20 * np.log10(np.sqrt(np.mean(quiet_tap ** 2))), -34.0)
        self.assertIsNone(an.push(quiet_tap, 25 * 0.0116))
        loud = an.push(_tap(BLOCK, tap_db=-30.0, seed=2), 26 * 0.0116)
        self.assertIsNotNone(loud, msg="同样的波形抬到 -30dBFS 之后应当被检出")

    def test_clean_environment_detects_and_reports_the_time(self) -> None:
        an = OnsetAnalyzer(SR)
        self._warm(an)
        onset = an.push(_tap(BLOCK), 25 * 0.0116)
        self.assertAlmostEqual(onset, 25 * 0.0116, places=6)
        self.assertEqual(an.onsets, 1)
        self.assertFalse(an.noisy)

    def test_refractory_swallows_the_second_click_inside_90ms(self) -> None:
        an = OnsetAnalyzer(SR, refractory_s=0.090)
        self._warm(an)
        self.assertIsNotNone(an.push(_tap(BLOCK, seed=4), 25 * 0.0116))
        an.push(_quiet(BLOCK, seed=5), 26 * 0.0116)
        self.assertIsNone(an.push(_tap(BLOCK, seed=6), 27 * 0.0116),
                          msg="距上一次起音只有 23ms，冷却期内不该再报一个")
        an.push(_quiet(BLOCK, seed=7), 28 * 0.0116)
        far = 25 * 0.0116 + 0.100
        self.assertIsNotNone(an.push(_tap(BLOCK, seed=8), far),
                             msg="过了 refractory 之后必须恢复灵敏")

    def test_slow_swell_is_not_a_knock(self) -> None:
        """人声/环境声是缓慢抬起来的：没有 attack 突增就不算敲击。"""
        an = OnsetAnalyzer(SR)
        self._warm(an)
        level = -70.0
        onset = None
        for step in range(30):
            level += 3.0  # 每 11.6ms 只涨 3dB，低于 attack_db=6
            onset = an.push(_quiet(BLOCK, level, seed=100 + step), (25 + step) * 0.0116)
        self.assertIsNone(onset)
        self.assertEqual(an.onsets, 0)

    def test_noise_hold_then_auto_release(self) -> None:
        # 底噪估计是“最近 96 块（≈1.1s）的 20% 分位”：要让底噪真的抬起来，
        # 嘈杂块必须占满窗口的 >80%，所以这里直接喂够一个窗口以上。
        an = OnsetAnalyzer(SR, max_floor_db=-38.0, noise_hold_s=0.1, release_hold_s=0.05)
        self._warm(an, blocks=30)
        now = 30 * 0.0116
        for _ in range(140):
            an.push(_quiet(BLOCK, -25.0, seed=11), now)
            now += 0.0116
        self.assertTrue(an.noisy, msg="底噪高于 max_floor_db 且持续够久时应自动停用")
        self.assertIn("噪声太大已停", an.status)
        self.assertIsNone(an.push(_tap(BLOCK, floor_db=-25.0, seed=12), now),
                          msg="停用期间一律不报起音")
        # 降回安静 → 恢复（同样要等窗口换过一轮 + release_hold）
        for _ in range(140):
            an.push(_quiet(BLOCK, -70.0, seed=13), now)
            now += 0.0116
            if not an.noisy:
                break
        self.assertFalse(an.noisy, msg="环境重新变安静后应自动恢复")
        self.assertTrue(an.status.startswith("开"), msg=f"恢复后状态应回到开：{an.status}")

    def test_hysteresis_keeps_it_off_just_below_the_threshold(self) -> None:
        """恢复要求底噪回落到 `max_floor_db - 6dB` 以下（滞回），不是刚过线就来回跳。"""
        an = OnsetAnalyzer(SR, max_floor_db=-38.0, noise_hold_s=0.05, release_hold_s=0.02)
        self._warm(an, blocks=30)
        now = 30 * 0.0116
        for _ in range(120):
            an.push(_quiet(BLOCK, -25.0, seed=21), now)
            now += 0.0116
        self.assertTrue(an.noisy)
        for _ in range(140):  # -40dB：高于 release 线（-44）但低于 max_floor（-38）
            an.push(_quiet(BLOCK, -40.0, seed=22), now)
            now += 0.0116
        self.assertTrue(an.noisy, msg="只降回 -40dB 属于滞回带内，不应该恢复")


class FusionTest(unittest.TestCase):
    """② 融合规则：什么时候允许麦克风补一个音。"""

    def setUp(self) -> None:
        self.clock = Clock()
        self.capture = SpyCapture()
        self.assist = _assist(self.clock, self.capture)

    def _onset(self, age: float = 0.02) -> float:
        at = self.clock.t - age
        self.capture.pending.append(at)
        return at

    def test_supplement_needs_a_fingertip_on_a_key(self) -> None:
        self._onset()
        self.assertEqual(self.assist.poll(None), [], msg="没有可信指尖时宁可漏，不乱响")
        self.assertEqual(self.assist.rejected, 1)

    def test_shallow_fingertip_is_not_enough(self) -> None:
        self._onset()
        self.assertEqual(self.assist.poll((7, 0.4)), [], msg="下压 0.4mm 只是悬停")
        self._onset()
        accepted = self.assist.poll((7, 1.5))
        self.assertEqual([key for key, _at in accepted], [7],
                         msg="达到 min_depth_mm 才允许补音")

    def test_a_real_supplement_returns_the_visual_key(self) -> None:
        at = self._onset()
        accepted = self.assist.poll((7, 6.0))
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0][0], 7, msg="补的必须是视觉选中的那个键")
        self.assertAlmostEqual(accepted[0][1], at, places=6)
        self.assertEqual(self.assist.accepted, 1)

    def test_vision_tap_suppresses_the_same_physical_tap(self) -> None:
        self.assist.vision_tap(self.clock.t)
        self._onset()
        self.assertEqual(self.assist.poll((7, 6.0)), [],
                         msg="视觉刚判过这一击，麦克风不许再补第二声")
        self.clock.t += 0.25  # 过了 vision_gap（110ms）与自激窗口（220ms）
        self._onset()
        self.assertEqual(len(self.assist.poll((7, 6.0))), 1)

    def test_own_note_gate_blocks_self_excitation(self) -> None:
        self.assist.note_played(self.clock.t)
        self._onset()
        self.assertEqual(self.assist.poll((7, 6.0)), [],
                         msg="自己刚发过声（gate_ms 窗口内）不能把琴声当敲击")
        self.clock.t += 0.25  # 过了 gate_ms（220ms）
        self._onset()
        self.assertEqual(len(self.assist.poll((7, 6.0))), 1)

    def test_first_supplement_enters_the_gate_immediately(self) -> None:
        self._onset()
        self.assertEqual(len(self.assist.poll((7, 6.0))), 1)
        self._onset()  # 同一帧又来了一个起音
        self.assertEqual(self.assist.poll((7, 6.0)), [],
                         msg="补完一个立刻进自激窗口，同一次敲击不会连响两下")

    def test_one_supplement_per_poll(self) -> None:
        self._onset()
        self._onset()
        self.assertEqual(len(self.assist.poll((7, 6.0))), 1)
        self.assertEqual(self.capture.pending, [], msg="队列里的起音应当已被取走")

    def test_stale_and_future_onsets_are_dropped(self) -> None:
        self.capture.pending.append(self.clock.t - 0.5)  # 太旧（音频线程停过）
        self.assertEqual(self.assist.poll((7, 6.0)), [])
        self.capture.pending.append(self.clock.t + 0.3)  # 时钟异常（未来）
        self.assertEqual(self.assist.poll((7, 6.0)), [])
        self.assertEqual(self.assist.rejected, 2)

    def test_disabled_capture_never_even_polls(self) -> None:
        capture = SpyCapture(enabled=False)
        assist = _assist(self.clock, capture)
        capture.pending.append(self.clock.t)
        self.assertEqual(assist.poll((7, 6.0)), [])
        self.assertEqual(capture.calls, [], msg="capture 没开时一次都不该被调用")
        self.assertFalse(assist.active)

    def test_status_is_the_capture_status(self) -> None:
        self.assertEqual(self.assist.status, "开")
        self.assist.capture.status = "噪声太大已停 · 底噪 -22dB"
        self.assertEqual(self.assist.status, "噪声太大已停 · 底噪 -22dB")


class SwitchOffTest(unittest.TestCase):
    """关闭时的行为：与接线前**逐位相同**（零调用 + 状态空串）。"""

    def test_from_config_returns_none_when_disabled(self) -> None:
        self.assertIsNone(from_config({}))
        self.assertIsNone(from_config({"mic": None}))
        self.assertIsNone(from_config({"mic": {}}))
        self.assertIsNone(from_config({"mic": {"enabled": False, "gate_ms": 999}}))

    def test_from_config_builds_and_does_not_touch_the_device(self) -> None:
        assist = from_config(_config())
        self.assertIsNotNone(assist)
        self.assertFalse(assist.active, msg="构造不得打开输入流（只有 start() 才会）")
        self.assertEqual(assist.capture.analyzer, None)
        self.assertEqual(assist.capture.stream, None)

    def test_disabled_config_never_starts_capture(self) -> None:
        capture = SpyCapture()
        assist = MicAssist({"enabled": False}, now=Clock(), capture=capture)
        self.assertFalse(assist.start())
        self.assertEqual(capture.calls, [], msg="开关关闭时连 start() 都不许调")
        self.assertEqual(assist.poll((7, 6.0)), [])

    def test_snapshot_field_defaults_to_empty(self) -> None:
        self.assertEqual(CameraSnapshot("旧的调用点").mic_status, "",
                         msg="mic_status 必须是带默认值的新字段，老的位置参数不受影响")
        self.assertEqual(CameraSnapshot("x").contact_note, "")

    def test_default_config_in_the_repo_is_enabled(self) -> None:
        self.assertTrue(_config()["mic"]["enabled"], msg="出厂配置默认打开这一路辅助")
        self.assertEqual(set(_config()["mic"]), {
            "enabled", "device", "samplerate", "block", "min_snr_db", "min_peak_db",
            "max_floor_db", "attack_db", "refractory_ms", "noise_hold_s", "release_hold_s",
            "gate_ms", "vision_gap_ms", "min_depth_mm",
        })


class NoDeviceTest(unittest.TestCase):
    """模拟“这台机器没有麦克风”：导入不报错、打开只降级、原因分类不靠猜。"""

    def test_module_imports_without_sounddevice(self) -> None:
        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "sounddevice":
                raise ImportError("no sounddevice in this environment")
            return real_import(name, *args, **kwargs)

        with mock.patch.object(builtins, "__import__", blocked):
            module = importlib.reload(mic_module)
            self.assertTrue(hasattr(module, "OnsetAnalyzer"))
            assist = module.from_config(_config())
            self.assertIsNotNone(assist)
            self.assertEqual(assist.poll(None), [])
        importlib.reload(mic_module)  # 还原成正常模块，后面的用例继续用

    def test_vp_no_mic_env_degrades_before_opening_anything(self) -> None:
        with mock.patch.dict(os.environ, {NO_MIC_ENV: "1"}):
            capture = MicCapture({"enabled": True})
            self.assertFalse(capture.start())
            self.assertFalse(capture.enabled)
            self.assertIsNone(capture.stream, msg="不许真的开麦")
            self.assertIn("VP_NO_MIC", capture.status)

    def test_open_failure_is_classified_not_guessed(self) -> None:
        cases = {
            "Error querying device -1: No Default Input Device": "无设备",
            "Error opening InputStream: Unanticipated host error [PaErrorCode -9999]": "权限失败",
            "something nobody has seen before": "打不开",
        }
        for text, expected in cases.items():
            status = classify_open_error(RuntimeError(text))
            self.assertTrue(status.startswith(expected), msg=f"{text!r} → {status}")

    def test_failed_capture_reports_and_stays_silent(self) -> None:
        capture = MicCapture({"enabled": True})
        capture.message = "无设备（No Default Input Device）"
        capture.enabled = False
        self.assertEqual(capture.status, "无设备（No Default Input Device）")
        self.assertEqual(capture.poll(), [])
        capture.close()  # 没开过也要能安全关闭

    def test_not_started_status_is_chinese(self) -> None:
        self.assertEqual(MicCapture({}).status, "关（未启动）")


class PendingTest(unittest.TestCase):
    """`mic_pending`：把“最像在敲的指尖”换成 (键, 毫米下压)。"""

    def test_none_picked_means_no_candidate(self) -> None:
        self.assertIsNone(mic_pending(None, StubCalibration(), 720))

    def test_key_none_means_no_candidate(self) -> None:
        picked = (0, "index", None, (100, 200), 8.0)
        self.assertIsNone(mic_pending(picked, StubCalibration(), 720))

    def test_pixels_are_converted_with_the_detector_ruler(self) -> None:
        calibration = StubCalibration(mm_per_unit=400.0)
        picked = (0, "index", 5, (100, 200), 9.0)
        key, depth_mm = mic_pending(picked, calibration, 720)
        self.assertEqual(key, 5)
        self.assertAlmostEqual(depth_mm, 9.0 / 720 * 400.0, places=9)
        self.assertEqual(calibration.calls, 1, msg="换算必须问标定，不许写死经验值")

    def test_zero_depth_is_a_hovering_finger(self) -> None:
        picked = (0, "index", 5, (100, 200), 0.0)
        self.assertEqual(mic_pending(picked, StubCalibration(), 720), (5, 0.0))


class DiagnosticsLineTest(unittest.TestCase):
    """诊断页那一行：只占摄像头那一行的右面，不新增纵向空间。"""

    def setUp(self) -> None:
        self.config = _config()
        self.environment = dp.Environment(
            version_line="v", files=(("仓库根", "x"),), params=dp.read_params(self.config))

    def _layout(self, **kwargs):
        return dp.build_layout(
            self.environment, (), running=False, camera_text="640×480（实时画面）",
            width=STAGE_WIDTH, height=STAGE_HEIGHT, elapsed_s=1.0,
            settings=("config/user.json", "与出厂值差 0 项"),
            contact_text="规则 · 已启用", **kwargs)

    def test_mic_line_shares_the_camera_baseline(self) -> None:
        base = self._layout()
        with_mic = self._layout(mic_text="麦克风辅助 开 · 电平 -41/底噪 -58dB")
        self.assertEqual(len(with_mic), len(base) + 1, msg="只多一条线")
        camera = [line for line in base if line.text == "640×480（实时画面）"][0]
        mic_line = [line for line in with_mic if line.text.startswith("麦克风辅助")][0]
        self.assertEqual(mic_line.baseline, camera.baseline, msg="同一基线")
        self.assertGreater(mic_line.x, camera.right(), msg="必须排在摄像头读数右面")

    def test_mic_line_stays_inside_the_stage(self) -> None:
        for text in ("麦克风辅助 开 · 电平 -41/底噪 -58dB",
                     "麦克风辅助 噪声太大已停 · 底噪 -22dB",
                     "麦克风辅助 无设备（No Default Input Device）"):
            for line in self._layout(mic_text=text):
                self.assertLessEqual(line.right(), STAGE_WIDTH - 8, msg=f"越界：{line.text}")
                self.assertLessEqual(line.baseline, STAGE_HEIGHT - 8, msg=f"越界：{line.text}")

    def test_empty_mic_text_keeps_the_page_byte_identical(self) -> None:
        base = self._layout()
        same = self._layout(mic_text="")
        self.assertEqual([(l.text, l.x, l.baseline, l.color) for l in base],
                         [(l.text, l.x, l.baseline, l.color) for l in same])

    def test_colors_follow_the_state(self) -> None:
        def color(text):
            return [line for line in self._layout(mic_text=text)
                    if line.text.startswith("麦克风辅助")][0].color

        self.assertEqual(color("麦克风辅助 开 · 电平 -41/底噪 -58dB"), dp.WHITE)
        self.assertEqual(color("麦克风辅助 噪声太大已停 · 底噪 -22dB"), dp.MUTED)
        self.assertEqual(color("麦克风辅助 关（配置已关闭）"), dp.MUTED)
        self.assertEqual(color("麦克风辅助 无设备（No Default Input Device）"), dp.RED)
        self.assertEqual(color("麦克风辅助 权限失败（access denied）"), dp.RED)

    def test_page_still_renders_with_the_mic_line(self) -> None:
        """加了这一行之后整页仍能渲染，而且那一行**真的画到了像素上**（不多占纵向空间）。"""
        from tools.night.render_pages import render_page

        def render(config):
            view = GameView(PianoRenderer(config), StubSound(), "diagnostics", config=config)
            return render_page(view, Viewport.fit(1440, 900), now=1.0)[0]

        view_with = GameView(PianoRenderer(self.config), StubSound(), "diagnostics",
                             config=self.config)
        self.assertTrue(view_with.mic_text().startswith("麦克风辅助"))
        with_mic = render(self.config)
        off = _config()
        off["mic"]["enabled"] = False
        without = render(off)
        self.assertEqual(with_mic.shape, without.shape)
        diff = np.abs(with_mic.astype(int) - without.astype(int)).max(axis=2)
        rows = np.nonzero(diff > 8)[0]
        self.assertGreater(rows.size, 0, msg="麦克风那一行没有画到像素上（只改了排版数据）")
        self.assertLess(int(rows.max()) - int(rows.min()), 40,
                        msg="差异必须集中在一条文字带里：说明是同一行，没有把整页往下推")


class GameViewMicTextTest(unittest.TestCase):
    """`GameView.mic_text()`：关掉时整段不画；开着时读快照、没开相机就说未启动。"""

    def _view(self, config, camera=None) -> GameView:
        view = GameView(PianoRenderer(config), StubSound(), "home", config=config)
        view.camera = camera
        return view

    def test_disabled_config_draws_nothing(self) -> None:
        config = _config()
        config["mic"]["enabled"] = False
        self.assertEqual(self._view(config).mic_text(), "")

    def test_missing_section_draws_nothing(self) -> None:
        config = _config()
        config.pop("mic")
        self.assertEqual(self._view(config).mic_text(), "")

    def test_enabled_but_camera_closed_says_not_started(self) -> None:
        text = self._view(_config()).mic_text()
        self.assertTrue(text.startswith("麦克风辅助 未启动"), msg=text)

    def test_snapshot_status_wins(self) -> None:
        camera = mock.Mock()
        camera.snapshot = CameraSnapshot("已标定", mic_status="噪声太大已停 · 底噪 -22dB")
        self.assertEqual(self._view(_config(), camera).mic_text(),
                         "麦克风辅助 噪声太大已停 · 底噪 -22dB")


class WiringTest(unittest.TestCase):
    """③ 接线层：`CameraPlay._mic_supplements` 的三条守卫（关闭时零调用）。"""

    def setUp(self) -> None:
        from src.app.camera_play import CameraPlay

        config = _config()
        config["debug_taps"] = False  # 别让逐帧日志污染测试输出
        self.play = CameraPlay(config, Path("models/hand_landmarker.task"))
        self.clock = Clock()
        self.capture = SpyCapture()
        self.session = mock.Mock()
        self.session.inject_tap.return_value = (
            mock.Mock(key_id=7, finger=1, velocity=0.85, confidence=0.9, ts=0.0), None)
        self.published: list[object] = []
        self.picked = (0, "index", 7, (100, 200), 9.0)

    def _run(self, mic, *, vision_fired: bool = False, picked="default") -> None:
        self.play._mic_supplements(
            mic, self.session,
            picked=self.picked if picked == "default" else picked,
            calibration=StubCalibration(), height=720,
            vision_fired=vision_fired,
            publish=lambda *outcome: self.published.append(outcome))

    def test_closed_switch_touches_nothing(self) -> None:
        self._run(None)
        self.assertEqual(self.session.inject_tap.call_args_list, [])
        self.assertEqual(self.published, [])

    def test_not_opened_assist_never_polls(self) -> None:
        assist = _assist(self.clock, self.capture, enabled=False)
        self.capture.enabled = False
        self.capture.pending.append(self.clock.t)
        self._run(assist)
        self.assertEqual(self.capture.calls, [], msg="没打开时 capture 一次都不该被调用")
        self.assertEqual(self.session.inject_tap.call_args_list, [])

    def test_no_fingertip_never_polls(self) -> None:
        assist = _assist(self.clock, self.capture)
        self.capture.pending.append(self.clock.t)
        self._run(assist, picked=None)
        self.assertEqual(self.capture.calls, [], msg="没有可信指尖时连 poll 都不做")
        self.assertEqual(self.session.inject_tap.call_args_list, [])

    def test_supplement_goes_through_the_same_downstream(self) -> None:
        assist = _assist(self.clock, self.capture)
        self.capture.pending.append(self.clock.t - 0.02)
        self._run(assist)
        self.assertEqual(self.session.inject_tap.call_count, 1)
        args, kwargs = self.session.inject_tap.call_args
        self.assertEqual(args[0], 7, msg="补的必须是视觉选中的键")
        self.assertEqual(args[2], 1, msg="手指下标按检出的指尖给（index=1）")
        self.assertIn("at", kwargs)
        self.assertEqual(len(self.published), 1, msg="补出来的音必须走同一条发布路径")

    def test_vision_event_first_blocks_the_supplement(self) -> None:
        assist = _assist(self.clock, self.capture)
        self.capture.pending.append(self.clock.t - 0.02)
        self._run(assist, vision_fired=True)
        self.assertEqual(self.session.inject_tap.call_args_list, [],
                         msg="视觉已经为这一击发声，麦克风不许再来一次")
        self.assertEqual(self.published, [])


if __name__ == "__main__":
    unittest.main()
