"""麦克风辅助敲击的离线测试：只用合成音频块，不需要真实声卡。

覆盖：
- 安静环境里一次“咔哒”脉冲能被识别为敲击；
- 同一击不会在冷却窗口内重复触发；
- 环境底噪过高时自动关闭（不乱响），重新安静后自动恢复；
- 与视觉候选融合：必须有“手指正压向某个键”才补音；视觉刚发过声 /
  自己琴声回放窗口内都不补。
"""

from __future__ import annotations

import unittest

import numpy as np

from src.core.audio.mic import MicAssist, OnsetAnalyzer

RATE = 44100
BLOCK = 512
DT = BLOCK / RATE  # ≈11.6ms


def _quiet(rng, amplitude: float = 3e-4):
    """约 -70dBFS 的安静底噪。"""
    return (rng.standard_normal(BLOCK) * amplitude).astype(np.float32)


def _tap(rng, amplitude: float = 0.35):
    """在安静底噪上叠加 12 个采样点的脉冲，模拟指尖敲纸的“咔哒”。"""
    block = _quiet(rng)
    block[100:112] += amplitude
    return block


class _FakeCapture:
    """替身：不打开声卡，只按脚本吐出 onset 时刻。"""

    def __init__(self, onsets=()):
        self.onsets = list(onsets)
        self.enabled = True
        self.status = "mic on"
        self.message = "mic on"
        self.closed = False

    def start(self):
        return True

    def poll(self):
        # 不消费：让一个用例里可以反复验证“拒绝路径”，接受路径由 note_played 闸门挡住
        return list(self.onsets)

    def close(self):
        self.closed = True


class OnsetAnalyzerTest(unittest.TestCase):
    def test_tap_detected_in_quiet_room(self) -> None:
        rng = np.random.default_rng(1)
        analyzer = OnsetAnalyzer(RATE)
        t = 0.0
        for _ in range(30):  # 先跑约 0.35s 建立底噪
            self.assertIsNone(analyzer.push(_quiet(rng), t))
            t += DT
        self.assertFalse(analyzer.noisy)
        onset = None
        for _ in range(2):
            onset = analyzer.push(_tap(rng), t) or onset
            t += DT
        self.assertIsNotNone(onset, "安静环境下的一次敲击应被检出")
        self.assertEqual(analyzer.onsets, 1)

    def test_refractory_blocks_double_trigger(self) -> None:
        rng = np.random.default_rng(2)
        analyzer = OnsetAnalyzer(RATE)
        t = 0.0
        for _ in range(30):
            analyzer.push(_quiet(rng), t)
            t += DT
        self.assertIsNotNone(analyzer.push(_tap(rng), t))
        t += DT
        # 冷却窗口内再来一声（模拟同一次敲击的余响）不应重复触发
        self.assertIsNone(analyzer.push(_tap(rng), t))
        self.assertEqual(analyzer.onsets, 1)

    def test_loud_environment_disables_assist(self) -> None:
        rng = np.random.default_rng(3)
        analyzer = OnsetAnalyzer(RATE, max_floor_db=-38.0, noise_hold_s=0.5)
        t = 0.0
        loud = (rng.standard_normal(BLOCK) * 0.03).astype(np.float32)  # ≈ -30dBFS
        for _ in range(120):  # ≈1.4s 嘈杂环境
            analyzer.push(loud, t)
            t += DT
        self.assertTrue(analyzer.noisy, "底噪高于阈值应自动关闭辅助通道")
        # 噪声里出现更大的瞬态也不应被当成敲击（避免乱响）
        spike = loud.copy()
        spike[100:140] += 0.5
        for _ in range(3):
            self.assertIsNone(analyzer.push(spike, t))
            t += DT
        self.assertEqual(analyzer.onsets, 0)

    def test_noise_state_recovers_when_quiet_again(self) -> None:
        rng = np.random.default_rng(4)
        analyzer = OnsetAnalyzer(RATE, max_floor_db=-38.0, noise_hold_s=0.4,
                                 release_hold_s=0.4)
        t = 0.0
        loud = (rng.standard_normal(BLOCK) * 0.03).astype(np.float32)
        for _ in range(100):
            analyzer.push(loud, t)
            t += DT
        self.assertTrue(analyzer.noisy)
        for _ in range(140):  # 环境重新安静（约 1.6s）
            analyzer.push(_quiet(rng), t)
            t += DT
        self.assertFalse(analyzer.noisy, "重新安静后辅助通道应自动恢复")


class MicAssistFusionTest(unittest.TestCase):
    def _assist(self, onsets, now, **cfg):
        base = {"enabled": True, "gate_ms": 220, "vision_gap_ms": 110,
                "min_depth_mm": 1.5}
        base.update(cfg)
        capture = _FakeCapture(onsets)
        return MicAssist(base, now=lambda: now[0], capture=capture), capture

    def test_needs_visual_pending_key(self) -> None:
        now = [10.0]
        assist, _capture = self._assist([9.99], now)
        # 没有视觉候选（没有手指压在键上）：不补音，避免环境噪声乱响
        self.assertEqual(assist.poll(None), [])
        # 候选下压量不足（仅悬停）：同样不补
        self.assertEqual(assist.poll((5, 0.4)), [])
        # 候选够深：补一声
        self.assertEqual(assist.poll((5, 2.5)), [(5, 9.99)])

    def test_gate_after_own_note(self) -> None:
        now = [20.0]
        assist, _capture = self._assist([19.98], now)
        assist.note_played(20.0)  # 刚弹过一声，麦克风听到的是自己的琴声
        self.assertEqual(assist.poll((7, 3.0)), [])

    def test_vision_already_sounded(self) -> None:
        now = [30.0]
        assist, _capture = self._assist([29.97], now)
        assist.vision_tap(30.0)  # 视觉刚为这一击发声
        self.assertEqual(assist.poll((7, 3.0)), [])

    def test_stale_onset_ignored(self) -> None:
        now = [40.0]
        assist, _capture = self._assist([39.0], now)  # 1s 前的旧事件
        self.assertEqual(assist.poll((7, 3.0)), [])

    def test_close_releases_capture(self) -> None:
        now = [50.0]
        assist, capture = self._assist([], now)
        assist.close()
        self.assertTrue(capture.closed)


class MicDeviceSwitchTest(unittest.TestCase):
    """开麦后如果系统把默认输出设备切走，必须立刻关麦保住播放。"""

    class _FakeInputStream:
        def __init__(self, callback):
            self.callback = callback
            self.active = False
            self.closed = False

        def start(self):
            self.active = True

        def stop(self):
            self.active = False

        def close(self):
            self.closed = True

    class _FakeSD:
        def __init__(self, switch: bool):
            self.out_name = "speaker"
            self.switch = switch
            self.streams = []

        def query_devices(self, device=None, kind=None):
            if kind == "output":
                return {"name": self.out_name}
            return {"name": "mic", "default_samplerate": 44100.0}

        def InputStream(self, **kwargs):  # noqa: N802
            if self.switch:
                self.out_name = "tws headset"
            stream = MicDeviceSwitchTest._FakeInputStream(kwargs["callback"])
            self.streams.append(stream)
            return stream

    def _start(self, switch: bool):
        import sys
        from unittest.mock import patch

        from src.core.audio.mic import MicCapture

        fake = self._FakeSD(switch)
        with patch.dict(sys.modules, {"sounddevice": fake}):
            capture = MicCapture({"block": 512, "min_snr_db": 14.0})
            ok = capture.start()
        return ok, capture, fake

    def test_output_switch_disables_mic(self) -> None:
        ok, capture, fake = self._start(switch=True)
        self.assertFalse(ok, "输出设备被切走时应放弃麦克风辅助")
        self.assertFalse(capture.enabled)
        self.assertIn("device switched", capture.message)
        self.assertTrue(fake.streams[0].closed, "输入流必须被关闭，避免继续占用/影响播放")

    def test_normal_case_enables_mic(self) -> None:
        ok, capture, fake = self._start(switch=False)
        self.assertTrue(ok)
        self.assertTrue(capture.enabled)
        self.assertFalse(fake.streams[0].closed)


if __name__ == "__main__":
    unittest.main()
