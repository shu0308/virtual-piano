"""音频输出链路单元测试：用假的 sounddevice 覆盖增益、越界键号、掉线重建。

这些用例不需要真实声卡，但完整走 ``PianoSound`` 的打开/混音/重建逻辑，
用来防止"某一次异常把输出流悄悄打死、从此完全没声音"这类回归。
"""

from __future__ import annotations

import unittest

import numpy as np
import pytest

import src.app.sound as sound_module


class _FakeStream:
    def __init__(self, *, samplerate, channels, dtype, latency, callback):
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.latency = latency
        self.callback = callback
        self.active = False
        self.closed = False

    def start(self):
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.active = False
        self.closed = True


class _FakeSD:
    """最小 sounddevice 替身：只管输出流。"""

    PortAudioError = RuntimeError

    def __init__(self, rate: float = 44100.0, fail: bool = False):
        self.rate = float(rate)
        self.fail = fail
        self.streams: list[_FakeStream] = []

    def query_devices(self, device=None, kind=None):
        return {"name": "fake speaker", "default_samplerate": self.rate}

    def OutputStream(self, *, samplerate, channels, dtype, latency, callback):  # noqa: N802
        if self.fail:
            raise RuntimeError("no output device")
        stream = _FakeStream(samplerate=samplerate, channels=channels, dtype=dtype,
                             latency=latency, callback=callback)
        self.streams.append(stream)
        return stream


class PianoSoundTest(unittest.TestCase):
    def setUp(self) -> None:
        self._real_sd = sound_module.sd

    def tearDown(self) -> None:
        sound_module.sd = self._real_sd

    def _make(self, gain: float = 1.0, **fake_kw):
        fake = _FakeSD(**fake_kw)
        sound_module.sd = fake
        return sound_module.PianoSound(["C4", "D4"], {"audio": {"master_gain": gain}}), fake

    def _render(self, snd, frames: int = 512) -> np.ndarray:
        out = np.zeros((frames, 1), dtype=np.float32)
        snd.stream.callback(out, frames, None, None)
        return out

    def test_gain_scales_output(self) -> None:
        loud, _ = self._make(gain=1.0)
        loud.play(0)
        peak_full = float(np.max(np.abs(self._render(loud))))
        loud.close()

        quiet, _ = self._make(gain=0.5)
        quiet.play(0)
        peak_half = float(np.max(np.abs(self._render(quiet))))
        quiet.close()

        self.assertGreater(peak_full, 0.05, "默认增益下必须产生可听的样本")
        self.assertAlmostEqual(peak_half / peak_full, 0.5, places=2)

    def test_zero_gain_is_silent_but_still_streams(self) -> None:
        snd, _ = self._make(gain=0.0)
        snd.play(0)
        out = self._render(snd)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)
        self.assertTrue(snd.stream.active)

    def test_out_of_range_key_is_ignored(self) -> None:
        snd, _ = self._make()
        snd.play(999)  # 旧实现会把这个键号塞进回调，导致 IndexError 打死整条流
        out = self._render(snd, 64)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)
        self.assertFalse(snd.error)

    def test_dead_stream_is_reopened_on_next_note(self) -> None:
        snd, fake = self._make()
        self.assertEqual(len(fake.streams), 1)
        fake.streams[0].active = False  # 模拟蓝牙耳机断开 / 输出设备被切走
        snd.play(0)
        self.assertEqual(len(fake.streams), 2, "掉线后应重建输出流")
        self.assertTrue(snd.stream.active)
        self.assertEqual(snd.pending.qsize(), 1)
        self.assertFalse(snd.error)

    def test_open_failure_sets_error_without_raising(self) -> None:
        fake = _FakeSD(fail=True)
        sound_module.sd = fake
        snd = sound_module.PianoSound(["C4"], {})
        self.assertTrue(snd.error)
        self.assertIn("no output device", snd.last_error)
        snd.play(0)  # 不应抛异常
        self.assertIsNone(snd.stream)

    def test_mix_error_is_contained(self) -> None:
        snd, _ = self._make()
        snd.voices = [("坏数据", 0)]  # 回调内部异常不能冒泡，否则整条流会被关闭
        out = self._render(snd, 8)
        self.assertEqual(float(np.max(np.abs(out))), 0.0)
        self.assertTrue(snd.error)


@pytest.mark.parametrize("prefer, same, fail, expected", [
    (True, True, False, [8]),          # same physical output, shared WASAPI
    (True, True, True, [8, None]),     # open error, recover on the same play attempt
    (True, False, False, [None]),      # different output: leave the user’s choice alone
    (False, True, False, [None]),      # explicit opt-out
])
def test_windows_output_selection(monkeypatch, prefer, same, fail, expected):
    class Devices(_FakeSD):
        def query_hostapis(self):
            return [{"name": "MME"}, {"name": "Windows WASAPI", "default_output_device": 8}]

        def query_devices(self, device=None, kind=None):
            return {"hostapi": int(device == 8), "max_output_channels": 2,
                    "name": "speakers" if same or device is None else "other",
                    "default_samplerate": 48000 if device == 8 else 44100}

        def OutputStream(self, *, device=None, **kwargs):
            attempts.append(device)
            if device == 8 and fail:
                raise RuntimeError("Unsupported format")
            stream = super().OutputStream(**kwargs)
            stream.latency = .022 if device == 8 else .091
            return stream

    attempts = []
    monkeypatch.setattr(sound_module, "sd", Devices())
    snd = sound_module.PianoSound(["C4"], {"audio": {"prefer_wasapi": prefer}})
    try:
        assert attempts == expected
        assert snd.stream.active and not snd.error
        assert snd.rate == (48000 if expected[-1] == 8 else 44100)
        assert snd.output_ms == (22 if expected[-1] == 8 else 91)
        snd.play(0)
        data = np.zeros((256, 1), dtype=np.float32)
        snd.mix(data, 256, None, None)
        assert np.any(data) and snd.queue_ms >= 0
    finally:
        snd.close()


if __name__ == "__main__":
    unittest.main()
