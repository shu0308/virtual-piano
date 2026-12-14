"""Low-latency synthesized piano tones for the desktop practice modes."""

from queue import Empty, SimpleQueue
import re
from time import monotonic

import numpy as np
import sounddevice as sd

PITCHES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# 单个音色的内部振幅。乘上默认 master_gain 0.8 后正好回到历史音量 0.52，
# 这样“把 config 里的增益接上”不会改变用户听到的响度，只是让旋钮真正生效。
TONE_AMPLITUDE = .65


def frequency(note: str) -> float:
    match = re.fullmatch(r"([A-G])([#b]?)(-?\d+)", note)
    if match is None:
        raise ValueError(f"无法识别音名：{note}")
    pitch, accidental, octave = match.groups()
    midi = (int(octave) + 1) * 12 + PITCHES[pitch] + {"#": 1, "b": -1, "": 0}[accidental]
    return 440 * 2 ** ((midi - 69) / 12)


def piano_tone(note: str, rate: int, gain: float = TONE_AMPLITUDE) -> np.ndarray:
    seconds = 0.72
    t = np.arange(round(seconds * rate)) / rate
    phase = 2 * np.pi * frequency(note) * t
    partials = sum(
        weight * np.sin(phase * harmonic) * np.exp(-decay * t)
        for harmonic, weight, decay in ((1, .62, 4), (2, .23, 6), (3, .11, 9), (4, .04, 13))
    )
    envelope = np.minimum(t / .008, 1) * np.minimum((seconds - t) / .055, 1)
    return (partials * envelope * gain).astype(np.float32)


class PianoSound:
    """全程序唯一的音频输出流。

    设计要点：
    - 采样率跟随**默认输出设备**（``default_samplerate``），不强行指定，避免
      蓝牙耳机只支持 44.1k/48k 其中之一时直接打不开流；
    - 音量由 ``config["audio"]["master_gain"]`` 控制（0 = 静音，默认 0.8）；
    - 输出流一旦掉线（蓝牙耳机断开、切换默认设备、驱动重启），下一次
      ``play()`` 会自动尝试重建，而不是永久沉默；
    - 回调内部绝不抛异常：任何错误都转成 ``error/last_error``，界面据此提示。
    """

    def __init__(self, names: list[str], config: dict | None = None):
        cfg = dict((config or {}).get("audio") or {})
        self.names = list(names)
        self.gain = float(cfg.get("master_gain", .8))
        self.verbose = bool((config or {}).get("debug_taps", False))
        self.stream = None
        self.error = False
        self.last_error = ""
        self.device_name = ""
        self.prefer_wasapi = bool(cfg.get("prefer_wasapi", True))
        self.backend = ""
        self.output_ms = None
        self.queue_ms = None
        self.rate = 0
        self.tones: list[np.ndarray] = []
        self.pending = SimpleQueue()
        self.voices = []
        self._last_try = -1e9
        self.metro = (0, 4)
        self._clock = None
        self._remaining = 0
        self._beat = 0
        self._open()

    # ------------------------------------------------------------------
    def _outputs(self):
        """只尝试与默认扬声器同名的 WASAPI 共享设备，保留原输出作回退。"""
        default = sd.query_devices(kind="output")
        backend = "Default"
        if "hostapi" in default:
            try:
                apis = sd.query_hostapis()
                backend = apis[default["hostapi"]]["name"]
                if self.prefer_wasapi and backend in ("MME", "Windows DirectSound"):
                    for api in apis:
                        if api["name"] != "Windows WASAPI":
                            continue
                        index = api["default_output_device"]
                        if index < 0:
                            continue
                        device = sd.query_devices(index)
                        if (device["name"] == default["name"]
                                and device["max_output_channels"] > 0):
                            yield index, device, "WASAPI"
            except Exception as exc:
                if self.verbose:
                    print(f"[audio] WASAPI 枚举失败，使用默认输出：{exc}")
        yield None, default, backend

    def _open(self) -> bool:
        """低延迟输出无法打开时，在同一次调用内尝试系统默认设备。"""
        try:
            for index, info, backend in self._outputs():
                try:
                    rate = int(info["default_samplerate"])
                    self.tones = [piano_tone(name, rate) for name in self.names]
                    self.rate = rate
                    t = np.arange(round(rate*.036))/rate
                    self.clicks = [(.36*np.sin(2*np.pi*f*t)*np.exp(-135*t)).astype(np.float32)
                                   for f in (1050, 1600)]
                    self._clock = None
                    opts = {} if index is None else {"device": index}
                    self.stream = sd.OutputStream(
                        samplerate=rate, channels=1, dtype="float32", latency="low",
                        callback=self.mix, **opts
                    )
                    self.stream.start()
                    self.device_name = str(info.get("name", ""))
                    self.backend = backend
                    latency = getattr(self.stream, "latency", None)
                    self.output_ms = 1000 * latency if isinstance(latency, (int, float)) else None
                    self.error = False
                    self.last_error = ""
                    return True
                except Exception as exc:
                    self.close()
                    if index is None:
                        raise
                    if self.verbose:
                        print(f"[audio] {backend} 打开失败，切回默认设备：{exc}")
        except Exception as exc:
            self.error = True
            self.last_error = f"{type(exc).__name__}: {exc}"
        return False

    def _recover(self) -> bool:
        """输出流掉线后限频重建（1.5s 内最多一次），避免每帧都重开设备。"""
        now = monotonic()
        if now - self._last_try < 1.5:
            return False
        self._last_try = now
        self.close()
        ok = self._open()
        if self.verbose or not ok:
            print(f"[audio] 输出流重建{'成功' if ok else '失败'}：{self.last_error or self.device_name}",
                  flush=True)
        return ok

    # ------------------------------------------------------------------
    def play(self, key_id: int) -> None:
        try:
            key = int(key_id)
        except (TypeError, ValueError):
            return
        if not 0 <= key < len(self.names):
            # 越界键号以前会在音频回调里抛 IndexError，直接把整条输出流打死，
            # 表现就是“弹一下之后再也没有声音”。这里直接忽略并提示。
            if self.verbose:
                print(f"[audio] 忽略越界键号 {key}（共 {len(self.names)} 键）", flush=True)
            return
        stream = self.stream
        if stream is None or not stream.active:
            if not self._recover():
                return  # 没有可用输出：保持静音，但 error 已置位，界面会提示
        self.pending.put((key, monotonic()))

    def transpose(self, names):
        self.names = list(names)
        if self.rate:
            self.tones = [piano_tone(n,self.rate) for n in names]

    def mix(self, outdata, _frames, _time, _status) -> None:
        out = outdata[:, 0]
        out.fill(0)
        try:
            while True:
                try:
                    key, queued_at = self.pending.get_nowait()
                except Empty:
                    break
                self.queue_ms = (monotonic() - queued_at) * 1000
                if 0 <= int(key) < len(self.tones):
                    self.voices.append((self.tones[int(key)], 0))
            remaining = []
            for tone, offset in self.voices[-12:]:
                count = min(len(out), len(tone) - offset)
                out[:count] += tone[offset:offset + count]
                if offset + count < len(tone):
                    remaining.append((tone, offset + count))
            self.voices = remaining
            clock = getattr(self, "metro", (0,4))
            bpm, group = clock
            if bpm:
                if self._clock != clock:
                    self._remaining = self._beat = 0
                # Count samples in the output stream, independent of video frame rate.
                while self._remaining < len(out):
                    start = int(self._remaining)
                    click = self.clicks[int(self._beat % group == 0)]
                    n = min(len(click),len(out)-start)
                    out[start:start+n] += click[:n]
                    if n < len(click):
                        self.voices.append((click,n))
                    self._beat += 1
                    self._remaining += 60*self.rate/bpm
                self._remaining -= len(out)
            self._clock = clock
            if self.gain != 1.0:
                out *= self.gain
            np.clip(out, -1, 1, out=out)
        except Exception as exc:  # noqa: BLE001 - 回调里抛异常会导致整条流被关闭
            out.fill(0)
            self.error = True
            self.last_error = f"mix: {type(exc).__name__}: {exc}"

    def close(self) -> None:
        stream, self.stream = self.stream, None
        self.backend = ""
        self.output_ms = self.queue_ms = None
        if stream is not None:
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - 设备已经消失时 close 也可能失败
                pass
