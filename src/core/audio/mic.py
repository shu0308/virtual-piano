"""麦克风辅助敲击识别：用“纸面敲击声”补齐视觉判定漏掉的敲击。

设计原则（和界面音频的关系）：
1. **只开一条输入流，绝不碰输出流。** 界面播放仍由 ``PianoSound`` 的 OutputStream
   负责；这里只在纸键模式下额外打开一个 ``InputStream``，回调里只做特征计算。
   打不开就整体降级（不报错、不影响发声与预览）。
2. **噪声自适应。** 底噪用慢速 EMA 跟踪；底噪高于 ``max_floor_db`` 持续一段时间
   就自动关闭这一路辅助，环境重新变安静后再自动恢复。
3. **防自激。** 我们自己弹出的琴声也会被麦克风听到，所以每次发声后都会关闭
   一段 ``gate_ms`` 的辅助窗口；视觉链路刚判定过敲击时也不再重复补一声。

模块分三层，方便离线测试：
- ``OnsetAnalyzer``：纯 numpy 的“敲击起始点”检测，可喂合成音频块；
- ``MicCapture``：sounddevice InputStream 封装，只把起始点送进队列；
- ``MicAssist``：与视觉结果融合的策略层（不依赖 sounddevice）。
"""

from __future__ import annotations

import math
from collections import deque
from threading import Lock
from time import monotonic

import numpy as np

from src.core.config import DETECTOR_CONFIG


class OnsetAnalyzer:
    """把连续的音频块判定成“敲击起始点”（纯计算，无设备依赖）。

    判定特征：
    - 能量（RMS，dBFS）相对**自适应底噪**的抬升量（SNR）；
    - 相邻块的**突增**（attack）：敲击是“咔哒”式瞬态，环境声/人声通常爬升更慢；
    - 绝对下限：太小的声音一律不算，避免耳机底噪/电流声被当成敲击。

    噪声自适应：
    - ``floor_db`` 只在“安静块”里跟随，敲击/音乐不会把底噪抬高；
    - 底噪高于 ``max_floor_db`` 持续 ``noise_hold_s`` → ``noisy=True``，辅助通道停用；
    - 底噪回落到 ``max_floor_db - 6dB`` 以下持续 ``release_hold_s`` → 自动恢复。
    """

    def __init__(
        self,
        samplerate: float,
        *,
        min_snr_db: float = 14.0,
        min_peak_db: float = -34.0,
        max_floor_db: float = -38.0,
        attack_db: float = 6.0,
        refractory_s: float = DETECTOR_CONFIG.refractory_seconds,
        noise_hold_s: float = 1.2,
        release_hold_s: float = 1.0,
    ) -> None:
        self.samplerate = float(samplerate)
        self.min_snr_db = float(min_snr_db)
        self.min_peak_db = float(min_peak_db)
        self.max_floor_db = float(max_floor_db)
        self.attack_db = float(attack_db)
        self.refractory_s = float(refractory_s)
        self.noise_hold_s = float(noise_hold_s)
        self.release_hold_s = float(release_hold_s)
        self.floor_db = -60.0  # 自适应底噪（dBFS）
        self.level_db = -120.0  # 最近一块的电平
        self.snr_db = 0.0  # 最近一块相对底噪的抬升量
        self.noisy = False  # 环境太吵 → 辅助通道关闭
        self.onsets = 0  # 累计检出的敲击数（诊断用）
        self._prev_db = -120.0
        self._initialized = False
        self._last_onset = -1e9
        self._noisy_since: float | None = None
        self._quiet_since: float | None = None
        # 底噪用“最近约 1 秒电平的 20% 分位”估计，而不是指数平均：
        # 连续敲击只占少量块，分位数不会被抬高；环境持续嘈杂时又会整体抬起来，
        # 于是能可靠地触发“噪声过高自动关闭”。
        self._history: deque[float] = deque(maxlen=96)

    # ------------------------------------------------------------------
    def push(self, block, now: float) -> float | None:
        """喂入一块音频（float32，单声道）。检出敲击时返回该起始时刻。"""
        signal = np.asarray(block, dtype=np.float32).reshape(-1)
        if signal.size == 0:
            return None
        signal = signal - float(signal.mean())  # 去掉直流偏置，避免底噪估计被拉高
        rms = float(np.sqrt(np.mean(signal * signal))) + 1e-9
        db = 20.0 * math.log10(rms)
        self.level_db = db

        if not self._initialized:
            self.floor_db = db
            self._prev_db = db
            self._history.append(db)
            self._initialized = True
            return None

        self._history.append(db)
        self.floor_db = float(np.percentile(self._history, 20))
        self.snr_db = db - self.floor_db

        self._update_noise_state(now)
        attack = db - self._prev_db
        self._prev_db = db
        if self.noisy:
            return None
        if (db >= self.min_peak_db and self.snr_db >= self.min_snr_db
                and attack >= self.attack_db
                and now - self._last_onset + 1e-9 >= self.refractory_s):
            self._last_onset = now
            self.onsets += 1
            return float(now)
        return None

    def _update_noise_state(self, now: float) -> None:
        """底噪过高 → 停用；重新变安静 → 恢复（双向都有滞回与保持时间）。"""
        # 刚开始的前 0.25 秒样本太少，分位数不可信，先不判定环境噪声。
        if len(self._history) >= 24 and self.floor_db > self.max_floor_db:
            self._quiet_since = None
            if self._noisy_since is None:
                self._noisy_since = now
            elif now - self._noisy_since >= self.noise_hold_s:
                self.noisy = True
            return
        self._noisy_since = None
        if not self.noisy:
            return
        if self.floor_db < self.max_floor_db - 6.0:
            if self._quiet_since is None:
                self._quiet_since = now
            elif now - self._quiet_since >= self.release_hold_s:
                self.noisy = False
                self._quiet_since = None
        else:
            self._quiet_since = None

    @property
    def status(self) -> str:
        """一行可读状态（ASCII，直接画在预览角上）。"""
        if self.noisy:
            return f"mic off: noise {self.floor_db:.0f}dB"
        return f"mic on {self.level_db:.0f}/{self.floor_db:.0f}dB"


class MicCapture:
    """sounddevice 输入流封装：只产出“敲击起始时刻”，不做任何播放。

    为了不抢走播放：只打开 ``InputStream``（与输出的 ``OutputStream`` 是两个方向），
    并在打开后复查“默认输出设备是否被系统切走”——Windows 把蓝牙耳机设为
    通信设备时会出现这种情况，一旦发生就立刻关掉输入流，优先保证有声音。
    """

    def __init__(self, config: dict | None = None, *, now=monotonic) -> None:
        cfg = dict(config or {})
        self.device = cfg.get("device")
        self.samplerate = cfg.get("samplerate")
        self.block = int(cfg.get("block", 512))
        self.analyzer_cfg = cfg
        self.now = now
        self.failed = False
        self.enabled = False
        self.message = "mic not started"
        self.analyzer: OnsetAnalyzer | None = None
        self._stream = None
        self._onsets: deque[float] = deque(maxlen=32)
        self._lock = Lock()

    # ------------------------------------------------------------------
    @staticmethod
    def _default_output_name() -> str:
        """当前默认输出设备名；用于发现“开麦后输出被系统切走”。"""
        try:
            import sounddevice as sd

            return str(sd.query_devices(kind="output").get("name", ""))
        except Exception:  # noqa: BLE001
            return ""

    def start(self) -> bool:
        """打开默认输入设备。任何失败都只降级，不抛异常。"""
        if self._stream is not None:
            return True
        output_before = self._default_output_name()
        try:
            import sounddevice as sd  # 延迟导入：无设备环境（测试/CI）也能导入本模块

            info = sd.query_devices(self.device, kind="input")
            rate = int(self.samplerate or info["default_samplerate"])
            cfg = self.analyzer_cfg
            self.analyzer = OnsetAnalyzer(
                rate,
                min_snr_db=float(cfg.get("min_snr_db", 14.0)),
                min_peak_db=float(cfg.get("min_peak_db", -34.0)),
                max_floor_db=float(cfg.get("max_floor_db", -38.0)),
                refractory_s=float(cfg.get("refractory_ms", DETECTOR_CONFIG.refractory_seconds * 1000)) / 1000.0,
                noise_hold_s=float(cfg.get("noise_hold_s", 1.2)),
            )
            # 只开输入流：与界面的 OutputStream 是两个方向，不会互相抢设备。
            self._stream = sd.InputStream(
                device=self.device,
                samplerate=rate,
                blocksize=self.block,
                channels=1,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001 - 没麦克风也要能正常弹琴
            self.failed = True
            self.enabled = False
            self.message = f"mic unavailable: {exc}"
            self._stream = None
            return False
        # 打开输入后复查输出设备：若被系统切成别的设备（常见于蓝牙耳机被设为
        # 通信设备），用户会突然“听不到琴声”。这种情况宁可放弃麦克风辅助。
        output_after = self._default_output_name()
        if output_before and output_after and output_before != output_after:
            print(f"[mic] 开麦后默认输出设备被切换（{output_before} -> {output_after}），"
                  f"已关闭麦克风辅助以保证播放", flush=True)
            self.close()
            self.failed = True
            self.message = "mic off: output device switched"
            return False
        self.enabled = True
        self.message = "mic on"
        return True

    def _callback(self, indata, _frames, _time_info, _status) -> None:
        """音频线程回调：只做轻量特征计算，异常一律吞掉以免杀掉音频流。"""
        try:
            onset = self.analyzer.push(indata[:, 0], self.now())
        except Exception:  # noqa: BLE001
            return
        if onset is not None:
            with self._lock:
                self._onsets.append(onset)

    # ------------------------------------------------------------------
    def poll(self) -> list[float]:
        """取走自上次调用以来检出的全部敲击时刻。"""
        with self._lock:
            items = list(self._onsets)
            self._onsets.clear()
        return items

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
        self.enabled = False

    @property
    def status(self) -> str:
        if self.analyzer is None:
            return self.message
        if not self.enabled:
            return self.message
        return self.analyzer.status


class MicAssist:
    """麦克风与视觉的融合策略：声音确认 + 视觉选键。

    只看“有声音”就发声会在环境噪音里乱响，因此要求同时满足：
    1. 视觉侧当前有候选指尖（手指已进入键床，且相对自身基线明显下沉）；
    2. 这一击是**视觉还没判定**的（视觉刚发过声的时间窗内不要重复）；
    3. 不在我们自己琴声的自激窗口内。

    这样麦克风只负责“补召回”（视觉因为阈值/丢帧漏掉的敲击），
    不会凭空多出无手指依据的音符。
    """

    def __init__(self, config: dict | None = None, *, now=monotonic, capture=None) -> None:
        cfg = dict(config or {})
        self.config_enabled = bool(cfg.get("enabled", True))
        self.gate_s = float(cfg.get("gate_ms", 220)) / 1000.0  # 自己发声后的静默窗口
        self.vision_gap_s = float(cfg.get("vision_gap_ms", 110)) / 1000.0  # 视觉已判定的去重窗口
        self.min_depth_mm = float(cfg.get("min_depth_mm", 1.5))  # 候选指尖的最小下压量
        self.now = now
        self.capture = capture if capture is not None else MicCapture(cfg, now=now)
        self.last_note_at = -1e9
        self.last_vision_at = -1e9
        self.accepted = 0  # 麦克风补出的音符数（诊断用）

    # ------------------------------------------------------------------
    def start(self) -> bool:
        if not self.config_enabled:
            self.capture.message = "mic disabled in config"
            return False
        return self.capture.start()

    def close(self) -> None:
        self.capture.close()

    @property
    def active(self) -> bool:
        return bool(self.capture.enabled)

    @property
    def status(self) -> str:
        return self.capture.status

    def note_played(self, at: float | None = None) -> None:
        """记录“刚刚发过声”（视觉或麦克风），用于自激保护。"""
        self.last_note_at = self.now() if at is None else float(at)

    def vision_tap(self, at: float | None = None) -> None:
        """视觉链路刚判定了一次敲击：短窗口内不再用麦克风重复补。"""
        t = self.now() if at is None else float(at)
        self.last_vision_at = t
        self.last_note_at = t

    # ------------------------------------------------------------------
    def supporting_onsets(self) -> list[float]:
        """Drain raw onsets as timing evidence only. Never select or play a key."""
        if not self.capture.enabled:
            return []
        now = self.now()
        return [at for at in self.capture.poll()
                if 0 <= now - at <= .30 and at - self.last_note_at >= self.gate_s
                and at - self.last_vision_at >= self.vision_gap_s]

    def poll(self, pending) -> list[tuple[int, float]]:
        """返回本帧由麦克风补出的 ``(key_id, 事件时刻)`` 列表。

        ``pending`` 是当前最像“正在敲”的视觉候选：``(key_id, depth_mm)``，
        没有候选时传 ``None``。
        """
        if not self.capture.enabled:
            return []
        onsets = self.capture.poll()
        if not onsets:
            return []
        now = self.now()
        results: list[tuple[int, float]] = []
        key = depth = None
        if pending is not None:
            key, depth = pending
        for at in onsets:
            age = now - at  # 音频回调到本帧处理之间的延迟
            if age < -0.05 or age > 0.30:  # 过旧/时钟异常的事件直接丢弃
                continue
            if now - self.last_note_at < self.gate_s:  # 自己琴声的回放窗口
                continue
            if now - self.last_vision_at < self.vision_gap_s:  # 视觉已判定过这一击
                continue
            if key is None or depth is None or depth < self.min_depth_mm:
                continue  # 没有可信的手指依据：宁可漏，不乱响
            results.append((int(key), at))
            self.accepted += 1
            self.note_played(now)  # 立刻进入自激保护，避免同一次敲击连响
            break  # 一次轮询最多补一个音，后续 onset 留给下一帧
        return results
