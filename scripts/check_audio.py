"""音频输出链路自检：枚举设备、启动 PianoSound、播一声、检查流与波形。

用法（项目根目录）：
  .\\runtime\\python.exe scripts\\check_audio.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.app.sound import PianoSound, piano_tone  # noqa: E402


def main() -> int:
    print("== sounddevice ==", sd.__version__)
    try:
        print("默认输出设备:", sd.query_devices(kind="output"))
    except Exception as exc:  # noqa: BLE001
        print("!! 没有可用的默认输出设备:", exc)
    try:
        print("默认输入设备:", sd.query_devices(kind="input"))
    except Exception as exc:  # noqa: BLE001
        print("!! 没有可用的默认输入设备:", exc)

    out_before = sd.query_devices(kind="output")["name"]
    config = json.loads((ROOT / "config" / "dev.json").read_text(encoding="utf-8"))
    names = config["key_names"]
    print("音频配置 audio =", config.get("audio"))

    tone = piano_tone(names[12], 48000)
    print(f"离线波形 C5: 长度 {tone.size} 采样, 峰值 {float(np.max(np.abs(tone))):.3f}")

    sound = PianoSound(names, config)
    print("PianoSound.error =", sound.error, "| last_error =", sound.last_error or "-")
    print("实际输出设备 =", sound.device_name, "| 采样率 =", sound.rate,
          "| master_gain =", sound.gain)
    stream = sound.stream
    print("stream =", stream)
    if stream is None:
        print("!! 输出流未建立：这就是完全没有声音的直接原因")
        return 1
    print("samplerate =", stream.samplerate, "channels =", stream.channels,
          "latency =", stream.latency, "active =", stream.active)

    sound.play(12)
    time.sleep(0.35)
    print("播放后 stream.active =", stream.active, "| error =", sound.error,
          "| voices 剩余 =", len(sound.voices))
    # 直接跑一次混音，确认确实会产生非零样本（这一步等价于设备回调取走音符）。
    # 注意：它会和真实回调竞争 pending 队列，只用于自检，不影响正式运行。
    block = np.zeros((512, 1), dtype=np.float32)
    sound.mix(block, 512, None, None)
    peak = float(np.max(np.abs(block)))
    print(f"回调输出峰值 = {peak:.4f}（应 > 0.01）")

    # 麦克风输入流是否会改变默认输出设备（Windows 通信设备自动切换）
    before = sd.query_devices(kind="output")["name"]
    try:
        mic = sd.InputStream(samplerate=44100, blocksize=512, channels=1,
                             dtype="float32", callback=lambda *a: None)
        mic.start()
        time.sleep(0.2)
        after = sd.query_devices(kind="output")["name"]
        print(f"开输入流前输出设备: {before}")
        print(f"开输入流后输出设备: {after}  相同={before == after}")
        mic.stop()
        mic.close()
    except Exception as exc:  # noqa: BLE001
        print("打开输入流失败（只会让麦克风辅助降级）:", exc)
    print("开输入流后 PianoSound stream.active =", sound.stream.active,
          "| error =", sound.error)

    ok = bool(sound.stream is not None and sound.stream.active
              and not sound.error and peak > 0.01)
    sound.close()
    print("== 结论:", "PASS（输出链路正常，可听到一声 C5）" if ok else
          "FAIL（见上面的 !! 与 last_error）", "==")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
