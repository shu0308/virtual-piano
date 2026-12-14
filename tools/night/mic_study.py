"""麦克风辅助敲击的离线标定：用**合成音频块**喂 `OnsetAnalyzer`，全程不开麦克风。

    python -m tools.night.mic_study

回答四个问题（每个都给出可指回 `_output/mic_study.json` 的数字）：
1. **干净环境下能听出多轻的敲击**：把“敲击块”的信噪比从 -6dB 扫到 30dB，看检出率；
2. **环境一吵会不会自己关**：底噪抬到 -30 / -20dB 时是否自动停用，降回安静后多久恢复；
3. **两下敲击最近能分多开**：与 `refractory_ms`（默认 90ms）对不对得上；
4. **自己弹的琴声会不会被当成敲击**：用一段衰减正弦模拟“我们自己的琴声”，
   分别量“只接分析器”和“加上融合层的自激窗口”两种情况。

为什么必须离线：这一路一旦接上真麦克风，就会把房间里的对话、室友的游戏声一起算进来，
量出来的数字不可复现。合成音频块的好处是每个数字都能重算——种子固定，
`np.random.default_rng(SEED)`，同一台机器跑两次结果一致。

口径说明（引用这些数字前请先读）：
- “信噪比”指**一整个音频块**的 RMS(dBFS) 相对自适应底噪的抬升量，与
  `OnsetAnalyzer.min_snr_db` 是同一个量。块长 512 @ 44.1kHz = 11.6ms，
  敲击声落在块里的**相位**是随机的（真的敲击也一样），所以每一档都跑多次取比例。
- “检出率”= 敲击块之后 3 个块内出现 ≥1 个起音的试验比例；“恰好一次”= 只出 1 个
  （出了两个就是一次敲击被算成两下，属于要压下去的误检）。
- 4 号实验里“只接分析器”一定会有起音——琴声的起音**本来就是瞬态**，这是物理事实，
  不是 bug；融合层的 `gate_ms` 才是“不把自己弹的当敲击”的那道闸。
"""

from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

import numpy as np

from src.core.audio.mic import DEFAULTS, MicAssist, OnsetAnalyzer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "_output" / "mic_study.json"
SEED = 20261210

SR = 44100
BLOCK = 512
BLOCK_S = BLOCK / SR  # 11.6ms


# ---------------------------------------------------------------------------
# 合成音频：底噪 / 敲击 / 琴声
# ---------------------------------------------------------------------------

def floor_block(rng: np.random.Generator, n: int, floor_db: float) -> np.ndarray:
    """一段纯底噪：白噪声，块 RMS 恰好等于 ``floor_db``（dBFS）。"""
    return (rng.standard_normal(n) * 10.0 ** (floor_db / 20.0)).astype(np.float32)


def tap_block(rng: np.random.Generator, n: int, snr_db: float, floor_db: float,
              *, decay_s: float = 0.004, offset: int = 0) -> np.ndarray:
    """一块“纸面敲击”：几毫秒的噪声瞬态 + 同一块里的底噪。

    目标是把**整块**的 RMS 抬到 ``floor_db + snr_db``；瞬态用 4ms 指数包络，
    ``offset`` 让敲击落在块内的不同相位（真敲击不会和音频块对齐）。
    """
    floor = floor_block(rng, n, floor_db)
    t = np.arange(n, dtype=np.float64) - offset
    envelope = np.exp(-np.maximum(t, 0.0) / (decay_s * SR))
    envelope[t < 0] = 0.0
    burst = rng.standard_normal(n) * envelope
    target = 10.0 ** ((floor_db + snr_db) / 20.0)
    # 解 a 使 mean((floor + a*burst)^2) = target^2（交叉项保留在数值里，不近似掉）
    cross = float(np.mean(floor * burst))
    power_burst = float(np.mean(burst * burst))
    power_floor = float(np.mean(floor * floor))
    if power_burst <= 0:
        return floor.astype(np.float32)
    # a^2*Pb + 2a*cross + Pf - target^2 = 0
    b = 2.0 * cross
    c = power_floor - target * target
    disc = max(0.0, b * b - 4.0 * power_burst * c)
    a = (-b + np.sqrt(disc)) / (2.0 * power_burst)
    return (floor + a * burst).astype(np.float32)


def note_block(n: int, t0: float, *, freq: float = 261.63, amp: float = 0.25,
               tau: float = 0.12) -> np.ndarray:
    """一段“自己弹的琴声”：衰减正弦（C4），起音在块的 t0 秒处。"""
    t = (np.arange(n, dtype=np.float64) + t0) / SR
    return (amp * np.exp(-t / tau) * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def block_db(block) -> float:
    """一块音频的 RMS（dBFS），与分析器内部同一套算法。"""
    signal = np.asarray(block, dtype=np.float32).reshape(-1)
    signal = signal - float(signal.mean())
    return 20.0 * float(np.log10(np.sqrt(np.mean(signal * signal)) + 1e-9))


def analyzer(**kwargs) -> OnsetAnalyzer:
    """与分析器默认口径一致的分析器（参数不传就用 DEFAULTS）。"""
    cfg = dict(DEFAULTS, **kwargs)
    return OnsetAnalyzer(
        SR,
        min_snr_db=float(cfg["min_snr_db"]),
        min_peak_db=float(cfg["min_peak_db"]),
        max_floor_db=float(cfg["max_floor_db"]),
        attack_db=float(cfg["attack_db"]),
        refractory_s=float(cfg["refractory_ms"]) / 1000.0,
        noise_hold_s=float(cfg["noise_hold_s"]),
        release_hold_s=float(cfg["release_hold_s"]),
    )


def feed(an: OnsetAnalyzer, blocks) -> list[int]:
    """按块喂进去，返回检出起音所在的**块下标**。"""
    hits: list[int] = []
    for index, block in enumerate(blocks):
        if an.push(block, (index + 1) * BLOCK_S) is not None:
            hits.append(index)
    return hits


# ---------------------------------------------------------------------------
# ① 干净环境：不同 SNR 的检出率
# ---------------------------------------------------------------------------

def study_detection(*, trials: int = 40, tap_db: float = -30.0,
                    floors=(-70.0, -60.0, -50.0, -44.0, -40.0, -36.0, -30.0, -24.0),
                    lead: int = 25, tail: int = 6) -> list[dict]:
    """敲击块的电平**固定在一个现实的绝对值**上（-30dBFS，约等于轻敲桌面），
    让底噪从 -70 一路抬到 -24，于是 SNR 从 40dB 扫到 -6dB。

    为什么不反过来“固定底噪、改敲击电平”：`min_peak_db` 是**绝对**门限（-34dBFS），
    底噪 -60dB 时把敲击降到 -36dBFS，无论 SNR 多高都不会触发——那测的是绝对门限，
    不是 SNR 的判别力。所以这里固定敲击电平，改底噪；绝对门限单独一行 `absolute_check`。
    """
    rng = np.random.default_rng(SEED)
    rows = []
    for floor_db in floors:
        snr = tap_db - floor_db
        detected = exactly_one = 0
        latencies: list[float] = []
        measured: list[float] = []
        for _ in range(trials):
            an = analyzer()
            at = lead + int(rng.integers(0, 3))
            offset = int(rng.integers(0, BLOCK))
            blocks = []
            for index in range(at + tail):
                if index == at:
                    block = tap_block(rng, BLOCK, snr, floor_db, offset=offset)
                    measured.append(block_db(block) - floor_db)
                else:
                    block = floor_block(rng, BLOCK, floor_db)
                blocks.append(block)
            hits = [h for h in feed(an, blocks) if at <= h <= at + 3]
            if hits:
                detected += 1
                latencies.append((hits[0] - at) * BLOCK_S * 1000.0)
            if len(hits) == 1:
                exactly_one += 1
        rows.append({
            "floor_db": floor_db,
            "tap_db": tap_db,
            "snr_db": round(snr, 1),
            "measured_snr_db": round(float(np.mean(measured)), 2),
            "trials": trials,
            "detected": detected,
            "rate": round(detected / trials, 3),
            "exactly_one": exactly_one,
            "single_rate": round(exactly_one / trials, 3),
            "latency_ms_p50": (round(float(np.median(latencies)), 1) if latencies else None),
        })
    return rows


def study_absolute_floor(*, trials: int = 20, floor_db: float = -70.0,
                         tap_db: float = -40.0) -> dict:
    """绝对门限的旁证：敲击 -40dBFS（低于 `min_peak_db`）、底噪 -70dB（SNR 30dB）。"""
    rng = np.random.default_rng(SEED + 7)
    detected = 0
    for _ in range(trials):
        an = analyzer()
        at = 25
        blocks = []
        for index in range(at + 6):
            if index == at:
                blocks.append(tap_block(rng, BLOCK, tap_db - floor_db, floor_db,
                                        offset=int(rng.integers(0, BLOCK))))
            else:
                blocks.append(floor_block(rng, BLOCK, floor_db))
        if [h for h in feed(an, blocks) if at <= h <= at + 3]:
            detected += 1
    return {"tap_db": tap_db, "floor_db": floor_db, "snr_db": tap_db - floor_db,
            "min_peak_db": DEFAULTS["min_peak_db"], "trials": trials,
            "detected": detected, "rate": round(detected / trials, 3)}


# ---------------------------------------------------------------------------
# ② 底噪升高 → 自动停用；降回 → 多久恢复
# ---------------------------------------------------------------------------

def study_noise(*, levels=(-45.0, -30.0, -20.0), quiet_db: float = -60.0,
                loud_blocks: int = 220, quiet_blocks: int = 260) -> dict:
    """先静 1 秒，再把底噪抬到某一档，看什么时候 ``noisy``；最后降回来看恢复。"""
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for level in levels:
        an = analyzer()
        pre = 90  # ≈1.05s 静场，够分位数站稳
        disabled_s = None
        index = 0
        for index in range(pre + loud_blocks):
            floor = quiet_db if index < pre else level
            an.push(floor_block(rng, BLOCK, floor), (index + 1) * BLOCK_S)
            if disabled_s is None and an.noisy:
                disabled_s = round((index + 1 - pre) * BLOCK_S, 3)
        disabled = bool(an.noisy)
        status_loud = an.status  # 嘈杂段结束时的状态（诊断页上就是这一句）
        recovery_s = None
        if disabled:
            for step in range(quiet_blocks):
                an.push(floor_block(rng, BLOCK, quiet_db), (index + 2 + step) * BLOCK_S)
                if not an.noisy:
                    recovery_s = round((step + 1) * BLOCK_S, 3)
                    break
        rows.append({
            "floor_db": level,
            "floor_vs_max_db": round(level - float(DEFAULTS["max_floor_db"]), 1),
            "disabled": disabled,
            "disabled_after_s": disabled_s,
            "recovery_s": recovery_s,
            "status_while_loud": status_loud,
            "status_after": an.status,
        })
    return {
        "rows": rows,
        "max_floor_db": DEFAULTS["max_floor_db"],
        "release_margin_db": 6.0,
        "noise_hold_s": DEFAULTS["noise_hold_s"],
        "release_hold_s": DEFAULTS["release_hold_s"],
    }


# ---------------------------------------------------------------------------
# ③ 两下敲击的最小可分间隔
# ---------------------------------------------------------------------------

def study_separation(*, trials: int = 20, floor_db: float = -60.0, tap_db: float = -30.0,
                     gaps_ms=(40, 60, 80, 90, 100, 120, 160, 200)) -> dict:
    rng = np.random.default_rng(SEED + 2)
    snr_db = tap_db - floor_db
    rows = []
    for gap_ms in gaps_ms:
        two = 0
        for _ in range(trials):
            an = analyzer()
            at = 25 + int(rng.integers(0, 3))
            gap_blocks = max(1, int(round(gap_ms / 1000.0 / BLOCK_S)))
            blocks = []
            for index in range(at + gap_blocks + 8):
                if index in (at, at + gap_blocks):
                    blocks.append(tap_block(rng, BLOCK, snr_db, floor_db,
                                            offset=int(rng.integers(0, BLOCK // 2))))
                else:
                    blocks.append(floor_block(rng, BLOCK, floor_db))
            hits = feed(an, blocks)
            if len(hits) >= 2:
                two += 1
        rows.append({
            "gap_ms": gap_ms,
            "two_onset_rate": round(two / trials, 3),
            "refractory_ms": DEFAULTS["refractory_ms"],
            "block_ms": round(BLOCK_S * 1000.0, 1),
        })
    solid = [row for row in rows if row["two_onset_rate"] >= 1.0]
    return {
        "rows": rows,
        "tap_db": tap_db,
        "floor_db": floor_db,
        "snr_db": round(snr_db, 1),
        "refractory_ms": DEFAULTS["refractory_ms"],
        "min_gap_ms_all_detected": (min(row["gap_ms"] for row in solid) if solid else None),
        "block_ms": round(BLOCK_S * 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# ④ 自己弹的琴声会不会被当成敲击（防自激）
# ---------------------------------------------------------------------------

class FakeCapture:
    """离线假 capture：起音时刻由脚本塞进去，**绝不碰声卡**。"""

    def __init__(self) -> None:
        self.enabled = True
        self.status = "开（离线假 capture）"
        self.pending: list[float] = []

    def start(self) -> bool:
        return True

    def close(self) -> None:
        self.enabled = False

    def poll(self) -> list[float]:
        items = list(self.pending)
        self.pending.clear()
        return items


def study_self_tone(*, floor_db: float = -60.0, note_amp: float = 0.25) -> dict:
    """量两件事：①只有分析器时，琴声的起音会不会被算成敲击；②融合层的闸是否挡住。"""
    rng = np.random.default_rng(SEED + 3)
    an = analyzer()
    at = 25
    blocks = []
    for index in range(at + 60):
        if index < at:
            blocks.append(floor_block(rng, BLOCK, floor_db))
        else:
            blocks.append(note_block(BLOCK, (index - at) * BLOCK, amp=note_amp))
    hits = feed(an, blocks)
    # 琴声起音所在的那一块（以及紧邻的几块）——这就是“被当成敲击”的口径
    attack_hits = [h for h in hits if at <= h <= at + 2]
    level_db = block_db(blocks[at])

    # 融合层：把那个起音塞进假 capture，并在“刚发过声”的时刻轮询
    clock = {"t": 10.0}
    capture = FakeCapture()
    assist = MicAssist(dict(DEFAULTS), now=lambda: clock["t"], capture=capture)
    onset_at = clock["t"] + 0.010
    capture.pending = [onset_at]
    clock["t"] = onset_at
    assist.note_played(onset_at - 0.010)  # 同一时刻我们刚弹出一个音
    blocked = assist.poll((3, 8.0))  # 有可信指尖（8mm 下压）、有键 3

    # 对照：同一个起音，但窗口早已过期（没有任何发声、也没有视觉判定）
    capture.pending = [onset_at]
    clock["t"] = onset_at
    assist.last_note_at = onset_at - 5.0
    assist.last_vision_at = onset_at - 5.0
    allowed = assist.poll((3, 8.0))

    return {
        "note_amp": note_amp,
        "note_block_db": round(level_db, 1),
        "note_snr_db": round(level_db - floor_db, 1),
        "analyzer_onsets_total": len(hits),
        "analyzer_onsets_in_attack": len(attack_hits),
        "gate_ms": DEFAULTS["gate_ms"],
        "accepted_with_gate": len(blocked),
        "accepted_control": len(allowed),
        "assist_rejected": assist.rejected,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    started = monotonic()
    detection = study_detection()
    absolute = study_absolute_floor()
    noise = study_noise()
    separation = study_separation()
    self_tone = study_self_tone()

    payload = {
        "meta": {
            "samplerate": SR,
            "block": BLOCK,
            "block_ms": round(BLOCK_S * 1000.0, 2),
            "seed": SEED,
            "params": {key: DEFAULTS[key] for key in sorted(DEFAULTS)},
            "note": "合成音频块离线实验；全程没有打开任何输入/输出流（source=offline）",
            "source": "offline",
        },
        "detection": {
            "rows": detection,
            "absolute_check": absolute,
            "min_snr_db": DEFAULTS["min_snr_db"],
            "min_peak_db": DEFAULTS["min_peak_db"],
        },
        "noise": noise,
        "separation": separation,
        "self_tone": self_tone,
        "elapsed_s": round(monotonic() - started, 2),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("麦克风辅助敲击 · 离线标定（合成音频块，未打开任何音频设备）")
    print(f"块长 {BLOCK} @ {SR}Hz = {BLOCK_S * 1000:.1f}ms；"
          f"min_snr {DEFAULTS['min_snr_db']}dB / min_peak {DEFAULTS['min_peak_db']}dB / "
          f"max_floor {DEFAULTS['max_floor_db']}dB / refractory {DEFAULTS['refractory_ms']}ms")
    print("\n① 干净→嘈杂：敲击块固定 -30dBFS，抬底噪改 SNR（每档 40 次，敲击相位随机）")
    print(f"{'底噪(dB)':>8} {'SNR(dB)':>8} {'实测':>6} {'检出':>8} {'恰好一次':>9} {'延迟ms':>7}")
    for row in detection:
        delay = "-" if row["latency_ms_p50"] is None else f"{row['latency_ms_p50']:.0f}"
        print(f"{row['floor_db']:>8.0f} {row['snr_db']:>8.1f} {row['measured_snr_db']:>6.1f} "
              f"{row['detected']:>4}/{row['trials']:<3} {row['exactly_one']:>4}/{row['trials']:<4} "
              f"{delay:>7}")
    print(f"   绝对下限旁证：敲击 {absolute['tap_db']:.0f}dBFS（低于 min_peak "
          f"{absolute['min_peak_db']:.0f}dB）、SNR {absolute['snr_db']:.0f}dB → "
          f"检出 {absolute['detected']}/{absolute['trials']}")
    print("\n② 底噪升高 → 自动停用 / 降回 → 恢复")
    print(f"{'底噪(dB)':>8} {'自动停用':>8} {'多久停(s)':>9} {'恢复(s)':>8}")
    for row in noise["rows"]:
        off = "是" if row["disabled"] else "否"
        when = "-" if row["disabled_after_s"] is None else f"{row['disabled_after_s']:.2f}"
        back = "-" if row["recovery_s"] is None else f"{row['recovery_s']:.2f}"
        print(f"{row['floor_db']:>8.0f} {off:>8} {when:>9} {back:>8}")
    print("\n③ 两下敲击的最小可分间隔（敲击 -30dBFS / 底噪 -60dB）")
    print(f"{'间隔(ms)':>9} {'两下都检出':>10}")
    for row in separation["rows"]:
        print(f"{row['gap_ms']:>9} {row['two_onset_rate'] * 100:>9.0f}%")
    print(f"   refractory_ms={separation['refractory_ms']:.0f}、块长 "
          f"{separation['block_ms']:.1f}ms → 全部检出的最小间隔 "
          f"{separation['min_gap_ms_all_detected']}ms")
    print("\n④ 自己弹的琴声（衰减正弦）会不会被当成敲击")
    print(f"琴声块 {self_tone['note_block_db']}dB（高出底噪 {self_tone['note_snr_db']}dB）；"
          f"只接分析器：起音处 {self_tone['analyzer_onsets_in_attack']} 个起音"
          f"（全曲共 {self_tone['analyzer_onsets_total']} 个）")
    print(f"加上融合层：自激窗口内补音 {self_tone['accepted_with_gate']} 个；"
          f"同一时刻的对照 {self_tone['accepted_control']} 个")
    print(f"\n写出 {OUT.relative_to(ROOT)}（{payload['elapsed_s']}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
