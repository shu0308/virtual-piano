"""离线评估"跟着节拍器敲"这个偏移估计器：四组问题，结果写 `_output/latency_study.json`。

不开窗口、不开声卡、不接摄像头：这里评估的是 `src/core/latency.py` 里的纯函数，
输入是合成的"敲击时刻"，所以每一组都有**已知真值**、都能固定种子复现。

四组问题（每组 200 次试验）：

1. **回收精度**：注入已知系统延迟 0/10/30/60/120ms，看估回来差多少。
   这是最基本的一条——估不准，界面上的"已对齐"就是骗人。
2. **人类抖动**：真实延迟固定 40ms，叠 σ=20/40/60ms 的高斯抖动。
   人手对节拍的抖动才是现场的主要噪声，这一组回答"抖到什么程度就不能用了"。
3. **离群鲁棒性**：正确敲击里混进 20%/40% 随机时刻的误触，对比
   "用均值"与"用中位数+MAD"两种估计。0% 那一行是同一条件下的对照。
4. **少样本**：只给 3/4/5 下时，估计器必须返回 low + 中文原因，而不是编个数字。

另附一项**离散度标定**：`spread_ms` 用的是样本 MAD（`MAD * 1.4826`），样本只有
8 下时它系统性偏小。这项把"n 下样本 MAD / 真实 σ"实测出来，可信度阈值
（25ms / 55ms）就是按这个比值换算定的。

用法::

    python -m tools.night.latency_study      # → _output/latency_study.json
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import numpy as np

from src.core.latency import (
    CLICKS, INTERVAL_MS, MAD_TO_SIGMA, MIN_TAPS, estimate_offset, nearest_residuals,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "_output"
SEED = 20261210
TRIALS = 200
BASE_DELAY_MS = 40.0     # 第 2~4 组用的"真实系统延迟"
CLEAN_SIGMA_MS = 10.0    # 第 1、3 组的人手抖动：手很稳的玩家，突出被测因素本身
GRID_START_MS = 1000.0   # 随便取，只要远离 0（真实时钟不会从 0 开始）


def _grid(clicks: int = CLICKS, interval_ms: float = INTERVAL_MS) -> list[float]:
    return [GRID_START_MS + index * interval_ms for index in range(clicks)]


def _taps(clicks, delay_ms: float, sigma_ms: float, rng) -> list[float]:
    """每拍一下，整体晚 delay_ms，再叠人手抖动。"""
    return [value + delay_ms + float(rng.normal(0.0, sigma_ms)) for value in clicks]


def _p95(values) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))]


def _stats(errors) -> dict:
    signed = list(errors)
    absolute = [abs(value) for value in signed]
    return {"bias_ms": round(mean(signed), 2),
            "mae_ms": round(mean(absolute), 2),
            "p95_ms": round(_p95(absolute), 2)}


def _confidence_mix(estimates) -> dict:
    mix = {"high": 0, "ok": 0, "low": 0}
    for estimate in estimates:
        mix[estimate.confidence] += 1
    return mix


# ---------------------------------------------------------------------------
# ① 回收精度
# ---------------------------------------------------------------------------

def recovery_study(rng) -> list[dict]:
    clicks = _grid()
    rows = []
    for delay in (0.0, 10.0, 30.0, 60.0, 120.0):
        estimates = [estimate_offset(_taps(clicks, delay, CLEAN_SIGMA_MS, rng), clicks)
                     for _ in range(TRIALS)]
        usable = [item for item in estimates if item.usable]
        errors = [item.offset_ms - delay for item in usable]
        spread = [item.spread_ms for item in usable]
        rows.append({
            "true_delay_ms": delay,
            "trials": TRIALS,
            "usable": len(usable),
            "confidence": _confidence_mix(estimates),
            **_stats(errors),
            "mean_spread_ms": round(mean(spread), 2) if spread else None,
        })
    return rows


# ---------------------------------------------------------------------------
# ② 人类抖动
# ---------------------------------------------------------------------------

def jitter_study(rng) -> list[dict]:
    clicks = _grid()
    rows = []
    for sigma in (20.0, 40.0, 60.0):
        estimates = [estimate_offset(_taps(clicks, BASE_DELAY_MS, sigma, rng), clicks)
                     for _ in range(TRIALS)]
        usable = [item for item in estimates if item.usable]
        errors = [item.offset_ms - BASE_DELAY_MS for item in usable]
        spread = [item.spread_ms for item in usable]
        rows.append({
            "true_delay_ms": BASE_DELAY_MS,
            "sigma_ms": sigma,
            "trials": TRIALS,
            "usable": len(usable),
            "confidence": _confidence_mix(estimates),
            **_stats(errors),
            "mean_spread_ms": round(mean(spread), 2) if spread else None,
        })
    return rows


# ---------------------------------------------------------------------------
# ③ 离群鲁棒性：均值 vs 中位数+MAD
# ---------------------------------------------------------------------------

def _false_taps(clicks, count: int, rng) -> list[float]:
    """误触：整段跨度内随机时刻（含首尾各半拍，模拟"多敲一下"和"抢拍"）。"""
    low = clicks[0] - INTERVAL_MS / 2.0
    high = clicks[-1] + INTERVAL_MS / 2.0
    return [float(value) for value in rng.uniform(low, high, size=count)]


def outlier_study(rng) -> list[dict]:
    clicks = _grid()
    rows = []
    for ratio in (0.0, 0.2, 0.4):
        count = round(len(clicks) * ratio)
        mean_errors, robust_errors = [], []
        robust_low = 0
        for _ in range(TRIALS):
            taps = _taps(clicks, BASE_DELAY_MS, CLEAN_SIGMA_MS, rng)
            taps += _false_taps(clicks, count, rng)
            # 朴素做法：同样只留窗内的残差，然后取均值。
            residuals = nearest_residuals(taps, clicks)
            if residuals:
                mean_errors.append(mean(residuals) - BASE_DELAY_MS)
            # 本项目的做法：中位数中心 + MAD 剔除离群。
            estimate = estimate_offset(taps, clicks)
            if estimate.usable:
                robust_errors.append(estimate.offset_ms - BASE_DELAY_MS)
            else:
                robust_low += 1
        rows.append({
            "false_ratio": ratio,
            "false_taps": count,
            "trials": TRIALS,
            "mean": _stats(mean_errors),
            "median_mad": _stats(robust_errors),
            "median_mad_low": robust_low,
        })
    return rows


# ---------------------------------------------------------------------------
# ④ 少样本
# ---------------------------------------------------------------------------

def few_sample_study(rng) -> list[dict]:
    clicks = _grid()
    rows = []
    for taps_count in (3, 4, 5):
        estimates = []
        for _ in range(TRIALS):
            taps = _taps(clicks[:taps_count], BASE_DELAY_MS, 20.0, rng)
            estimates.append(estimate_offset(taps, clicks))
        gave_number = sum(1 for item in estimates if item.offset_ms is not None)
        rows.append({
            "taps": taps_count,
            "min_taps": MIN_TAPS,
            "trials": TRIALS,
            "gave_number": gave_number,
            "confidence": _confidence_mix(estimates),
            "n_used": estimates[0].n_used,
            "reason": estimates[0].reason,
        })
    return rows


# ---------------------------------------------------------------------------
# 附：离散度标定（spread 用的是样本 MAD，小样本会偏小）
# ---------------------------------------------------------------------------

def spread_calibration(rng, sigma_ms: float = 60.0, draws: int = 4000) -> list[dict]:
    """实测"n 下样本 MAD × 1.4826"与真实 σ 的比值。

    ``estimate_offset`` 里的 spread 就是这个量。它的渐近值是 σ，但 n 只有 8 下时
    会明显偏小，可信度阈值（HIGH_SPREAD_MS / OK_SPREAD_MS）要按实测比值换算，
    不能拿阈值直接跟 σ 比。
    """
    rows = []
    for count in (8, 12, 20, 200):
        ratios = []
        for _ in range(draws):
            sample = rng.normal(0.0, sigma_ms, count)
            center = float(np.median(sample))
            mad = float(np.median(np.abs(sample - center))) * MAD_TO_SIGMA
            ratios.append(mad / sigma_ms)
        rows.append({"n": count, "draws": draws, "sigma_ms": sigma_ms,
                     "ratio": round(float(np.mean(ratios)), 3)})
    return rows


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _checks(recovery, jitter, outliers, few) -> dict:
    return {
        "recovery_bias_within_5ms": all(abs(row["bias_ms"]) <= 5.0 for row in recovery),
        "recovery_p95_within_12ms": all(row["p95_ms"] <= 12.0 for row in recovery),
        "jitter_bias_within_15ms": all(abs(row["bias_ms"]) <= 15.0 for row in jitter),
        "outlier_median_beats_mean": all(
            row["median_mad"]["mae_ms"] < 0.5 * row["mean"]["mae_ms"]
            for row in outliers if row["false_ratio"] > 0),
        "few_samples_give_no_number": all(row["gave_number"] == 0 for row in few),
    }


def main() -> int:
    rng = np.random.default_rng(SEED)
    print(f"种子 {SEED}，每组 {TRIALS} 次试验，节拍 {CLICKS} 下 / 间隔 {INTERVAL_MS:.0f}ms\n")

    recovery = recovery_study(rng)
    print(f"{'真实延迟ms':>10} {'偏差ms':>8} {'平均误差':>9} {'p95ms':>7} {'可用':>5} "
          f"{'抖动ms':>7}  可信度")
    for row in recovery:
        print(f"{row['true_delay_ms']:>10.0f} {row['bias_ms']:>8.2f} {row['mae_ms']:>9.2f} "
              f"{row['p95_ms']:>7.2f} {row['usable']:>5} {row['mean_spread_ms']:>7.2f}  "
              f"{row['confidence']}")

    jitter = jitter_study(rng)
    print(f"\n{'抖动σms':>8} {'偏差ms':>8} {'平均误差':>9} {'p95ms':>7} {'可用':>5} "
          f"{'估计抖动':>9}  可信度")
    for row in jitter:
        print(f"{row['sigma_ms']:>8.0f} {row['bias_ms']:>8.2f} {row['mae_ms']:>9.2f} "
              f"{row['p95_ms']:>7.2f} {row['usable']:>5} {row['mean_spread_ms']:>9.2f}  "
              f"{row['confidence']}")

    outliers = outlier_study(rng)
    print(f"\n{'误触比例':>8} {'方法':>10} {'偏差ms':>8} {'平均误差':>9} {'p95ms':>7}")
    for row in outliers:
        for name, key in (("均值", "mean"), ("中位数+MAD", "median_mad")):
            stats = row[key]
            print(f"{row['false_ratio']:>8.0%} {name:>10} {stats['bias_ms']:>8.2f} "
                  f"{stats['mae_ms']:>9.2f} {stats['p95_ms']:>7.2f}")
        if row["median_mad_low"]:
            print(f"{'':>8} {'':>10} 另有 {row['median_mad_low']} 次给出 low（不给数字）")

    few = few_sample_study(rng)
    print(f"\n{'只敲':>6} {'给出数字':>8}  可信度 / 原因")
    for row in few:
        print(f"{row['taps']:>6} {row['gave_number']:>8}  {row['confidence']} {row['reason']}")

    calibration = spread_calibration(rng)
    print(f"\n离散度标定（样本 MAD×1.4826 / 真实 σ，每组 4000 次抽样）")
    for row in calibration:
        print(f"  n={row['n']:>3}  比值 {row['ratio']:.3f}")

    checks = _checks(recovery, jitter, outliers, few)
    OUT.mkdir(exist_ok=True)
    payload = {
        "seed": SEED,
        "trials": TRIALS,
        "clicks": CLICKS,
        "interval_ms": INTERVAL_MS,
        "min_taps": MIN_TAPS,
        "recovery": recovery,
        "jitter": jitter,
        "outliers": outliers,
        "few_samples": few,
        "spread_calibration": calibration,
        "checks": checks,
    }
    (OUT / "latency_study.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    passed = sum(1 for value in checks.values() if value)
    print(f"\n结论检查 {passed}/{len(checks)} 通过："
          + "、".join(f"{name}={'OK' if value else '失败'}" for name, value in checks.items()))
    print(f"已写入 {OUT / 'latency_study.json'}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
