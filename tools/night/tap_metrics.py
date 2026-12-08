"""把 `collect_taps.py` 采集到的 JSON 算成指标：真阳性率、误触率、错键率。

口径（写进报告时照抄这一段）
--------------------------
- **真阳性 TP**：一次标注（你说"我敲了"）在 ±250ms 内存在一条事件，且键号一致；
- **错键 FP_key**：标注找到了事件但键号不同（说明"响了但弹错音"）；
- **漏检 FN**：标注在 ±250ms 内没有任何事件；
- **误触 FP**：没有任何标注在 ±250ms 内的事件（"没敲却响了"）；
- 真阳性率 = TP / 标注数，误触率 = FP / 事件总数，错键率 = FP_key / 事件总数。

用法::

    python -m tools.night.tap_metrics _output/taps_20261209-071500.json
    python -m tools.night.tap_metrics --latest
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WINDOW_S = 0.25


def _match(records: list[dict], window: float = WINDOW_S):
    labels = [r for r in records if r.get("kind") == "label"]
    events = [r for r in records if r.get("kind") == "event"]
    used_events: set[int] = set()
    true_positive = []
    wrong_key = []
    missed = []
    for label in labels:
        best, best_dt = None, None
        for index, event in enumerate(events):
            if index in used_events:
                continue
            delta = abs(float(event["t"]) - float(label["t"]))
            if delta <= window and (best_dt is None or delta < best_dt):
                best, best_dt = index, delta
        if best is None:
            missed.append(label)
            continue
        used_events.add(best)
        event = events[best]
        # 标注不带键号：用"事件键号"当作命中，错键另判（需要 --labels-with-key 的文件）
        if label.get("key_id") is not None and label["key_id"] != event["key_id"]:
            wrong_key.append((label, event))
        else:
            true_positive.append((label, event))
    false_positive = [event for index, event in enumerate(events) if index not in used_events]
    return labels, events, true_positive, wrong_key, missed, false_positive


def report(path: Path, window: float = WINDOW_S) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    labels, events, tp, wrong, missed, fp = _match(records, window)
    if not labels and not events:
        print("没有数据。")
        return 1
    recall = len(tp) / max(1, len(labels))
    fp_rate = len(fp) / max(1, len(events))
    wrong_rate = len(wrong) / max(1, len(events))
    print(f"文件：{path.name}    来源：{payload.get('source')}    "
          f"默认口径：{payload.get('config_depth_source')}")
    print(f"标注 {len(labels)} 次 · 事件 {len(events)} 个 · 窗口 ±{int(window * 1000)}ms")
    print("-" * 62)
    print(f"真阳性 TP        {len(tp):>4}    真阳性率 {recall:>6.1%}")
    print(f"漏检   FN        {len(missed):>4}    （标注没被任何事件接住）")
    print(f"错键   FP_key    {len(wrong):>4}    错键率 {wrong_rate:>6.1%}")
    print(f"误触   FP        {len(fp):>4}    误触率 {fp_rate:>6.1%}")
    if wrong:
        print("\n错键明细（标注时刻 → 事件键）：")
        for label, event in wrong[:10]:
            print(f"  t={label['t']:.2f}s  key={event['key_id']}  "
                  f"finger={event.get('finger')}  depth={event.get('depth_mm')}mm")
    if fp:
        print("\n误触明细（前 10 条）：")
        for event in fp[:10]:
            print(f"  t={event['t']:.2f}s  key={event['key_id']}  "
                  f"finger={event.get('finger')}  depth={event.get('depth_mm')}mm")
    depths = [float(event.get("depth_mm") or 0.0) for _, event in tp]
    if depths:
        depths.sort()
        print(f"\n命中事件的深度：中位数 {depths[len(depths) // 2]:.1f}mm，"
              f"最小 {depths[0]:.1f}mm，最大 {depths[-1]:.1f}mm")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--latest", action="store_true")
    parser.add_argument("--window", type=float, default=WINDOW_S)
    args = parser.parse_args()
    if args.latest or args.path is None:
        files = sorted((ROOT / "_output").glob("taps_*.json"))
        if not files:
            raise SystemExit("_output 下还没有 taps_*.json，先跑 collect_taps.py")
        args.path = files[-1]
    return report(args.path, args.window)


if __name__ == "__main__":
    raise SystemExit(main())
