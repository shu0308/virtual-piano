"""`tools/night/tap_metrics.py` 的配对口径测试。

指标是给报告用的，口径必须先钉死：TP / 漏检 / 错键 / 误触各是什么、窗口多大。
这里用一份人造数据把四种情况各造一次，锁住语义。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.night.tap_metrics import _match  # noqa: E402

RECORDS = [
    {"kind": "label", "t": 1.00, "key_id": 12},
    {"kind": "event", "t": 1.02, "key_id": 12, "finger": "index", "depth_mm": 18.0},
    {"kind": "label", "t": 2.00, "key_id": 12},
    {"kind": "event", "t": 2.03, "key_id": 13, "finger": "index", "depth_mm": 17.0},
    {"kind": "event", "t": 3.60, "key_id": 7, "finger": "middle", "depth_mm": 9.0},
    {"kind": "label", "t": 5.00, "key_id": 9},
]


class MatchSemanticsTest(unittest.TestCase):
    def test_four_outcomes(self) -> None:
        labels, events, tp, wrong, missed, fp = _match(RECORDS)
        self.assertEqual(len(labels), 3)
        self.assertEqual(len(events), 3)
        self.assertEqual(len(tp), 1, msg="1.00s 的标注应被 1.02s 的同键事件接住")
        self.assertEqual(len(wrong), 1, msg="2.00s 的标注被 2.03s 接住但键号不同 → 错键")
        self.assertEqual(len(missed), 1, msg="5.00s 的标注没有事件 → 漏检")
        self.assertEqual(len(fp), 1, msg="3.60s 的事件没有标注 → 误触")

    def test_window_is_two_sided_and_inclusive(self) -> None:
        records = [
            {"kind": "label", "t": 1.0},
            {"kind": "event", "t": 1.24, "key_id": 12},
        ]
        _l, _e, tp, _w, missed, fp = _match(records, window=0.25)
        self.assertEqual((len(tp), len(missed), len(fp)), (1, 0, 0))
        _l, _e, tp, _w, missed, fp = _match(records, window=0.20)
        self.assertEqual((len(tp), len(missed), len(fp)), (0, 1, 1))

    def test_events_are_not_reused(self) -> None:
        records = [
            {"kind": "label", "t": 1.00},
            {"kind": "label", "t": 1.05},
            {"kind": "event", "t": 1.02, "key_id": 12},
        ]
        _l, _e, tp, _w, missed, fp = _match(records)
        self.assertEqual((len(tp), len(missed), len(fp)), (1, 1, 0))

    def test_json_payload_roundtrip(self) -> None:
        # 采集器写出来的就是这种结构，确保字段名对得上
        payload = json.loads(json.dumps({"created": "x", "records": RECORDS}))
        _l, _e, tp, wrong, missed, fp = _match(payload["records"])
        self.assertEqual((len(tp), len(wrong), len(missed), len(fp)), (1, 1, 1, 1))


if __name__ == "__main__":
    unittest.main()
