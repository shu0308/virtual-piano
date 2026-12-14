"""指尖黄色光圈的半径规则：必须随键宽缩放，否则小预览里会盖到邻键上。

为什么单独钉这一条：真机反馈"哪个手指落的时候有个黄圈圈，那个圈太大了，导致
光晕容易碰到琴键边缘，产生误判"。根因不是判定逻辑，而是**同一个 9px 光圈在
不同预览尺寸下的物理含义完全不同**——1280×720 时一个白键约 40px，460×252 时
只有 11px，9px 的圈加上 3px 线宽会横跨到相邻键。

这里只测纯函数 `focus_radius_px`（不渲染），渲染后的观感由 `render_pages` 出图。
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from scripts.vision_demo import (
    FOCUS_RADIUS_MAX,
    FOCUS_RADIUS_MIN,
    FOCUS_RADIUS_RATIO,
    focus_radius_px,
)


def geometry(*keys: tuple[int, float]) -> SimpleNamespace:
    """造一个最小 geometry：`(key_id, 键宽px)` → 矩形多边形。"""
    rows = [(kid, np.array([[0.0, 0.0], [width, 0.0], [width, 100.0], [0.0, 100.0]]),
             (width / 2.0, 50.0)) for kid, width in keys]
    return SimpleNamespace(keys=rows)


class FocusRadiusTest(unittest.TestCase):
    def test_narrow_key_gets_a_small_ring(self) -> None:
        """460px 宽的预览里白键约 11px：圈必须缩到 3~4px，不然就压到邻键。"""
        radius = focus_radius_px(geometry((7, 11.4)), 7)
        self.assertLessEqual(radius, 4, msg=f"11.4px 的键拿到了 {radius}px 的圈")
        self.assertGreaterEqual(radius, FOCUS_RADIUS_MIN)

    def test_wide_key_keeps_the_original_size(self) -> None:
        """1280px 预览里白键约 40px：仍是原来那档 9px，观感不变。"""
        self.assertEqual(focus_radius_px(geometry((7, 40.0)), 7), FOCUS_RADIUS_MAX)

    def test_radius_never_exceeds_a_third_of_the_key(self) -> None:
        """任何键宽下，圈都不超过键宽的 30%（含四舍五入的余量）。"""
        for width in (6.0, 9.0, 11.4, 18.0, 24.0, 40.0, 80.0, 200.0):
            radius = focus_radius_px(geometry((3, width)), 3)
            self.assertLessEqual(radius, max(FOCUS_RADIUS_MIN, width * FOCUS_RADIUS_RATIO + 0.5),
                                 msg=f"键宽 {width} 时圈半径 {radius} 超标")

    def test_ring_is_clamped_at_both_ends(self) -> None:
        self.assertEqual(focus_radius_px(geometry((0, 1.0)), 0), FOCUS_RADIUS_MIN)
        self.assertEqual(focus_radius_px(geometry((0, 1000.0)), 0), FOCUS_RADIUS_MAX)

    def test_unknown_key_falls_back_to_the_default(self) -> None:
        """拿不到键（没命中/没标定）时不要缩成看不见，退回默认值。"""
        self.assertEqual(focus_radius_px(geometry((1, 11.0)), None), FOCUS_RADIUS_MAX)
        self.assertEqual(focus_radius_px(geometry((1, 11.0)), 9), FOCUS_RADIUS_MAX)
        self.assertEqual(focus_radius_px(None, 1), FOCUS_RADIUS_MAX)

    def test_degenerate_polygon_does_not_divide_by_zero(self) -> None:
        flat = SimpleNamespace(keys=[(5, np.zeros((4, 2)), (0.0, 0.0))])
        self.assertEqual(focus_radius_px(flat, 5), FOCUS_RADIUS_MAX)


if __name__ == "__main__":
    unittest.main()
