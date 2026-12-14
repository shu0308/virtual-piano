"""Resolve key IDs in the coordinate system of the printed keyboard."""

from dataclasses import dataclass

# 边缘容忍的上界（毫米）。它不是审美值：
# - 一把白键宽 23.5mm（`keybed_mm` 363.5mm / 15 把白键），3mm 只有 1/8 键宽，
#   夹过去的点绝不会跨到隔一个的键上；
# - 实测（`_output/thumb_study.json`，915 帧）拇指落在键床外时的“到键床距离”
#   分档是 30+mm:447 帧 / 10-30:17 / 5-10:6 / 2-5:3 / ≤2mm:0 —— 2mm 以内一帧都没有。
#   也就是说真实的“差一点点”最多出现在 2~5mm 这一档，3mm 刚好是不越权又有用的上限；
# - 再大就开始把“手在键盘前面晃”判成敲键了，而那正是最坏的误判方向。
MAX_KEY_EDGE_MM = 3.0


@dataclass(frozen=True)
class KeyRegion:
    key_id: int
    left: float
    right: float
    bottom: float
    black: bool


class KeyboardLayout:
    def __init__(self, paper: dict):
        self.left, self.top, self.right, self.bottom = paper["keybed_mm"]
        white_ids = paper["white_key_ids"]
        step = (self.right - self.left) / len(white_ids)
        half_width = step * paper["black_key_width_ratio"] / 2
        black_bottom = self.top + (self.bottom - self.top) * paper["black_key_height_ratio"]
        self.white_keys = [
            KeyRegion(key, self.left + i * step, self.left + (i + 1) * step, self.bottom, False)
            for i, key in enumerate(white_ids)
        ]
        self.black_keys = [
            KeyRegion(key, self.left + i * step - half_width,
                      self.left + i * step + half_width, black_bottom, True)
            for i, key in enumerate(paper["black_key_ids_by_gap"], 1)
            if key is not None
        ]

    def key_at(self, point_mm: tuple[float, float] | None) -> int | None:
        """Return the key below a calibrated fingertip, or None if it is absent."""
        if point_mm is None:
            return None
        x, y = point_mm
        for key in (*self.black_keys, *self.white_keys):
            if key.left <= x < key.right and self.top <= y < key.bottom:
                return key.key_id
        return None

    def key_at_stable(self, point_mm: tuple[float, float] | None,
                      last_key_id: int | None = None,
                      hysteresis_mm: float = 3.0,
                      edge_mm: float = 0.0) -> int | None:
        """带滞回的键位命中，专门给“手指落在哪个键”用。

        为什么不能直接复用 key_at：
        - 黑键是压在白键上面的，白键多边形覆盖整列（含黑键区域）。
          如果先判“是否还在上一个白键的扩展范围内”，手指就永远切不到黑键。
        - 指尖在键缝上抖 1~2mm 时，严格边界会左右反复横跳，一次按压被拆成两个键。

        规则（按优先级）：
        1. 严格落在黑键上 → 黑键（黑键区域无歧义，最高优先级）；
        2. 上一个键是黑键且还没离开其外扩 hysteresis_mm → 保持黑键；
        3. 严格落在白键上 → 若上一个键也是白键且仍在它的外扩范围内，保持旧键；
        4. 否则用严格命中的白键；
        5. 完全在键床外 → 只有仍在上一个键的外扩范围内才保持，否则 None。
        这样既不会卡在黑键/白键切换上，又能压住键缝抖动。

        `edge_mm`（**默认 0 = 完全等价于改动前**）是有界的边缘容忍：
        点落在键床外、但离键床**四个方向都在 `edge_mm` 以内**时，先把点夹回键床
        （夹到最近的那条边），再走上面 1~5 的规则。

        为什么要“有界”而不是直接把点夹进来：没有上界的话，指尖在画面任何位置都会被
        投成某个键，等于把“手根本不在琴键上”判成敲键——那是最坏的误判方向。
        上界取 3mm（见 `MAX_KEY_EDGE_MM`），理由与实测见
        `docs/NIGHT_SHIFT_20261208.md` §28。
        """
        if point_mm is None:
            return None
        x, y = point_mm
        limit = max(0.0, float(edge_mm))
        if limit > 0.0:
            dx = max(self.left - x, 0.0, x - self.right)
            dy = max(self.top - y, 0.0, y - self.bottom)
            if (dx > 0.0 or dy > 0.0) and dx <= limit and dy <= limit:
                # 右/下边界是开区间（`x < right` / `y < bottom`），夹到边界上会落成“越界”，
                # 所以退一点点进去，否则右侧出界的点永远救不回来。
                x = min(max(x, self.left), self.right - 1e-9)
                y = min(max(y, self.top), self.bottom - 1e-9)
        margin = max(0.0, float(hysteresis_mm))

        # 1) 黑键严格命中
        for key in self.black_keys:
            if key.left <= x < key.right and self.top <= y < key.bottom:
                return key.key_id
        # 2) 上一个黑键的滞回
        last = self._region(last_key_id)
        if last is not None and last.black and self._expanded(last, x, y, margin):
            return last.key_id
        # 3) 白键严格命中 + 白键之间的滞回
        if self.top <= y < self.bottom:
            for key in self.white_keys:
                if key.left <= x < key.right:
                    if last is not None and not last.black and self._expanded(last, x, y, margin):
                        return last.key_id
                    return key.key_id
        # 4) 键床外：只允许沿上一个键的边缘短暂保持
        if last is not None and self._expanded(last, x, y, margin):
            return last.key_id
        return None

    def _region(self, key_id: int | None) -> KeyRegion | None:
        if key_id is None:
            return None
        for key in (*self.black_keys, *self.white_keys):
            if key.key_id == key_id:
                return key
        return None

    def _expanded(self, key: KeyRegion, x: float, y: float, margin: float) -> bool:
        return key.left - margin <= x < key.right + margin and \
            self.top - margin <= y < key.bottom + margin
