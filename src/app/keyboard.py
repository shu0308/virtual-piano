"""Resolve key IDs in the coordinate system of the printed keyboard."""

from dataclasses import dataclass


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
                      hysteresis_mm: float = 3.0) -> int | None:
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
        """
        if point_mm is None:
            return None
        x, y = point_mm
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
