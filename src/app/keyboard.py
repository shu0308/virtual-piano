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
