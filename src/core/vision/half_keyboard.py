"""把“只有同侧两颗角标”变成可用但受限的模式：只信任靠近角标的那一半**键床区域**。

依据（`tools/night/partial_calib_study.py`）：同侧两角标的误差沿“离角标行”的方向线性放大
（45° 下靠近角标那一排 1.26mm、另一排 4.84mm）。注意这是**每根琴键沿长度方向**的差异，
不是“某几个键更准”——所以限制的是一条横向带（y 区间），不是一组 key_id。
"""

from __future__ import annotations


def trusted_band_mm(paper: dict, marker_ids) -> tuple[float, float] | None:
    """返回可信触键带 (y0, y1)；角标跨两侧或数据不足时返回 None（表示不限制）。

    角标在纸上半部 → 信任键床上半段；在下半部 → 信任下半段。
    """
    left, top, right, bottom = (float(v) for v in paper["keybed_mm"])
    centers = {int(k): v for k, v in paper["marker_centers_mm"].items()}
    ys = [float(centers[int(i)][1]) for i in marker_ids if int(i) in centers]
    if len(ys) < 2:
        return None
    spread = max(ys) - min(ys)
    # 角标分处上下两侧（跨度超过键床高度的 60%）说明不是"同侧"，不限制
    if spread > (bottom - top) * 0.6:
        return None
    mid = (top + bottom) / 2.0
    if sum(ys) / len(ys) < mid:
        return (top, mid)
    return (mid, bottom)


def band_from_meta(meta: dict | None) -> tuple[float, float] | None:
    """从 `Calibration.meta['partial']` 里取可信带；没有就返回 None（不限制）。"""
    if not meta:
        return None
    partial = meta.get("partial") or {}
    band = partial.get("trusted_band_mm")
    if not band or len(band) != 2:
        return None
    y0, y1 = float(band[0]), float(band[1])
    return (min(y0, y1), max(y0, y1))
