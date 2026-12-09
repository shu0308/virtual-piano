# 来源：队友 B 分支 virtual-piano-main:/src/core/vision/fingertip_shadow.py，原样搬入、未改逻辑；
# P2 接入时需要适配，见 docs/teammate/README.md。
"""Conservative non-contact evidence from a bright gap before a fingertip shadow."""
import numpy as np


# Search away from the preceding joint, leaving the body of the finger behind.
ANGLES = np.deg2rad((-90, -60, -30, 0, 30, 60, 90))
COSINES = np.cos(ANGLES)
SINES = np.sin(ANGLES)


def has_separated_shadow(image, tip, joint, is_white_key):
    """True only for a bright paper gap and a distinct dark band on one white key."""
    height, width = image.shape[:2]
    tip, joint = np.asarray([tip[:2], joint[:2]], dtype=float) * (width, height)
    if not np.isfinite([tip, joint]).all():
        return False
    finger = tip - joint
    length = np.linalg.norm(finger)
    if length < 4:
        return False

    direction = finger / length
    normal = np.array([-direction[1], direction[0]])
    rays = COSINES[:, None] * direction + SINES[:, None] * normal
    sideways = np.column_stack((-rays[:, 1], rays[:, 0]))
    step = np.clip(length / 8, 1, 2.2)
    distances = np.arange(2, 13)
    points = tip + step * (rays[:, None, None, :] * distances[None, :, None, None]
                           + sideways[:, None, None, :] * np.array([-1, 0, 1])[None, None, :, None])
    pixels = np.rint(points).astype(int)
    valid = ((pixels >= 0) & (pixels < (width, height))).all(axis=(1, 2, 3))
    pixels = pixels[valid]
    colors = image[pixels[..., 1], pixels[..., 0]].astype(float)
    light = colors.mean(axis=-1)
    neutral = np.ptp(colors, axis=-1) <= 30
    for strip, brightness, gray in zip(pixels, light, neutral, strict=True):
        for start in (2, 3, 4, 5):
            gap = brightness[:start]
            shadow = brightness[start:start + 3]
            paper = float(np.median(gap))
            if (paper >= 155 and np.all(gap >= paper - 16)
                    and np.all(shadow >= paper * .40) and np.all(shadow <= paper - 28)
                    and np.all(gray[:start + 3])
                    and is_white_key(strip[:start + 3].reshape(-1, 2))):
                return True
    return False
