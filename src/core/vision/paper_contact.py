# 来源：队友 B 分支 virtual-piano-main:/src/core/vision/paper_contact.py，原样搬入、未改逻辑；
# 说明见 docs/teammate/README.md。顶层只依赖 numpy，TensorFlow 在 load() 里延迟导入。
"""Paper-Piano's 40×40 fingertip CNN input and H5 inference adapter."""
from pathlib import Path

import numpy as np

MODEL_PATH = Path("models/touch_detection_model.h5")
CROP_SIZE = 40


def fingertip_crop(image, point):
    """Crop unannotated BGR pixels using MediaPipe's normalized coordinates."""
    height, width = image.shape[:2]
    if not np.isfinite(point[:2]).all():
        return None
    x, y = int(point[0] * width), int(point[1] * height)
    half = CROP_SIZE // 2
    if not (half <= x <= width - half and half <= y <= height - half):
        return None
    return image[y - half:y + half, x - half:x + half]


class PaperContactClassifier:
    def __init__(self, model):
        if model.input_shape[1:] != (40, 40, 3) or model.output_shape[1:] != (1,):
            raise ValueError("Expected a Paper-Piano 40×40×3 binary classifier")
        self.model = model

    @classmethod
    def load(cls, path):
        from tensorflow.keras.models import load_model

        return cls(load_model(str(path), compile=False))

    def touch_probabilities(self, crops):
        # Upstream predicts the alphabetical class index: touched=0, untouched=1.
        batch = np.asarray(crops, dtype=np.float32) / 255.0
        untouched = np.asarray(self.model(batch, training=False)).reshape(-1)
        if untouched.shape != (len(batch),) or not np.isfinite(untouched).all():
            raise ValueError("Invalid Paper-Piano classifier output")
        return 1.0 - np.clip(untouched, 0.0, 1.0)
