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
        self._predict = lambda batch: model(batch, training=False)

    @classmethod
    def load(cls, path):
        import tensorflow as tf
        from tensorflow.keras.models import load_model

        classifier = cls(load_model(str(path), compile=False))
        # Trace once at startup, not on the first light tap or a new chord size.
        classifier._predict = tf.function(
            classifier._predict, input_signature=[tf.TensorSpec([None, 40, 40, 3], tf.float32)]
        )
        classifier._predict(tf.zeros([1, 40, 40, 3]))
        return classifier

    def touch_probabilities(self, crops):
        # Upstream predicts the alphabetical class index: touched=0, untouched=1.
        batch = np.asarray(crops, dtype=np.float32) / 255.0
        untouched = np.asarray(self._predict(batch)).reshape(-1)
        if untouched.shape != (len(batch),) or not np.isfinite(untouched).all():
            raise ValueError("Invalid Paper-Piano classifier output")
        return 1.0 - np.clip(untouched, 0.0, 1.0)
