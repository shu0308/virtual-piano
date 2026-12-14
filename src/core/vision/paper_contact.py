"""Paper-Piano 40x40 BGR classifier. Only numeric Keras weights are shipped."""
from pathlib import Path
from time import perf_counter

import numpy as np

MODELS = Path(__file__).resolve().parents[3] / "models"


class ContactCNN:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as weights:
            self.layers = [(weights[f"w{i}"], weights[f"b{i}"]) for i in range(5)]
        self.score(np.zeros((40, 40, 3), dtype=np.uint8))

    def score(self, crop):
        x = crop.astype(np.float32) / 255
        for w, b in self.layers[:2]:
            # Keras: valid 3x3 convolution, ReLU, then 2x2 max pooling.
            windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(0, 1))
            h, width = windows.shape[:2]
            patches = windows.transpose(0, 1, 3, 4, 2).reshape(-1, w.shape[0])
            y = (patches @ w + b).reshape(h, width, -1)
            x = np.maximum.reduce([y[r:h//2*2:2, c:width//2*2:2]
                                   for r in range(2) for c in range(2)])
            np.maximum(x, 0, out=x)
        x = x.ravel()
        for w, b in self.layers[2:4]:
            x = np.maximum(x @ w + b, 0)
        w, b = self.layers[-1]
        logit = (x @ w + b).item()
        if not np.isfinite(logit):
            raise ValueError("Invalid contact score")
        # Training labels: touched=0, untouched=1.
        return float(1 / (1 + np.exp(np.clip(logit, -80, 80))))


class ContactAssist:
    """One instance per camera. No camera images are cached or written."""
    def __init__(self, enabled=True, directory=MODELS):
        self.nets = {}
        self.last_ms = None
        self.last_score = None
        self.count = 0
        self.enabled = enabled
        if enabled:
            for group, name in (("thumb", "touch_detection_model.npz"),
                                ("other", "before-thumb-20261214.npz")):
                try:
                    self.nets[group] = ContactCNN(directory / name)
                except Exception as exc:
                    print(f"[contact] {name}: {exc}", flush=True)

    @property
    def status(self):
        if not self.enabled:
            return "已关闭"
        if len(self.nets) == 2:
            return "五指已加载"
        if not self.nets:
            return "规则模式"
        return "仅拇指" if "thumb" in self.nets else "拇指除外"

    def confirms(self, image, finger, tip, mirrored=False):
        group = "thumb" if finger == "thumb" else "other"
        net = self.nets.get(group)
        if net is None or not np.isfinite([tip.x, tip.y]).all():
            return False
        height, width = image.shape[:2]
        x = int((1 - tip.x if mirrored else tip.x) * width)
        y = int(tip.y * height)
        if not (20 <= x <= width - 20 and 20 <= y <= height - 20):
            return False
        crop = image[y-20:y+20, x-20:x+20]
        # 遮挡镜头产生的纯黑块也可能得到高分，不能作为接触证据。
        if np.ptp(crop) < 12:
            return False
        start = perf_counter()
        try:
            self.last_score = net.score(crop)
        except Exception as exc:
            del self.nets[group]
            self.last_score = self.last_ms = None
            print(f"[contact] {group}: {exc}", flush=True)
            return False
        self.count += 1
        self.last_ms = (perf_counter() - start) * 1000
        return self.last_score >= .60
