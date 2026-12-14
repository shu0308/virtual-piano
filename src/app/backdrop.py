"""Prepare the full-window piano background independently of the game UI."""

from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

DEFAULT_IMAGE = Path(__file__).resolve().parents[2] / "assets" / "piano-background.jpg"


class PianoBackdrop:
    def __init__(self, path: Path = DEFAULT_IMAGE):
        self.image = None
        self.size = None
        self.cached = None
        try:
            with Image.open(path) as source:
                self.image = ImageOps.exif_transpose(source).convert("RGB")
        except OSError:
            return
        self.image.thumbnail((1920, 1200), Image.Resampling.LANCZOS)
        self.image = ImageEnhance.Brightness(self.image).enhance(.58)

    def for_size(self, width: int, height: int) -> Image.Image | None:
        if self.image is None or width < 2 or height < 2:
            return None
        size = (width, height)
        if size == self.size:
            return self.cached

        self.cached = ImageOps.fit(self.image, size, Image.Resampling.LANCZOS)
        self.size = size
        return self.cached
