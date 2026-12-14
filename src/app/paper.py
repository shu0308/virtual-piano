"""Generate the printable A3 keyboard and its four calibration markers."""

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from src.app.keyboard import KeyboardLayout

DPI = 300


def pixels(mm: float) -> int:
    return round(mm * DPI / 25.4)


def generate(config: dict, output: Path) -> None:
    paper = config["keyboard_paper"]
    key_names = config["key_names"]
    image = Image.new("RGB", tuple(map(pixels, paper["page_mm"])), "white")
    draw = ImageDraw.Draw(image)
    title = ImageFont.load_default(size=pixels(9))
    label = ImageFont.load_default(size=pixels(6))

    dictionary = cv2.aruco.getPredefinedDictionary(
        getattr(cv2.aruco, paper["marker_dictionary"])
    )
    marker_size = pixels(paper["marker_size_mm"])
    for marker_id, (x, y) in paper["marker_centers_mm"].items():
        marker = cv2.aruco.generateImageMarker(dictionary, int(marker_id), marker_size)
        left, top = pixels(x) - marker_size // 2, pixels(y) - marker_size // 2
        image.paste(Image.fromarray(marker).convert("RGB"), (left, top))

    layout = KeyboardLayout(paper)
    left, top, right, bottom = layout.left, layout.top, layout.right, layout.bottom
    center = (left + right) / 2
    draw.text((pixels(center), pixels(33)), "VIRTUAL PIANO", font=title, fill="black", anchor="mm")
    draw.text((pixels(center), pixels(47)), "A3 landscape | Print at 100%", font=label, fill="black", anchor="mm")

    for key in layout.white_keys:
        draw.rectangle(
            (pixels(key.left), pixels(top), pixels(key.right), pixels(bottom)),
            outline="black",
            width=pixels(0.5),
        )
        draw.text((pixels((key.left + key.right) / 2), pixels(bottom - 10)),
                  key_names[key.key_id], fill="black", font=label, anchor="mm")

    for key in layout.black_keys:
        draw.rectangle(
            (pixels(key.left), pixels(top), pixels(key.right), pixels(key.bottom)),
            fill="black",
        )
        draw.text((pixels((key.left + key.right) / 2), pixels(key.bottom - 10)),
                  key_names[key.key_id], fill="white", font=label, anchor="mm")

    draw.text((pixels(center), pixels(263)), "Keep all four markers in view.",
              fill="black", font=label, anchor="mm")
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output, format="PDF", resolution=DPI, title="Virtual Piano A3 Keyboard")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/dev.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/keyboard-a3.pdf"))
    args = parser.parse_args()
    generate(json.loads(args.config.read_text(encoding="utf-8")), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
