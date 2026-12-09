# 来源：队友 B 分支 virtual-piano-main:/scripts/train_paper_contact.py，原样搬入；用他们的 src API 写的，
# 不保证在本仓库能跑（说明见 docs/teammate/README.md）。
"""Collect fingertip images and train the Paper-Piano contact CNN."""
import argparse
from pathlib import Path
import sys
from time import monotonic
from uuid import uuid4

import cv2

from src.core.vision import CameraCapture, HandTracker
from src.core.vision.paper_contact import CROP_SIZE, MODEL_PATH, fingertip_crop
from src.core.vision.schema import FINGER_TIPS


def collect(args):
    classes = {"touched": args.data / "touched", "untouched": args.data / "untouched"}
    for folder in classes.values():
        folder.mkdir(parents=True, exist_ok=True)
    counts = dict.fromkeys(classes, 0)
    label = None
    countdown = stop_at = next_sample = monotonic()
    last_frame = monotonic()
    window = "Paper-Piano training capture"
    buttons = (("T: Touch", ord("t")), ("H: Hover", ord("h")), ("Q: Exit", ord("q")))
    clicked = None

    def click(event, x, y, _flags, _data):
        nonlocal clicked
        if event == cv2.EVENT_LBUTTONUP and 66 <= y < 98:
            for index, (_, key) in enumerate(buttons):
                left = 10 + 110 * index
                if left <= x < left + 102:
                    clicked = key
                    break

    try:
        with CameraCapture(index=args.camera, mirror=False) as source, HandTracker(
            model_path=Path("models/hand_landmarker.task"), num_hands=2, mirror=False
        ) as tracker:
            cv2.namedWindow(window)
            cv2.setMouseCallback(window, click)
            while True:
                item = source.read(timeout=.15)
                if item is None:
                    if monotonic() - last_frame > 3:
                        raise RuntimeError("No frames received from the camera")
                    continue
                image, ts = item
                last_frame = now = monotonic()
                detected = tracker.detect(image, ts)
                hands = detected if len(detected) == 1 else ()
                preview = image.copy()
                tracking = "Show one hand"
                if len(detected) > 1:
                    tracking = "Move the other hand out of frame"
                if label and now >= stop_at:
                    label = None
                for hand in hands:
                    point = hand.tip(args.finger)
                    crop = fingertip_crop(image, point)
                    if crop is None:
                        tracking = "Move fingertip away from camera frame edge"
                        continue
                    tracking = "Fingertip detected"
                    x, y = int(point[0] * image.shape[1]), int(point[1] * image.shape[0])
                    half = CROP_SIZE // 2
                    cv2.rectangle(preview, (x - half, y - half), (x + half, y + half), (0, 200, 255), 2)
                    if label and now >= countdown and now >= next_sample:
                        ok, png = cv2.imencode(".png", crop)
                        if not ok:
                            raise RuntimeError("Unable to encode the fingertip crop")
                        (classes[label] / f"{uuid4().hex}.png").write_bytes(png.tobytes())
                        counts[label] += 1
                if label and now >= countdown and now >= next_sample:
                    next_sample = now + .10
                status = "One hand only | T: touch  H: hover  Q: quit"
                if label:
                    status = f"{label}: " + (f"starts in {countdown - now:.1f}s" if now < countdown
                                             else f"recording {stop_at - now:.1f}s")
                cv2.putText(preview, status, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 200, 255), 2)
                cv2.putText(preview, f"Touch {counts['touched']}   Hover {counts['untouched']}",
                            (10, 54), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 200, 255), 2)
                for index, (caption, _) in enumerate(buttons):
                    left = 10 + 110 * index
                    cv2.rectangle(preview, (left, 66), (left + 102, 98), (35, 35, 35), -1)
                    cv2.putText(preview, caption, (left + 5, 88), cv2.FONT_HERSHEY_SIMPLEX,
                                .5, (255, 255, 255), 1)
                cv2.putText(preview, tracking, (10, 122), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (0, 200, 255), 2)
                cv2.imshow(window, preview)
                key = cv2.waitKey(1) & 0xff
                if clicked is not None:
                    key, clicked = clicked, None
                if ord("A") <= key <= ord("Z"):
                    key += ord("a") - ord("A")
                if key in (ord("q"), 27) or cv2.getWindowProperty(
                    window, cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
                if key in (ord("t"), ord("h")):
                    label = "touched" if key == ord("t") else "untouched"
                    countdown = next_sample = now + 3
                    stop_at = countdown + args.seconds
    finally:
        cv2.destroyAllWindows()
    print(counts)


def train(args):
    classes = ["touched", "untouched"]
    for name in classes:
        if not any((args.data / name).glob("*.png")):
            raise SystemExit(f"No PNG samples in {args.data / name}. Run collect first.")
    try:
        from tensorflow import keras
    except ModuleNotFoundError as exc:
        if exc.name != "tensorflow":
            raise
        raise SystemExit(
            'TensorFlow is required for training. Install it in this Python environment with '
            f'& "{sys.executable}" -m pip install "tensorflow>=2.20,<3"'
        ) from None
    dataset = keras.utils.image_dataset_from_directory(
        args.data, class_names=classes, image_size=(CROP_SIZE, CROP_SIZE), batch_size=32, seed=42,
    )
    # Match the adapter at inference time: H5 receives normalized BGR pixels.
    dataset = dataset.map(lambda images, labels: (images[..., ::-1] / 255.0, labels))
    layers = keras.layers
    # Architecture adapted from Mayuresh1611/Paper-Piano, src/train_model.py (MIT).
    model = keras.Sequential([
        keras.Input((CROP_SIZE, CROP_SIZE, 3)),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"),
        layers.Dense(256, activation="relu"), layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.fit(dataset, epochs=args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.stem}-{uuid4().hex}.h5")
    try:
        model.save(temporary)
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Saved {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    capture = actions.add_parser("collect")
    capture.add_argument("--camera", type=int, default=0)
    capture.add_argument("--finger", choices=tuple(FINGER_TIPS), default="index")
    capture.add_argument("--seconds", type=float, default=5)
    capture.set_defaults(run=collect)
    fit = actions.add_parser("train")
    fit.add_argument("--epochs", type=int, default=23)
    fit.add_argument("--output", type=Path, default=MODEL_PATH)
    fit.set_defaults(run=train)
    for command in (capture, fit):
        command.add_argument("--data", type=Path, default=Path("models/contact_samples"))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
