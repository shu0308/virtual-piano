"""Measure camera capture throughput independently of hand tracking."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2


def measure(camera: dict, index: int, seconds: float, fallback: bool) -> int:
    width = camera["fallback_width" if fallback else "width"]
    height = camera["fallback_height" if fallback else "height"]
    target = camera["target_fps"]
    device = cv2.VideoCapture(index)
    try:
        if not device.isOpened():
            print(f"Could not open camera {index}. Check the index and camera access.")
            return 2

        device.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        device.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        device.set(cv2.CAP_PROP_FPS, target)

        for _ in range(5):
            ok, frame = device.read()
            if not ok or frame is None:
                print(f"Camera {index} opened but did not return a frame.")
                return 2

        frames = 0
        failed_reads = 0
        consecutive_failures = 0
        actual_height, actual_width = frame.shape[:2]
        start = perf_counter()
        elapsed = 0.0
        while elapsed < seconds:
            ok, frame = device.read()
            if ok and frame is not None:
                frames += 1
                consecutive_failures = 0
                actual_height, actual_width = frame.shape[:2]
            else:
                failed_reads += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    print("Camera stopped returning frames.")
                    return 2
            elapsed = perf_counter() - start

        fps = frames / elapsed
        print(f"Requested: {width}x{height} @ {target} FPS")
        print(f"Actual: {actual_width}x{actual_height}")
        print(f"Driver FPS: {device.get(cv2.CAP_PROP_FPS):.2f}")
        print(f"Measured: {fps:.2f} FPS ({frames} frames / {elapsed:.2f} s)")
        print(f"Failed reads: {failed_reads}")
        if (actual_width, actual_height) != (width, height) or fps < target:
            print("Capture target not met.")
            return 1
        print("Capture target met.")
        return 0
    finally:
        device.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/dev.json"))
    parser.add_argument("--camera", type=int, help="Override the configured camera index")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--fallback", action="store_true", help="Use the fallback resolution")
    args = parser.parse_args()
    if not 0.1 <= args.seconds <= 300:
        parser.error("--seconds must be between 0.1 and 300")

    camera = json.loads(args.config.read_text(encoding="utf-8"))["camera"]
    index = camera["index"] if args.camera is None else args.camera
    return measure(camera, index, args.seconds, args.fallback)


if __name__ == "__main__":
    raise SystemExit(main())
