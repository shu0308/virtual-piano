"""Track hands in a camera stream with the MediaPipe Hand Landmarker Tasks API."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from src.core.types import Hand, Landmark

MODEL_PATH = Path("models/hand_landmarker.task")


def mirror_hands(hands: list[Hand]) -> list[Hand]:
    """Return ``hands`` with "Left" and "Right" handedness swapped."""
    swapped: list[Hand] = []
    for hand in hands:
        handedness = {"Left": "Right", "Right": "Left"}.get(hand.handedness, hand.handedness)
        swapped.append(Hand(hand.landmarks, handedness, hand.visibility))
    return swapped


class HandTracker:
    """Detect up to two hands per frame with the MediaPipe Hand Landmarker."""

    def __init__(
        self,
        model_path=MODEL_PATH,
        num_hands=2,
        min_detection=0.5,
        min_presence=0.5,
        min_tracking=0.5,
    ):
        self.model_path = Path(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr, timestamp_ms, mirror=False) -> list[Hand]:
        """Return the detected hands with normalized landmarks and handedness.

        ``mirror=True`` swaps "Left" and "Right" so the result matches what the
        player sees in a mirrored preview.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, int(timestamp_ms))

        hands: list[Hand] = []
        for index, hand_landmarks in enumerate(result.hand_landmarks or []):
            landmarks = [Landmark(p.x, p.y, p.z) for p in hand_landmarks]
            handedness = "Right"
            if result.handedness and index < len(result.handedness):
                handedness = result.handedness[index][0].category_name
            hands.append(Hand(landmarks, handedness, 1.0))
        return mirror_hands(hands) if mirror else hands

    def close(self) -> None:
        """Release the underlying MediaPipe task."""
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class Smoother:
    """Exponential moving average over landmark coordinates.

    State is keyed by ``(hand index, landmark index)`` so each hand keeps its
    own history, and a hand that reappears at a new index starts from the raw
    value instead of a stale one.
    """

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self._previous: dict[tuple[int, int], tuple[float, float, float]] = {}
        self._count: int | None = None

    def apply(self, hands) -> list[Hand]:
        """Return a smoothed copy of ``hands``, preserving their shape."""
        if len(hands) != self._count:
            # The number of hands changed, so index positions no longer refer
            # to the same hands; restart every index from the raw values.
            self._previous.clear()
            self._count = len(hands)
        smoothed: list[Hand] = []
        for hand_index, hand in enumerate(hands):
            points: list[Landmark] = []
            for landmark_index, landmark in enumerate(hand.landmarks):
                key = (hand_index, landmark_index)
                previous = self._previous.get(key)
                if previous is None:
                    x, y, z = landmark.x, landmark.y, landmark.z
                else:
                    px, py, pz = previous
                    x = self.alpha * landmark.x + (1.0 - self.alpha) * px
                    y = self.alpha * landmark.y + (1.0 - self.alpha) * py
                    z = self.alpha * landmark.z + (1.0 - self.alpha) * pz
                self._previous[key] = (x, y, z)
                points.append(Landmark(x, y, z))
            smoothed.append(Hand(points, hand.handedness, hand.visibility))
        return smoothed

    def reset(self) -> None:
        """Forget all history so the next sample passes through unchanged."""
        self._previous.clear()


class DropoutFilter:
    """Hold the last seen hands across brief detection dropouts."""

    def __init__(self, max_gap_s=0.5):
        self.max_gap_s = max_gap_s
        self._last_hands: list[Hand] | None = None
        self._last_ts: float | None = None

    def feed(self, hands, ts) -> tuple[list[Hand], bool]:
        """Return ``(hands_to_use, stale)`` for a frame at time ``ts``.

        Frames that carry hands are returned as-is. Empty frames fall back to
        the last seen hands, flagged ``stale`` once ``max_gap_s`` has elapsed.
        """
        if hands:
            self._last_hands = hands
            self._last_ts = ts
            return hands, False
        if self._last_hands is None:
            return [], False
        stale = ts - self._last_ts > self.max_gap_s
        return self._last_hands, stale

    def reset(self) -> None:
        """Forget the last held hands."""
        self._last_hands = None
        self._last_ts = None


def run(camera: int, seconds: float, mirror: bool, model: Path) -> int:
    """Measure hand tracking throughput from a live camera. Exit 0/2."""
    if not model.exists():
        print(f"Model not found: {model}")
        return 2
    try:
        tracker = HandTracker(model_path=model)
    except Exception as exc:  # pragma: no cover - depends on a corrupt model
        print(f"Could not load the hand model: {exc}")
        return 2

    device = cv2.VideoCapture(camera)
    if not device.isOpened():
        print(f"Could not open camera {camera}. Check the index and camera access.")
        tracker.close()
        return 2

    frames = 0
    frames_with_hand = 0
    max_hands = 0
    landmark_counts: list[int] = []
    start = perf_counter()
    elapsed = 0.0
    try:
        while elapsed < seconds:
            ok, frame = device.read()
            if not ok or frame is None:
                print(f"Camera {camera} opened but did not return a frame.")
                return 2
            timestamp_ms = int((perf_counter() - start) * 1000)
            hands = tracker.detect(frame, timestamp_ms, mirror=mirror)
            frames += 1
            if hands:
                frames_with_hand += 1
                max_hands = max(max_hands, len(hands))
                landmark_counts.extend(len(hand.landmarks) for hand in hands)
            elapsed = perf_counter() - start
    finally:
        tracker.close()
        device.release()

    fps = frames / elapsed if elapsed > 0 else 0.0
    print(f"Measured: {fps:.2f} FPS ({frames} frames / {elapsed:.2f} s)")
    print(f"Frames with a hand: {frames_with_hand}")
    print(f"Max hands seen: {max_hands}")
    if landmark_counts:
        print(f"Landmarks per hand: {sum(landmark_counts) / len(landmark_counts):.1f}")
    else:
        print("Landmarks per hand: n/a")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--mirror", action="store_true", help="Mirror handedness for a preview")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    if not 0.1 <= args.seconds <= 300:
        parser.error("--seconds must be between 0.1 and 300")
    return run(args.camera, args.seconds, args.mirror, args.model)


if __name__ == "__main__":
    raise SystemExit(main())
