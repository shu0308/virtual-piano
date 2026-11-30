"""Detect the four calibration markers and map paper millimetres to pixels.

The printed keyboard carries one DICT_4X4_50 ArUco marker in each corner. Their
centres (millimetres from the page's top-left) are listed in the config, so
detecting them yields the homography that maps paper coordinates to image
pixels and back.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

# Marker corner order: top-left, top-right, bottom-right, bottom-left, as
# offsets from the marker centre in units of half the marker size.
_OFFSETS = ((-1, -1), (1, -1), (1, 1), (-1, 1))


def detect_markers(frame: np.ndarray) -> dict[int, np.ndarray]:
    """Return ``{marker id: 4x2 corners}``, corners ordered TL, TR, BR, BL."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        cv2.aruco.DetectorParameters(),
    )
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    ids = np.asarray(ids).reshape(-1)
    return {int(ids[i]): corners[i].reshape(4, 2) for i in range(len(ids))}


def _centers(config: dict) -> dict[int, tuple[float, float]]:
    paper = config["keyboard_paper"]
    return {int(marker_id): tuple(center) for marker_id, center in paper["marker_centers_mm"].items()}


def _corner_points(config: dict, marker_id: int) -> np.ndarray:
    """Return the four millimetre corners of a marker as an (4, 2) array."""
    paper = config["keyboard_paper"]
    half = paper["marker_size_mm"] / 2.0
    cx, cy = _centers(config)[marker_id]
    return np.asarray([[cx + half * dx, cy + half * dy] for dx, dy in _OFFSETS], dtype=np.float64)


def _apply(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Map an (N, 2) array of points through a 3x3 homography."""
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    transformed = homogeneous @ homography.T
    return transformed[:, :2] / transformed[:, 2:3]


def compute_homography(config: dict, markers: dict[int, np.ndarray]) -> np.ndarray:
    """Fit the millimetres-to-pixels homography from every found marker corner.

    Raises :class:`ValueError` when fewer than one marker is available.
    """
    centers = _centers(config)
    source: list[list[float]] = []
    target: list[list[float]] = []
    for marker_id, corners in markers.items():
        if marker_id not in centers:
            continue
        source.extend(_corner_points(config, marker_id).tolist())
        target.extend(corners.tolist())
    if len(source) < 4:
        raise ValueError("at least one marker is required to compute a homography")
    homography, _ = cv2.findHomography(np.asarray(source), np.asarray(target))
    return homography


def paper_to_image(homography: np.ndarray, point_mm) -> tuple[float, float]:
    """Map a paper point in millimetres to image pixels."""
    x, y = _apply(homography, np.array([[point_mm[0], point_mm[1]]]))[0]
    return float(x), float(y)


def image_to_paper(homography: np.ndarray, point_px) -> tuple[float, float]:
    """Map an image point in pixels back to paper millimetres."""
    x, y = _apply(np.linalg.inv(homography), np.array([[point_px[0], point_px[1]]]))[0]
    return float(x), float(y)


def _key_geometry(config: dict) -> tuple[float, float, float, float, float, float]:
    """Return ``(left, top, right, bottom, white_width, black_bottom)``."""
    paper = config["keyboard_paper"]
    left, top, right, bottom = paper["keybed_mm"]
    white_width = (right - left) / len(paper["white_key_ids"])
    black_bottom = top + (bottom - top) * paper["black_key_height_ratio"]
    return left, top, right, bottom, white_width, black_bottom


def key_at(config: dict, point_mm) -> int | None:
    """Return the key id under a paper point in millimetres, or ``None``.

    Key ids range 0..11. Black keys take priority where their rectangles
    overlap the white keys beneath them, and points outside the keybed return
    ``None``.
    """
    paper = config["keyboard_paper"]
    left, top, right, bottom, white_width, black_bottom = _key_geometry(config)
    x, y = point_mm
    if not (left <= x <= right and top <= y <= bottom):
        return None

    black_half = white_width * paper["black_key_width_ratio"] / 2.0
    for gap, key_id in enumerate(paper["black_key_ids_by_gap"], start=1):
        if key_id is None:
            continue
        center = left + gap * white_width
        if center - black_half <= x <= center + black_half and top <= y <= black_bottom:
            return key_id

    for index, key_id in enumerate(paper["white_key_ids"]):
        x0 = left + index * white_width
        if x0 <= x <= x0 + white_width:
            return key_id
    return None


def reprojection_error(config: dict, markers: dict[int, np.ndarray], homography: np.ndarray) -> float:
    """Return the RMS reprojection error in pixels over every marker corner."""
    centers = _centers(config)
    squared, count = 0.0, 0
    for marker_id, corners in markers.items():
        if marker_id not in centers:
            continue
        delta = _apply(homography, _corner_points(config, marker_id)) - corners.reshape(4, 2)
        squared += float(np.sum(delta * delta))
        count += 4
    return 0.0 if count == 0 else float(np.sqrt(squared / count))


def _sample_points(config: dict) -> list[tuple[str, tuple[float, float]]]:
    left, top, right, bottom, white_width, black_bottom = _key_geometry(config)
    return [
        ("first white key centre", (left + white_width / 2.0, (top + bottom) / 2.0)),
        ("first black key centre", (left + white_width, (top + black_bottom) / 2.0)),
        ("above keybed", ((left + right) / 2.0, top - 20.0)),
    ]


def _write_preview(frame: np.ndarray, markers: dict[int, np.ndarray]) -> None:
    output = Path("runs/aruco_preview.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    annotated = frame.copy()
    for marker_id, corners in markers.items():
        points = corners.reshape(-1, 1, 2).astype(np.int32)
        cv2.polylines(annotated, [points], True, (0, 255, 0), 2)
        x, y = points[0][0]
        cv2.putText(annotated, str(marker_id), (int(x), int(y) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(str(output), annotated)
    print(f"Wrote annotated preview to {output}")


def _grab(config: dict, index: int, seconds: float) -> np.ndarray | None:
    device = cv2.VideoCapture(index)
    if not device.isOpened():
        print(f"Could not open camera {index}. Check the index and camera access.")
        return None
    try:
        best: np.ndarray | None = None
        best_count = -1
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            ok, frame = device.read()
            if not ok or frame is None:
                print(f"Camera {index} opened but did not return a frame.")
                return None
            count = len(detect_markers(frame))
            if count > best_count:
                best, best_count = frame, count
            if count >= 4:
                break
        return best
    finally:
        device.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/dev.json"))
    parser.add_argument("--image", type=Path, help="Detect markers in a still image")
    parser.add_argument("--camera", type=int, help="Detect markers from a camera index")
    parser.add_argument("--seconds", type=float, default=3.0, help="How long to keep looking at the camera")
    parser.add_argument("--preview", action="store_true", help="Write an annotated image to runs/aruco_preview.png")
    args = parser.parse_args()
    if args.image is not None and args.camera is not None:
        parser.error("--image and --camera are mutually exclusive")

    config = json.loads(args.config.read_text(encoding="utf-8"))

    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            print(f"Could not read image {args.image}.")
            return 2
    else:
        index = args.camera if args.camera is not None else config["camera"]["index"]
        frame = _grab(config, index, args.seconds)
        if frame is None:
            return 2

    markers = detect_markers(frame)
    print(f"Detected ids: {sorted(markers)}")

    missing = {0, 1, 2, 3} - set(markers)
    if not markers:
        print("No markers detected; cannot compute a homography.")
        if args.preview:
            _write_preview(frame, markers)
        return 1

    homography = compute_homography(config, markers)
    error = reprojection_error(config, markers, homography)
    print(f"Mean reprojection error: {error:.3f} px")

    for label, point in _sample_points(config):
        px = paper_to_image(homography, point)
        key_id = key_at(config, point)
        print(f"{label}: paper {point} -> px ({px[0]:.1f}, {px[1]:.1f}) -> key {key_id}")

    if args.preview:
        _write_preview(frame, markers)

    if missing:
        print(f"Missing markers: {sorted(missing)}")
        return 1
    if error >= 2.0:
        print("Reprojection error above 2.0 px.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
