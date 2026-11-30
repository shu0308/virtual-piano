"""ArUco marker detection and paper-to-image mapping."""

import json

import cv2
import numpy as np
import pytest

from src.core.vision.aruco import (
    compute_homography,
    detect_markers,
    image_to_paper,
    key_at,
    paper_to_image,
    reprojection_error,
)
from tests.conftest import CONFIG_PATH

SCALE = 3.78  # px/mm


@pytest.fixture()
def config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _synthetic(config: dict, scale: float = SCALE) -> np.ndarray:
    """Render the four markers on a white page at a known pixels-per-mm scale."""
    paper = config["keyboard_paper"]
    width = round(paper["page_mm"][0] * scale)
    height = round(paper["page_mm"][1] * scale)
    image = np.full((height, width), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    size = round(paper["marker_size_mm"] * scale)
    for marker_id, (cx, cy) in paper["marker_centers_mm"].items():
        marker = cv2.aruco.generateImageMarker(dictionary, int(marker_id), size)
        top = round(cy * scale) - size // 2
        left = round(cx * scale) - size // 2
        image[top : top + size, left : left + size] = marker
    return image


def test_detect_markers_finds_all_four(config: dict):
    markers = detect_markers(_synthetic(config))
    assert set(markers) == {0, 1, 2, 3}
    assert all(corners.shape == (4, 2) for corners in markers.values())


def test_homography_reprojection_is_accurate(config: dict):
    markers = detect_markers(_synthetic(config))
    homography = compute_homography(config, markers)
    assert reprojection_error(config, markers, homography) < 1.5


def test_round_trip_paper_image(config: dict):
    markers = detect_markers(_synthetic(config))
    homography = compute_homography(config, markers)
    points = [(27.0, 27.0), (210.0, 148.5), (393.0, 270.0), (52.0, 75.0), (368.0, 222.0)]
    for point_mm in points:
        px = paper_to_image(homography, point_mm)
        back = image_to_paper(homography, px)
        assert back[0] == pytest.approx(point_mm[0], abs=1.0 / SCALE)
        assert back[1] == pytest.approx(point_mm[1], abs=1.0 / SCALE)


def test_key_at_white_keys(config: dict):
    paper = config["keyboard_paper"]
    left, top, right, bottom = paper["keybed_mm"]
    white_width = (right - left) / len(paper["white_key_ids"])
    y = (top + bottom) / 2.0
    for index, key_id in enumerate(paper["white_key_ids"]):
        x = left + (index + 0.5) * white_width
        assert key_at(config, (x, y)) == key_id


def test_key_at_black_key(config: dict):
    paper = config["keyboard_paper"]
    left, top, right, bottom = paper["keybed_mm"]
    white_width = (right - left) / len(paper["white_key_ids"])
    black_bottom = top + (bottom - top) * paper["black_key_height_ratio"]
    x = left + white_width  # first black key sits at the first gap (id 1)
    y = (top + black_bottom) / 2.0
    assert key_at(config, (x, y)) == 1


def test_key_at_outside_keybed_returns_none(config: dict):
    paper = config["keyboard_paper"]
    left, top, right, bottom = paper["keybed_mm"]
    assert key_at(config, ((left + right) / 2.0, top - 10.0)) is None
