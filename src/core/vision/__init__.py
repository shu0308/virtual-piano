"""A · 感知与标定（摄像头 / ArUco 标定 / MediaPipe 追踪 / 平滑）。

对外约定见《分工与计划》第四节：本包只产 `HandFrame`。
"""

from .aruco import (
    Calibration,
    Key,
    KeyLayout,
    apply_homography,
    calibration_from_marker_corners,
    calibrate_from_image,
    detect_markers,
    dlt_homography,
    marker_centers,
    marker_corners_mm,
    merge_marker_corners,
    order_quad,
    polygon_contains,
    polygon_signed_distance,
    reprojection_error,
)
from .capture import CameraCapture, CameraOpenError, FrameSlot, VideoFileCapture
from .hands import HandTracker
from .schema import FINGER_TIPS, Hand, HandFrame, empty_frame
from .smooth import DropoutHandler, LandmarkSmoother, OneEuroFilter, VisionSmoother

__all__ = [
    "Calibration",
    "CameraCapture",
    "CameraOpenError",
    "DropoutHandler",
    "FINGER_TIPS",
    "FrameSlot",
    "Hand",
    "HandFrame",
    "HandTracker",
    "Key",
    "KeyLayout",
    "LandmarkSmoother",
    "OneEuroFilter",
    "VideoFileCapture",
    "VisionSmoother",
    "apply_homography",
    "calibrate_from_image",
    "calibration_from_marker_corners",
    "detect_markers",
    "dlt_homography",
    "empty_frame",
    "marker_centers",
    "marker_corners_mm",
    "merge_marker_corners",
    "order_quad",
    "polygon_contains",
    "polygon_signed_distance",
    "reprojection_error",
]

__version__ = "0.1.0"
