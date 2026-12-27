"""Homography camera calibration for real-world measurements on calibrated planes."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def compute_homography(
    image_points: list[list[float]],
    world_points: list[list[float]],
) -> dict[str, Any]:
    """Compute a 3x3 homography matrix mapping normalized image points -> world plane (meters)."""
    if len(image_points) < 4 or len(world_points) < 4 or len(image_points) != len(world_points):
        raise ValueError("Calibration requires at least 4 matching image/world point pairs.")

    src = np.array(image_points, dtype=np.float32)
    dst = np.array(world_points, dtype=np.float32)
    h, _status = cv2.findHomography(src, dst, method=cv2.RANSAC if len(src) > 4 else 0)
    if h is None:
        raise ValueError("Could not compute homography matrix from provided points.")

    # Compute mean reprojection error in meters
    projected = cv2.perspectiveTransform(src.reshape(-1, 1, 2), h).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst, axis=1)
    mean_err = float(np.mean(errors))

    return {
        "homography": h.tolist(),
        "reprojection_error_m": round(mean_err, 4),
        "unit": "m",
    }


def project_point(homography: list[list[float]], image_point: tuple[float, float]) -> tuple[float, float]:
    """Project a normalized image point [x, y] to world coordinates (meters)."""
    h = np.array(homography, dtype=np.float64)
    pt = np.array([[[image_point[0], image_point[1]]]], dtype=np.float64)
    out = cv2.perspectiveTransform(pt, h)[0, 0]
    return float(out[0]), float(out[1])


def measure_distance_m(
    homography: list[list[float]] | None,
    p1_norm: tuple[float, float],
    p2_norm: tuple[float, float],
) -> dict[str, Any]:
    """Measure real-world distance ONLY when a valid calibration homography exists."""
    if not homography:
        return {
            "calibrated": False,
            "distance_m": None,
            "distance_cm": None,
            "note": "Uncalibrated camera: physical distances cannot be reported reliably.",
        }
    w1 = project_point(homography, p1_norm)
    w2 = project_point(homography, p2_norm)
    dist_m = math.hypot(w2[0] - w1[0], w2[1] - w1[1])
    return {
        "calibrated": True,
        "distance_m": round(dist_m, 3),
        "distance_cm": round(dist_m * 100.0, 1),
        "world_p1_m": [round(w1[0], 3), round(w1[1], 3)],
        "world_p2_m": [round(w2[0], 3), round(w2[1], 3)],
    }
