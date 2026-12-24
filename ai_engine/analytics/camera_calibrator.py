"""3x3 perspective homography calibration (pixel <-> real-world road meters)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class CalibrationResult:
    homography_matrix: List[List[float]]
    reprojection_error_m: float
    is_valid: bool


def compute_homography(
    image_points: List[List[float]],
    ground_points_m: List[List[float]],
    max_reprojection_error_m: float = 0.25,
) -> CalibrationResult:
    """Compute and validate a 3x3 homography from 4+ non-collinear point pairs."""
    if len(image_points) < 4 or len(image_points) != len(ground_points_m):
        raise ValueError("At least 4 matching image_points and ground_points_m are required.")

    src = np.array(image_points, dtype=np.float64)
    dst = np.array(ground_points_m, dtype=np.float64)

    if len(image_points) == 4:
        H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
    else:
        H, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=0.5)

    if H is None or abs(float(np.linalg.det(H))) < 1e-9:
        raise ValueError("Homography matrix is singular or could not be computed.")

    # Compute mean reprojection error in meters
    errors: List[float] = []
    for (px, py), (gx, gy) in zip(image_points, ground_points_m):
        proj_x, proj_y = pixel_to_ground((px, py), H)
        errors.append(math.hypot(proj_x - gx, proj_y - gy))
    mean_err = round(sum(errors) / len(errors), 4)

    return CalibrationResult(
        homography_matrix=H.tolist(),
        reprojection_error_m=mean_err,
        is_valid=mean_err <= max_reprojection_error_m,
    )


def pixel_to_ground(point_xy: Tuple[float, float], H: np.ndarray | List[List[float]]) -> Tuple[float, float]:
    """Project image pixel (x, y) to ground-plane meters (gx, gy)."""
    H_mat = np.asarray(H, dtype=np.float64)
    pt = np.array([point_xy[0], point_xy[1], 1.0], dtype=np.float64)
    res = H_mat @ pt
    w = res[2] if abs(res[2]) > 1e-9 else 1e-9
    return float(res[0] / w), float(res[1] / w)


def ground_to_pixel(ground_xy: Tuple[float, float], H_inv: np.ndarray | List[List[float]]) -> Tuple[float, float]:
    """Project ground-plane meters (gx, gy) back to image pixel (x, y)."""
    return pixel_to_ground(ground_xy, H_inv)
