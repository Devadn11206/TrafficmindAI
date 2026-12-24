"""Crop sharpness (Laplacian variance) & luminance (HSV V) quality gate."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class QualityMetrics:
    sharpness: float
    mean_v: float
    is_acceptable: bool
    reason: str


def evaluate_crop_quality(
    crop: np.ndarray,
    min_sharpness: float = 35.0,
    min_brightness: float = 28.0,
    max_brightness: float = 235.0,
) -> QualityMetrics:
    """Reject severely blurred or washed-out/underexposed crops before seatbelt/OCR inference."""
    if crop is None or crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return QualityMetrics(sharpness=0.0, mean_v=0.0, is_acceptable=False, reason="empty_or_tiny")

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_v = float(hsv[:, :, 2].mean())

    if sharpness < min_sharpness:
        return QualityMetrics(
            sharpness=round(sharpness, 2),
            mean_v=round(mean_v, 2),
            is_acceptable=False,
            reason="blurry",
        )
    if mean_v < min_brightness:
        return QualityMetrics(
            sharpness=round(sharpness, 2),
            mean_v=round(mean_v, 2),
            is_acceptable=False,
            reason="underexposed",
        )
    if mean_v > max_brightness:
        return QualityMetrics(
            sharpness=round(sharpness, 2),
            mean_v=round(mean_v, 2),
            is_acceptable=False,
            reason="overexposed",
        )

    return QualityMetrics(
        sharpness=round(sharpness, 2),
        mean_v=round(mean_v, 2),
        is_acceptable=True,
        reason="ok",
    )
