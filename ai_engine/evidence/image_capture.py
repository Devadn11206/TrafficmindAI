"""Captures full-frame, vehicle crop, and violation head/helmet crop as JPEGs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class ViolationEvidenceBuffers:
    full_frame_jpg: bytes
    vehicle_crop_jpg: bytes
    violation_crop_jpg: bytes


def _encode_jpg(img: np.ndarray, quality: int = 88) -> bytes:
    if img.size == 0:
        img = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def capture_violation_evidence(
    frame: np.ndarray,
    vehicle_bbox: List[float],
    head_bbox: Optional[List[float]] = None,
    label_text: str = "NO HELMET",
) -> ViolationEvidenceBuffers:
    """Generate full_frame, vehicle_crop, and violation_crop JPEG buffers."""
    h, w = frame.shape[:2]
    annotated = frame.copy()

    vx1, vy1, vx2, vy2 = [int(round(v)) for v in vehicle_bbox]
    vx1, vy1 = max(0, vx1), max(0, vy1)
    vx2, vy2 = min(w, vx2), min(h, vy2)
    cv2.rectangle(annotated, (vx1, vy1), (vx2, vy2), (220, 38, 38), 2)
    cv2.putText(
        annotated,
        label_text,
        (vx1, max(20, vy1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 38, 38),
        2,
        cv2.LINE_AA,
    )

    # Padded vehicle crop (20% upward for rider/passenger)
    bh = max(1, vy2 - vy1)
    py1 = max(0, int(round(vy1 - bh * 0.25)))
    vehicle_crop = frame[py1:vy2, vx1:vx2]

    # Tight head/helmet crop with minimum 120px context + bicubic upscale & sharpen
    if head_bbox is not None:
        hx1, hy1, hx2, hy2 = [int(round(v)) for v in head_bbox]
        pad_x = max(24, int((hx2 - hx1) * 0.5))
        pad_y = max(24, int((hy2 - hy1) * 0.5))
        hx1, hy1 = max(0, hx1 - pad_x), max(0, hy1 - pad_y)
        hx2, hy2 = min(w, hx2 + pad_x), min(h, hy2 + pad_y)
        violation_crop = frame[hy1:hy2, hx1:hx2]
    else:
        top_h = max(1, int(round((vy2 - py1) * 0.45)))
        violation_crop = frame[py1 : py1 + top_h, vx1:vx2]

    if violation_crop.size > 0 and min(violation_crop.shape[:2]) < 160:
        scale = 160.0 / min(violation_crop.shape[:2])
        violation_crop = cv2.resize(
            violation_crop,
            (int(round(violation_crop.shape[1] * scale)), int(round(violation_crop.shape[0] * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        gaussian = cv2.GaussianBlur(violation_crop, (0, 0), 1.5)
        violation_crop = cv2.addWeighted(violation_crop, 1.4, gaussian, -0.4, 0)

    return ViolationEvidenceBuffers(
        full_frame_jpg=_encode_jpg(annotated),
        vehicle_crop_jpg=_encode_jpg(vehicle_crop),
        violation_crop_jpg=_encode_jpg(violation_crop),
    )
