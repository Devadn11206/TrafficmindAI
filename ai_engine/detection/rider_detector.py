"""Extracts padded two-wheeler crop and detects rider & passenger regions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class OccupantCrop:
    role: str  # "rider" or "passenger"
    occupant_code: str  # "OCC_001", "OCC_002"
    crop_bbox: List[int]  # [x1, y1, x2, y2] in full-frame coordinates
    image: np.ndarray


def extract_padded_motorcycle_crop(
    frame: np.ndarray,
    bbox: List[float],
    pad_top_ratio: float = 0.25,
    pad_side_ratio: float = 0.10,
) -> Tuple[np.ndarray, List[int]]:
    """Crop two-wheeler region padded upward so rider/passenger heads are visible."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)

    nx1 = max(0, int(round(x1 - bw * pad_side_ratio)))
    nx2 = min(w, int(round(x2 + bw * pad_side_ratio)))
    ny1 = max(0, int(round(y1 - bh * pad_top_ratio)))
    ny2 = min(h, int(round(y2)))
    return frame[ny1:ny2, nx1:nx2], [nx1, ny1, nx2, ny2]


def detect_two_wheeler_occupants(
    frame: np.ndarray,
    vehicle_bbox: List[float],
) -> List[OccupantCrop]:
    """Return upper-body/head occupant crop(s) for a tracked motorcycle/scooter."""
    crop, [cx1, cy1, cx2, cy2] = extract_padded_motorcycle_crop(frame, vehicle_bbox)
    if crop.size == 0:
        return []

    ch, cw = crop.shape[:2]
    # Primary rider upper region (top 65% of padded crop)
    head_h = max(1, int(round(ch * 0.65)))
    rider_img = crop[0:head_h, 0:cw]
    return [
        OccupantCrop(
            role="rider",
            occupant_code="OCC_001",
            crop_bbox=[cx1, cy1, cx2, cy1 + head_h],
            image=rider_img,
        )
    ]
