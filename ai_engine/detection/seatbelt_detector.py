"""Cabin/Windshield occupant extraction and seatbelt compliance detector."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from backend.app.schemas.enums import OccupantRole, SeatbeltStatus


@dataclass
class CabinOccupantCrop:
    role: str  # "driver" or "front_passenger"
    occupant_code: str  # "OCC_001" or "OCC_002"
    crop_bbox: List[int]  # [x1, y1, x2, y2] in full-frame coords
    image: np.ndarray


@dataclass
class SeatbeltPrediction:
    status: str  # worn | not_worn | uncertain | not_applicable
    confidence: float
    crop_bbox: List[int]


def normalize_seatbelt_label(raw_label: str) -> str:
    key = raw_label.strip().lower().replace(" ", "_").replace("-", "_")
    if any(k in key for k in ("no_seatbelt", "without_seatbelt", "unbelted", "no_belt")):
        return SeatbeltStatus.NOT_WORN.value
    if any(k in key for k in ("seatbelt", "seat_belt", "belted", "with_seatbelt", "belt_worn")):
        return SeatbeltStatus.WORN.value
    return SeatbeltStatus.UNCERTAIN.value


def is_cabin_crop_visible(crop: np.ndarray) -> bool:
    """Anti-false-positive guardrail: reject low-res, glare-saturated, or pitch-dark crops."""
    if crop.size == 0 or crop.shape[0] < 48 or crop.shape[1] < 48:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    if mean_luma < 20.0 or mean_luma > 240.0:
        return False
    return True


def extract_cabin_occupants(
    frame: np.ndarray,
    vehicle_bbox: List[float],
    driver_side: Optional[str] = None,
) -> List[CabinOccupantCrop]:
    """Extract driver and front_passenger upper-body/windshield crops from a car/van/truck."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in vehicle_bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    bw = x2 - x1
    bh = y2 - y1
    if bw < 60 or bh < 60:
        return []

    cabin_y2 = min(h, y1 + int(round(bh * 0.58)))
    mid_x = x1 + bw // 2
    side = (driver_side or os.getenv("DRIVER_SIDE", "right")).strip().lower()

    if side == "left":
        driver_box = [x1, y1, mid_x, cabin_y2]
        pass_box = [mid_x, y1, x2, cabin_y2]
    else:
        driver_box = [mid_x, y1, x2, cabin_y2]
        pass_box = [x1, y1, mid_x, cabin_y2]

    return [
        CabinOccupantCrop(
            role=OccupantRole.DRIVER.value,
            occupant_code="OCC_001",
            crop_bbox=driver_box,
            image=frame[driver_box[1] : driver_box[3], driver_box[0] : driver_box[2]],
        ),
        CabinOccupantCrop(
            role=OccupantRole.FRONT_PASSENGER.value,
            occupant_code="OCC_002",
            crop_bbox=pass_box,
            image=frame[pass_box[1] : pass_box[3], pass_box[0] : pass_box[2]],
        ),
    ]


class SeatbeltDetector:
    """Supports both Ultralytics classify and detect seatbelt checkpoints."""

    def __init__(
        self,
        model,
        device: str = "cpu",
        conf_threshold: float = 0.60,
        imgsz: int = 320,
        use_fp16: bool = True,
    ) -> None:
        self.model = model
        self.device = device
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.use_fp16 = use_fp16 and device != "cpu"

    def predict_crop(self, crop_img: np.ndarray, crop_bbox: List[int]) -> SeatbeltPrediction:
        if not is_cabin_crop_visible(crop_img):
            return SeatbeltPrediction(
                status=SeatbeltStatus.UNCERTAIN.value, confidence=0.0, crop_bbox=crop_bbox
            )

        results = self.model.predict(
            crop_img,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            half=self.use_fp16,
            verbose=False,
        )
        if not results:
            return SeatbeltPrediction(
                status=SeatbeltStatus.UNCERTAIN.value, confidence=0.0, crop_bbox=crop_bbox
            )

        res = results[0]
        names = res.names or {}

        # Classification model
        if getattr(res, "probs", None) is not None:
            top1_idx = int(res.probs.top1)
            top1_conf = float(res.probs.top1conf)
            if top1_conf < self.conf_threshold:
                return SeatbeltPrediction(
                    status=SeatbeltStatus.UNCERTAIN.value,
                    confidence=round(top1_conf, 4),
                    crop_bbox=crop_bbox,
                )
            raw_label = str(names.get(top1_idx, ""))
            return SeatbeltPrediction(
                status=normalize_seatbelt_label(raw_label),
                confidence=round(top1_conf, 4),
                crop_bbox=crop_bbox,
            )

        # Detection model
        if getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
            confs = res.boxes.conf.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            best_idx = int(np.argmax(confs))
            best_conf = float(confs[best_idx])
            raw_label = str(names.get(int(cls_ids[best_idx]), ""))
            return SeatbeltPrediction(
                status=normalize_seatbelt_label(raw_label),
                confidence=round(best_conf, 4),
                crop_bbox=crop_bbox,
            )

        return SeatbeltPrediction(
            status=SeatbeltStatus.UNCERTAIN.value, confidence=0.0, crop_bbox=crop_bbox
        )
