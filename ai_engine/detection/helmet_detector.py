"""Helmet classifier/detector on occupant upper/head crops."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from backend.app.schemas.enums import HelmetStatus


@dataclass
class HelmetPrediction:
    status: str  # worn | not_worn | uncertain | not_applicable
    confidence: float
    head_bbox: Optional[List[float]] = None  # [x1, y1, x2, y2] in full-frame coords


def normalize_helmet_label(raw_label: str) -> str:
    key = raw_label.strip().lower().replace(" ", "_").replace("-", "_")
    if any(k in key for k in ("no_helmet", "without_helmet", "no_hardhat", "bare_head", "head")):
        if "with_helmet" in key or key == "helmet":
            return HelmetStatus.WORN.value
        return HelmetStatus.NOT_WORN.value
    if any(k in key for k in ("helmet", "hardhat", "with_helmet")):
        return HelmetStatus.WORN.value
    return HelmetStatus.UNCERTAIN.value


class HelmetDetector:
    """Runs YOLO helmet detection on cropped occupant regions."""

    def __init__(
        self,
        model,
        device: str = "cpu",
        conf_threshold: float = 0.50,
        imgsz: int = 320,
        use_fp16: bool = True,
    ) -> None:
        self.model = model
        self.device = device
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.use_fp16 = use_fp16 and device != "cpu"

    def predict_crop(
        self,
        crop_img: np.ndarray,
        crop_offset_xy: tuple[int, int] = (0, 0),
    ) -> HelmetPrediction:
        if crop_img.size == 0 or crop_img.shape[0] < 12 or crop_img.shape[1] < 12:
            return HelmetPrediction(status=HelmetStatus.UNCERTAIN.value, confidence=0.0)

        results = self.model.predict(
            crop_img,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            half=self.use_fp16,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return HelmetPrediction(status=HelmetStatus.UNCERTAIN.value, confidence=0.0)

        result = results[0]
        names = result.names or {}
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        best_idx = int(np.argmax(confs))
        best_conf = float(confs[best_idx])
        raw_label = str(names.get(int(cls_ids[best_idx]), ""))
        status = normalize_helmet_label(raw_label)
        bx1, by1, bx2, by2 = boxes[best_idx].tolist()
        ox, oy = crop_offset_xy
        return HelmetPrediction(
            status=status,
            confidence=round(best_conf, 4),
            head_bbox=[
                round(bx1 + ox, 2),
                round(by1 + oy, 2),
                round(bx2 + ox, 2),
                round(by2 + oy, 2),
            ],
        )
