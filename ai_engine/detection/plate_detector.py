"""License plate detector on tracked vehicle crops with sharpness scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class PlateCropDetection:
    bbox: List[float]  # [x1, y1, x2, y2] in full-frame coords
    confidence: float
    sharpness: float
    crop_img: np.ndarray


def compute_sharpness(img: np.ndarray) -> float:
    if img.size == 0:
        return 0.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class PlateDetector:
    """Runs YOLO license plate detection exclusively on cropped vehicle regions."""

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

    def detect_in_vehicle(
        self, frame: np.ndarray, vehicle_bbox: List[float]
    ) -> Optional[PlateCropDetection]:
        h, w = frame.shape[:2]
        vx1, vy1, vx2, vy2 = [int(round(v)) for v in vehicle_bbox]
        vx1, vy1 = max(0, vx1), max(0, vy1)
        vx2, vy2 = min(w, vx2), min(h, vy2)
        veh_crop = frame[vy1:vy2, vx1:vx2]
        if veh_crop.size == 0 or veh_crop.shape[0] < 24 or veh_crop.shape[1] < 24:
            return None

        results = self.model.predict(
            veh_crop,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            half=self.use_fp16,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None

        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confs))
        px1, py1, px2, py2 = boxes[best_idx].tolist()
        abs_x1 = max(0, int(round(vx1 + px1)))
        abs_y1 = max(0, int(round(vy1 + py1)))
        abs_x2 = min(w, int(round(vx1 + px2)))
        abs_y2 = min(h, int(round(vy1 + py2)))
        plate_img = frame[abs_y1:abs_y2, abs_x1:abs_x2]
        if plate_img.size == 0:
            return None

        return PlateCropDetection(
            bbox=[float(abs_x1), float(abs_y1), float(abs_x2), float(abs_y2)],
            confidence=round(float(confs[best_idx]), 4),
            sharpness=round(compute_sharpness(plate_img), 2),
            crop_img=plate_img,
        )
