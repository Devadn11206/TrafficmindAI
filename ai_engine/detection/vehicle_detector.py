"""YOLO vehicle detector, class mapper, confidence filter, and bbox annotator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Map COCO + custom VehicleNet labels to TRAFFICMIND domain vehicle classes
CLASS_MAPPING: Dict[str, str] = {
    "car": "car",
    "sedan": "car",
    "suv": "car",
    "hatchback": "car",
    "taxi": "car",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "motor": "motorcycle",
    "tricycle": "auto_rickshaw",
    "awning-tricycle": "auto_rickshaw",
    "bike": "motorcycle",
    "two_wheeler": "motorcycle",
    "scooter": "scooter",
    "scooty": "scooter",
    "auto_rickshaw": "auto_rickshaw",
    "autorickshaw": "auto_rickshaw",
    "three_wheeler": "auto_rickshaw",
    "auto": "auto_rickshaw",
    "rickshaw": "auto_rickshaw",
    "tuk_tuk": "auto_rickshaw",
    "bus": "bus",
    "truck": "truck",
    "lorry": "truck",
    "van": "van",
    "minivan": "van",
    "tempo": "van",
    "pickup": "truck",
}

CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (37, 99, 235),          # Blue
    "motorcycle": (234, 88, 12),   # Orange
    "scooter": (245, 158, 11),     # Amber
    "auto_rickshaw": (16, 185, 129),  # Emerald
    "bus": (139, 92, 246),         # Purple
    "truck": (220, 38, 38),        # Red
    "van": (14, 165, 233),         # Sky
    "other": (100, 116, 139),      # Slate
}


def normalize_vehicle_class(raw_label: str) -> Optional[str]:
    """Map raw YOLO class label to TRAFFICMIND vehicle class, or None if non-vehicle."""
    key = raw_label.strip().lower().replace(" ", "_").replace("-", "_")
    return CLASS_MAPPING.get(key)


@dataclass
class VehicleDetection:
    vehicle_id: Optional[int]
    vehicle_class: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]
    frame_number: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "vehicle_id": self.vehicle_id,
            "class": self.vehicle_class,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "frame_number": self.frame_number,
        }


class VehicleDetector:
    """Wrapper around Ultralytics YOLO for vehicle-only detection and class normalization."""

    def __init__(
        self,
        model,
        device: str = "cpu",
        conf_threshold: float = 0.45,
        imgsz: int = 640,
        use_fp16: bool = True,
    ) -> None:
        self.model = model
        self.device = device
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.use_fp16 = use_fp16 and device != "cpu"

    def predict_frame(self, frame: np.ndarray, frame_number: int) -> List[VehicleDetection]:
        """Run vehicle detection on a single BGR frame."""
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            half=self.use_fp16,
            verbose=False,
        )
        detections: List[VehicleDetection] = []
        if not results:
            return detections

        result = results[0]
        names = result.names or {}
        if result.boxes is None:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        for box, conf, cls_id in zip(boxes, confs, cls_ids):
            raw_label = str(names.get(int(cls_id), ""))
            norm_class = normalize_vehicle_class(raw_label)
            if norm_class is None:
                continue
            detections.append(
                VehicleDetection(
                    vehicle_id=None,  # Assigned in Phase 4 by ByteTrack
                    vehicle_class=norm_class,
                    confidence=round(float(conf), 4),
                    bbox=[round(float(v), 2) for v in box.tolist()],
                    frame_number=frame_number,
                )
            )
        return detections


def draw_vehicle_detections(frame: np.ndarray, detections: List[VehicleDetection]) -> np.ndarray:
    """Draw color-coded bounding boxes and readable class + confidence badges."""
    annotated = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        color = CLASS_COLORS.get(det.vehicle_class, CLASS_COLORS["other"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = f"{det.vehicle_class.upper()} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_top = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, y_top), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated
