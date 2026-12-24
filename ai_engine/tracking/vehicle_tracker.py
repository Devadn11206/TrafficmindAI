"""Decoupled ByteTrack / BoT-SORT tracker assigning persistent VEH_XXX IDs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from ai_engine.detection.vehicle_detector import normalize_vehicle_class


@dataclass
class TrackedDetection:
    raw_track_id: int
    track_code: str
    vehicle_class: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]
    frame_number: int


class VehicleTracker:
    """Wraps Ultralytics ByteTrack/BoT-SORT and maps raw IDs to VEH_XXX codes."""

    def __init__(
        self,
        model,
        device: str = "cpu",
        conf_threshold: float = 0.45,
        imgsz: int = 640,
        use_fp16: bool = True,
        tracker_type: str = "bytetrack",
    ) -> None:
        self.model = model
        self.device = device
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.use_fp16 = use_fp16 and device != "cpu"
        self.tracker_yaml = "botsort.yaml" if tracker_type.lower() == "botsort" else "bytetrack.yaml"
        self._id_map: Dict[int, str] = {}
        self._next_seq: int = 1

    def _get_track_code(self, raw_id: int) -> str:
        if raw_id not in self._id_map:
            self._id_map[raw_id] = f"VEH_{self._next_seq:03d}"
            self._next_seq += 1
        return self._id_map[raw_id]

    def track_frame(self, frame: np.ndarray, frame_number: int) -> List[TrackedDetection]:
        """Run detection + tracking on a single frame, stepping tracker even on empty frames."""
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker_yaml,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            device=self.device,
            half=self.use_fp16,
            verbose=False,
        )
        tracked: List[TrackedDetection] = []
        if not results:
            return tracked

        result = results[0]
        names = result.names or {}
        if result.boxes is None or result.boxes.id is None:
            return tracked

        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)
        track_ids = result.boxes.id.cpu().numpy().astype(int)

        for box, conf, cls_id, raw_tid in zip(boxes, confs, cls_ids, track_ids):
            raw_label = str(names.get(int(cls_id), ""))
            norm_class = normalize_vehicle_class(raw_label)
            if norm_class is None:
                continue
            track_code = self._get_track_code(int(raw_tid))
            tracked.append(
                TrackedDetection(
                    raw_track_id=int(raw_tid),
                    track_code=track_code,
                    vehicle_class=norm_class,
                    confidence=round(float(conf), 4),
                    bbox=[round(float(v), 2) for v in box.tolist()],
                    frame_number=frame_number,
                )
            )
        return tracked
