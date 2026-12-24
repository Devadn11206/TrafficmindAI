"""Pydantic v2 schemas for Vehicle Detections and Annotated Video Summary."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class DetectionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    video_id: int
    track_id: Optional[int] = None
    frame_number: int
    module_name: str
    label: str
    confidence: float
    bbox: List[float]
    model_version: str


class DetectionListResponse(BaseModel):
    total: int
    items: List[DetectionRead]


class VideoDetectionSummary(BaseModel):
    video_id: int
    total_detections: int
    avg_vehicles_per_frame: float
    class_counts: Dict[str, int]
    model_version: Optional[str] = None
    annotated_video_url: Optional[str] = None
