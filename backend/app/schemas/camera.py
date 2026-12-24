"""Pydantic v2 schemas for Camera Management, Homography Calibration, and Lane Configs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class CalibrationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: int
    homography_matrix: Dict[str, Any]
    reference_points: Dict[str, Any]
    pixels_per_meter: Optional[float] = None
    speed_tolerance_kmph: float
    is_calibrated: bool
    calibrated_at: Optional[datetime] = None


class CalibrationRequest(BaseModel):
    image_points: List[List[float]]  # 4+ [[px, py], ...]
    ground_points_m: List[List[float]]  # 4+ [[mx, my], ...]
    speed_tolerance_kmph: float = 5.0


class LaneConfigCreate(BaseModel):
    lane_number: int
    lane_name: str
    polygon_coords: Dict[str, Any] = {}
    allowed_direction_deg: Optional[float] = None
    stop_line_coords: Optional[Dict[str, Any]] = None
    counting_line_coords: Optional[Dict[str, Any]] = None
    speed_limit_kmph: float = 40.0


class LaneConfigRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: int
    lane_number: int
    lane_name: str
    polygon_coords: Dict[str, Any]
    allowed_direction_deg: Optional[float] = None
    stop_line_coords: Optional[Dict[str, Any]] = None
    counting_line_coords: Optional[Dict[str, Any]] = None
    speed_limit_kmph: float


class CameraCreate(BaseModel):
    intersection_id: int
    camera_code: str
    name: str
    stream_url: Optional[str] = None
    camera_angle: str = "hybrid"
    resolution_width: int = 1920
    resolution_height: int = 1080
    fps: float = 30.0


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    stream_url: Optional[str] = None
    camera_angle: Optional[str] = None
    operational_status: Optional[str] = None
    signal_roi_coords: Optional[Dict[str, Any]] = None
    red_light_grace_sec: Optional[float] = None


class CameraDetailRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    intersection_id: int
    camera_code: str
    name: str
    stream_url: Optional[str] = None
    camera_angle: str
    resolution_width: int
    resolution_height: int
    fps: float
    is_active: bool
    operational_status: str
    signal_roi_coords: Optional[Dict[str, Any]] = None
    red_light_grace_sec: float = 0.5
    created_at: datetime
    calibration: Optional[CalibrationRead] = None
    lanes: List[LaneConfigRead] = []
    reference_snapshot_url: Optional[str] = None
