"""Pydantic v2 schemas for Vehicle Tracking, Observations, and Analytics."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class VehicleObservationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    track_id: int
    frame_number: int
    timestamp_sec: float
    bbox: List[float]
    center_x: float
    center_y: float
    confidence: float


class VehicleTrackRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    track_code: str
    video_id: int
    camera_id: int
    vehicle_class: str
    class_confidence: float
    first_seen_frame: int
    last_seen_frame: int
    first_seen_ts: float
    last_seen_ts: float
    estimated_speed_kmph: Optional[float] = None
    created_at: datetime
    registration_number: Optional[str] = None
    plate_status: Optional[str] = None
    violations_count: int = 0
    occupants_summary: Optional[str] = None


class VehicleTrackListResponse(BaseModel):
    total: int
    items: List[VehicleTrackRead]


class VehicleTrackDetailRead(VehicleTrackRead):
    camera_code: Optional[str] = None
    plate_crop_url: Optional[str] = None
    trajectory_summary: Optional[Dict[str, Any]] = None
    observations: List[VehicleObservationRead] = []
    number_plates: List[Dict[str, Any]] = []
    occupants: List[Dict[str, Any]] = []
    violations: List[Dict[str, Any]] = []
    historical_observations: List[Dict[str, Any]] = []


class VehicleCountAnalytics(BaseModel):
    total_counted: int
    by_class: Dict[str, int]
    by_lane: Dict[str, int]


class OverviewAnalyticsResponse(BaseModel):
    total_vehicles: int
    total_counted_crossings: int
    active_cameras: int
    total_violations: int
    helmet_compliance_pct: Optional[float] = None
    seatbelt_compliance_pct: Optional[float] = None
