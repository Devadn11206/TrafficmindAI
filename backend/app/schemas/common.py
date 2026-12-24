"""Common Pydantic v2 response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class GPUStatus(BaseModel):
    cuda_available: bool
    device_name: Optional[str] = None
    vram_total_gb: Optional[float] = None
    use_fp16: bool = True


class HealthStatusResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    timestamp_utc: datetime
    postgres: bool
    redis: bool
    minio: bool
    gpu: GPUStatus


class IntersectionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    code: str
    name: str
    latitude: float
    longitude: float
    city: str
    timezone: str
    created_at: datetime


class CameraRead(BaseModel):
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
    created_at: datetime


class SystemConfigResponse(BaseModel):
    app_name: str
    timezone: str
    device: str
    max_vram_gb: float
    use_fp16: bool
    default_imgsz: int
    vehicle_classes: List[str]
    helmet_statuses: List[str]
    seatbelt_statuses: List[str]
    signal_states: List[str]
    tracking: Dict[str, Any]
    retention_policy: Dict[str, Any]
