"""Pydantic v2 schemas for Occupants, Violations, Evidence, and Compliance Analytics."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class OccupantRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    track_id: int
    occupant_code: str
    role: str
    helmet_status: str
    helmet_confidence: Optional[float] = None
    seatbelt_status: str
    seatbelt_confidence: Optional[float] = None


class EvidenceRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    violation_id: int
    evidence_type: str
    storage_path: str
    image_url: Optional[str] = None
    frame_number: Optional[int] = None
    clip_start_sec: Optional[float] = None
    clip_end_sec: Optional[float] = None
    created_at: datetime


class ViolationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    violation_code: str
    track_id: int
    occupant_id: Optional[int] = None
    camera_id: int
    video_id: int
    violation_type: str
    registration_number: Optional[str] = None
    event_timestamp: datetime
    frame_number: int
    confidence: float
    estimated_speed_kmph: Optional[float] = None
    evidence_status: str
    review_status: str
    model_version: str
    created_at: datetime


class ViolationDetailRead(ViolationRead):
    track_code: Optional[str] = None
    vehicle_class: Optional[str] = None
    occupant: Optional[OccupantRead] = None
    evidence_items: List[EvidenceRead] = []


class ViolationListResponse(BaseModel):
    total: int
    items: List[ViolationRead]


class ComplianceSummary(BaseModel):
    total_occupants_evaluated: int
    helmet_worn_count: int
    helmet_not_worn_count: int
    helmet_uncertain_count: int
    helmet_compliance_pct: Optional[float] = None
    seatbelt_worn_count: int = 0
    seatbelt_not_worn_count: int = 0
    seatbelt_uncertain_count: int = 0
    seatbelt_compliance_pct: Optional[float] = None
    driver_seatbelt_compliance_pct: Optional[float] = None
    passenger_seatbelt_compliance_pct: Optional[float] = None
