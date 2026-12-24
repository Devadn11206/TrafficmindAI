"""Pydantic v2 schemas for Evidence Center, Reviewer Audit Trail, and Incident Exports."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict

from backend.app.schemas.violation import EvidenceRead, OccupantRead


class ReviewHistoryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    violation_id: int
    reviewer_id: int
    reviewer_name: Optional[str] = None
    previous_status: str
    new_status: str
    corrected_plate: Optional[str] = None
    comments: Optional[str] = None
    reviewed_at: datetime


class ReviewActionRequest(BaseModel):
    new_status: str  # verified | rejected | insufficient_evidence | pending
    corrected_plate: Optional[str] = None
    comments: Optional[str] = None
    reviewer_id: Optional[int] = None


class EvidencePackageDetailRead(BaseModel):
    violation_id: int
    violation_code: str
    violation_type: str
    track_id: int
    track_code: Optional[str] = None
    vehicle_class: Optional[str] = None
    camera_id: int
    camera_code: Optional[str] = None
    intersection_code: Optional[str] = None
    registration_number: Optional[str] = None
    estimated_speed_kmph: Optional[float] = None
    event_timestamp: datetime
    frame_number: int
    confidence: float
    review_status: str
    model_version: str
    occupant: Optional[OccupantRead] = None
    evidence_items: List[EvidenceRead] = []
    review_history: List[ReviewHistoryRead] = []


class EvidenceListResponse(BaseModel):
    total: int
    items: List[EvidencePackageDetailRead]


class IncidentReportRead(BaseModel):
    violation_code: str
    intersection_code: str
    intersection_name: str
    camera_code: str
    camera_name: str
    event_timestamp_utc: datetime
    track_code: str
    vehicle_class: str
    registration_number: Optional[str] = None
    is_plate_verified: bool = False
    estimated_speed_kmph: Optional[float] = None
    violation_type: str
    confidence: float
    review_status: str
    model_version: str
    evidence_hashes: Dict[str, Optional[str]] = {}
    review_history: List[ReviewHistoryRead] = []
    html_summary: str
