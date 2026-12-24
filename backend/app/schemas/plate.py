"""Pydantic v2 schemas for ANPR Number Plates and Manual Reviewer Correction."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class NumberPlateRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    track_id: int
    raw_text: Optional[str] = None
    normalized_text: Optional[str] = None
    ocr_confidence: Optional[float] = None
    plate_status: str
    plate_crop_path: Optional[str] = None
    plate_crop_url: Optional[str] = None
    is_verified: bool
    corrected_text: Optional[str] = None
    created_at: datetime


class NumberPlateListResponse(BaseModel):
    total: int
    items: List[NumberPlateRead]


class PlateCorrectionRequest(BaseModel):
    corrected_text: str
    comments: Optional[str] = None
