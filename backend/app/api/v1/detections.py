"""Vehicle detection query and video detection summary endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.schemas.detection import DetectionListResponse, VideoDetectionSummary
from backend.app.services.detection_service import (
    get_video_detection_summary,
    list_detections,
)

router = APIRouter(tags=["Detections"])


@router.get("/detections", response_model=DetectionListResponse)
def get_detections(
    video_id: Optional[int] = Query(None),
    frame_number: Optional[int] = Query(None, ge=0),
    label: Optional[str] = Query(None),
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> DetectionListResponse:
    """List raw vehicle detections with optional filters."""
    total, items = list_detections(
        db=db,
        video_id=video_id,
        frame_number=frame_number,
        label=label,
        min_confidence=min_confidence,
        skip=skip,
        limit=limit,
    )
    return DetectionListResponse(total=total, items=items)


@router.get("/videos/{video_id}/detection-summary", response_model=VideoDetectionSummary)
def read_video_detection_summary(
    video_id: int,
    db: Session = Depends(get_db),
) -> VideoDetectionSummary:
    """Return class counts, average vehicles/frame, model version, and annotated video URL."""
    return get_video_detection_summary(db=db, video_id=video_id)
