"""ANPR Number Plate query and manual reviewer correction endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import require_roles
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.schemas.plate import (
    NumberPlateListResponse,
    NumberPlateRead,
    PlateCorrectionRequest,
)
from backend.app.services.plate_service import correct_plate, list_plates

router = APIRouter(prefix="/plates", tags=["Number Plates"])


@router.get("", response_model=NumberPlateListResponse)
def get_plates(
    video_id: Optional[int] = Query(None),
    plate_status: Optional[str] = Query(None),
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    search: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> NumberPlateListResponse:
    total, items = list_plates(
        db=db,
        video_id=video_id,
        plate_status=plate_status,
        min_confidence=min_confidence,
        search=search,
        skip=skip,
        limit=limit,
    )
    return NumberPlateListResponse(total=total, items=items)


@router.patch("/{plate_id}/correct", response_model=NumberPlateRead)
def patch_correct_plate(
    plate_id: int,
    body: PlateCorrectionRequest,
    _reviewer: User = Depends(require_roles("admin", "reviewer")),
    db: Session = Depends(get_db),
) -> NumberPlateRead:
    return correct_plate(
        db=db,
        plate_id=plate_id,
        corrected_text=body.corrected_text,
        comments=body.comments,
    )
