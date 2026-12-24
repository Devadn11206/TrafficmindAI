"""Violation query and visual evidence endpoints."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import require_roles
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.schemas.evidence import ReviewActionRequest
from backend.app.schemas.violation import (
    EvidenceRead,
    ViolationDetailRead,
    ViolationListResponse,
    ViolationRead,
)
from backend.app.services.evidence_service import submit_review_action
from backend.app.services.violation_service import (
    get_violation_detail,
    list_violations,
)

router = APIRouter(prefix="/violations", tags=["Violations"])


@router.get("", response_model=ViolationListResponse)
def get_violations(
    video_id: Optional[int] = Query(None),
    camera_id: Optional[int] = Query(None),
    violation_type: Optional[str] = Query(None),
    review_status: Optional[str] = Query(None),
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> ViolationListResponse:
    total, items = list_violations(
        db=db,
        video_id=video_id,
        camera_id=camera_id,
        violation_type=violation_type,
        review_status=review_status,
        min_confidence=min_confidence,
        skip=skip,
        limit=limit,
    )
    return ViolationListResponse(total=total, items=items)


@router.get("/{violation_id}", response_model=ViolationDetailRead)
def read_violation_detail(
    violation_id: int, db: Session = Depends(get_db)
) -> ViolationDetailRead:
    return get_violation_detail(db=db, violation_id=violation_id)


@router.get("/{violation_id}/evidence", response_model=List[EvidenceRead])
def read_violation_evidence(
    violation_id: int, db: Session = Depends(get_db)
) -> List[EvidenceRead]:
    detail = get_violation_detail(db=db, violation_id=violation_id)
    return detail.evidence_items


@router.patch("/{violation_id}/review", response_model=ViolationRead)
def review_violation(
    violation_id: int,
    body: ReviewActionRequest,
    reviewer: User = Depends(require_roles("admin", "reviewer")),
    db: Session = Depends(get_db),
) -> ViolationRead:
    if body.reviewer_id is None:
        body.reviewer_id = reviewer.id
    return submit_review_action(db=db, violation_id=violation_id, payload=body)
