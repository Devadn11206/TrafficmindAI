"""Evidence Center catalog, Incident Report, and ZIP Export endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import require_roles
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.schemas.evidence import EvidenceListResponse, IncidentReportRead
from backend.app.services.active_learning_service import export_rejected_hard_negatives
from backend.app.services.evidence_service import (
    build_export_zip,
    build_incident_report,
    list_evidence_packages,
)

router = APIRouter(prefix="/evidence", tags=["Evidence Center"])


@router.get("", response_model=EvidenceListResponse)
def get_evidence_catalog(
    violation_type: Optional[str] = Query(None),
    review_status: Optional[str] = Query(None),
    camera_id: Optional[int] = Query(None),
    registration_number: Optional[str] = Query(None),
    date_from: Optional[datetime] = Query(None),
    date_to: Optional[datetime] = Query(None),
    has_video_clip: Optional[bool] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> EvidenceListResponse:
    total, items = list_evidence_packages(
        db=db,
        violation_type=violation_type,
        review_status=review_status,
        camera_id=camera_id,
        registration_number=registration_number,
        date_from=date_from,
        date_to=date_to,
        has_video_clip=has_video_clip,
        skip=skip,
        limit=limit,
    )
    return EvidenceListResponse(total=total, items=items)


@router.post("/export-hard-negatives")
def export_hard_negatives(
    _user: User = Depends(require_roles("admin", "reviewer")),
    db: Session = Depends(get_db),
) -> dict:
    return export_rejected_hard_negatives(db=db)


@router.get("/{violation_id}/report", response_model=IncidentReportRead)
def get_incident_report(
    violation_id: int, db: Session = Depends(get_db)
) -> IncidentReportRead:
    return build_incident_report(db=db, violation_id=violation_id)


@router.get("/{violation_id}/export-zip")
def export_evidence_zip(
    violation_id: int, db: Session = Depends(get_db)
) -> Response:
    filename, zip_bytes = build_export_zip(db=db, violation_id=violation_id)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
