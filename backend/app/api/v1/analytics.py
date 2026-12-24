"""Complete Section 9.4 Traffic Analytics REST endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.services.analytics_service import (
    build_shift_summary_report,
    compute_compliance_analytics,
    compute_overview_analytics,
    compute_traffic_analytics,
    compute_vehicle_analytics,
    compute_violation_analytics,
)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/overview")
def read_overview_analytics(
    camera_id: Optional[int] = Query(None),
    intersection_id: Optional[int] = Query(None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return compute_overview_analytics(
        db=db, camera_id=camera_id, intersection_id=intersection_id
    )


@router.get("/vehicles")
def read_vehicle_analytics(
    video_id: Optional[int] = Query(None),
    camera_id: Optional[int] = Query(None),
    intersection_id: Optional[int] = Query(None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return compute_vehicle_analytics(
        db=db, video_id=video_id, camera_id=camera_id, intersection_id=intersection_id
    )


@router.get("/violations")
def read_violation_analytics(
    camera_id: Optional[int] = Query(None),
    intersection_id: Optional[int] = Query(None),
    violation_type: Optional[str] = Query(None),
    date_from: Optional[datetime] = Query(None),
    date_to: Optional[datetime] = Query(None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return compute_violation_analytics(
        db=db,
        camera_id=camera_id,
        intersection_id=intersection_id,
        violation_type=violation_type,
        date_from=date_from,
        date_to=date_to,
    )


@router.get("/compliance")
def read_compliance_analytics(
    camera_id: Optional[int] = Query(None),
    intersection_id: Optional[int] = Query(None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return compute_compliance_analytics(
        db=db, camera_id=camera_id, intersection_id=intersection_id
    )


@router.get("/traffic")
def read_traffic_analytics(
    camera_id: Optional[int] = Query(None),
    intersection_id: Optional[int] = Query(None),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    return compute_traffic_analytics(
        db=db, camera_id=camera_id, intersection_id=intersection_id
    )


@router.get("/shift-report")
def read_shift_report(
    camera_id: Optional[int] = Query(None),
    intersection_id: Optional[int] = Query(None),
    date_from: Optional[datetime] = Query(None),
    date_to: Optional[datetime] = Query(None),
    format: str = Query("json", pattern="^(json|html)$"),
    db: Session = Depends(get_db),
) -> Any:
    report = build_shift_summary_report(
        db=db,
        camera_id=camera_id,
        intersection_id=intersection_id,
        date_from=date_from,
        date_to=date_to,
    )
    if format == "html":
        return HTMLResponse(content=report["html_summary"])
    return report
