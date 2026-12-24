"""Vehicle track query endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.schemas.tracking import VehicleTrackDetailRead, VehicleTrackListResponse
from backend.app.services.tracking_service import get_track_detail, list_tracks

router = APIRouter(prefix="/tracks", tags=["Vehicle Tracks"])


@router.get("", response_model=VehicleTrackListResponse)
def get_tracks(
    video_id: Optional[int] = Query(None),
    camera_id: Optional[int] = Query(None),
    vehicle_class: Optional[str] = Query(None),
    has_violations: Optional[bool] = Query(None),
    plate_status: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> VehicleTrackListResponse:
    total, items = list_tracks(
        db=db,
        video_id=video_id,
        camera_id=camera_id,
        vehicle_class=vehicle_class,
        has_violations=has_violations,
        plate_status=plate_status,
        search=search,
        skip=skip,
        limit=limit,
    )
    return VehicleTrackListResponse(total=total, items=items)


@router.get("/{track_id}", response_model=VehicleTrackDetailRead)
def read_track_detail(track_id: int, db: Session = Depends(get_db)) -> VehicleTrackDetailRead:
    return get_track_detail(db=db, track_id=track_id)
