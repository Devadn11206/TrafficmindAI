"""Camera CRUD, Homography Calibration, and Lane Configuration endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import require_roles
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.schemas.camera import (
    CalibrationRead,
    CalibrationRequest,
    CameraCreate,
    CameraDetailRead,
    CameraUpdate,
    LaneConfigCreate,
    LaneConfigRead,
)
from backend.app.schemas.common import CameraRead
from backend.app.services.camera_service import (
    calibrate_camera,
    create_camera,
    get_camera_detail,
    save_camera_lanes,
    update_camera,
)

router = APIRouter(prefix="/cameras", tags=["Cameras & Calibration"])


@router.get("/{camera_id}", response_model=CameraDetailRead)
def read_camera_detail(camera_id: int, db: Session = Depends(get_db)) -> CameraDetailRead:
    return get_camera_detail(db=db, camera_id=camera_id)


@router.post("", response_model=CameraRead, status_code=status.HTTP_201_CREATED)
def post_camera(
    payload: CameraCreate,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> CameraRead:
    cam = create_camera(db=db, payload=payload)
    return CameraRead.model_validate(cam)


@router.patch("/{camera_id}", response_model=CameraRead)
def patch_camera(
    camera_id: int,
    payload: CameraUpdate,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> CameraRead:
    cam = update_camera(db=db, camera_id=camera_id, payload=payload)
    return CameraRead.model_validate(cam)


@router.post("/{camera_id}/calibrate", response_model=CalibrationRead)
def post_calibrate_camera(
    camera_id: int,
    payload: CalibrationRequest,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> CalibrationRead:
    return calibrate_camera(db=db, camera_id=camera_id, payload=payload)


@router.post("/{camera_id}/lanes", response_model=List[LaneConfigRead])
@router.put("/{camera_id}/lanes", response_model=List[LaneConfigRead])
def upsert_camera_lanes(
    camera_id: int,
    lanes: List[LaneConfigCreate],
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> List[LaneConfigRead]:
    return save_camera_lanes(db=db, camera_id=camera_id, lanes=lanes)
