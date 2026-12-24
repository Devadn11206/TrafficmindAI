"""Camera CRUD, Homography Calibration, and Lane Configuration service."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from ai_engine.analytics.camera_calibrator import compute_homography
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera, CameraCalibration, LaneConfiguration
from backend.app.models.video import Video
from backend.app.schemas.camera import (
    CalibrationRead,
    CalibrationRequest,
    CameraCreate,
    CameraDetailRead,
    CameraUpdate,
    LaneConfigCreate,
    LaneConfigRead,
)


def _presign(storage_path: Optional[str]) -> Optional[str]:
    if not storage_path or "/" not in storage_path:
        return None
    bucket, obj = storage_path.split("/", 1)
    try:
        return get_storage().get_presigned_url(bucket, obj)
    except Exception:
        return None


def get_camera_detail(db: Session, camera_id: int) -> CameraDetailRead:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")

    latest_video = (
        db.query(Video)
        .filter(Video.camera_id == cam.id, Video.thumbnail_path.isnot(None))
        .order_by(Video.id.desc())
        .first()
    )
    snap_url = _presign(latest_video.thumbnail_path) if latest_video else None

    return CameraDetailRead(
        id=cam.id,
        intersection_id=cam.intersection_id,
        camera_code=cam.camera_code,
        name=cam.name,
        stream_url=cam.stream_url,
        camera_angle=cam.camera_angle,
        resolution_width=cam.resolution_width,
        resolution_height=cam.resolution_height,
        fps=cam.fps,
        is_active=cam.is_active,
        operational_status=cam.operational_status,
        signal_roi_coords=cam.signal_roi_coords,
        red_light_grace_sec=cam.red_light_grace_sec,
        created_at=cam.created_at,
        calibration=CalibrationRead.model_validate(cam.calibration) if cam.calibration else None,
        lanes=[LaneConfigRead.model_validate(l) for l in cam.lanes],
        reference_snapshot_url=snap_url,
    )


def create_camera(db: Session, payload: CameraCreate) -> Camera:
    existing = db.query(Camera).filter(Camera.camera_code == payload.camera_code).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Camera code '{payload.camera_code}' already exists.",
        )
    cam = Camera(**payload.model_dump())
    db.add(cam)
    db.commit()
    db.refresh(cam)
    return cam


def update_camera(db: Session, camera_id: int, payload: CameraUpdate) -> Camera:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")
    for k, v in payload.model_dump(exclude_unset=True).items():
        setattr(cam, k, v)
    db.commit()
    db.refresh(cam)
    return cam


def calibrate_camera(
    db: Session, camera_id: int, payload: CalibrationRequest
) -> CalibrationRead:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")

    try:
        res = compute_homography(payload.image_points, payload.ground_points_m)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    cal = db.query(CameraCalibration).filter(CameraCalibration.camera_id == cam.id).first()
    if not cal:
        cal = CameraCalibration(camera_id=cam.id)
        db.add(cal)

    cal.homography_matrix = {"matrix": res.homography_matrix, "reprojection_error_m": res.reprojection_error_m}
    cal.reference_points = {
        "image_points": payload.image_points,
        "ground_points_m": payload.ground_points_m,
    }
    cal.speed_tolerance_kmph = payload.speed_tolerance_kmph
    cal.is_calibrated = res.is_valid
    cal.calibrated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(cal)
    return CalibrationRead.model_validate(cal)


def save_camera_lanes(
    db: Session, camera_id: int, lanes: List[LaneConfigCreate]
) -> List[LaneConfigRead]:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")

    db.query(LaneConfiguration).filter(LaneConfiguration.camera_id == cam.id).delete()
    created: List[LaneConfiguration] = []
    for ln in lanes:
        row = LaneConfiguration(camera_id=cam.id, **ln.model_dump())
        db.add(row)
        created.append(row)
    db.commit()
    for r in created:
        db.refresh(r)
    return [LaneConfigRead.model_validate(r) for r in created]
