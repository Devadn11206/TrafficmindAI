"""Live RTSP / IP camera stream control and snapshot endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import require_roles
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.workers.stream_worker import stream_manager

router = APIRouter(prefix="/cameras", tags=["Live Streams"])


class StreamStartRequest(BaseModel):
    stream_url: Optional[str] = None


class StreamStatusRead(BaseModel):
    camera_id: int
    camera_code: str
    stream_status: str
    source_url: Optional[str] = None
    frames_read: int
    measured_fps: float
    reconnect_attempts: int
    last_error: Optional[str] = None
    buffer_size: int


@router.post("/{camera_id}/stream/start", response_model=StreamStatusRead)
def start_camera_stream(
    camera_id: int,
    body: Optional[StreamStartRequest] = None,
    _user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
) -> StreamStatusRead:
    data = stream_manager.start_stream(
        db=db,
        camera_id=camera_id,
        stream_url_override=body.stream_url if body else None,
    )
    return StreamStatusRead(**data)


@router.post("/{camera_id}/stream/stop", response_model=StreamStatusRead)
def stop_camera_stream(
    camera_id: int,
    _user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
) -> StreamStatusRead:
    data = stream_manager.stop_stream(db=db, camera_id=camera_id)
    return StreamStatusRead(**data)


@router.get("/{camera_id}/stream/status", response_model=StreamStatusRead)
def get_camera_stream_status(
    camera_id: int,
    db: Session = Depends(get_db),
) -> StreamStatusRead:
    data = stream_manager.get_status(db=db, camera_id=camera_id)
    return StreamStatusRead(**data)


@router.get("/{camera_id}/stream/snapshot")
def get_camera_stream_snapshot(
    camera_id: int,
    db: Session = Depends(get_db),
) -> Response:
    jpg = stream_manager.get_snapshot_jpeg(db=db, camera_id=camera_id)
    return Response(content=jpg, media_type="image/jpeg")
