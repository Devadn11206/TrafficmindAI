"""Image upload, listing, and single-frame forensic inspection endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import require_roles
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.schemas.video import VideoDetailRead, VideoListResponse
from backend.app.services.image_ingestion_service import (
    get_image_detail,
    ingest_and_process_images,
    list_images,
)

router = APIRouter(prefix="/images", tags=["Images"])


@router.post("/upload", response_model=List[VideoDetailRead], status_code=status.HTTP_201_CREATED)
def upload_images(
    files: List[UploadFile] = File(...),
    camera_id: int = Form(...),
    recorded_at: Optional[datetime] = Form(None),
    auto_process: bool = Form(True),
    _user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
) -> List[VideoDetailRead]:
    """Upload one or more traffic images (.jpg, .jpeg, .png, .webp) and run single-frame AI forensics."""
    return ingest_and_process_images(
        db=db,
        files=files,
        camera_id=camera_id,
        recorded_at=recorded_at,
        auto_process=auto_process,
    )


@router.get("", response_model=VideoListResponse)
def get_images(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    camera_id: Optional[int] = Query(None),
    db: Session = Depends(get_db),
) -> VideoListResponse:
    total, items = list_images(db=db, skip=skip, limit=limit, camera_id=camera_id)
    return VideoListResponse(total=total, items=items)


@router.get("/{image_id}", response_model=VideoDetailRead)
def get_image(image_id: int, db: Session = Depends(get_db)) -> VideoDetailRead:
    return get_image_detail(db=db, image_id=image_id)
