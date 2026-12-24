"""Video ingestion, listing, detail, and processing trigger endpoints."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import require_roles
from backend.app.core.database import get_db
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera
from backend.app.models.user import User
from backend.app.models.video import Video
from backend.app.schemas.video import (
    ProcessingJobRead,
    ProcessTriggerRequest,
    VideoDetailRead,
    VideoListResponse,
)
from backend.app.services.detection_service import get_annotated_object_name, run_phase3_detection_job
from backend.app.services.image_ingestion_service import (
    ALLOWED_IMAGE_EXTS,
    get_image_detail,
    ingest_and_process_images,
    run_existing_image_analysis_job,
)
from backend.app.services.video_service import (
    delete_video,
    get_video_detail,
    ingest_uploaded_video,
    list_videos,
    trigger_video_processing,
)

router = APIRouter(prefix="/videos", tags=["Videos"])


@router.post("/upload", response_model=VideoDetailRead, status_code=status.HTTP_201_CREATED)
def upload_video(
    file: UploadFile = File(...),
    camera_id: int = Form(...),
    recorded_at: Optional[datetime] = Form(None),
    _user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
) -> VideoDetailRead:
    """Upload a traffic video (or image), extract metadata/thumbnail/preview frames, and persist."""
    if Path(file.filename or "").suffix.lower() in ALLOWED_IMAGE_EXTS:
        return ingest_and_process_images(
            db=db, files=[file], camera_id=camera_id, recorded_at=recorded_at, auto_process=True
        )[0]
    return ingest_uploaded_video(db=db, file=file, camera_id=camera_id, recorded_at=recorded_at)


@router.get("", response_model=VideoListResponse)
def get_videos(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    camera_id: Optional[int] = Query(None),
    db: Session = Depends(get_db),
) -> VideoListResponse:
    """List uploaded videos with pagination and latest processing job status."""
    total, items = list_videos(db=db, skip=skip, limit=limit, camera_id=camera_id)
    return VideoListResponse(total=total, items=items)


@router.get("/{video_id}", response_model=VideoDetailRead)
def get_video(video_id: int, db: Session = Depends(get_db)) -> VideoDetailRead:
    """Get full video (or image) metadata, presigned URLs, jobs, and extracted preview frames."""
    vid = db.query(Video).filter(Video.id == video_id).first()
    if vid and getattr(vid, "media_type", "video") == "image":
        return get_image_detail(db=db, image_id=video_id)
    return get_video_detail(db=db, video_id=video_id)


@router.get("/{video_id}/stream")
def stream_video(
    video_id: int,
    kind: str = Query("annotated", pattern="^(annotated|original)$"),
    db: Session = Depends(get_db),
) -> StreamingResponse:
    """Stream annotated or original MP4 directly from MinIO."""
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    storage = get_storage()
    if kind == "annotated":
        camera = db.query(Camera).filter(Camera.id == video.camera_id).first()
        if not camera:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")
        bucket = storage.bucket_evidence
        obj_name = get_annotated_object_name(camera.camera_code, video.id)
    else:
        bucket, obj_name = video.storage_path.split("/", 1)

    try:
        obj = storage.client.get_object(bucket, obj_name)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video stream not found.") from exc

    return StreamingResponse(
        obj.stream(64 * 1024),
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"},
    )


@router.post("/{video_id}/process", response_model=ProcessingJobRead)
def process_video(
    video_id: int,
    background_tasks: BackgroundTasks,
    body: Optional[ProcessTriggerRequest] = None,
    _user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
) -> ProcessingJobRead:
    """Enqueue a video for AI pipeline processing (or ingestion_check dry-run)."""
    mode = body.mode if body else "ai_pipeline"
    job = trigger_video_processing(db=db, video_id=video_id, mode=mode)
    if mode == "ai_pipeline":
        vid = db.query(Video).filter(Video.id == video_id).first()
        if vid and getattr(vid, "media_type", "video") == "image":
            return run_existing_image_analysis_job(db=db, video_id=video_id, job_id=job.id)
        else:
            background_tasks.add_task(run_phase3_detection_job, job.id)
    return job


@router.delete("/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_video(
    video_id: int,
    _user: User = Depends(require_roles("admin", "operator")),
    db: Session = Depends(get_db),
) -> None:
    """Delete a video and all related tracks, detections, counts, jobs, and MinIO files."""
    delete_video(db=db, video_id=video_id)
