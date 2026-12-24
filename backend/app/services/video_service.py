"""Video ingestion, storage, metadata, and processing job orchestration service."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from ai_engine.ingestion import (
    CorruptedVideoError,
    InvalidVideoFormatError,
    extract_preview_frames,
    extract_video_metadata,
    generate_thumbnail,
    validate_video_file,
)
from backend.app.core.redis_client import get_redis
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera
from backend.app.models.video import ProcessingJob, Video
from backend.app.schemas.enums import JobStatus
from backend.app.schemas.video import (
    PreviewFrameRead,
    ProcessingJobRead,
    VideoDetailRead,
    VideoRead,
)

VIDEO_PROCESSING_QUEUE = "trafficmind:jobs:video_processing"


def _presign_from_storage_path(storage_path: Optional[str]) -> Optional[str]:
    if not storage_path or "/" not in storage_path:
        return None
    bucket, obj = storage_path.split("/", 1)
    try:
        return get_storage().get_presigned_url(bucket, obj)
    except Exception:
        return None


def _to_video_read(video: Video) -> VideoRead:
    latest_job = (
        sorted(video.jobs, key=lambda j: j.id, reverse=True)[0] if video.jobs else None
    )
    return VideoRead(
        id=video.id,
        camera_id=video.camera_id,
        filename=video.filename,
        storage_path=video.storage_path,
        thumbnail_path=video.thumbnail_path,
        thumbnail_url=_presign_from_storage_path(video.thumbnail_path),
        duration_sec=video.duration_sec,
        fps=video.fps,
        width=video.width,
        height=video.height,
        file_size_bytes=video.file_size_bytes,
        media_type=getattr(video, "media_type", "video"),
        source_image_count=getattr(video, "source_image_count", 1),
        recorded_at=video.recorded_at,
        uploaded_at=video.uploaded_at,
        latest_job=ProcessingJobRead.model_validate(latest_job) if latest_job else None,
    )


def ingest_uploaded_video(
    db: Session,
    file: UploadFile,
    camera_id: int,
    recorded_at: Optional[datetime] = None,
) -> VideoDetailRead:
    """Validate, extract metadata/thumbnail/frames, upload to MinIO, and persist DB rows."""
    camera = db.query(Camera).filter(Camera.id == camera_id).first()
    if not camera:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Camera with id={camera_id} not found.",
        )

    original_filename = Path(file.filename or "upload.mp4").name
    suffix = Path(original_filename).suffix.lower() or ".tmp"

    tmp_fd, tmp_path_str = tempfile.mkstemp(suffix=suffix)
    os.close(tmp_fd)
    tmp_path = Path(tmp_path_str)

    try:
        with tmp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        try:
            validation = validate_video_file(tmp_path, original_filename=original_filename)
        except InvalidVideoFormatError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except CorruptedVideoError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc

        metadata = extract_video_metadata(tmp_path, recorded_at=recorded_at)
        thumb_bytes = generate_thumbnail(tmp_path)
        preview_frames = extract_preview_frames(tmp_path, max_frames=12)

        storage = get_storage()
        uid = uuid.uuid4().hex[:12]
        video_obj = f"cameras/{camera.camera_code}/videos/{uid}_{original_filename}"
        video_storage_path = storage.upload_file(
            storage.bucket_videos,
            video_obj,
            tmp_path,
            content_type=file.content_type or "video/mp4",
        )

        video = Video(
            camera_id=camera.id,
            filename=original_filename,
            storage_path=video_storage_path,
            thumbnail_path=None,
            duration_sec=metadata.duration_sec,
            fps=metadata.fps,
            width=metadata.width,
            height=metadata.height,
            file_size_bytes=validation.file_size_bytes,
            recorded_at=metadata.recorded_at,
        )
        db.add(video)
        db.flush()

        thumb_obj = f"cameras/{camera.camera_code}/previews/{video.id}/thumbnail.jpg"
        video.thumbnail_path = storage.upload_bytes(
            storage.bucket_evidence, thumb_obj, thumb_bytes, content_type="image/jpeg"
        )

        frame_reads: List[PreviewFrameRead] = []
        for pf in preview_frames:
            frame_obj = (
                f"cameras/{camera.camera_code}/previews/{video.id}/"
                f"frame_{pf.frame_number:06d}_{pf.timestamp_sec:.3f}.jpg"
            )
            storage.upload_bytes(
                storage.bucket_evidence, frame_obj, pf.image_bytes, content_type="image/jpeg"
            )
            frame_reads.append(
                PreviewFrameRead(
                    frame_number=pf.frame_number,
                    timestamp_sec=pf.timestamp_sec,
                    image_url=storage.get_presigned_url(storage.bucket_evidence, frame_obj),
                )
            )

        job = ProcessingJob(
            video_id=video.id,
            status=JobStatus.QUEUED.value,
            progress_pct=0.0,
            current_stage="ingested",
        )
        db.add(job)
        db.commit()
        db.refresh(video)

        base_read = _to_video_read(video)
        return VideoDetailRead(
            **base_read.model_dump(),
            video_url=_presign_from_storage_path(video.storage_path),
            jobs=[ProcessingJobRead.model_validate(j) for j in video.jobs],
            preview_frames=frame_reads,
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def list_videos(
    db: Session, skip: int = 0, limit: int = 20, camera_id: Optional[int] = None
) -> Tuple[int, List[VideoRead]]:
    query = db.query(Video)
    if camera_id is not None:
        query = query.filter(Video.camera_id == camera_id)
    total = query.count()
    videos = query.order_by(Video.id.desc()).offset(skip).limit(limit).all()
    return total, [_to_video_read(v) for v in videos]


def get_video_detail(db: Session, video_id: int) -> VideoDetailRead:
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    camera = db.query(Camera).filter(Camera.id == video.camera_id).first()
    storage = get_storage()
    prefix = f"cameras/{camera.camera_code}/previews/{video.id}/frame_" if camera else ""
    preview_frames: List[PreviewFrameRead] = []
    if prefix:
        for obj_name in sorted(storage.list_objects(storage.bucket_evidence, prefix)):
            stem = Path(obj_name).stem  # frame_000010_0.333
            parts = stem.split("_")
            frame_num = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
            ts_sec = float(parts[2]) if len(parts) >= 3 else 0.0
            preview_frames.append(
                PreviewFrameRead(
                    frame_number=frame_num,
                    timestamp_sec=ts_sec,
                    image_url=storage.get_presigned_url(storage.bucket_evidence, obj_name),
                )
            )

    base_read = _to_video_read(video)
    return VideoDetailRead(
        **base_read.model_dump(),
        video_url=_presign_from_storage_path(video.storage_path),
        jobs=[
            ProcessingJobRead.model_validate(j)
            for j in sorted(video.jobs, key=lambda x: x.id, reverse=True)
        ],
        preview_frames=preview_frames,
    )


def trigger_video_processing(
    db: Session, video_id: int, mode: str = "ai_pipeline"
) -> ProcessingJobRead:
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    job = ProcessingJob(
        video_id=video.id,
        status=JobStatus.QUEUED.value,
        progress_pct=0.0,
        current_stage="queued_for_ai_pipeline",
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    payload = json.dumps(
        {"job_id": job.id, "video_id": video.id, "camera_id": video.camera_id, "mode": mode}
    )
    try:
        get_redis().enqueue(VIDEO_PROCESSING_QUEUE, payload)
    except Exception:
        pass  # BackgroundTasks handles dev-mode execution when Redis is offline

    if mode == "ingestion_check":
        now = datetime.now(timezone.utc)
        job.status = JobStatus.COMPLETED.value
        job.progress_pct = 100.0
        job.current_stage = "ingestion_check_completed"
        job.started_at = now
        job.completed_at = now
        db.commit()
        db.refresh(job)

    return ProcessingJobRead.model_validate(job)


def get_job(db: Session, job_id: int) -> ProcessingJobRead:
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Processing job not found.")
    return ProcessingJobRead.model_validate(job)


def retry_job(db: Session, job_id: int) -> ProcessingJobRead:
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Processing job not found.")
    if job.status != JobStatus.FAILED.value:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Only failed jobs can be retried (current status: {job.status}).",
        )

    job.status = JobStatus.QUEUED.value
    job.progress_pct = 0.0
    job.current_stage = "retried_queued"
    job.error_message = None
    job.completed_at = None
    db.commit()
    db.refresh(job)

    payload = json.dumps({"job_id": job.id, "video_id": job.video_id, "mode": "ai_pipeline"})
    get_redis().enqueue(VIDEO_PROCESSING_QUEUE, payload)
    return ProcessingJobRead.model_validate(job)


def delete_video(db: Session, video_id: int) -> None:
    """Delete video, all cascaded DB records, and MinIO objects."""
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    camera = db.query(Camera).filter(Camera.id == video.camera_id).first()
    storage = get_storage()

    # Delete raw video from traffic-videos
    if "/" in video.storage_path:
        bucket, obj = video.storage_path.split("/", 1)
        try:
            storage.client.remove_object(bucket, obj)
        except Exception:
            pass

    # Delete previews and annotated video from traffic-evidence
    if camera:
        for prefix in (
            f"cameras/{camera.camera_code}/previews/{video.id}/",
            f"cameras/{camera.camera_code}/annotated/{video.id}/",
        ):
            for obj_name in storage.list_objects(storage.bucket_evidence, prefix):
                try:
                    storage.client.remove_object(storage.bucket_evidence, obj_name)
                except Exception:
                    pass

    db.delete(video)
    db.commit()
