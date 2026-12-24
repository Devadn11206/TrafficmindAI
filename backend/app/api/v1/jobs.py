"""Processing job status and retry endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.schemas.video import ProcessingJobRead
from backend.app.services.video_service import get_job, retry_job

router = APIRouter(prefix="/jobs", tags=["Processing Jobs"])


@router.get("/{job_id}", response_model=ProcessingJobRead)
def read_job(job_id: int, db: Session = Depends(get_db)) -> ProcessingJobRead:
    """Get real-time processing job status."""
    return get_job(db=db, job_id=job_id)


@router.post("/{job_id}/retry", response_model=ProcessingJobRead)
def retry_failed_job(job_id: int, db: Session = Depends(get_db)) -> ProcessingJobRead:
    """Reset a failed job back to queued and re-enqueue in Redis."""
    return retry_job(db=db, job_id=job_id)
