"""Pydantic v2 schemas for Video Ingestion and Processing Jobs."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class ProcessingJobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    video_id: int
    status: str
    progress_pct: float
    current_stage: Optional[str] = None
    error_message: Optional[str] = None
    worker_id: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime


class PreviewFrameRead(BaseModel):
    frame_number: int
    timestamp_sec: float
    image_url: str


class VideoRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    camera_id: int
    filename: str
    storage_path: str
    thumbnail_path: Optional[str] = None
    thumbnail_url: Optional[str] = None
    duration_sec: float
    fps: float
    width: int
    height: int
    file_size_bytes: int
    media_type: str = "video"
    source_image_count: int = 1
    annotated_image_url: Optional[str] = None
    recorded_at: Optional[datetime] = None
    uploaded_at: datetime
    latest_job: Optional[ProcessingJobRead] = None


class VideoDetailRead(VideoRead):
    video_url: Optional[str] = None
    jobs: List[ProcessingJobRead] = []
    preview_frames: List[PreviewFrameRead] = []


class VideoListResponse(BaseModel):
    total: int
    items: List[VideoRead]


class ProcessTriggerRequest(BaseModel):
    mode: str = "ai_pipeline"
