"""Video metadata extraction, thumbnail generation, and synchronized frame sampling."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import cv2

from ai_engine.ingestion.validator import CorruptedVideoError


@dataclass(frozen=True)
class VideoMetadata:
    fps: float
    width: int
    height: int
    total_frames: int
    duration_sec: float
    codec: str
    recorded_at: datetime


@dataclass(frozen=True)
class ExtractedFrame:
    frame_number: int
    timestamp_sec: float
    image_bytes: bytes


def _decode_fourcc(fourcc_int: int) -> str:
    if fourcc_int <= 0:
        return "unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    codec = "".join(c for c in chars if c.isprintable()).strip()
    return codec or "unknown"


def _resize_preserving_aspect(frame, max_width: int = 640):
    h, w = frame.shape[:2]
    if w <= max_width or w == 0:
        return frame
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def extract_video_metadata(
    file_path: str | Path,
    recorded_at: Optional[datetime] = None,
) -> VideoMetadata:
    """Extract exact video stream metadata using OpenCV."""
    cap = cv2.VideoCapture(str(file_path))
    try:
        if not cap.isOpened():
            raise CorruptedVideoError("Failed to open video for metadata extraction.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)

        if fps <= 0 or width <= 0 or height <= 0:
            raise CorruptedVideoError("Invalid video metadata.")

        duration_sec = (total_frames / fps) if total_frames > 0 else (1.0 / fps)
        ts = recorded_at or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        return VideoMetadata(
            fps=round(fps, 3),
            width=width,
            height=height,
            total_frames=max(total_frames, 1),
            duration_sec=round(duration_sec, 3),
            codec=_decode_fourcc(fourcc),
            recorded_at=ts,
        )
    finally:
        cap.release()


def generate_thumbnail(file_path: str | Path, max_width: int = 480) -> bytes:
    """Generate a representative JPEG thumbnail at ~10% duration or first valid frame."""
    cap = cv2.VideoCapture(str(file_path))
    try:
        if not cap.isOpened():
            raise CorruptedVideoError("Failed to open video for thumbnail generation.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_frame = max(0, int(total_frames * 0.1)) if total_frames > 1 else 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if not ret or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if not ret or frame is None:
            raise CorruptedVideoError("Could not read a frame for thumbnail generation.")

        resized = _resize_preserving_aspect(frame, max_width=max_width)
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise CorruptedVideoError("Failed to encode thumbnail JPEG.")
        return buf.tobytes()
    finally:
        cap.release()


def extract_preview_frames(
    file_path: str | Path,
    max_frames: int = 12,
    max_width: int = 640,
) -> List[ExtractedFrame]:
    """Extract up to `max_frames` evenly spaced preview frames with exact frame_number & timestamp_sec."""
    cap = cv2.VideoCapture(str(file_path))
    try:
        if not cap.isOpened():
            raise CorruptedVideoError("Failed to open video for frame extraction.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            total_frames = 1

        count = min(max_frames, total_frames)
        if count == 1:
            indices = [0]
        else:
            step = (total_frames - 1) / float(count - 1)
            indices = sorted({int(round(i * step)) for i in range(count)})

        frames: List[ExtractedFrame] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue
            resized = _resize_preserving_aspect(frame, max_width=max_width)
            ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if not ok:
                continue
            frames.append(
                ExtractedFrame(
                    frame_number=idx,
                    timestamp_sec=round(idx / fps, 3),
                    image_bytes=buf.tobytes(),
                )
            )

        if not frames:
            raise CorruptedVideoError("No preview frames could be extracted from video.")
        return frames
    finally:
        cap.release()
