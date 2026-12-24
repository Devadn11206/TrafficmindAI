"""Video file format, size, and stream integrity validator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet

import cv2

SUPPORTED_EXTENSIONS: FrozenSet[str] = frozenset({".mp4", ".avi", ".mov", ".mkv"})
DEFAULT_MAX_FILE_SIZE_BYTES: int = 2 * 1024 * 1024 * 1024  # 2 GB


class InvalidVideoFormatError(ValueError):
    """Raised when the uploaded file has an unsupported extension or exceeds size limits."""


class CorruptedVideoError(ValueError):
    """Raised when the video stream cannot be opened or has invalid stream properties."""


@dataclass(frozen=True)
class VideoValidationResult:
    file_path: Path
    file_size_bytes: int
    fps: float
    width: int
    height: int
    total_frames: int
    duration_sec: float


def validate_video_file(
    file_path: str | Path,
    original_filename: str | None = None,
    max_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
) -> VideoValidationResult:
    """Validate extension, file size, and OpenCV stream readability."""
    path = Path(file_path)
    if not path.is_file():
        raise CorruptedVideoError("Video file does not exist on disk.")

    ext = Path(original_filename or path.name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InvalidVideoFormatError(
            f"Unsupported video format '{ext}'. Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    file_size = path.stat().st_size
    if file_size <= 0:
        raise CorruptedVideoError("Uploaded video file is empty (0 bytes).")
    if file_size > max_size_bytes:
        raise InvalidVideoFormatError(
            f"Video file size ({file_size} bytes) exceeds limit ({max_size_bytes} bytes)."
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise CorruptedVideoError("Unable to open video stream with OpenCV.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if fps <= 0 or width <= 0 or height <= 0:
            raise CorruptedVideoError(
                f"Invalid video stream properties: fps={fps}, width={width}, height={height}."
            )

        ret, _frame = cap.read()
        if not ret:
            raise CorruptedVideoError("Video stream contains no readable frames.")

        duration_sec = (total_frames / fps) if total_frames > 0 else 0.0
        if duration_sec <= 0:
            duration_sec = 1.0 / fps

        return VideoValidationResult(
            file_path=path,
            file_size_bytes=file_size,
            fps=fps,
            width=width,
            height=height,
            total_frames=max(total_frames, 1),
            duration_sec=duration_sec,
        )
    finally:
        cap.release()
