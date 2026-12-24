"""TRAFFICMIND AI — Video Ingestion Package."""

from ai_engine.ingestion.validator import (
    CorruptedVideoError,
    InvalidVideoFormatError,
    VideoValidationResult,
    validate_video_file,
)
from ai_engine.ingestion.video_processor import (
    ExtractedFrame,
    VideoMetadata,
    extract_preview_frames,
    extract_video_metadata,
    generate_thumbnail,
)

__all__ = [
    "InvalidVideoFormatError",
    "CorruptedVideoError",
    "VideoValidationResult",
    "validate_video_file",
    "ExtractedFrame",
    "VideoMetadata",
    "extract_video_metadata",
    "generate_thumbnail",
    "extract_preview_frames",
]
