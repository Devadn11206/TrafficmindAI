"""Standardized EvidencePackageBuilder with SHA-256 provenance and universal context clips."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ai_engine.evidence.image_capture import capture_violation_evidence
from ai_engine.evidence.video_clipper import extract_context_clip


@dataclass
class EvidenceArtifact:
    evidence_type: str  # full_frame | vehicle_crop | violation_crop | plate_crop | video_clip
    filename: str
    content_type: str
    data: bytes
    sha256_digest: str
    frame_number: Optional[int] = None
    clip_start_sec: Optional[float] = None
    clip_end_sec: Optional[float] = None
    metadata_json: Dict[str, Any] = field(default_factory=dict)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _burn_footer(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, max(0, h - 28)), (w, h), (15, 23, 42), -1)
    cv2.putText(
        out,
        text,
        (10, max(18, h - 9)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out


class EvidencePackageBuilder:
    """Builds tamper-evident JPEG + H.264 MP4 evidence packages for any violation type."""

    @staticmethod
    def build(
        frame: np.ndarray,
        vehicle_bbox: List[float],
        violation_type: str,
        track_code: str,
        frame_number: int,
        event_timestamp_utc: datetime,
        camera_code: str = "CAM_001",
        intersection_code: str = "INT_001",
        video_filename: str = "video.mp4",
        model_version: str = "trafficmind_v1",
        confidence: float = 0.90,
        head_or_roi_bbox: Optional[List[float]] = None,
        plate_crop_img: Optional[np.ndarray] = None,
        source_video_path: Optional[str | Path] = None,
        event_sec: float = 0.0,
        filmstrip_frames: Optional[List[Tuple[int, int, np.ndarray]]] = None,
    ) -> List[EvidenceArtifact]:
        ts_iso = event_timestamp_utc.astimezone(timezone.utc).isoformat()
        footer = f"{intersection_code} | {camera_code} | {track_code} | F#{frame_number} | {ts_iso}"
        burned_frame = _burn_footer(frame, footer)

        bufs = capture_violation_evidence(
            frame=burned_frame,
            vehicle_bbox=vehicle_bbox,
            head_bbox=head_or_roi_bbox,
            label_text=f"{track_code} {violation_type.upper()}",
        )

        base_meta = {
            "camera_code": camera_code,
            "intersection_code": intersection_code,
            "video_filename": video_filename,
            "frame_number": frame_number,
            "event_timestamp_utc": ts_iso,
            "model_version": model_version,
            "confidence": confidence,
            "track_code": track_code,
        }

        artifacts: List[EvidenceArtifact] = []
        for ev_type, fname, jpg in (
            ("full_frame", "full_frame.jpg", bufs.full_frame_jpg),
            ("vehicle_crop", "vehicle_crop.jpg", bufs.vehicle_crop_jpg),
            ("violation_crop", "violation_crop.jpg", bufs.violation_crop_jpg),
        ):
            digest = _sha256_hex(jpg)
            artifacts.append(
                EvidenceArtifact(
                    evidence_type=ev_type,
                    filename=fname,
                    content_type="image/jpeg",
                    data=jpg,
                    sha256_digest=digest,
                    frame_number=frame_number,
                    metadata_json={**base_meta, "sha256_digest": digest},
                )
            )

        if plate_crop_img is not None and plate_crop_img.size > 0:
            ok, p_buf = cv2.imencode(".jpg", plate_crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                p_bytes = p_buf.tobytes()
                digest = _sha256_hex(p_bytes)
                artifacts.append(
                    EvidenceArtifact(
                        evidence_type="plate_crop",
                        filename="plate_crop.jpg",
                        content_type="image/jpeg",
                        data=p_bytes,
                        sha256_digest=digest,
                        frame_number=frame_number,
                        metadata_json={**base_meta, "sha256_digest": digest},
                    )
                )

        if source_video_path is not None:
            clip_res = extract_context_clip(source_video_path, event_sec=event_sec, pre_sec=2.5, post_sec=2.5)
            if clip_res is not None:
                clip_bytes, c_start, c_end = clip_res
                digest = _sha256_hex(clip_bytes)
                artifacts.append(
                    EvidenceArtifact(
                        evidence_type="video_clip",
                        filename="context_clip.mp4",
                        content_type="video/mp4",
                        data=clip_bytes,
                        sha256_digest=digest,
                        frame_number=frame_number,
                        clip_start_sec=c_start,
                        clip_end_sec=c_end,
                        metadata_json={**base_meta, "sha256_digest": digest},
                    )
                )

        if filmstrip_frames:
            offset_names = {
                -2: "filmstrip_t_minus_2.jpg",
                -1: "filmstrip_t_minus_1.jpg",
                0: "filmstrip_peak.jpg",
                1: "filmstrip_t_plus_1.jpg",
                2: "filmstrip_t_plus_2.jpg",
            }
            for seq_offset, f_num, f_img in filmstrip_frames:
                if f_img is None or f_img.size == 0:
                    continue
                ok, f_buf = cv2.imencode(".jpg", f_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not ok:
                    continue
                f_bytes = f_buf.tobytes()
                digest = _sha256_hex(f_bytes)
                artifacts.append(
                    EvidenceArtifact(
                        evidence_type="filmstrip_frame",
                        filename=offset_names.get(seq_offset, f"filmstrip_{seq_offset}.jpg"),
                        content_type="image/jpeg",
                        data=f_bytes,
                        sha256_digest=digest,
                        frame_number=f_num,
                        metadata_json={
                            **base_meta,
                            "sequence_offset": seq_offset,
                            "sha256_digest": digest,
                        },
                    )
                )

        return artifacts
