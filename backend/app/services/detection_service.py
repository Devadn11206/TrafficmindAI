"""Phase 3 Detection Service: downloads video, runs InferenceEngine, persists detections & annotated MP4."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from ai_engine.analytics.vehicle_counter import CountingLine
from ai_engine.behavior import LaneZone
from ai_engine.behavior.signal_violation_detector import StopLineConfig
from ai_engine.inference import VideoInferenceEngine
from backend.app.core.database import SessionLocal
from backend.app.core.redis_client import get_redis
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera, LaneConfiguration
from backend.app.models.intelligence import Detection
from backend.app.models.video import ProcessingJob, Video
from backend.app.schemas.detection import DetectionRead, VideoDetectionSummary
from backend.app.schemas.enums import JobStatus
from backend.app.services.plate_service import persist_plate_results
from backend.app.services.tracking_service import persist_tracking_results
from backend.app.services.violation_service import (
    persist_behavior_violations,
    persist_helmet_results,
    persist_seatbelt_results,
    persist_signal_violations,
    persist_speed_violations,
)


def get_annotated_object_name(camera_code: str, video_id: int) -> str:
    return f"cameras/{camera_code}/annotated/{video_id}/annotated.mp4"


def run_phase3_detection_job(job_id: int) -> None:
    """Execute Phase 3 vehicle detection pipeline for a processing job with Redis lock."""
    redis_client = None
    lock_key = f"trafficmind:lock:job:{job_id}"
    try:
        redis_client = get_redis().client
        if not redis_client.set(lock_key, "1", nx=True, ex=600):
            return
    except Exception:
        redis_client = None

    db = SessionLocal()
    tmp_dir: Optional[tempfile.TemporaryDirectory] = None
    try:
        job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if not job:
            return
        video = db.query(Video).filter(Video.id == job.video_id).first()
        if not video:
            job.status = JobStatus.FAILED.value
            job.error_message = "Associated video record not found."
            db.commit()
            return
        camera = db.query(Camera).filter(Camera.id == video.camera_id).first()
        if not camera:
            job.status = JobStatus.FAILED.value
            job.error_message = "Associated camera record not found."
            db.commit()
            return

        job.status = JobStatus.PROCESSING.value
        job.progress_pct = 5.0
        job.current_stage = "running_vehicle_detection"
        job.started_at = datetime.now(timezone.utc)
        job.error_message = None
        db.commit()

        tmp_dir = tempfile.TemporaryDirectory()
        tmp_path = Path(tmp_dir.name)
        local_input = tmp_path / video.filename
        local_output = tmp_path / "annotated.mp4"

        storage = get_storage()
        bucket, obj_name = video.storage_path.split("/", 1)
        storage.client.fget_object(bucket, obj_name, str(local_input))

        last_pct = 0.0

        def _on_progress(pct: float, stage: str) -> None:
            nonlocal last_pct
            if pct - last_pct < 5.0 and pct < 95.0:
                return
            last_pct = pct
            job.progress_pct = pct
            job.current_stage = stage
            db.commit()
            try:
                get_redis().publish(
                    "trafficmind:job_updates",
                    json.dumps({"job_id": job.id, "video_id": video.id, "progress_pct": pct, "stage": stage}),
                )
            except Exception:
                pass
            try:
                from backend.app.websocket.manager import ws_manager

                ws_manager.publish_sync(
                    f"job:{job.id}",
                    "job_progress",
                    {
                        "job_id": job.id,
                        "video_id": video.id,
                        "status": job.status,
                        "progress_pct": pct,
                        "current_stage": stage,
                    },
                )
            except Exception:
                pass

        # Load camera homography calibration & speed limit if calibrated
        h_matrix = None
        speed_tol = 5.0
        if camera.calibration and camera.calibration.is_calibrated:
            h_matrix = (camera.calibration.homography_matrix or {}).get("matrix")
            speed_tol = camera.calibration.speed_tolerance_kmph
        speed_lim = camera.lanes[0].speed_limit_kmph if camera.lanes else 40.0

        # Build LaneZone & StopLineConfig objects
        lane_zones: List[LaneZone] = []
        stop_lines: List[StopLineConfig] = []
        scale_x = (video.width / camera.resolution_width) if camera.resolution_width else 1.0
        scale_y = (video.height / camera.resolution_height) if camera.resolution_height else 1.0
        for ln in camera.lanes:
            pts = (ln.polygon_coords or {}).get("points", [])
            if len(pts) >= 3:
                lane_zones.append(
                    LaneZone(
                        lane_id=ln.id,
                        lane_name=ln.lane_name,
                        polygon_points=[(float(p[0]) * scale_x, float(p[1]) * scale_y) for p in pts],
                        allowed_direction_deg=ln.allowed_direction_deg,
                    )
                )
            sl_pts = (ln.stop_line_coords or {}).get("line", [])
            if len(sl_pts) == 2:
                stop_lines.append(
                    StopLineConfig(
                        lane_id=ln.id,
                        lane_name=ln.lane_name,
                        p1=(float(sl_pts[0][0]) * scale_x, float(sl_pts[0][1]) * scale_y),
                        p2=(float(sl_pts[1][0]) * scale_x, float(sl_pts[1][1]) * scale_y),
                        allowed_direction_deg=ln.allowed_direction_deg,
                    )
                )

        sig_cfg = camera.signal_roi_coords or {}
        sig_roi = sig_cfg.get("bbox")
        sig_orient = sig_cfg.get("orientation", "vertical")

        # Use full-width / auto-oriented counting gate across the entire road
        counting_lines: List[CountingLine] = []

        stride = max(1, int(os.getenv("FRAME_STRIDE", "2")))
        engine = VideoInferenceEngine(frame_stride=stride)
        result = engine.run_vehicle_detection(
            video_path=local_input,
            output_mp4_path=local_output,
            counting_lines=counting_lines or None,
            lanes=lane_zones or None,
            stop_lines=stop_lines or None,
            signal_roi=sig_roi,
            signal_orientation=sig_orient,
            red_light_grace_sec=camera.red_light_grace_sec,
            homography_matrix=h_matrix,
            speed_limit_kmph=speed_lim,
            speed_tolerance_kmph=speed_tol,
            progress_callback=_on_progress,
        )

        # Clear previous Phase 3 detections for this video to prevent duplicates on re-run
        db.query(Detection).filter(
            Detection.video_id == video.id,
            Detection.module_name == "vehicle_detector",
        ).delete()

        track_code_to_id = persist_tracking_results(
            db=db,
            video=video,
            tracks=result.tracks,
            counting_events=result.counting_events,
            track_speeds=result.track_speeds,
            obs_ground=result.obs_ground,
        )

        persist_helmet_results(
            db=db,
            video=video,
            camera=camera,
            track_code_to_id=track_code_to_id,
            occupants=result.occupants,
            captured_violations=result.violations,
        )

        persist_seatbelt_results(
            db=db,
            video=video,
            camera=camera,
            track_code_to_id=track_code_to_id,
            occupants=result.seatbelt_occupants,
            captured_violations=result.seatbelt_violations,
        )

        persist_speed_violations(
            db=db,
            video=video,
            camera=camera,
            track_code_to_id=track_code_to_id,
            speed_violations=result.speed_violations,
        )

        persist_behavior_violations(
            db=db,
            video=video,
            camera=camera,
            track_code_to_id=track_code_to_id,
            behavior_violations=result.behavior_violations,
        )

        persist_signal_violations(
            db=db,
            video=video,
            camera=camera,
            track_code_to_id=track_code_to_id,
            signal_violations=result.signal_violations,
        )

        persist_plate_results(
            db=db,
            video=video,
            camera=camera,
            track_code_to_id=track_code_to_id,
            plates=result.plates,
        )

        detection_rows = [
            Detection(
                video_id=video.id,
                track_id=track_code_to_id.get(d.track_code),
                frame_number=d.frame_number,
                module_name="vehicle_detector",
                label=d.vehicle_class,
                confidence=d.confidence,
                bbox=d.bbox,
                model_version=result.model_version,
                raw_metadata=None,
            )
            for d in result.detections
        ]
        if detection_rows:
            db.bulk_save_objects(detection_rows)

        annotated_obj = get_annotated_object_name(camera.camera_code, video.id)
        storage.upload_file(
            storage.bucket_evidence,
            annotated_obj,
            result.annotated_video_path,
            content_type="video/mp4",
        )

        job.status = JobStatus.COMPLETED.value
        job.progress_pct = 100.0
        job.current_stage = "vehicle_detection_completed"
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        try:
            from backend.app.websocket.manager import ws_manager

            ws_manager.publish_sync(
                f"job:{job.id}",
                "job_progress",
                {
                    "job_id": job.id,
                    "video_id": video.id,
                    "status": job.status,
                    "progress_pct": 100.0,
                    "current_stage": job.current_stage,
                },
            )
            ws_manager.publish_sync(
                f"camera:{camera.id}",
                "traffic_stats_updated",
                {"camera_id": camera.id, "video_id": video.id},
            )
        except Exception:
            pass
    except Exception as exc:
        db.rollback()
        job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if job:
            job.status = JobStatus.FAILED.value
            job.current_stage = "failed"
            job.error_message = str(exc)[:1000]
            job.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
        db.close()
        if redis_client is not None:
            try:
                redis_client.delete(lock_key)
            except Exception:
                pass


def list_detections(
    db: Session,
    video_id: Optional[int] = None,
    frame_number: Optional[int] = None,
    label: Optional[str] = None,
    min_confidence: Optional[float] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[int, List[DetectionRead]]:
    query = db.query(Detection)
    if video_id is not None:
        query = query.filter(Detection.video_id == video_id)
    if frame_number is not None:
        query = query.filter(Detection.frame_number == frame_number)
    if label is not None:
        query = query.filter(Detection.label == label)
    if min_confidence is not None:
        query = query.filter(Detection.confidence >= min_confidence)

    total = query.count()
    rows = query.order_by(Detection.frame_number.asc(), Detection.id.asc()).offset(skip).limit(limit).all()
    return total, [DetectionRead.model_validate(r) for r in rows]


def get_video_detection_summary(db: Session, video_id: int) -> VideoDetectionSummary:
    video = db.query(Video).filter(Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found.")

    camera = db.query(Camera).filter(Camera.id == video.camera_id).first()
    rows = (
        db.query(Detection.label, func.count(Detection.id))
        .filter(Detection.video_id == video_id, Detection.module_name == "vehicle_detector")
        .group_by(Detection.label)
        .all()
    )
    class_counts: Dict[str, int] = {label: int(cnt) for label, cnt in rows}
    total_detections = sum(class_counts.values())

    distinct_frames = (
        db.query(func.count(func.distinct(Detection.frame_number)))
        .filter(Detection.video_id == video_id, Detection.module_name == "vehicle_detector")
        .scalar()
        or 0
    )
    avg_per_frame = round(total_detections / distinct_frames, 2) if distinct_frames > 0 else 0.0

    latest_det = (
        db.query(Detection.model_version)
        .filter(Detection.video_id == video_id, Detection.module_name == "vehicle_detector")
        .first()
    )
    model_version = latest_det[0] if latest_det else None

    annotated_url: Optional[str] = None
    if camera:
        storage = get_storage()
        obj_name = get_annotated_object_name(camera.camera_code, video.id)
        try:
            storage.client.stat_object(storage.bucket_evidence, obj_name)
            annotated_url = storage.get_presigned_url(storage.bucket_evidence, obj_name)
        except Exception:
            annotated_url = None

    return VideoDetectionSummary(
        video_id=video_id,
        total_detections=total_detections,
        avg_vehicles_per_frame=avg_per_frame,
        class_counts=class_counts,
        model_version=model_version,
        annotated_video_url=annotated_url,
    )
