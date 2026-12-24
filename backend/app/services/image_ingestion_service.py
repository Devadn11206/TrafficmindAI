"""Image upload, validation, MinIO persistence, and single-frame AI forensic analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile, status
from sqlalchemy.orm import Session

from ai_engine.inference.image_analyzer import ImageInferenceEngine
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera, Intersection
from backend.app.models.intelligence import Detection, Evidence, NumberPlate, VehicleCount, Violation
from backend.app.models.tracking import Occupant, VehicleTrack
from backend.app.models.video import ProcessingJob, Video
from backend.app.schemas.enums import JobStatus, ViolationType
from backend.app.schemas.video import PreviewFrameRead, ProcessingJobRead, VideoDetailRead, VideoRead
from backend.app.services.watchlist_service import check_plate_watchlist_or_repeat
from backend.app.websocket.manager import ws_manager

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def get_annotated_image_object_name(camera_code: str, video_id: int) -> str:
    return f"cameras/{camera_code}/images/{video_id}_annotated.jpg"


def _presign(storage_path: Optional[str]) -> Optional[str]:
    if not storage_path or "/" not in storage_path:
        return None
    bucket, obj = storage_path.split("/", 1)
    try:
        return get_storage().get_presigned_url(bucket, obj)
    except Exception:
        return None


def _build_image_detail(db: Session, vid: Video, cam: Optional[Camera]) -> VideoDetailRead:
    jobs = (
        db.query(ProcessingJob)
        .filter(ProcessingJob.video_id == vid.id)
        .order_by(ProcessingJob.created_at.desc())
        .all()
    )
    storage = get_storage()
    annotated_url: Optional[str] = None
    if cam:
        ann_obj = get_annotated_image_object_name(cam.camera_code, vid.id)
        try:
            storage.client.stat_object(storage.bucket_evidence, ann_obj)
            annotated_url = storage.get_presigned_url(storage.bucket_evidence, ann_obj)
        except Exception:
            annotated_url = None

    thumb_url = _presign(vid.thumbnail_path)
    orig_url = _presign(vid.storage_path)
    preview_frames: List[PreviewFrameRead] = []
    if annotated_url or orig_url:
        preview_frames.append(
            PreviewFrameRead(
                frame_number=1,
                timestamp_sec=0.0,
                image_url=annotated_url or orig_url or "",
            )
        )

    return VideoDetailRead(
        id=vid.id,
        camera_id=vid.camera_id,
        filename=vid.filename,
        storage_path=vid.storage_path,
        thumbnail_path=vid.thumbnail_path,
        thumbnail_url=thumb_url,
        duration_sec=vid.duration_sec,
        fps=vid.fps,
        width=vid.width,
        height=vid.height,
        file_size_bytes=vid.file_size_bytes,
        media_type=vid.media_type,
        source_image_count=vid.source_image_count,
        annotated_image_url=annotated_url,
        recorded_at=vid.recorded_at,
        uploaded_at=vid.uploaded_at,
        latest_job=ProcessingJobRead.model_validate(jobs[0]) if jobs else None,
        video_url=orig_url,
        jobs=[ProcessingJobRead.model_validate(j) for j in jobs],
        preview_frames=preview_frames,
    )


def ingest_and_process_images(
    db: Session,
    files: List[UploadFile],
    camera_id: int,
    recorded_at: Optional[datetime] = None,
    auto_process: bool = True,
) -> List[VideoDetailRead]:
    cam = db.query(Camera).filter(Camera.id == camera_id).first()
    if not cam:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No image files provided.")

    inter = db.query(Intersection).filter(Intersection.id == cam.intersection_id).first()
    inter_code = inter.code if inter else "INT_001"
    storage = get_storage()
    engine = ImageInferenceEngine() if auto_process else None

    results: List[VideoDetailRead] = []
    batch_count = len(files)

    for up in files:
        fname = up.filename or f"upload_{uuid4().hex[:8]}.jpg"
        ext = Path(fname).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported image format '{ext}'. Allowed: {sorted(ALLOWED_IMAGE_EXTS)}.",
            )

        raw_bytes = up.file.read()
        if not raw_bytes:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"Empty image '{fname}'.")

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Corrupted or unreadable image '{fname}'.",
            )

        h, w = img_bgr.shape[:2]
        obj_name = f"images/{cam.camera_code}/{uuid4().hex[:12]}_{Path(fname).name}"
        content_type = up.content_type or "image/jpeg"
        storage_path = storage.upload_bytes(storage.bucket_videos, obj_name, raw_bytes, content_type=content_type)

        # Create clean JPEG thumbnail
        ok_t, thumb_buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        thumb_path = None
        if ok_t:
            thumb_obj = f"thumbnails/{cam.camera_code}/{uuid4().hex[:12]}.jpg"
            thumb_path = storage.upload_bytes(
                storage.bucket_evidence, thumb_obj, thumb_buf.tobytes(), content_type="image/jpeg"
            )

        ts_utc = recorded_at or datetime.now(timezone.utc)
        vid = Video(
            camera_id=cam.id,
            filename=fname,
            storage_path=storage_path,
            thumbnail_path=thumb_path,
            duration_sec=0.0,
            fps=1.0,
            width=w,
            height=h,
            file_size_bytes=len(raw_bytes),
            media_type="image",
            source_image_count=batch_count,
            recorded_at=ts_utc,
        )
        db.add(vid)
        db.flush()

        job = ProcessingJob(
            video_id=vid.id,
            status=JobStatus.PROCESSING.value if auto_process else JobStatus.QUEUED.value,
            progress_pct=10.0 if auto_process else 0.0,
            current_stage="image_analysis" if auto_process else "queued",
            started_at=datetime.now(timezone.utc) if auto_process else None,
        )
        db.add(job)
        db.commit()
        db.refresh(vid)
        db.refresh(job)

        if auto_process and engine is not None:
            sig_roi = (cam.signal_roi_coords or {}).get("bbox") if cam.signal_roi_coords else None
            sig_orient = (cam.signal_roi_coords or {}).get("orientation", "vertical") if cam.signal_roi_coords else "vertical"
            def _on_progress(pct: float, stage: str) -> None:
                job.progress_pct = pct
                job.current_stage = stage
                db.commit()

            analysis = engine.analyze_image(
                image_bgr=img_bgr,
                filename=fname,
                camera_code=cam.camera_code,
                intersection_code=inter_code,
                signal_roi=sig_roi,
                signal_orientation=sig_orient,
                event_timestamp_utc=ts_utc,
                progress_cb=_on_progress,
            )

            ann_obj = get_annotated_image_object_name(cam.camera_code, vid.id)
            storage.upload_bytes(
                storage.bucket_evidence,
                ann_obj,
                analysis.annotated_image_jpg,
                content_type="image/jpeg",
            )

            track_map: Dict[str, int] = {}
            for v_rec in analysis.vehicles:
                t_row = VehicleTrack(
                    video_id=vid.id,
                    camera_id=cam.id,
                    track_code=v_rec.track_code,
                    vehicle_class=v_rec.vehicle_class,
                    class_confidence=v_rec.confidence,
                    first_seen_frame=1,
                    last_seen_frame=1,
                    first_seen_ts=0.0,
                    last_seen_ts=0.0,
                    estimated_speed_kmph=None,
                )
                db.add(t_row)
                db.flush()
                track_map[v_rec.track_code] = t_row.id

                db.add(
                    VehicleCount(
                        video_id=vid.id,
                        camera_id=cam.id,
                        track_id=t_row.id,
                        vehicle_class=v_rec.vehicle_class,
                        crossing_frame=1,
                        crossing_timestamp=ts_utc,
                    )
                )
                db.add(
                    Detection(
                        video_id=vid.id,
                        track_id=t_row.id,
                        frame_number=1,
                        module_name="vehicle_detector",
                        label=v_rec.vehicle_class,
                        confidence=v_rec.confidence,
                        bbox=[int(c) for c in v_rec.bbox],
                        model_version="yolo26s",
                    )
                )

            occ_map: Dict[Tuple[str, str], int] = {}
            for o_rec in analysis.occupants:
                tid = track_map.get(o_rec.track_code)
                if not tid:
                    continue
                o_row = Occupant(
                    track_id=tid,
                    occupant_code=o_rec.occupant_code,
                    role=o_rec.role,
                    helmet_status=o_rec.helmet_status,
                    helmet_confidence=o_rec.helmet_confidence,
                    seatbelt_status=o_rec.seatbelt_status,
                    seatbelt_confidence=o_rec.seatbelt_confidence,
                )
                db.add(o_row)
                db.flush()
                occ_map[(o_rec.track_code, o_rec.occupant_code)] = o_row.id

            for p_rec in analysis.plates:
                tid = track_map.get(p_rec.track_code)
                if not tid:
                    continue
                crop_path = None
                if p_rec.best_plate_crop is not None:
                    ok_p, p_buf = cv2.imencode(".jpg", p_rec.best_plate_crop)
                    if ok_p:
                        p_obj = f"cameras/{cam.camera_code}/plates/{vid.id}/{p_rec.track_code}.jpg"
                        crop_path = storage.upload_bytes(
                            storage.bucket_evidence, p_obj, p_buf.tobytes(), content_type="image/jpeg"
                        )
                db.add(
                    NumberPlate(
                        track_id=tid,
                        raw_text=p_rec.raw_text,
                        normalized_text=p_rec.normalized_text,
                        ocr_confidence=p_rec.ocr_confidence,
                        plate_status=p_rec.plate_status,
                        plate_crop_path=crop_path,
                        is_verified=False,
                    )
                )
                if (
                    p_rec.plate_status == "recognized"
                    and p_rec.normalized_text
                    and (p_rec.ocr_confidence or 0.0) >= 0.75
                ):
                    wl = check_plate_watchlist_or_repeat(
                        db=db,
                        plate_number=p_rec.normalized_text,
                        ocr_confidence=float(p_rec.ocr_confidence or 0.0),
                        camera_code=cam.camera_code,
                        track_code=p_rec.track_code,
                    )
                    if wl:
                        db.add(
                            Violation(
                                violation_code=f"WL_{vid.id}_{p_rec.track_code}",
                                track_id=tid,
                                camera_id=cam.id,
                                video_id=vid.id,
                                violation_type=ViolationType.WATCHLIST_ALERT.value,
                                registration_number=p_rec.normalized_text,
                                event_timestamp=ts_utc,
                                frame_number=1,
                                confidence=float(p_rec.ocr_confidence or 0.85),
                                review_status="pending",
                                model_version="image_analyzer_v1",
                            )
                        )

            for v_idx, vio_rec in enumerate(analysis.violations, start=1):
                tid = track_map.get(vio_rec.track_code)
                if not tid:
                    continue
                occ_id = (
                    occ_map.get((vio_rec.track_code, vio_rec.occupant_code))
                    if vio_rec.occupant_code
                    else None
                )
                v_code = f"IMG_{vid.id}_{v_idx:03d}"
                v_row = Violation(
                    violation_code=v_code,
                    track_id=tid,
                    occupant_id=occ_id,
                    camera_id=cam.id,
                    video_id=vid.id,
                    violation_type=vio_rec.violation_type,
                    registration_number=vio_rec.registration_number,
                    event_timestamp=ts_utc,
                    frame_number=1,
                    confidence=vio_rec.confidence,
                    estimated_speed_kmph=None,
                    evidence_status="captured",
                    review_status="pending",
                    model_version="image_analyzer_v1",
                )
                db.add(v_row)
                db.flush()

                for art in vio_rec.artifacts:
                    art_obj = f"cameras/{cam.camera_code}/evidence/{vid.id}/{v_code}_{art.filename}"
                    art_path = storage.upload_bytes(
                        storage.bucket_evidence, art_obj, art.data, content_type=art.content_type
                    )
                    db.add(
                        Evidence(
                            violation_id=v_row.id,
                            evidence_type=art.evidence_type,
                            storage_path=art_path,
                            frame_number=art.frame_number,
                            metadata_json=art.metadata_json,
                        )
                    )

                ws_manager.publish_sync(
                    "violations:all",
                    "new_violation_candidate",
                    {
                        "violation_id": v_row.id,
                        "violation_code": v_row.violation_code,
                        "violation_type": v_row.violation_type,
                        "registration_number": v_row.registration_number,
                        "camera_code": cam.camera_code,
                        "confidence": v_row.confidence,
                    },
                )

            job.status = JobStatus.COMPLETED.value
            job.progress_pct = 100.0
            job.current_stage = "image_analysis_completed"
            job.completed_at = datetime.now(timezone.utc)
            db.commit()

            ws_manager.publish_sync(
                f"job:{job.id}",
                "job_progress",
                {
                    "job_id": job.id,
                    "video_id": vid.id,
                    "status": job.status,
                    "progress_pct": 100.0,
                    "current_stage": job.current_stage,
                },
            )
            ws_manager.publish_sync(
                f"camera:{cam.id}",
                "traffic_stats_updated",
                {"camera_id": cam.id, "video_id": vid.id},
            )

        results.append(_build_image_detail(db, vid, cam))

    return results


def list_images(
    db: Session,
    skip: int = 0,
    limit: int = 20,
    camera_id: Optional[int] = None,
) -> Tuple[int, List[VideoRead]]:
    q = db.query(Video).filter(Video.media_type == "image")
    if camera_id is not None:
        q = q.filter(Video.camera_id == camera_id)
    total = q.count()
    rows = q.order_by(Video.uploaded_at.desc()).offset(skip).limit(limit).all()
    items = []
    for vid in rows:
        cam = db.query(Camera).filter(Camera.id == vid.camera_id).first()
        detail = _build_image_detail(db, vid, cam)
        items.append(VideoRead(**detail.model_dump(exclude={"video_url", "jobs", "preview_frames"})))
    return total, items


def get_image_detail(db: Session, image_id: int) -> VideoDetailRead:
    vid = db.query(Video).filter(Video.id == image_id, Video.media_type == "image").first()
    if not vid:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image record not found.")
    cam = db.query(Camera).filter(Camera.id == vid.camera_id).first()
    return _build_image_detail(db, vid, cam)


def run_existing_image_analysis_job(db: Session, video_id: int, job_id: int) -> ProcessingJobRead:
    """Re-run ImageInferenceEngine on an already-uploaded image record (for POST /videos/{id}/process)."""
    vid = db.query(Video).filter(Video.id == video_id).first()
    job = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
    if not vid or not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video or job not found.")
    cam = db.query(Camera).filter(Camera.id == vid.camera_id).first()
    if not cam:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")
    inter = db.query(Intersection).filter(Intersection.id == cam.intersection_id).first()
    inter_code = inter.code if inter else "INT_001"
    storage = get_storage()

    try:
        bucket, obj = vid.storage_path.split("/", 1)
        raw_bytes = storage.client.get_object(bucket, obj).read()
        img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("Unable to decode stored image.")

        job.status = JobStatus.PROCESSING.value
        job.progress_pct = 20.0
        job.current_stage = "image_analysis"
        job.started_at = datetime.now(timezone.utc)
        db.commit()

        sig_roi = (cam.signal_roi_coords or {}).get("bbox") if cam.signal_roi_coords else None
        sig_orient = (cam.signal_roi_coords or {}).get("orientation", "vertical") if cam.signal_roi_coords else "vertical"
        def _on_progress(pct: float, stage: str) -> None:
            job.progress_pct = pct
            job.current_stage = stage
            db.commit()

        analysis = ImageInferenceEngine().analyze_image(
            image_bgr=img_bgr,
            filename=vid.filename,
            camera_code=cam.camera_code,
            intersection_code=inter_code,
            signal_roi=sig_roi,
            signal_orientation=sig_orient,
            event_timestamp_utc=vid.recorded_at or datetime.now(timezone.utc),
            progress_cb=_on_progress,
        )
        ann_obj = get_annotated_image_object_name(cam.camera_code, vid.id)
        storage.upload_bytes(
            storage.bucket_evidence, ann_obj, analysis.annotated_image_jpg, content_type="image/jpeg"
        )

        # Clear prior detections/tracks for idempotent re-run
        db.query(Detection).filter(Detection.video_id == vid.id).delete(synchronize_session=False)
        db.query(VehicleTrack).filter(VehicleTrack.video_id == vid.id).delete(synchronize_session=False)
        db.flush()

        ts_utc = vid.recorded_at or datetime.now(timezone.utc)
        track_map: Dict[str, int] = {}
        for v_rec in analysis.vehicles:
            t_row = VehicleTrack(
                video_id=vid.id,
                camera_id=cam.id,
                track_code=v_rec.track_code,
                vehicle_class=v_rec.vehicle_class,
                class_confidence=v_rec.confidence,
                first_seen_frame=1,
                last_seen_frame=1,
                first_seen_ts=0.0,
                last_seen_ts=0.0,
                estimated_speed_kmph=None,
            )
            db.add(t_row)
            db.flush()
            track_map[v_rec.track_code] = t_row.id
            db.add(
                VehicleCount(
                    video_id=vid.id,
                    camera_id=cam.id,
                    track_id=t_row.id,
                    vehicle_class=v_rec.vehicle_class,
                    crossing_frame=1,
                    crossing_timestamp=ts_utc,
                )
            )

        for o_rec in analysis.occupants:
            tid = track_map.get(o_rec.track_code)
            if tid:
                db.add(
                    Occupant(
                        track_id=tid,
                        occupant_code=o_rec.occupant_code,
                        role=o_rec.role,
                        helmet_status=o_rec.helmet_status,
                        helmet_confidence=o_rec.helmet_confidence,
                        seatbelt_status=o_rec.seatbelt_status,
                        seatbelt_confidence=o_rec.seatbelt_confidence,
                    )
                )

        for v_idx, vio_rec in enumerate(analysis.violations, start=1):
            tid = track_map.get(vio_rec.track_code)
            if not tid:
                continue
            v_code = f"IMG_{vid.id}_{v_idx:03d}"
            v_row = Violation(
                violation_code=v_code,
                track_id=tid,
                camera_id=cam.id,
                video_id=vid.id,
                violation_type=vio_rec.violation_type,
                registration_number=vio_rec.registration_number,
                event_timestamp=ts_utc,
                frame_number=1,
                confidence=vio_rec.confidence,
                evidence_status="captured",
                review_status="pending",
                model_version="image_analyzer_v1",
            )
            db.add(v_row)
            db.flush()
            for art in vio_rec.artifacts:
                art_obj = f"cameras/{cam.camera_code}/evidence/{vid.id}/{v_code}_{art.filename}"
                art_path = storage.upload_bytes(
                    storage.bucket_evidence, art_obj, art.data, content_type=art.content_type
                )
                db.add(
                    Evidence(
                        violation_id=v_row.id,
                        evidence_type=art.evidence_type,
                        storage_path=art_path,
                        frame_number=art.frame_number,
                        metadata_json=art.metadata_json,
                    )
                )

        job.status = JobStatus.COMPLETED.value
        job.progress_pct = 100.0
        job.current_stage = "image_analysis_completed"
        job.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(job)
        return ProcessingJobRead.model_validate(job)
    except Exception as exc:
        db.rollback()
        j = db.query(ProcessingJob).filter(ProcessingJob.id == job_id).first()
        if j:
            j.status = JobStatus.FAILED.value
            j.current_stage = "failed"
            j.error_message = str(exc)[:500]
            db.commit()
            db.refresh(j)
            return ProcessingJobRead.model_validate(j)
        raise
