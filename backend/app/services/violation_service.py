"""Violation, Occupant, Evidence persistence and Compliance Analytics service."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from ai_engine.correlation.occupant_associator import OccupantAggregate
from ai_engine.inference.inference_engine import CapturedViolation
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera
from backend.app.models.intelligence import Evidence, Violation
from backend.app.models.tracking import Occupant, VehicleTrack
from backend.app.models.video import Video
from backend.app.schemas.enums import EvidenceType, HelmetStatus, ReviewStatus, SeatbeltStatus
from backend.app.schemas.violation import (
    ComplianceSummary,
    EvidenceRead,
    OccupantRead,
    ViolationDetailRead,
    ViolationRead,
)


def _presign(storage_path: str) -> Optional[str]:
    if "/" not in storage_path:
        return None
    bucket, obj = storage_path.split("/", 1)
    try:
        return get_storage().get_presigned_url(bucket, obj)
    except Exception:
        return None


def persist_helmet_results(
    db: Session,
    video: Video,
    camera: Camera,
    track_code_to_id: Dict[str, int],
    occupants: List[OccupantAggregate],
    captured_violations: List[CapturedViolation],
) -> None:
    """Idempotently persist occupants, violations (VIO_XXXX), and MinIO evidence crops."""
    db.query(Violation).filter(Violation.video_id == video.id).delete()
    track_ids = list(track_code_to_id.values())
    if track_ids:
        db.query(Occupant).filter(Occupant.track_id.in_(track_ids)).delete(synchronize_session=False)
    db.flush()

    occ_key_to_id: Dict[Tuple[str, str], int] = {}
    for occ in occupants:
        tid = track_code_to_id.get(occ.track_code)
        if tid is None:
            continue
        row = Occupant(
            track_id=tid,
            occupant_code=occ.occupant_code,
            role=occ.role,
            helmet_status=occ.final_helmet_status,
            helmet_confidence=occ.final_confidence,
        )
        db.add(row)
        db.flush()
        occ_key_to_id[(occ.track_code, occ.occupant_code)] = row.id

    base_ts = video.recorded_at or video.uploaded_at or datetime.now(timezone.utc)
    existing_count = db.query(Violation).count()
    storage = get_storage()

    for idx, cv_item in enumerate(captured_violations, start=1):
        cand = cv_item.candidate
        tid = track_code_to_id.get(cand.track_code)
        if tid is None:
            continue
        occ_id = occ_key_to_id.get((cand.track_code, cand.occupant_code))
        v_code = f"VIO_{existing_count + idx:04d}"

        vio = Violation(
            violation_code=v_code,
            track_id=tid,
            occupant_id=occ_id,
            camera_id=camera.id,
            video_id=video.id,
            violation_type=cand.violation_type,
            registration_number=None,
            event_timestamp=base_ts + timedelta(seconds=cand.best_timestamp_sec),
            frame_number=cand.best_frame_number,
            confidence=cand.mean_confidence,
            evidence_status="available",
            review_status=ReviewStatus.PENDING.value,
            model_version="helmet_v1",
        )
        db.add(vio)
        db.flush()

        ev_uploads = [
            (EvidenceType.FULL_FRAME.value, "full_frame.jpg", cv_item.evidence.full_frame_jpg),
            (EvidenceType.VEHICLE_CROP.value, "vehicle_crop.jpg", cv_item.evidence.vehicle_crop_jpg),
            (EvidenceType.VIOLATION_CROP.value, "violation_crop.jpg", cv_item.evidence.violation_crop_jpg),
        ]
        for ev_type, fname, jpg_bytes in ev_uploads:
            obj_name = f"cameras/{camera.camera_code}/violations/{v_code}/{fname}"
            s_path = storage.upload_bytes(
                storage.bucket_evidence, obj_name, jpg_bytes, content_type="image/jpeg"
            )
            db.add(
                Evidence(
                    violation_id=vio.id,
                    evidence_type=ev_type,
                    storage_path=s_path,
                    frame_number=cand.best_frame_number,
                )
            )


def persist_seatbelt_results(
    db: Session,
    video: Video,
    camera: Camera,
    track_code_to_id: Dict[str, int],
    occupants: List[OccupantAggregate],
    captured_violations: List[CapturedViolation],
) -> None:
    """Persist four-wheeler occupants, seatbelt violations (VIO_XXXX), and MinIO evidence."""
    occ_key_to_id: Dict[Tuple[str, str], int] = {}
    for occ in occupants:
        tid = track_code_to_id.get(occ.track_code)
        if tid is None:
            continue
        row = Occupant(
            track_id=tid,
            occupant_code=occ.occupant_code,
            role=occ.role,
            helmet_status=HelmetStatus.NOT_APPLICABLE.value,
            seatbelt_status=occ.final_seatbelt_status,
            seatbelt_confidence=occ.final_seatbelt_confidence,
        )
        db.add(row)
        db.flush()
        occ_key_to_id[(occ.track_code, occ.occupant_code)] = row.id

    base_ts = video.recorded_at or video.uploaded_at or datetime.now(timezone.utc)
    existing_count = db.query(Violation).count()
    storage = get_storage()

    for idx, cv_item in enumerate(captured_violations, start=1):
        cand = cv_item.candidate
        tid = track_code_to_id.get(cand.track_code)
        if tid is None:
            continue
        occ_id = occ_key_to_id.get((cand.track_code, cand.occupant_code))
        v_code = f"VIO_{existing_count + idx:04d}"

        vio = Violation(
            violation_code=v_code,
            track_id=tid,
            occupant_id=occ_id,
            camera_id=camera.id,
            video_id=video.id,
            violation_type=cand.violation_type,
            registration_number=None,
            event_timestamp=base_ts + timedelta(seconds=cand.best_timestamp_sec),
            frame_number=cand.best_frame_number,
            confidence=cand.mean_confidence,
            evidence_status="available",
            review_status=ReviewStatus.PENDING.value,
            model_version="seatbelt_v1",
        )
        db.add(vio)
        db.flush()

        ev_uploads = [
            (EvidenceType.FULL_FRAME.value, "full_frame.jpg", cv_item.evidence.full_frame_jpg),
            (EvidenceType.VEHICLE_CROP.value, "vehicle_crop.jpg", cv_item.evidence.vehicle_crop_jpg),
            (EvidenceType.VIOLATION_CROP.value, "violation_crop.jpg", cv_item.evidence.violation_crop_jpg),
        ]
        for ev_type, fname, jpg_bytes in ev_uploads:
            obj_name = f"cameras/{camera.camera_code}/violations/{v_code}/{fname}"
            s_path = storage.upload_bytes(
                storage.bucket_evidence, obj_name, jpg_bytes, content_type="image/jpeg"
            )
            db.add(
                Evidence(
                    violation_id=vio.id,
                    evidence_type=ev_type,
                    storage_path=s_path,
                    frame_number=cand.best_frame_number,
                )
            )


def list_violations(
    db: Session,
    video_id: Optional[int] = None,
    camera_id: Optional[int] = None,
    violation_type: Optional[str] = None,
    review_status: Optional[str] = None,
    min_confidence: Optional[float] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[int, List[ViolationRead]]:
    query = db.query(Violation)
    if video_id is not None:
        query = query.filter(Violation.video_id == video_id)
    if camera_id is not None:
        query = query.filter(Violation.camera_id == camera_id)
    if violation_type:
        query = query.filter(Violation.violation_type == violation_type)
    if review_status:
        query = query.filter(Violation.review_status == review_status)
    if min_confidence is not None:
        query = query.filter(Violation.confidence >= min_confidence)

    total = query.count()
    rows = query.order_by(Violation.id.desc()).offset(skip).limit(limit).all()
    return total, [ViolationRead.model_validate(r) for r in rows]


def get_violation_detail(db: Session, violation_id: int) -> ViolationDetailRead:
    vio = db.query(Violation).filter(Violation.id == violation_id).first()
    if not vio:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Violation not found.")

    track = db.query(VehicleTrack).filter(VehicleTrack.id == vio.track_id).first()
    occ = db.query(Occupant).filter(Occupant.id == vio.occupant_id).first() if vio.occupant_id else None
    ev_rows = db.query(Evidence).filter(Evidence.violation_id == vio.id).all()

    ev_reads = [
        EvidenceRead(
            id=e.id,
            violation_id=e.violation_id,
            evidence_type=e.evidence_type,
            storage_path=e.storage_path,
            image_url=_presign(e.storage_path),
            frame_number=e.frame_number,
            clip_start_sec=e.clip_start_sec,
            clip_end_sec=e.clip_end_sec,
            created_at=e.created_at,
        )
        for e in ev_rows
    ]

    base = ViolationRead.model_validate(vio)
    return ViolationDetailRead(
        **base.model_dump(),
        track_code=track.track_code if track else None,
        vehicle_class=track.vehicle_class if track else None,
        occupant=OccupantRead.model_validate(occ) if occ else None,
        evidence_items=ev_reads,
    )


def get_compliance_summary(db: Session) -> ComplianceSummary:
    """Compute occupant-level helmet & seatbelt compliance excluding uncertain and not_applicable."""
    occs = db.query(Occupant).all()
    h_worn = sum(1 for o in occs if o.helmet_status == HelmetStatus.WORN.value)
    h_not_worn = sum(1 for o in occs if o.helmet_status == HelmetStatus.NOT_WORN.value)
    h_uncertain = sum(1 for o in occs if o.helmet_status == HelmetStatus.UNCERTAIN.value)
    h_known = h_worn + h_not_worn
    h_pct = round((h_worn / h_known) * 100.0, 2) if h_known > 0 else None

    s_worn = sum(1 for o in occs if o.seatbelt_status == SeatbeltStatus.WORN.value)
    s_not_worn = sum(1 for o in occs if o.seatbelt_status == SeatbeltStatus.NOT_WORN.value)
    s_uncertain = sum(1 for o in occs if o.seatbelt_status == SeatbeltStatus.UNCERTAIN.value)
    s_known = s_worn + s_not_worn
    s_pct = round((s_worn / s_known) * 100.0, 2) if s_known > 0 else None

    d_worn = sum(1 for o in occs if o.role == "driver" and o.seatbelt_status == SeatbeltStatus.WORN.value)
    d_known = sum(
        1 for o in occs if o.role == "driver" and o.seatbelt_status in (SeatbeltStatus.WORN.value, SeatbeltStatus.NOT_WORN.value)
    )
    p_worn = sum(1 for o in occs if o.role == "front_passenger" and o.seatbelt_status == SeatbeltStatus.WORN.value)
    p_known = sum(
        1 for o in occs if o.role == "front_passenger" and o.seatbelt_status in (SeatbeltStatus.WORN.value, SeatbeltStatus.NOT_WORN.value)
    )

    return ComplianceSummary(
        total_occupants_evaluated=h_known + h_uncertain + s_known + s_uncertain,
        helmet_worn_count=h_worn,
        helmet_not_worn_count=h_not_worn,
        helmet_uncertain_count=h_uncertain,
        helmet_compliance_pct=h_pct,
        seatbelt_worn_count=s_worn,
        seatbelt_not_worn_count=s_not_worn,
        seatbelt_uncertain_count=s_uncertain,
        seatbelt_compliance_pct=s_pct,
        driver_seatbelt_compliance_pct=round((d_worn / d_known) * 100.0, 2) if d_known > 0 else None,
        passenger_seatbelt_compliance_pct=round((p_worn / p_known) * 100.0, 2) if p_known > 0 else None,
    )


def update_violation_review(
    db: Session,
    violation_id: int,
    new_status: str,
) -> ViolationRead:
    """Update violation review_status (approved, rejected, pending, needs_review)."""
    vio = db.query(Violation).filter(Violation.id == violation_id).first()
    if not vio:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Violation not found.")
    vio.review_status = new_status
    db.commit()
    db.refresh(vio)
    return ViolationRead.model_validate(vio)


def persist_speed_violations(
    db: Session,
    video: Video,
    camera: Camera,
    track_code_to_id: Dict[str, int],
    speed_violations: List[tuple],
) -> None:
    """Persist OVERSPEEDING violations and MinIO evidence crops."""
    if not speed_violations:
        return
    base_ts = video.recorded_at or video.uploaded_at or datetime.now(timezone.utc)
    existing_count = db.query(Violation).count()
    storage = get_storage()

    for idx, (sc, ev_buf) in enumerate(speed_violations, start=1):
        tid = track_code_to_id.get(sc.track_code)
        if tid is None:
            continue
        v_code = f"VIO_{existing_count + idx:04d}"
        vio = Violation(
            violation_code=v_code,
            track_id=tid,
            occupant_id=None,
            camera_id=camera.id,
            video_id=video.id,
            violation_type="overspeeding",
            registration_number=None,
            event_timestamp=base_ts + timedelta(seconds=sc.peak_timestamp_sec),
            frame_number=sc.peak_frame_number,
            confidence=0.95,
            estimated_speed_kmph=sc.estimated_speed_kmph,
            evidence_status="available",
            review_status=ReviewStatus.PENDING.value,
            model_version="homography_speed_v1",
        )
        db.add(vio)
        db.flush()

        for ev_type, fname, jpg_bytes in (
            (EvidenceType.FULL_FRAME.value, "full_frame.jpg", ev_buf.full_frame_jpg),
            (EvidenceType.VEHICLE_CROP.value, "vehicle_crop.jpg", ev_buf.vehicle_crop_jpg),
            (EvidenceType.VIOLATION_CROP.value, "violation_crop.jpg", ev_buf.violation_crop_jpg),
        ):
            obj_name = f"cameras/{camera.camera_code}/violations/{v_code}/{fname}"
            s_path = storage.upload_bytes(
                storage.bucket_evidence, obj_name, jpg_bytes, content_type="image/jpeg"
            )
            db.add(
                Evidence(
                    violation_id=vio.id,
                    evidence_type=ev_type,
                    storage_path=s_path,
                    frame_number=sc.peak_frame_number,
                )
            )


def persist_behavior_violations(
    db: Session,
    video: Video,
    camera: Camera,
    track_code_to_id: Dict[str, int],
    behavior_violations: List[tuple],
) -> None:
    """Persist rash-driving behavior violations, JPEG crops, and H.264 context video clips."""
    if not behavior_violations:
        return
    base_ts = video.recorded_at or video.uploaded_at or datetime.now(timezone.utc)
    existing_count = db.query(Violation).count()
    storage = get_storage()

    for idx, (bc, ev_buf, clip_res) in enumerate(behavior_violations, start=1):
        tid = track_code_to_id.get(bc.track_code)
        if tid is None:
            continue
        v_code = f"VIO_{existing_count + idx:04d}"
        vio = Violation(
            violation_code=v_code,
            track_id=tid,
            occupant_id=None,
            camera_id=camera.id,
            video_id=video.id,
            violation_type=bc.violation_type,
            registration_number=None,
            event_timestamp=base_ts + timedelta(seconds=bc.event_timestamp_sec),
            frame_number=bc.event_frame,
            confidence=bc.confidence,
            evidence_status="available",
            review_status=ReviewStatus.PENDING.value,
            model_version="trajectory_behavior_v1",
        )
        db.add(vio)
        db.flush()

        for ev_type, fname, jpg_bytes in (
            (EvidenceType.FULL_FRAME.value, "full_frame.jpg", ev_buf.full_frame_jpg),
            (EvidenceType.VEHICLE_CROP.value, "vehicle_crop.jpg", ev_buf.vehicle_crop_jpg),
            (EvidenceType.VIOLATION_CROP.value, "violation_crop.jpg", ev_buf.violation_crop_jpg),
        ):
            obj_name = f"cameras/{camera.camera_code}/violations/{v_code}/{fname}"
            s_path = storage.upload_bytes(
                storage.bucket_evidence, obj_name, jpg_bytes, content_type="image/jpeg"
            )
            db.add(
                Evidence(
                    violation_id=vio.id,
                    evidence_type=ev_type,
                    storage_path=s_path,
                    frame_number=bc.event_frame,
                )
            )

        if clip_res is not None:
            clip_bytes, c_start, c_end = clip_res
            clip_obj = f"cameras/{camera.camera_code}/violations/{v_code}/context_clip.mp4"
            clip_path = storage.upload_bytes(
                storage.bucket_evidence, clip_obj, clip_bytes, content_type="video/mp4"
            )
            db.add(
                Evidence(
                    violation_id=vio.id,
                    evidence_type=EvidenceType.VIDEO_CLIP.value,
                    storage_path=clip_path,
                    frame_number=bc.event_frame,
                    clip_start_sec=c_start,
                    clip_end_sec=c_end,
                )
            )


def persist_signal_violations(
    db: Session,
    video: Video,
    camera: Camera,
    track_code_to_id: Dict[str, int],
    signal_violations: List[tuple],
) -> None:
    """Persist RED_LIGHT_JUMP violations, JPEG crops, and H.264 context clips."""
    if not signal_violations:
        return
    base_ts = video.recorded_at or video.uploaded_at or datetime.now(timezone.utc)
    existing_count = db.query(Violation).count()
    storage = get_storage()

    for idx, (sg, ev_buf, clip_res) in enumerate(signal_violations, start=1):
        tid = track_code_to_id.get(sg.track_code)
        if tid is None:
            continue
        v_code = f"VIO_{existing_count + idx:04d}"
        vio = Violation(
            violation_code=v_code,
            track_id=tid,
            occupant_id=None,
            camera_id=camera.id,
            video_id=video.id,
            violation_type="red_light_jump",
            registration_number=None,
            event_timestamp=base_ts + timedelta(seconds=sg.crossing_timestamp_sec),
            frame_number=sg.crossing_frame,
            confidence=sg.confidence,
            evidence_status="available",
            review_status=ReviewStatus.PENDING.value,
            model_version="signal_stopline_v1",
        )
        db.add(vio)
        db.flush()

        for ev_type, fname, jpg_bytes in (
            (EvidenceType.FULL_FRAME.value, "full_frame.jpg", ev_buf.full_frame_jpg),
            (EvidenceType.VEHICLE_CROP.value, "vehicle_crop.jpg", ev_buf.vehicle_crop_jpg),
            (EvidenceType.VIOLATION_CROP.value, "violation_crop.jpg", ev_buf.violation_crop_jpg),
        ):
            obj_name = f"cameras/{camera.camera_code}/violations/{v_code}/{fname}"
            s_path = storage.upload_bytes(
                storage.bucket_evidence, obj_name, jpg_bytes, content_type="image/jpeg"
            )
            db.add(
                Evidence(
                    violation_id=vio.id,
                    evidence_type=ev_type,
                    storage_path=s_path,
                    frame_number=sg.crossing_frame,
                )
            )

        if clip_res is not None:
            clip_bytes, c_start, c_end = clip_res
            clip_obj = f"cameras/{camera.camera_code}/violations/{v_code}/context_clip.mp4"
            clip_path = storage.upload_bytes(
                storage.bucket_evidence, clip_obj, clip_bytes, content_type="video/mp4"
            )
            db.add(
                Evidence(
                    violation_id=vio.id,
                    evidence_type=EvidenceType.VIDEO_CLIP.value,
                    storage_path=clip_path,
                    frame_number=sg.crossing_frame,
                    clip_start_sec=c_start,
                    clip_end_sec=c_end,
                )
            )
