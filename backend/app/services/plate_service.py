"""Number plate persistence, MinIO crop upload, violation propagation, and reviewer correction."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import cv2
from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from ai_engine.recognition.plate_validator import AggregatedPlateResult, normalize_plate_text
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera
from backend.app.models.intelligence import Evidence, NumberPlate, ReviewHistory, Violation
from backend.app.models.tracking import VehicleTrack
from backend.app.models.user import User
from backend.app.models.video import Video
from backend.app.schemas.enums import EvidenceType, ViolationType
from backend.app.schemas.plate import NumberPlateRead
from backend.app.services.watchlist_service import check_plate_watchlist_or_repeat


def _presign(storage_path: Optional[str]) -> Optional[str]:
    if not storage_path or "/" not in storage_path:
        return None
    bucket, obj = storage_path.split("/", 1)
    try:
        return get_storage().get_presigned_url(bucket, obj)
    except Exception:
        return None


def persist_plate_results(
    db: Session,
    video: Video,
    camera: Camera,
    track_code_to_id: Dict[str, int],
    plates: List[AggregatedPlateResult],
) -> None:
    """Idempotently persist number_plates, upload plate_crop to MinIO, and update violations."""
    track_ids = list(track_code_to_id.values())
    if track_ids:
        db.query(NumberPlate).filter(NumberPlate.track_id.in_(track_ids)).delete(
            synchronize_session=False
        )
    db.flush()

    storage = get_storage()
    for p in plates:
        tid = track_code_to_id.get(p.track_code)
        if tid is None:
            continue

        crop_path: Optional[str] = None
        if p.best_plate_crop is not None:
            ok, buf = cv2.imencode(".jpg", p.best_plate_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok:
                obj_name = f"cameras/{camera.camera_code}/plates/{video.id}/{p.track_code}.jpg"
                crop_path = storage.upload_bytes(
                    storage.bucket_evidence, obj_name, buf.tobytes(), content_type="image/jpeg"
                )

        db.add(
            NumberPlate(
                track_id=tid,
                raw_text=p.raw_text,
                normalized_text=p.normalized_text,
                ocr_confidence=p.ocr_confidence,
                plate_status=p.plate_status,
                plate_crop_path=crop_path,
                is_verified=False,
            )
        )

        # Propagate recognized plate to linked violations & attach plate_crop evidence
        if p.normalized_text and p.plate_status != "unreadable":
            if p.plate_status == "recognized" and (p.ocr_confidence or 0.0) >= 0.75:
                wl_alert = check_plate_watchlist_or_repeat(
                    db=db,
                    plate_number=p.normalized_text,
                    ocr_confidence=float(p.ocr_confidence or 0.0),
                    camera_code=camera.camera_code,
                    track_code=p.track_code,
                )
                if wl_alert:
                    db.add(
                        Violation(
                            violation_code=f"WL_{video.id}_{p.track_code}",
                            track_id=tid,
                            camera_id=camera.id,
                            video_id=video.id,
                            violation_type=ViolationType.WATCHLIST_ALERT.value,
                            registration_number=p.normalized_text,
                            event_timestamp=datetime.now(timezone.utc),
                            frame_number=1,
                            confidence=float(p.ocr_confidence or 0.85),
                            review_status="pending",
                            model_version="anpr_watchlist_v1",
                        )
                    )
            vios = db.query(Violation).filter(Violation.track_id == tid).all()
            for vio in vios:
                vio.registration_number = p.normalized_text
                if crop_path:
                    db.add(
                        Evidence(
                            violation_id=vio.id,
                            evidence_type=EvidenceType.PLATE_CROP.value,
                            storage_path=crop_path,
                            frame_number=vio.frame_number,
                        )
                    )


def list_plates(
    db: Session,
    video_id: Optional[int] = None,
    plate_status: Optional[str] = None,
    min_confidence: Optional[float] = None,
    search: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[int, List[NumberPlateRead]]:
    query = db.query(NumberPlate)
    if video_id is not None:
        query = query.join(VehicleTrack, NumberPlate.track_id == VehicleTrack.id).filter(
            VehicleTrack.video_id == video_id
        )
    if plate_status:
        query = query.filter(NumberPlate.plate_status == plate_status)
    if min_confidence is not None:
        query = query.filter(NumberPlate.ocr_confidence >= min_confidence)
    if search:
        norm_q = normalize_plate_text(search)
        query = query.filter(NumberPlate.normalized_text.ilike(f"%{norm_q}%"))

    total = query.count()
    rows = query.order_by(NumberPlate.id.desc()).offset(skip).limit(limit).all()
    items = [
        NumberPlateRead(
            **NumberPlateRead.model_validate(r).model_dump(exclude={"plate_crop_url"}),
            plate_crop_url=_presign(r.plate_crop_path),
        )
        for r in rows
    ]
    return total, items


def correct_plate(
    db: Session,
    plate_id: int,
    corrected_text: str,
    comments: Optional[str] = None,
) -> NumberPlateRead:
    plate = db.query(NumberPlate).filter(NumberPlate.id == plate_id).first()
    if not plate:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Number plate not found.")

    norm = normalize_plate_text(corrected_text)
    if not norm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Corrected plate text cannot be empty."
        )

    plate.corrected_text = norm
    plate.normalized_text = norm
    plate.plate_status = "recognized"
    plate.is_verified = True

    vios = db.query(Violation).filter(Violation.track_id == plate.track_id).all()
    reviewer = db.query(User).first()
    for vio in vios:
        prev = vio.review_status
        vio.registration_number = norm
        if reviewer:
            db.add(
                ReviewHistory(
                    violation_id=vio.id,
                    reviewer_id=reviewer.id,
                    previous_status=prev,
                    new_status=prev,
                    corrected_plate=norm,
                    comments=comments or "Manual OCR plate correction",
                )
            )

    db.commit()
    db.refresh(plate)
    return NumberPlateRead(
        **NumberPlateRead.model_validate(plate).model_dump(exclude={"plate_crop_url"}),
        plate_crop_url=_presign(plate.plate_crop_path),
    )
