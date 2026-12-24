"""Evidence Center, Human Reviewer Audit Workflow, and Incident Report/ZIP Export service."""

from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from ai_engine.recognition.plate_validator import normalize_plate_text
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera, Intersection
from backend.app.models.intelligence import Evidence, NumberPlate, ReviewHistory, Violation
from backend.app.models.tracking import Occupant, VehicleTrack
from backend.app.models.user import User
from backend.app.schemas.evidence import (
    EvidencePackageDetailRead,
    IncidentReportRead,
    ReviewActionRequest,
    ReviewHistoryRead,
)
from backend.app.schemas.violation import EvidenceRead, OccupantRead, ViolationRead
from backend.app.websocket.manager import ws_manager

ALLOWED_REVIEW_STATUSES = {"verified", "rejected", "insufficient_evidence", "pending", "approved"}


def _presign(storage_path: Optional[str]) -> Optional[str]:
    if not storage_path or "/" not in storage_path:
        return None
    bucket, obj = storage_path.split("/", 1)
    try:
        return get_storage().get_presigned_url(bucket, obj)
    except Exception:
        return None


def _build_package_detail(db: Session, vio: Violation) -> EvidencePackageDetailRead:
    track = db.query(VehicleTrack).filter(VehicleTrack.id == vio.track_id).first()
    cam = db.query(Camera).filter(Camera.id == vio.camera_id).first()
    inter = (
        db.query(Intersection).filter(Intersection.id == cam.intersection_id).first()
        if cam
        else None
    )
    occ = db.query(Occupant).filter(Occupant.id == vio.occupant_id).first() if vio.occupant_id else None
    ev_rows = db.query(Evidence).filter(Evidence.violation_id == vio.id).all()
    rev_rows = (
        db.query(ReviewHistory)
        .filter(ReviewHistory.violation_id == vio.id)
        .order_by(ReviewHistory.reviewed_at.asc())
        .all()
    )

    user_names = {u.id: u.full_name for u in db.query(User).all()}

    return EvidencePackageDetailRead(
        violation_id=vio.id,
        violation_code=vio.violation_code,
        violation_type=vio.violation_type,
        track_id=vio.track_id,
        track_code=track.track_code if track else None,
        vehicle_class=track.vehicle_class if track else None,
        camera_id=vio.camera_id,
        camera_code=cam.camera_code if cam else None,
        intersection_code=inter.code if inter else None,
        registration_number=vio.registration_number,
        estimated_speed_kmph=vio.estimated_speed_kmph,
        event_timestamp=vio.event_timestamp,
        frame_number=vio.frame_number,
        confidence=vio.confidence,
        review_status=vio.review_status,
        model_version=vio.model_version,
        occupant=OccupantRead.model_validate(occ) if occ else None,
        evidence_items=[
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
        ],
        review_history=[
            ReviewHistoryRead(
                id=r.id,
                violation_id=r.violation_id,
                reviewer_id=r.reviewer_id,
                reviewer_name=user_names.get(r.reviewer_id, "Reviewer"),
                previous_status=r.previous_status,
                new_status=r.new_status,
                corrected_plate=r.corrected_plate,
                comments=r.comments,
                reviewed_at=r.reviewed_at,
            )
            for r in rev_rows
        ],
    )


def submit_review_action(
    db: Session, violation_id: int, payload: ReviewActionRequest
) -> ViolationRead:
    if payload.new_status not in ALLOWED_REVIEW_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid review status '{payload.new_status}'.",
        )

    vio = db.query(Violation).filter(Violation.id == violation_id).first()
    if not vio:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Violation not found.")

    reviewer_id = payload.reviewer_id
    if reviewer_id is None:
        default_user = db.query(User).order_by(User.id.asc()).first()
        if not default_user:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No reviewer user found in database.",
            )
        reviewer_id = default_user.id

    prev_status = vio.review_status
    vio.review_status = payload.new_status

    norm_plate: Optional[str] = None
    if payload.corrected_plate:
        norm_plate = normalize_plate_text(payload.corrected_plate)
        if norm_plate:
            vio.registration_number = norm_plate
            plate_row = db.query(NumberPlate).filter(NumberPlate.track_id == vio.track_id).first()
            if plate_row:
                plate_row.corrected_text = norm_plate
                plate_row.normalized_text = norm_plate
                plate_row.plate_status = "recognized"
                plate_row.is_verified = True

    db.add(
        ReviewHistory(
            violation_id=vio.id,
            reviewer_id=reviewer_id,
            previous_status=prev_status,
            new_status=payload.new_status,
            corrected_plate=norm_plate,
            comments=payload.comments,
        )
    )
    db.commit()
    db.refresh(vio)
    ws_manager.publish_sync(
        "violations:all",
        "violation_reviewed",
        {
            "violation_id": vio.id,
            "violation_code": vio.violation_code,
            "review_status": vio.review_status,
            "registration_number": vio.registration_number,
        },
    )
    return ViolationRead.model_validate(vio)


def list_evidence_packages(
    db: Session,
    violation_type: Optional[str] = None,
    review_status: Optional[str] = None,
    camera_id: Optional[int] = None,
    registration_number: Optional[str] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    has_video_clip: Optional[bool] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[int, List[EvidencePackageDetailRead]]:
    query = db.query(Violation)
    if violation_type:
        query = query.filter(Violation.violation_type == violation_type)
    if review_status:
        query = query.filter(Violation.review_status == review_status)
    if camera_id is not None:
        query = query.filter(Violation.camera_id == camera_id)
    if registration_number:
        norm = normalize_plate_text(registration_number)
        query = query.filter(Violation.registration_number.ilike(f"%{norm}%"))
    if date_from:
        query = query.filter(Violation.event_timestamp >= date_from)
    if date_to:
        query = query.filter(Violation.event_timestamp <= date_to)
    if has_video_clip is True:
        query = query.filter(
            db.query(Evidence.id)
            .filter(Evidence.violation_id == Violation.id, Evidence.evidence_type == "video_clip")
            .exists()
        )

    total = query.count()
    rows = query.order_by(Violation.id.desc()).offset(skip).limit(limit).all()
    return total, [_build_package_detail(db, v) for v in rows]


def build_incident_report(db: Session, violation_id: int) -> IncidentReportRead:
    vio = db.query(Violation).filter(Violation.id == violation_id).first()
    if not vio:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Violation not found.")

    pkg = _build_package_detail(db, vio)
    cam = db.query(Camera).filter(Camera.id == vio.camera_id).first()
    inter = (
        db.query(Intersection).filter(Intersection.id == cam.intersection_id).first()
        if cam
        else None
    )
    plate = db.query(NumberPlate).filter(NumberPlate.track_id == vio.track_id).first()
    ev_rows = db.query(Evidence).filter(Evidence.violation_id == vio.id).all()

    hashes: Dict[str, Optional[str]] = {
        e.evidence_type: (e.metadata_json or {}).get("sha256_digest") for e in ev_rows
    }

    html = (
        f"<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>TRAFFICMIND Incident {pkg.violation_code}</title>"
        f"<style>body{{font-family:Inter,Arial,sans-serif;padding:24px;color:#0f172a}}"
        f"table{{border-collapse:collapse;width:100%;margin-top:12px}}"
        f"td,th{{border:1px solid #cbd5e1;padding:8px;text-align:left;font-size:13px}}</style>"
        f"</head><body>"
        f"<h2>TRAFFICMIND AI — Incident Evidence Report ({pkg.violation_code})</h2>"
        f"<table>"
        f"<tr><th>Intersection</th><td>{inter.code if inter else ''} — {inter.name if inter else ''}</td></tr>"
        f"<tr><th>Camera</th><td>{cam.camera_code if cam else ''} — {cam.name if cam else ''}</td></tr>"
        f"<tr><th>Event Timestamp (UTC)</th><td>{pkg.event_timestamp.isoformat()}</td></tr>"
        f"<tr><th>Vehicle Track</th><td>{pkg.track_code} ({pkg.vehicle_class})</td></tr>"
        f"<tr><th>Registration Number</th><td>{pkg.registration_number or 'Unreadable'}</td></tr>"
        f"<tr><th>Violation Type</th><td>{pkg.violation_type}</td></tr>"
        f"<tr><th>Confidence</th><td>{(pkg.confidence * 100):.1f}%</td></tr>"
        f"<tr><th>Review Status</th><td>{pkg.review_status}</td></tr>"
        f"</table></body></html>"
    )

    return IncidentReportRead(
        violation_code=pkg.violation_code,
        intersection_code=inter.code if inter else "INT_001",
        intersection_name=inter.name if inter else "Intersection",
        camera_code=cam.camera_code if cam else "CAM_001",
        camera_name=cam.name if cam else "Camera",
        event_timestamp_utc=pkg.event_timestamp,
        track_code=pkg.track_code or "VEH",
        vehicle_class=pkg.vehicle_class or "unknown",
        registration_number=pkg.registration_number,
        is_plate_verified=bool(plate.is_verified) if plate else False,
        estimated_speed_kmph=pkg.estimated_speed_kmph,
        violation_type=pkg.violation_type,
        confidence=pkg.confidence,
        review_status=pkg.review_status,
        model_version=pkg.model_version,
        evidence_hashes=hashes,
        review_history=pkg.review_history,
        html_summary=html,
    )


def build_export_zip(db: Session, violation_id: int) -> Tuple[str, bytes]:
    report = build_incident_report(db, violation_id)
    ev_rows = db.query(Evidence).filter(Evidence.violation_id == violation_id).all()
    storage = get_storage()

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "incident_report.json",
            json.dumps(report.model_dump(mode="json", exclude={"html_summary"}), indent=2),
        )
        zf.writestr("incident_report.html", report.html_summary)

        for ev in ev_rows:
            if "/" not in ev.storage_path:
                continue
            bucket, obj = ev.storage_path.split("/", 1)
            ext = "mp4" if ev.evidence_type == "video_clip" else "jpg"
            arcname = f"{ev.evidence_type}.{ext}"
            try:
                resp = storage.client.get_object(bucket, obj)
                zf.writestr(arcname, resp.read())
                resp.close()
                resp.release_conn()
            except Exception:
                continue

    return f"TRAFFICMIND_Incident_{report.violation_code}.zip", buf.getvalue()
