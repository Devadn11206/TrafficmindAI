"""Tracking & Vehicle Analytics persistence and query service."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

from fastapi import HTTPException, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from ai_engine.analytics.vehicle_counter import LineCrossingEvent
from ai_engine.tracking.track_manager import VehicleTrackState
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera, LaneConfiguration
from backend.app.models.intelligence import Detection, NumberPlate, VehicleCount, Violation
from backend.app.models.tracking import Occupant, VehicleObservation, VehicleTrack
from backend.app.models.video import Video
from backend.app.schemas.enums import HelmetStatus


def _presign_plate(storage_path: Optional[str]) -> Optional[str]:
    if not storage_path or "/" not in storage_path:
        return None
    bucket, obj = storage_path.split("/", 1)
    try:
        return get_storage().get_presigned_url(bucket, obj)
    except Exception:
        return None
from backend.app.schemas.tracking import (
    OverviewAnalyticsResponse,
    VehicleCountAnalytics,
    VehicleObservationRead,
    VehicleTrackDetailRead,
    VehicleTrackRead,
)


def persist_tracking_results(
    db: Session,
    video: Video,
    tracks: List[VehicleTrackState],
    counting_events: List[LineCrossingEvent],
    track_speeds: Optional[Dict[str, float]] = None,
    obs_ground: Optional[Dict[tuple, tuple]] = None,
) -> Dict[str, int]:
    """Clear prior tracking/counting rows for video_id and bulk-insert new tracks, observations, and counts."""
    db.query(VehicleCount).filter(VehicleCount.video_id == video.id).delete()
    db.query(VehicleTrack).filter(VehicleTrack.video_id == video.id).delete()
    db.flush()

    track_code_to_id: Dict[str, int] = {}
    for t in tracks:
        row = VehicleTrack(
            track_code=t.track_code,
            video_id=video.id,
            camera_id=video.camera_id,
            vehicle_class=t.vehicle_class,
            class_confidence=t.class_confidence,
            first_seen_frame=t.first_seen_frame,
            last_seen_frame=t.last_seen_frame,
            first_seen_ts=round(t.first_seen_ts, 3),
            last_seen_ts=round(t.last_seen_ts, 3),
            trajectory_summary=t.get_trajectory_summary(),
            estimated_speed_kmph=(track_speeds or {}).get(t.track_code),
        )
        db.add(row)
        db.flush()
        track_code_to_id[t.track_code] = row.id

    obs_mappings = []
    for t in tracks:
        tid = track_code_to_id[t.track_code]
        for obs in t.observations:
            g_info = (obs_ground or {}).get((t.track_code, obs.frame_number))
            obs_mappings.append(
                {
                    "track_id": tid,
                    "frame_number": obs.frame_number,
                    "timestamp_sec": obs.timestamp_sec,
                    "bbox": obs.bbox,
                    "center_x": obs.center_x,
                    "center_y": obs.center_y,
                    "ground_x": g_info[0] if g_info else None,
                    "ground_y": g_info[1] if g_info else None,
                    "instantaneous_speed_kmph": g_info[2] if g_info else None,
                    "confidence": obs.confidence,
                }
            )
    if obs_mappings:
        db.bulk_insert_mappings(VehicleObservation, obs_mappings)

    base_ts = video.recorded_at or video.uploaded_at or datetime.now(timezone.utc)
    count_mappings = []
    for ev in counting_events:
        tid = track_code_to_id.get(ev.track_code)
        if tid is None:
            continue
        count_mappings.append(
            {
                "video_id": video.id,
                "camera_id": video.camera_id,
                "track_id": tid,
                "lane_id": ev.lane_id,
                "vehicle_class": ev.vehicle_class,
                "crossing_frame": ev.crossing_frame,
                "crossing_timestamp": base_ts + timedelta(seconds=ev.timestamp_sec),
            }
        )
    if count_mappings:
        db.bulk_insert_mappings(VehicleCount, count_mappings)

    return track_code_to_id


def list_tracks(
    db: Session,
    video_id: Optional[int] = None,
    camera_id: Optional[int] = None,
    vehicle_class: Optional[str] = None,
    has_violations: Optional[bool] = None,
    plate_status: Optional[str] = None,
    search: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[int, List[VehicleTrackRead]]:
    query = db.query(VehicleTrack)
    if video_id is not None:
        query = query.filter(VehicleTrack.video_id == video_id)
    if camera_id is not None:
        query = query.filter(VehicleTrack.camera_id == camera_id)
    if vehicle_class:
        query = query.filter(VehicleTrack.vehicle_class == vehicle_class)
    if has_violations is True:
        query = query.filter(
            db.query(Violation.id).filter(Violation.track_id == VehicleTrack.id).exists()
        )
    elif has_violations is False:
        query = query.filter(
            ~db.query(Violation.id).filter(Violation.track_id == VehicleTrack.id).exists()
        )
    if plate_status:
        query = query.join(NumberPlate, NumberPlate.track_id == VehicleTrack.id).filter(
            NumberPlate.plate_status == plate_status
        )
    if search:
        s = search.strip()
        plate_sub = (
            db.query(NumberPlate.track_id)
            .filter(NumberPlate.normalized_text.ilike(f"%{s.upper()}%"))
        )
        query = query.filter(
            (VehicleTrack.track_code.ilike(f"%{s}%")) | (VehicleTrack.id.in_(plate_sub))
        )

    total = query.count()
    rows = query.order_by(VehicleTrack.id.desc()).offset(skip).limit(limit).all()
    items: List[VehicleTrackRead] = []
    for r in rows:
        plate = db.query(NumberPlate).filter(NumberPlate.track_id == r.id).first()
        v_cnt = db.query(func.count(Violation.id)).filter(Violation.track_id == r.id).scalar() or 0
        occs = db.query(Occupant).filter(Occupant.track_id == r.id).all()
        occ_summary = (
            ", ".join(
                f"{o.role}: {o.helmet_status if o.helmet_status != 'not_applicable' else o.seatbelt_status}"
                for o in occs
            )
            if occs
            else None
        )
        base = VehicleTrackRead.model_validate(r)
        base.registration_number = plate.normalized_text if plate else None
        base.plate_status = plate.plate_status if plate else None
        base.violations_count = int(v_cnt)
        base.occupants_summary = occ_summary
        items.append(base)
    return total, items


def get_track_detail(db: Session, track_id: int) -> VehicleTrackDetailRead:
    track = db.query(VehicleTrack).filter(VehicleTrack.id == track_id).first()
    if not track:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Vehicle track not found.")

    camera = db.query(Camera).filter(Camera.id == track.camera_id).first()
    obs = (
        db.query(VehicleObservation)
        .filter(VehicleObservation.track_id == track.id)
        .order_by(VehicleObservation.frame_number.asc())
        .all()
    )
    occs = db.query(Occupant).filter(Occupant.track_id == track.id).all()
    vios = db.query(Violation).filter(Violation.track_id == track.id).all()
    plates = db.query(NumberPlate).filter(NumberPlate.track_id == track.id).all()
    primary_plate = plates[0] if plates else None

    historical: List[Dict[str, object]] = []
    if (
        primary_plate
        and primary_plate.normalized_text
        and primary_plate.plate_status == "recognized"
        and (primary_plate.is_verified or (primary_plate.ocr_confidence or 0.0) >= 0.85)
    ):
        matches = (
            db.query(NumberPlate, VehicleTrack)
            .join(VehicleTrack, NumberPlate.track_id == VehicleTrack.id)
            .filter(
                NumberPlate.normalized_text == primary_plate.normalized_text,
                VehicleTrack.id != track.id,
            )
            .limit(20)
            .all()
        )
        for mp, mt in matches:
            historical.append(
                {
                    "track_id": mt.id,
                    "track_code": mt.track_code,
                    "video_id": mt.video_id,
                    "camera_id": mt.camera_id,
                    "ocr_confidence": mp.ocr_confidence,
                    "created_at": mt.created_at.isoformat(),
                    "cross_camera_verified": False,
                }
            )

    base = VehicleTrackRead.model_validate(track)
    base.registration_number = primary_plate.normalized_text if primary_plate else None
    base.plate_status = primary_plate.plate_status if primary_plate else None
    base.violations_count = len(vios)

    return VehicleTrackDetailRead(
        **base.model_dump(),
        camera_code=camera.camera_code if camera else None,
        plate_crop_url=_presign_plate(primary_plate.plate_crop_path) if primary_plate else None,
        trajectory_summary=track.trajectory_summary,
        observations=[VehicleObservationRead.model_validate(o) for o in obs],
        number_plates=[
            {
                "id": p.id,
                "raw_text": p.raw_text,
                "normalized_text": p.normalized_text,
                "ocr_confidence": p.ocr_confidence,
                "plate_status": p.plate_status,
                "is_verified": p.is_verified,
            }
            for p in plates
        ],
        occupants=[
            {
                "id": o.id,
                "occupant_code": o.occupant_code,
                "role": o.role,
                "helmet_status": o.helmet_status,
                "helmet_confidence": o.helmet_confidence,
                "seatbelt_status": o.seatbelt_status,
                "seatbelt_confidence": o.seatbelt_confidence,
            }
            for o in occs
        ],
        violations=[
            {
                "id": v.id,
                "violation_code": v.violation_code,
                "violation_type": v.violation_type,
                "confidence": v.confidence,
                "review_status": v.review_status,
                "event_timestamp": v.event_timestamp.isoformat(),
            }
            for v in vios
        ],
        historical_observations=historical,
    )


def get_vehicle_analytics(
    db: Session,
    video_id: Optional[int] = None,
    camera_id: Optional[int] = None,
) -> VehicleCountAnalytics:
    query = db.query(VehicleCount)
    if video_id is not None:
        query = query.filter(VehicleCount.video_id == video_id)
    if camera_id is not None:
        query = query.filter(VehicleCount.camera_id == camera_id)

    rows = query.all()
    by_class: Dict[str, int] = {}
    by_lane: Dict[str, int] = {}
    lane_names = {l.id: l.lane_name for l in db.query(LaneConfiguration).all()}

    for r in rows:
        by_class[r.vehicle_class] = by_class.get(r.vehicle_class, 0) + 1
        lname = lane_names.get(r.lane_id, "Default Lane") if r.lane_id else "Default Lane"
        by_lane[lname] = by_lane.get(lname, 0) + 1

    return VehicleCountAnalytics(
        total_counted=len(rows),
        by_class=by_class,
        by_lane=by_lane,
    )


def get_overview_analytics(db: Session) -> OverviewAnalyticsResponse:
    total_vehicles = db.query(func.count(VehicleTrack.id)).scalar() or 0
    total_counted = db.query(func.count(VehicleCount.id)).scalar() or 0
    active_cameras = (
        db.query(func.count(Camera.id)).filter(Camera.operational_status == "online").scalar() or 0
    )
    total_violations = db.query(func.count(Violation.id)).scalar() or 0
    occs = db.query(Occupant).all()
    worn = sum(1 for o in occs if o.helmet_status == HelmetStatus.WORN.value)
    not_worn = sum(1 for o in occs if o.helmet_status == HelmetStatus.NOT_WORN.value)
    known = worn + not_worn
    helmet_pct = round((worn / known) * 100.0, 2) if known > 0 else None

    return OverviewAnalyticsResponse(
        total_vehicles=int(total_vehicles),
        total_counted_crossings=int(total_counted),
        active_cameras=int(active_cameras),
        total_violations=int(total_violations),
        helmet_compliance_pct=helmet_pct,
        seatbelt_compliance_pct=None,
    )
