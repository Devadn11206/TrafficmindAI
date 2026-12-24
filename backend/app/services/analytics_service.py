"""Comprehensive SQL analytics aggregations for Section 9.4 Traffic Analytics APIs."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from backend.app.models.infrastructure import Camera, LaneConfiguration
from backend.app.models.intelligence import VehicleCount, Violation
from backend.app.models.tracking import Occupant, VehicleTrack


def _apply_camera_intersection_filter(
    rows_query: Any,
    model: Any,
    db: Session,
    camera_id: Optional[int] = None,
    intersection_id: Optional[int] = None,
) -> Any:
    if camera_id is not None:
        rows_query = rows_query.filter(model.camera_id == camera_id)
    if intersection_id is not None:
        cam_ids = [
            c.id for c in db.query(Camera.id).filter(Camera.intersection_id == intersection_id).all()
        ]
        if not cam_ids:
            return rows_query.filter(model.camera_id == -1)
        rows_query = rows_query.filter(model.camera_id.in_(cam_ids))
    return rows_query


def compute_overview_analytics(
    db: Session,
    camera_id: Optional[int] = None,
    intersection_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Overview KPIs: unique vehicles, potential vs verified violations, compliance %, overspeeding, camera health."""
    track_q = _apply_camera_intersection_filter(db.query(VehicleTrack), VehicleTrack, db, camera_id, intersection_id)
    total_vehicles = int(track_q.count())

    count_q = _apply_camera_intersection_filter(db.query(VehicleCount), VehicleCount, db, camera_id, intersection_id)
    total_counted_crossings = int(count_q.count())

    vio_q = _apply_camera_intersection_filter(db.query(Violation), Violation, db, camera_id, intersection_id)
    violations = vio_q.all()
    total_violations = len(violations)
    verified_violations = sum(1 for v in violations if v.review_status in {"verified", "approved"})
    potential_violations = sum(1 for v in violations if v.review_status == "pending")
    overspeeding_events = sum(1 for v in violations if v.violation_type == "overspeeding")

    cam_q = db.query(Camera)
    if camera_id is not None:
        cam_q = cam_q.filter(Camera.id == camera_id)
    if intersection_id is not None:
        cam_q = cam_q.filter(Camera.intersection_id == intersection_id)
    cameras = cam_q.all()
    active_cameras = sum(1 for c in cameras if c.is_active)
    camera_breakdown: Dict[str, int] = defaultdict(int)
    for c in cameras:
        camera_breakdown[c.operational_status or "unknown"] += 1

    # Occupant-level compliance (exclude uncertain & not_applicable)
    occ_q = db.query(Occupant).join(VehicleTrack, Occupant.track_id == VehicleTrack.id)
    if camera_id is not None:
        occ_q = occ_q.filter(VehicleTrack.camera_id == camera_id)
    occupants = occ_q.all()

    h_worn = sum(1 for o in occupants if o.helmet_status == "worn")
    h_not = sum(1 for o in occupants if o.helmet_status == "not_worn")
    helmet_pct = round((h_worn / (h_worn + h_not)) * 100.0, 2) if (h_worn + h_not) > 0 else None

    s_worn = sum(1 for o in occupants if o.seatbelt_status == "worn")
    s_not = sum(1 for o in occupants if o.seatbelt_status == "not_worn")
    seatbelt_pct = round((s_worn / (s_worn + s_not)) * 100.0, 2) if (s_worn + s_not) > 0 else None

    return {
        "total_vehicles": total_vehicles,
        "total_counted_crossings": total_counted_crossings,
        "active_cameras": active_cameras,
        "total_violations": total_violations,
        "potential_violations": potential_violations,
        "verified_violations": verified_violations,
        "overspeeding_events": overspeeding_events,
        "helmet_compliance_pct": helmet_pct,
        "seatbelt_compliance_pct": seatbelt_pct,
        "camera_operational_breakdown": dict(camera_breakdown),
    }


def compute_vehicle_analytics(
    db: Session,
    video_id: Optional[int] = None,
    camera_id: Optional[int] = None,
    intersection_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Deduplicated vehicle counts over time, per lane, and by vehicle class."""
    q = db.query(VehicleCount)
    if video_id is not None:
        q = q.filter(VehicleCount.video_id == video_id)
    q = _apply_camera_intersection_filter(q, VehicleCount, db, camera_id, intersection_id)
    rows = q.order_by(VehicleCount.crossing_timestamp.asc()).all()

    lane_names = {
        lc.id: lc.lane_name for lc in db.query(LaneConfiguration).all()
    }
    by_class: Dict[str, int] = defaultdict(int)
    by_lane: Dict[str, int] = defaultdict(int)
    hourly_buckets: Dict[str, int] = defaultdict(int)

    for r in rows:
        by_class[r.vehicle_class] += 1
        lname = lane_names.get(r.lane_id, f"Lane {r.lane_id}") if r.lane_id else "Unassigned"
        by_lane[lname] += 1
        hour_key = r.crossing_timestamp.strftime("%Y-%m-%d %H:00") if r.crossing_timestamp else "unknown"
        hourly_buckets[hour_key] += 1

    hourly_series = [{"bucket": k, "count": v} for k, v in sorted(hourly_buckets.items())]

    return {
        "total_counted": len(rows),
        "by_class": dict(by_class),
        "by_lane": dict(by_lane),
        "hourly_series": hourly_series,
    }


def compute_violation_analytics(
    db: Session,
    camera_id: Optional[int] = None,
    intersection_id: Optional[int] = None,
    violation_type: Optional[str] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Violations grouped by category, review status, lane, and time trend."""
    q = _apply_camera_intersection_filter(db.query(Violation), Violation, db, camera_id, intersection_id)
    if violation_type:
        q = q.filter(Violation.violation_type == violation_type)
    if date_from:
        q = q.filter(Violation.event_timestamp >= date_from)
    if date_to:
        q = q.filter(Violation.event_timestamp <= date_to)

    rows = q.order_by(Violation.event_timestamp.asc()).all()

    by_type: Dict[str, int] = defaultdict(int)
    by_review_status: Dict[str, int] = defaultdict(int)
    trend_buckets: Dict[str, int] = defaultdict(int)

    for v in rows:
        by_type[v.violation_type] += 1
        by_review_status[v.review_status] += 1
        day_key = v.event_timestamp.strftime("%Y-%m-%d") if v.event_timestamp else "unknown"
        trend_buckets[day_key] += 1

    time_trend = [{"date": k, "count": v} for k, v in sorted(trend_buckets.items())]

    return {
        "total_violations": len(rows),
        "by_type": dict(by_type),
        "by_review_status": dict(by_review_status),
        "time_trend": time_trend,
    }


def compute_compliance_analytics(
    db: Session,
    camera_id: Optional[int] = None,
    intersection_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Occupant-level helmet & seatbelt compliance excluding uncertain/not_applicable."""
    q = db.query(Occupant).join(VehicleTrack, Occupant.track_id == VehicleTrack.id)
    if camera_id is not None:
        q = q.filter(VehicleTrack.camera_id == camera_id)
    if intersection_id is not None:
        cam_ids = [
            c.id for c in db.query(Camera.id).filter(Camera.intersection_id == intersection_id).all()
        ]
        if not cam_ids:
            q = q.filter(VehicleTrack.camera_id == -1)
        else:
            q = q.filter(VehicleTrack.camera_id.in_(cam_ids))

    occupants = q.all()

    h_worn = sum(1 for o in occupants if o.helmet_status == "worn")
    h_not = sum(1 for o in occupants if o.helmet_status == "not_worn")
    h_unc = sum(1 for o in occupants if o.helmet_status == "uncertain")

    rider_h_worn = sum(1 for o in occupants if o.role == "rider" and o.helmet_status == "worn")
    rider_h_not = sum(1 for o in occupants if o.role == "rider" and o.helmet_status == "not_worn")
    pass_h_worn = sum(1 for o in occupants if o.role == "passenger" and o.helmet_status == "worn")
    pass_h_not = sum(1 for o in occupants if o.role == "passenger" and o.helmet_status == "not_worn")

    s_worn = sum(1 for o in occupants if o.seatbelt_status == "worn")
    s_not = sum(1 for o in occupants if o.seatbelt_status == "not_worn")
    s_unc = sum(1 for o in occupants if o.seatbelt_status == "uncertain")

    drv_s_worn = sum(1 for o in occupants if o.role == "driver" and o.seatbelt_status == "worn")
    drv_s_not = sum(1 for o in occupants if o.role == "driver" and o.seatbelt_status == "not_worn")
    fp_s_worn = sum(1 for o in occupants if o.role == "front_passenger" and o.seatbelt_status == "worn")
    fp_s_not = sum(1 for o in occupants if o.role == "front_passenger" and o.seatbelt_status == "not_worn")

    def _pct(w: int, nw: int) -> Optional[float]:
        return round((w / (w + nw)) * 100.0, 2) if (w + nw) > 0 else None

    return {
        "total_occupants_evaluated": len(occupants),
        "helmet_worn_count": h_worn,
        "helmet_not_worn_count": h_not,
        "helmet_uncertain_count": h_unc,
        "helmet_compliance_pct": _pct(h_worn, h_not),
        "rider_helmet_compliance_pct": _pct(rider_h_worn, rider_h_not),
        "passenger_helmet_compliance_pct": _pct(pass_h_worn, pass_h_not),
        "seatbelt_worn_count": s_worn,
        "seatbelt_not_worn_count": s_not,
        "seatbelt_uncertain_count": s_unc,
        "seatbelt_compliance_pct": _pct(s_worn, s_not),
        "driver_seatbelt_compliance_pct": _pct(drv_s_worn, drv_s_not),
        "passenger_seatbelt_compliance_pct": _pct(fp_s_worn, fp_s_not),
    }


def compute_traffic_analytics(
    db: Session,
    camera_id: Optional[int] = None,
    intersection_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Hourly volume, peak congestion period, throughput, speed histogram, and camera health."""
    count_q = _apply_camera_intersection_filter(db.query(VehicleCount), VehicleCount, db, camera_id, intersection_id)
    counts = count_q.all()

    hourly_vol: Dict[str, int] = defaultdict(int)
    for c in counts:
        hr = c.crossing_timestamp.strftime("%H:00") if c.crossing_timestamp else "00:00"
        hourly_vol[hr] += 1

    hourly_list = [{"hour": h, "volume": v} for h, v in sorted(hourly_vol.items())]
    peak_period = max(hourly_list, key=lambda x: x["volume"])["hour"] if hourly_list else None
    avg_throughput_per_hour = (
        round(sum(hourly_vol.values()) / len(hourly_vol), 2) if hourly_vol else 0.0
    )

    track_q = _apply_camera_intersection_filter(db.query(VehicleTrack), VehicleTrack, db, camera_id, intersection_id)
    tracks = track_q.all()
    speed_bins = {"0-20": 0, "20-40": 0, "40-60": 0, "60-80": 0, "80+": 0}
    valid_speeds: List[float] = []
    for t in tracks:
        if t.estimated_speed_kmph is None:
            continue
        spd = float(t.estimated_speed_kmph)
        valid_speeds.append(spd)
        if spd < 20:
            speed_bins["0-20"] += 1
        elif spd < 40:
            speed_bins["20-40"] += 1
        elif spd < 60:
            speed_bins["40-60"] += 1
        elif spd < 80:
            speed_bins["60-80"] += 1
        else:
            speed_bins["80+"] += 1

    avg_speed = round(sum(valid_speeds) / len(valid_speeds), 2) if valid_speeds else None

    cam_q = db.query(Camera)
    if camera_id is not None:
        cam_q = cam_q.filter(Camera.id == camera_id)
    if intersection_id is not None:
        cam_q = cam_q.filter(Camera.intersection_id == intersection_id)
    cameras = cam_q.all()
    camera_health = [
        {
            "camera_id": c.id,
            "camera_code": c.camera_code,
            "name": c.name,
            "is_active": c.is_active,
            "operational_status": c.operational_status,
        }
        for c in cameras
    ]

    return {
        "total_counted_volume": len(counts),
        "hourly_volume": hourly_list,
        "peak_congestion_hour": peak_period,
        "avg_throughput_vehicles_per_hour": avg_throughput_per_hour,
        "avg_speed_kmph": avg_speed,
        "speed_distribution_bins": speed_bins,
        "camera_health": camera_health,
    }


def build_shift_summary_report(
    db: Session,
    camera_id: Optional[int] = None,
    intersection_id: Optional[int] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Generate Shift Summary Report JSON + print-ready HTML digest."""
    ov = compute_overview_analytics(db=db, camera_id=camera_id, intersection_id=intersection_id)
    veh = compute_vehicle_analytics(db=db, camera_id=camera_id, intersection_id=intersection_id)
    vio = compute_violation_analytics(
        db=db,
        camera_id=camera_id,
        intersection_id=intersection_id,
        date_from=date_from,
        date_to=date_to,
    )
    traf = compute_traffic_analytics(db=db, camera_id=camera_id, intersection_id=intersection_id)
    watchlist_hits = vio["by_type"].get("watchlist_alert", 0)

    by_cat_rows = "".join(
        f"<tr><td style='padding:6px 10px;border-bottom:1px solid #e2e8f0'>{k.replace('_',' ').title()}</td>"
        f"<td style='padding:6px 10px;border-bottom:1px solid #e2e8f0;text-align:right;font-family:monospace'>{v}</td></tr>"
        for k, v in sorted(vio["by_type"].items())
    ) or "<tr><td colspan='2' style='padding:8px;color:#64748b'>No violations recorded</td></tr>"

    html = f"""
    <div style="font-family:Inter,system-ui,sans-serif;color:#0f172a;max-width:760px;margin:0 auto">
      <h2 style="margin:0 0 4px 0;font-size:18px">TRAFFICMIND AI — Shift Summary Report</h2>
      <p style="margin:0 0 16px 0;font-size:12px;color:#475569">
        Window: {date_from.isoformat() if date_from else 'All'} to {date_to.isoformat() if date_to else 'Now'} |
        Camera Filter: {camera_id if camera_id is not None else 'All Cameras'}
      </p>
      <table style="width:100%;border-collapse:collapse;font-size:12px;margin-bottom:16px">
        <tr><td style="padding:6px;border:1px solid #e2e8f0"><strong>Total Throughput</strong></td><td style="padding:6px;border:1px solid #e2e8f0">{veh['total_counted']} crossings ({ov['total_vehicles']} tracks)</td></tr>
        <tr><td style="padding:6px;border:1px solid #e2e8f0"><strong>Peak Congestion Hour</strong></td><td style="padding:6px;border:1px solid #e2e8f0">{traf['peak_congestion_hour'] or 'N/A'}</td></tr>
        <tr><td style="padding:6px;border:1px solid #e2e8f0"><strong>Helmet / Seatbelt Compliance</strong></td><td style="padding:6px;border:1px solid #e2e8f0">Helmet: {ov['helmet_compliance_pct'] if ov['helmet_compliance_pct'] is not None else 'N/A'}% | Seatbelt: {ov['seatbelt_compliance_pct'] if ov['seatbelt_compliance_pct'] is not None else 'N/A'}%</td></tr>
        <tr><td style="padding:6px;border:1px solid #e2e8f0"><strong>Violations (Verified / Pending)</strong></td><td style="padding:6px;border:1px solid #e2e8f0">{ov['verified_violations']} verified / {ov['potential_violations']} pending</td></tr>
        <tr><td style="padding:6px;border:1px solid #e2e8f0"><strong>Watchlist Hits</strong></td><td style="padding:6px;border:1px solid #e2e8f0">{watchlist_hits}</td></tr>
      </table>
      <h3 style="font-size:13px;margin:0 0 8px 0">Violations by Category</h3>
      <table style="width:100%;border-collapse:collapse;font-size:12px;border:1px solid #e2e8f0">
        {by_cat_rows}
      </table>
    </div>
    """.strip()

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_counted_volume": veh["total_counted"],
        "total_vehicles": ov["total_vehicles"],
        "by_class": veh["by_class"],
        "peak_congestion_hour": traf["peak_congestion_hour"],
        "helmet_compliance_pct": ov["helmet_compliance_pct"],
        "seatbelt_compliance_pct": ov["seatbelt_compliance_pct"],
        "verified_violations": ov["verified_violations"],
        "pending_violations": ov["potential_violations"],
        "violations_by_category": vio["by_type"],
        "watchlist_hits": watchlist_hits,
        "camera_health": traf["camera_health"],
        "html_summary": html,
    }
