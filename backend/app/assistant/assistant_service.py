"""Grounded Traffic Intelligence Assistant executing read-only PostgreSQL queries."""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from backend.app.assistant.query_planner import parse_user_query
from backend.app.core.config import get_settings
from backend.app.models.infrastructure import Camera, CameraCalibration, Intersection
from backend.app.models.intelligence import NumberPlate, Violation
from backend.app.models.tracking import VehicleTrack
from backend.app.schemas.assistant import AssistantCitation, AssistantQueryResponse
from backend.app.services.analytics_service import (
    compute_compliance_analytics,
    compute_overview_analytics,
    compute_traffic_analytics,
    compute_violation_analytics,
)


def _synthesize_with_ollama(query: str, facts: Dict[str, Any]) -> Optional[str]:
    """Ask local Ollama to summarize strictly from queried JSON facts, with fast fallback."""
    settings = get_settings()
    url = f"{settings.ollama_base_url.rstrip('/')}/api/generate"
    prompt = (
        "You are TRAFFICMIND AI Assistant. Answer the user question using ONLY the exact JSON facts below. "
        "Never invent numbers or plate numbers. Always distinguish pending/candidate violations from human-verified violations.\n\n"
        f"User Question: {query}\n"
        f"Database Facts (JSON): {json.dumps(facts, default=str)}\n\n"
        "Provide a concise 2-4 sentence summary:"
    )
    body = json.dumps(
        {"model": settings.ollama_model, "prompt": prompt, "stream": False}
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            text = str(payload.get("response", "")).strip()
            return text or None
    except Exception:
        return None


def answer_assistant_query(
    db: Session,
    query: str,
    camera_id: Optional[int] = None,
    intersection_id: Optional[int] = None,
) -> AssistantQueryResponse:
    cleaned = query.strip().lower().rstrip("!?.,")
    if cleaned in {"hi", "hello", "hey", "hii", "help", "what can you do"}:
        return AssistantQueryResponse(
            answer=(
                "Hi! I'm your TrafficMind AI Assistant. Ask me about today's violations, "
                "helmet or seatbelt compliance, camera health, overspeeding vehicles, or look up a plate (e.g. 'TN01AB1234')."
            ),
            intent="greeting",
            metrics={},
            chart_data=[],
            citations=[],
            data_source_mode="INSTANT_GREETING",
        )

    plan = parse_user_query(query)

    # Resolve camera_code filter if mentioned in query
    resolved_cam_id = camera_id
    if plan.camera_code and resolved_cam_id is None:
        cam = db.query(Camera).filter(Camera.camera_code == plan.camera_code).first()
        if cam:
            resolved_cam_id = cam.id

    metrics: Dict[str, Any] = {}
    chart_data: List[Dict[str, Any]] = []
    citations: List[AssistantCitation] = []
    deterministic_answer = ""

    if plan.intent == "plate_lookup":
        q = db.query(Violation)
        if plan.plate_query:
            q = q.filter(Violation.registration_number.ilike(f"%{plan.plate_query}%"))
        vios = q.order_by(Violation.event_timestamp.desc()).limit(20).all()

        tracks_q = db.query(VehicleTrack).join(NumberPlate, NumberPlate.track_id == VehicleTrack.id)
        if plan.plate_query:
            tracks_q = tracks_q.filter(NumberPlate.normalized_text.ilike(f"%{plan.plate_query}%"))
        matched_tracks = tracks_q.limit(20).all()

        pending_cnt = sum(1 for v in vios if v.review_status == "pending")
        verified_cnt = sum(1 for v in vios if v.review_status in {"verified", "approved"})
        speeds = [t.estimated_speed_kmph for t in matched_tracks if t.estimated_speed_kmph is not None]

        metrics = {
            "plate_query": plan.plate_query or "ALL",
            "matched_tracks": len(matched_tracks),
            "total_violations": len(vios),
            "pending_candidates": pending_cnt,
            "verified_violations": verified_cnt,
            "max_speed_kmph": round(max(speeds), 1) if speeds else None,
        }
        deterministic_answer = (
            f"Plate lookup for **{metrics['plate_query']}** found **{len(matched_tracks)}** tracked vehicle(s) "
            f"and **{len(vios)}** violation record(s) (**{verified_cnt}** human-verified, **{pending_cnt}** pending review)."
        )
        if speeds:
            deterministic_answer += f" Peak calibrated speed recorded: **{metrics['max_speed_kmph']} km/h**."
        citations.append(
            AssistantCitation(
                label="View in Vehicle Intelligence →",
                route=f"/vehicles?search={plan.plate_query or ''}",
            )
        )

    elif plan.intent == "camera_health":
        cams = db.query(Camera).all()
        cals = {c.camera_id: c.is_calibrated for c in db.query(CameraCalibration).all()}
        online = [c.camera_code for c in cams if c.operational_status == "online"]
        offline = [c.camera_code for c in cams if c.operational_status != "online"]
        uncalibrated = [c.camera_code for c in cams if not cals.get(c.id, False)]
        metrics = {
            "total_cameras": len(cams),
            "online_count": len(online),
            "offline_or_degraded": offline,
            "uncalibrated_cameras": uncalibrated,
        }
        deterministic_answer = (
            f"Out of **{len(cams)}** registered camera(s), **{len(online)}** are online "
            f"and **{len(offline)}** are offline/degraded ({', '.join(offline) or 'none'}). "
            f"Uncalibrated cameras: **{len(uncalibrated)}** ({', '.join(uncalibrated) or 'none'})."
        )
        citations.append(AssistantCitation(label="Open Camera & Lane Config →", route="/cameras"))

    elif plan.intent == "compliance_comparison":
        comp = compute_compliance_analytics(db=db, camera_id=resolved_cam_id, intersection_id=intersection_id)
        metrics = comp
        chart_data = [
            {"name": "Helmet %", "value": comp["helmet_compliance_pct"] or 0},
            {"name": "Seatbelt %", "value": comp["seatbelt_compliance_pct"] or 0},
        ]
        h_str = f"{comp['helmet_compliance_pct']}%" if comp["helmet_compliance_pct"] is not None else "N/A"
        s_str = f"{comp['seatbelt_compliance_pct']}%" if comp["seatbelt_compliance_pct"] is not None else "N/A"
        deterministic_answer = (
            f"Across **{comp['total_occupants_evaluated']}** evaluated occupant(s) (excluding uncertain/not-applicable), "
            f"helmet compliance is **{h_str}** ({comp['helmet_worn_count']} worn, {comp['helmet_not_worn_count']} not worn) "
            f"and seatbelt compliance is **{s_str}** ({comp['seatbelt_worn_count']} worn, {comp['seatbelt_not_worn_count']} not worn)."
        )
        citations.append(AssistantCitation(label="View Compliance Analytics →", route="/analytics"))

    elif plan.intent == "overspeeding":
        thr = plan.speed_threshold or 50.0
        q = db.query(VehicleTrack).filter(VehicleTrack.estimated_speed_kmph >= thr)
        if resolved_cam_id is not None:
            q = q.filter(VehicleTrack.camera_id == resolved_cam_id)
        fast_tracks = q.all()
        vio_q = db.query(Violation).filter(Violation.violation_type == "overspeeding")
        if resolved_cam_id is not None:
            vio_q = vio_q.filter(Violation.camera_id == resolved_cam_id)
        vios = vio_q.all()
        pending_cnt = sum(1 for v in vios if v.review_status == "pending")
        verified_cnt = sum(1 for v in vios if v.review_status in {"verified", "approved"})
        metrics = {
            "speed_threshold_kmph": thr,
            "tracks_above_threshold": len(fast_tracks),
            "overspeeding_violations": len(vios),
            "pending_candidates": pending_cnt,
            "verified_violations": verified_cnt,
        }
        deterministic_answer = (
            f"Found **{len(fast_tracks)}** tracked vehicle(s) with calibrated speed ≥ **{thr:.0f} km/h** "
            f"and **{len(vios)}** overspeeding violation event(s) (**{verified_cnt}** human-verified, **{pending_cnt}** pending review)."
        )
        citations.append(
            AssistantCitation(
                label="View Overspeeding Violations →",
                route="/violations?violation_type=overspeeding",
            )
        )

    elif plan.intent == "traffic_volume":
        traf = compute_traffic_analytics(db=db, camera_id=resolved_cam_id, intersection_id=intersection_id)
        inters = {i.id: i.name for i in db.query(Intersection).all()}
        cams = db.query(Camera).all()
        metrics = {
            "total_counted_volume": traf["total_counted_volume"],
            "peak_congestion_hour": traf["peak_congestion_hour"],
            "avg_throughput_vehicles_per_hour": traf["avg_throughput_vehicles_per_hour"],
            "intersections_monitored": list(inters.values()),
            "active_cameras": len(cams),
        }
        chart_data = [{"name": h["hour"], "value": h["volume"]} for h in traf["hourly_volume"][:12]]
        deterministic_answer = (
            f"Total deduplicated traffic volume is **{traf['total_counted_volume']}** vehicle crossings "
            f"with an average throughput of **{traf['avg_throughput_vehicles_per_hour']} vehicles/hour**. "
            f"Peak congestion hour: **{traf['peak_congestion_hour'] or 'N/A'}**."
        )
        citations.append(AssistantCitation(label="Open Traffic Analytics →", route="/analytics"))

    else:  # violation_summary
        ov = compute_overview_analytics(db=db, camera_id=resolved_cam_id, intersection_id=intersection_id)
        vstats = compute_violation_analytics(db=db, camera_id=resolved_cam_id, intersection_id=intersection_id)
        metrics = {
            "total_vehicles": ov["total_vehicles"],
            "total_violations": ov["total_violations"],
            "pending_candidates": ov["potential_violations"],
            "verified_violations": ov["verified_violations"],
            "helmet_compliance_pct": ov["helmet_compliance_pct"],
            "seatbelt_compliance_pct": ov["seatbelt_compliance_pct"],
            "by_type": vstats["by_type"],
        }
        chart_data = [{"name": k.replace("_", " "), "value": v} for k, v in vstats["by_type"].items()]
        deterministic_answer = (
            f"Tracked **{ov['total_vehicles']}** unique vehicle(s) with **{ov['total_violations']}** total violation record(s) "
            f"(**{ov['verified_violations']}** human-verified, **{ov['potential_violations']}** pending review). "
            f"Helmet compliance: **{ov['helmet_compliance_pct'] if ov['helmet_compliance_pct'] is not None else 'N/A'}%**, "
            f"Seatbelt compliance: **{ov['seatbelt_compliance_pct'] if ov['seatbelt_compliance_pct'] is not None else 'N/A'}%**."
        )
        citations.append(AssistantCitation(label="Open Violation Management →", route="/violations"))

    ollama_text = _synthesize_with_ollama(query, metrics)
    if ollama_text:
        return AssistantQueryResponse(
            answer=ollama_text,
            intent=plan.intent,
            metrics=metrics,
            chart_data=chart_data,
            citations=citations,
            data_source_mode="ollama_grounded",
        )

    return AssistantQueryResponse(
        answer=deterministic_answer,
        intent=plan.intent,
        metrics=metrics,
        chart_data=chart_data,
        citations=citations,
        data_source_mode="deterministic_sql",
    )
