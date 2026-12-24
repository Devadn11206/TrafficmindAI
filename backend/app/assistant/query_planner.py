"""Deterministic intent & entity parser for read-only traffic database queries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

PLATE_RE = re.compile(r"\b([A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{3,4})\b", re.IGNORECASE)
CAM_RE = re.compile(r"\b(CAM_[A-Z0-9_]+)\b", re.IGNORECASE)
SPEED_RE = re.compile(r"\b(\d{2,3})\s*(?:km/?h|kmph)\b", re.IGNORECASE)


@dataclass
class QueryPlan:
    intent: str  # plate_lookup | camera_health | compliance_comparison | overspeeding | traffic_volume | violation_summary
    camera_code: Optional[str] = None
    plate_query: Optional[str] = None
    speed_threshold: Optional[float] = None


def parse_user_query(query: str) -> QueryPlan:
    q = query.strip()
    ql = q.lower()

    cam_match = CAM_RE.search(q)
    camera_code = cam_match.group(1).upper() if cam_match else None

    plate_match = PLATE_RE.search(q)
    plate_query = re.sub(r"\s+", "", plate_match.group(1)).upper() if plate_match else None

    speed_match = SPEED_RE.search(q)
    speed_threshold = float(speed_match.group(1)) if speed_match else None

    if plate_query or "plate" in ql or "registration" in ql:
        return QueryPlan(
            intent="plate_lookup",
            camera_code=camera_code,
            plate_query=plate_query,
        )

    if any(k in ql for k in ("offline", "uncalibrated", "camera health", "calibration", "cameras")):
        if not any(k in ql for k in ("helmet", "seatbelt", "violation", "volume", "traffic")):
            return QueryPlan(intent="camera_health", camera_code=camera_code)

    if any(k in ql for k in ("helmet", "seatbelt", "compliance")):
        return QueryPlan(intent="compliance_comparison", camera_code=camera_code)

    if "overspeed" in ql or "speed" in ql or speed_threshold is not None:
        return QueryPlan(
            intent="overspeeding",
            camera_code=camera_code,
            speed_threshold=speed_threshold or 50.0,
        )

    if any(k in ql for k in ("volume", "highest traffic", "congestion", "peak", "busiest", "throughput")):
        return QueryPlan(intent="traffic_volume", camera_code=camera_code)

    return QueryPlan(intent="violation_summary", camera_code=camera_code)
