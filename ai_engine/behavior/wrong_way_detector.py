"""Wrong-way driving detector against configured lane allowed_direction_deg."""

from __future__ import annotations

import math
from typing import Dict, List

from ai_engine.behavior.rash_driving_detector import BehaviorCandidate
from ai_engine.behavior.trajectory_analyzer import LaneZone, TrackKinematics


def angular_diff_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def detect_wrong_way(
    kinematics: Dict[str, TrackKinematics],
    lanes: List[LaneZone],
    min_frames: int = 8,
    min_disp_m: float = 4.0,
    min_disp_px: float = 60.0,
    deviation_threshold_deg: float = 135.0,
) -> List[BehaviorCandidate]:
    """Detect sustained movement opposing configured lane allowed_direction_deg."""
    lane_dir_map: Dict[int, float] = {
        ln.lane_id: ln.allowed_direction_deg
        for ln in lanes
        if ln.lane_id is not None and ln.allowed_direction_deg is not None
    }
    if not lane_dir_map:
        return []

    candidates: List[BehaviorCandidate] = []
    for code, tk in kinematics.items():
        opposing_pts = []
        for pt in tk.points:
            if pt.lane_id is None or pt.lane_id not in lane_dir_map:
                continue
            allowed = lane_dir_map[pt.lane_id]
            if angular_diff_deg(pt.heading_deg, allowed) > deviation_threshold_deg:
                opposing_pts.append(pt)

        if len(opposing_pts) < min_frames:
            continue

        disp = math.hypot(
            opposing_pts[-1].x - opposing_pts[0].x,
            opposing_pts[-1].y - opposing_pts[0].y,
        )
        req_disp = min_disp_m if tk.is_calibrated else min_disp_px
        if disp < req_disp:
            continue

        mid = opposing_pts[len(opposing_pts) // 2]
        candidates.append(
            BehaviorCandidate(
                track_code=code,
                violation_type="wrong_way",
                event_frame=mid.frame_number,
                event_timestamp_sec=mid.timestamp_sec,
                confidence=round(min(0.98, 0.72 + 0.02 * len(opposing_pts)), 4),
                vehicle_bbox=mid.bbox,
                metadata={
                    "opposing_frames": len(opposing_pts),
                    "displacement": round(disp, 2),
                },
            )
        )
    return candidates
