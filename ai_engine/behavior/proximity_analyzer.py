"""Pairwise vehicle distance & Time-to-Collision (TTC) analyzer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ai_engine.behavior.trajectory_analyzer import KinematicPoint, TrackKinematics


@dataclass
class ProximityCandidate:
    track_code: str
    other_track_code: str
    event_frame: int
    event_timestamp_sec: float
    min_ttc_sec: float
    min_distance_m: float
    confidence: float
    vehicle_bbox: List[float]


def analyze_proximity(
    kinematics: Dict[str, TrackKinematics],
    ttc_threshold_sec: float = 1.5,
    min_sep_m: float = 2.5,
    min_speed_kmph: float = 25.0,
    min_consecutive_frames: int = 4,
) -> List[ProximityCandidate]:
    """Detect tailgating / near-miss unsafe proximity across calibrated tracks."""
    # Index points by frame_number
    by_frame: Dict[int, List[Tuple[str, KinematicPoint]]] = {}
    for code, tk in kinematics.items():
        if not tk.is_calibrated:
            continue
        for pt in tk.points:
            by_frame.setdefault(pt.frame_number, []).append((code, pt))

    pair_streaks: Dict[Tuple[str, str], List[Tuple[KinematicPoint, float, float]]] = {}

    for f_num in sorted(by_frame.keys()):
        items = by_frame[f_num]
        if len(items) < 2:
            continue
        for i in range(len(items)):
            c1, p1 = items[i]
            for j in range(i + 1, len(items)):
                c2, p2 = items[j]
                if p1.lane_id is not None and p2.lane_id is not None and p1.lane_id != p2.lane_id:
                    continue
                dist_m = math.hypot(p1.x - p2.x, p1.y - p2.y)
                # Closing velocity along line connecting p1 and p2
                ux = (p2.x - p1.x) / max(1e-6, dist_m)
                uy = (p2.y - p1.y) / max(1e-6, dist_m)
                v1x = p1.speed_mps * math.cos(math.radians(p1.heading_deg))
                v1y = p1.speed_mps * math.sin(math.radians(p1.heading_deg))
                v2x = p2.speed_mps * math.cos(math.radians(p2.heading_deg))
                v2y = p2.speed_mps * math.sin(math.radians(p2.heading_deg))
                v_rel = (v1x - v2x) * ux + (v1y - v2y) * uy

                ttc = (dist_m / v_rel) if v_rel > 0.5 else 999.0
                max_spd_kmph = max(p1.speed_mps, p2.speed_mps) * 3.6
                is_unsafe = (ttc < ttc_threshold_sec) or (
                    dist_m < min_sep_m and max_spd_kmph > min_speed_kmph
                )
                if is_unsafe:
                    pair_key = (c1, c2)
                    pair_streaks.setdefault(pair_key, []).append((p1, ttc, dist_m))

    candidates: List[ProximityCandidate] = []
    for (c1, c2), hits in pair_streaks.items():
        if len(hits) < min_consecutive_frames:
            continue
        best_pt, min_ttc, min_dist = min(hits, key=lambda h: (h[1], h[2]))
        candidates.append(
            ProximityCandidate(
                track_code=c1,
                other_track_code=c2,
                event_frame=best_pt.frame_number,
                event_timestamp_sec=best_pt.timestamp_sec,
                min_ttc_sec=round(min_ttc, 2),
                min_distance_m=round(min_dist, 2),
                confidence=round(min(0.96, 0.70 + 0.03 * len(hits)), 4),
                vehicle_bbox=best_pt.bbox,
            )
        )
    return candidates
