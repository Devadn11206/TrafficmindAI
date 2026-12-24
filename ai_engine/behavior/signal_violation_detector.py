"""Synchronizes vehicle stop-line crossings with debounced signal states & grace buffer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from ai_engine.tracking.track_manager import VehicleTrackState
from backend.app.schemas.enums import SignalState


@dataclass(frozen=True)
class StopLineConfig:
    lane_id: Optional[int]
    lane_name: str
    p1: Tuple[float, float]
    p2: Tuple[float, float]
    allowed_direction_deg: Optional[float] = None


@dataclass
class SignalViolationCandidate:
    track_code: str
    lane_id: Optional[int]
    crossing_frame: int
    crossing_timestamp_sec: float
    red_duration_sec: float
    confidence: float
    vehicle_bbox: List[float]


def _ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def _segments_intersect(
    A: Tuple[float, float],
    B: Tuple[float, float],
    C: Tuple[float, float],
    D: Tuple[float, float],
) -> bool:
    return _ccw(A, C, D) != _ccw(B, C, D) and _ccw(A, B, C) != _ccw(A, B, D)


def detect_signal_violations(
    tracks: List[VehicleTrackState],
    stop_lines: List[StopLineConfig],
    signal_timeline: Dict[int, Tuple[str, float]],  # {frame_number: (debounced_state, red_duration_sec)}
    red_light_grace_sec: float = 0.5,
) -> List[SignalViolationCandidate]:
    """Emit at most one RED_LIGHT_VIOLATION per (track_code, lane_id) when crossing on steady RED."""
    if not stop_lines or not signal_timeline:
        return []

    emitted_pairs: Set[Tuple[str, Optional[int]]] = set()
    candidates: List[SignalViolationCandidate] = []

    for track in tracks:
        if len(track.observations) < 3:
            continue

        for i in range(1, len(track.observations)):
            prev_obs = track.observations[i - 1]
            curr_obs = track.observations[i]
            p_prev = (prev_obs.center_x, prev_obs.bottom_y)
            p_curr = (curr_obs.center_x, curr_obs.bottom_y)

            sig_info = signal_timeline.get(curr_obs.frame_number)
            if not sig_info:
                continue
            sig_state, red_dur = sig_info

            # Strict safeguard: only RED past grace buffer can trigger violation
            if sig_state != SignalState.RED.value or red_dur < red_light_grace_sec:
                continue

            for sl in stop_lines:
                pair_key = (track.track_code, sl.lane_id)
                if pair_key in emitted_pairs:
                    continue

                if _segments_intersect(p_prev, p_curr, sl.p1, sl.p2):
                    # Optional forward direction check if allowed_direction_deg is set
                    if sl.allowed_direction_deg is not None:
                        dx = p_curr[0] - p_prev[0]
                        dy = p_curr[1] - p_prev[1]
                        if math.hypot(dx, dy) > 1e-3:
                            hdg = (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0
                            diff = abs((hdg - sl.allowed_direction_deg + 180.0) % 360.0 - 180.0)
                            if diff > 90.0:
                                continue

                    emitted_pairs.add(pair_key)
                    candidates.append(
                        SignalViolationCandidate(
                            track_code=track.track_code,
                            lane_id=sl.lane_id,
                            crossing_frame=curr_obs.frame_number,
                            crossing_timestamp_sec=curr_obs.timestamp_sec,
                            red_duration_sec=red_dur,
                            confidence=0.92,
                            vehicle_bbox=curr_obs.bbox,
                        )
                    )

    return candidates
