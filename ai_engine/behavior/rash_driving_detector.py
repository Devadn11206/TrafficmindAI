"""Detects sudden lane changes, dangerous weaving, abrupt accel/decel, and dangerous turning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from ai_engine.behavior.trajectory_analyzer import TrackKinematics


@dataclass
class BehaviorCandidate:
    track_code: str
    violation_type: str
    event_frame: int
    event_timestamp_sec: float
    confidence: float
    vehicle_bbox: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)


def _angular_delta(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def detect_rash_driving_behaviors(
    kinematics: Dict[str, TrackKinematics],
) -> List[BehaviorCandidate]:
    """Detect lane-change, weaving, abrupt accel/decel, and sharp high-speed turning."""
    candidates: List[BehaviorCandidate] = []

    for code, tk in kinematics.items():
        pts = tk.points
        if len(pts) < 5:
            continue

        emitted_types = set()

        # 1. Lane transitions -> SUDDEN_LANE_CHANGE & DANGEROUS_WEAVING
        lane_changes: List[tuple] = []
        for i in range(1, len(pts)):
            prev_l, curr_l = pts[i - 1].lane_id, pts[i].lane_id
            if prev_l is not None and curr_l is not None and prev_l != curr_l:
                lane_changes.append((pts[i], prev_l, curr_l))

        if lane_changes:
            # Check for rapid lateral jump
            for pt, _pl, _cl in lane_changes:
                if "sudden_lane_change" not in emitted_types and (
                    (tk.is_calibrated and pt.speed_mps > 4.0) or not tk.is_calibrated
                ):
                    emitted_types.add("sudden_lane_change")
                    candidates.append(
                        BehaviorCandidate(
                            track_code=code,
                            violation_type="sudden_lane_change",
                            event_frame=pt.frame_number,
                            event_timestamp_sec=pt.timestamp_sec,
                            confidence=0.80,
                            vehicle_bbox=pt.bbox,
                        )
                    )
                    break

            # Dangerous weaving: >= 2 lane crossings within 5.0 seconds
            if len(lane_changes) >= 2:
                dt_weave = lane_changes[-1][0].timestamp_sec - lane_changes[0][0].timestamp_sec
                if dt_weave <= 5.0 and "dangerous_weaving" not in emitted_types:
                    emitted_types.add("dangerous_weaving")
                    pt_w = lane_changes[-1][0]
                    candidates.append(
                        BehaviorCandidate(
                            track_code=code,
                            violation_type="dangerous_weaving",
                            event_frame=pt_w.frame_number,
                            event_timestamp_sec=pt_w.timestamp_sec,
                            confidence=0.85,
                            vehicle_bbox=pt_w.bbox,
                            metadata={"crossings": len(lane_changes), "window_sec": round(dt_weave, 2)},
                        )
                    )

        # 2. Abrupt Acceleration (> +4.5 m/s^2) / Harsh Braking (< -5.5 m/s^2) across >= 4 frames
        if tk.is_calibrated:
            accel_hits = [p for p in pts if p.accel_mps2 > 4.5]
            decel_hits = [p for p in pts if p.accel_mps2 < -5.5]

            if len(accel_hits) >= 4 and "abrupt_acceleration" not in emitted_types:
                emitted_types.add("abrupt_acceleration")
                pk = max(accel_hits, key=lambda p: p.accel_mps2)
                candidates.append(
                    BehaviorCandidate(
                        track_code=code,
                        violation_type="abrupt_acceleration",
                        event_frame=pk.frame_number,
                        event_timestamp_sec=pk.timestamp_sec,
                        confidence=0.82,
                        vehicle_bbox=pk.bbox,
                        metadata={"max_accel_mps2": pk.accel_mps2},
                    )
                )

            if len(decel_hits) >= 4 and "abrupt_deceleration" not in emitted_types:
                emitted_types.add("abrupt_deceleration")
                pk = min(decel_hits, key=lambda p: p.accel_mps2)
                candidates.append(
                    BehaviorCandidate(
                        track_code=code,
                        violation_type="abrupt_deceleration",
                        event_frame=pk.frame_number,
                        event_timestamp_sec=pk.timestamp_sec,
                        confidence=0.84,
                        vehicle_bbox=pk.bbox,
                        metadata={"min_accel_mps2": pk.accel_mps2},
                    )
                )

            # 3. Dangerous Turning: yaw_rate > 35 deg/s while speed > 30 km/h (8.33 m/s)
            for i in range(1, len(pts)):
                dt = pts[i].timestamp_sec - pts[i - 1].timestamp_sec
                if dt <= 1e-3:
                    continue
                yaw_rate = _angular_delta(pts[i].heading_deg, pts[i - 1].heading_deg) / dt
                if yaw_rate > 35.0 and (pts[i].speed_mps * 3.6) > 30.0:
                    if "dangerous_turning" not in emitted_types:
                        emitted_types.add("dangerous_turning")
                        candidates.append(
                            BehaviorCandidate(
                                track_code=code,
                                violation_type="dangerous_turning",
                                event_frame=pts[i].frame_number,
                                event_timestamp_sec=pts[i].timestamp_sec,
                                confidence=0.81,
                                vehicle_bbox=pts[i].bbox,
                                metadata={"yaw_rate_dps": round(yaw_rate, 1)},
                            )
                        )
                        break

    return candidates
