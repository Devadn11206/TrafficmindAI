"""Ground-plane windowed vehicle speed estimator and overspeeding detector."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ai_engine.analytics.camera_calibrator import pixel_to_ground
from ai_engine.tracking.track_manager import VehicleTrackState


@dataclass
class SpeedViolationCandidate:
    track_code: str
    estimated_speed_kmph: float
    speed_limit_kmph: float
    peak_frame_number: int
    peak_timestamp_sec: float
    vehicle_bbox: List[float]


def estimate_track_speeds(
    tracks: List[VehicleTrackState],
    homography_matrix: Optional[List[List[float]]],
    fps: float,
    speed_limit_kmph: float = 40.0,
    speed_tolerance_kmph: float = 5.0,
    max_plausible_kmph: float = 220.0,
) -> Tuple[Dict[str, float], Dict[Tuple[str, int], Tuple[float, float, Optional[float]]], List[SpeedViolationCandidate]]:
    """
    Compute ground-plane coordinates, windowed speeds, and overspeeding candidates.
    Returns:
      - track_speeds: {track_code: estimated_speed_kmph}
      - obs_ground: {(track_code, frame_number): (gx, gy, inst_speed_kmph)}
      - violations: List[SpeedViolationCandidate]
    """
    if not homography_matrix:
        return {}, {}, []

    H = np.asarray(homography_matrix, dtype=np.float64)
    window = max(3, int(round(0.4 * max(1.0, fps))))
    track_speeds: Dict[str, float] = {}
    obs_ground: Dict[Tuple[str, int], Tuple[float, float, Optional[float]]] = {}
    violations: List[SpeedViolationCandidate] = []

    for t in tracks:
        if len(t.observations) < 2:
            continue

        ground_pts: List[Tuple[float, float]] = []
        for obs in t.observations:
            gx, gy = pixel_to_ground((obs.center_x, obs.bottom_y), H)
            ground_pts.append((gx, gy))
            obs_ground[(t.track_code, obs.frame_number)] = (round(gx, 3), round(gy, 3), None)

        valid_speeds: List[float] = []
        peak_speed = 0.0
        peak_frame = t.observations[-1].frame_number
        peak_ts = t.observations[-1].timestamp_sec
        peak_bbox = t.observations[-1].bbox

        for i in range(len(t.observations)):
            j = max(0, i - window)
            if i == j:
                continue
            dt = t.observations[i].timestamp_sec - t.observations[j].timestamp_sec
            if dt <= 1e-3:
                continue
            dist_m = math.hypot(
                ground_pts[i][0] - ground_pts[j][0],
                ground_pts[i][1] - ground_pts[j][1],
            )
            speed_kmph = (dist_m / dt) * 3.6
            if 0.5 <= speed_kmph <= max_plausible_kmph:
                valid_speeds.append(speed_kmph)
                gx, gy, _ = obs_ground[(t.track_code, t.observations[i].frame_number)]
                obs_ground[(t.track_code, t.observations[i].frame_number)] = (gx, gy, round(speed_kmph, 2))
                if speed_kmph > peak_speed:
                    peak_speed = speed_kmph
                    peak_frame = t.observations[i].frame_number
                    peak_ts = t.observations[i].timestamp_sec
                    peak_bbox = t.observations[i].bbox

        total_dt = t.last_seen_ts - t.first_seen_ts
        total_disp_m = math.hypot(
            ground_pts[-1][0] - ground_pts[0][0],
            ground_pts[-1][1] - ground_pts[0][1],
        )
        if valid_speeds and total_dt >= 0.3 and total_disp_m >= 2.0:
            est_speed = round(float(np.percentile(valid_speeds, 85)), 2)
            track_speeds[t.track_code] = est_speed

            if est_speed > (speed_limit_kmph + speed_tolerance_kmph):
                violations.append(
                    SpeedViolationCandidate(
                        track_code=t.track_code,
                        estimated_speed_kmph=est_speed,
                        speed_limit_kmph=speed_limit_kmph,
                        peak_frame_number=peak_frame,
                        peak_timestamp_sec=peak_ts,
                        vehicle_bbox=peak_bbox,
                    )
                )

    return track_speeds, obs_ground, violations
