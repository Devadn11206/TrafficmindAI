"""Extracts smoothed velocity vectors, heading angles, acceleration, and lane membership."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ai_engine.analytics.camera_calibrator import pixel_to_ground
from ai_engine.tracking.track_manager import VehicleTrackState


@dataclass
class LaneZone:
    lane_id: Optional[int]
    lane_name: str
    polygon_points: List[Tuple[float, float]]
    allowed_direction_deg: Optional[float] = None


@dataclass
class KinematicPoint:
    frame_number: int
    timestamp_sec: float
    x: float  # meters if calibrated, else pixels
    y: float
    is_calibrated: bool
    heading_deg: float  # [0, 360)
    speed_mps: float
    accel_mps2: float
    lane_id: Optional[int]
    lane_name: Optional[str]
    bbox: List[float]


@dataclass
class TrackKinematics:
    track_code: str
    vehicle_class: str
    is_calibrated: bool
    points: List[KinematicPoint] = field(default_factory=list)


def _point_in_polygon(pt: Tuple[float, float], poly: List[Tuple[float, float]]) -> bool:
    if len(poly) < 3:
        return False
    x, y = pt
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def _assign_lane(pt_px: Tuple[float, float], lanes: List[LaneZone]) -> Tuple[Optional[int], Optional[str]]:
    for ln in lanes:
        if ln.polygon_points and _point_in_polygon(pt_px, ln.polygon_points):
            return ln.lane_id, ln.lane_name
    return None, None


def analyze_trajectories(
    tracks: List[VehicleTrackState],
    lanes: Optional[List[LaneZone]] = None,
    homography_matrix: Optional[List[List[float]]] = None,
    fps: float = 15.0,
) -> Dict[str, TrackKinematics]:
    """Compute per-observation kinematics (heading, speed, acceleration, lane) for all tracks."""
    lane_list = lanes or []
    is_cal = homography_matrix is not None
    H = np.asarray(homography_matrix, dtype=np.float64) if homography_matrix else None
    window = max(2, int(round(0.25 * max(1.0, fps))))
    result: Dict[str, TrackKinematics] = {}

    for t in tracks:
        if len(t.observations) < 3:
            continue

        coords: List[Tuple[float, float]] = []
        px_coords: List[Tuple[float, float]] = []
        for obs in t.observations:
            px_pt = (obs.center_x, obs.bottom_y)
            px_coords.append(px_pt)
            if H is not None:
                coords.append(pixel_to_ground(px_pt, H))
            else:
                coords.append(px_pt)

        k_pts: List[KinematicPoint] = []
        speeds: List[float] = []

        for i, obs in enumerate(t.observations):
            j = max(0, i - window)
            dt = obs.timestamp_sec - t.observations[j].timestamp_sec
            if i > j and dt > 1e-3:
                dx = coords[i][0] - coords[j][0]
                dy = coords[i][1] - coords[j][1]
                dist = math.hypot(dx, dy)
                speed_mps = dist / dt
                # Heading in degrees [0, 360), 0=East/+X, 90=South/+Y
                heading = (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0
            else:
                speed_mps = 0.0
                heading = k_pts[-1].heading_deg if k_pts else 0.0

            speeds.append(speed_mps)
            if i > j and dt > 1e-3 and len(speeds) > window:
                accel = (speed_mps - speeds[j]) / dt
            else:
                accel = 0.0

            lane_id, lane_name = _assign_lane(px_coords[i], lane_list)
            k_pts.append(
                KinematicPoint(
                    frame_number=obs.frame_number,
                    timestamp_sec=obs.timestamp_sec,
                    x=round(coords[i][0], 3),
                    y=round(coords[i][1], 3),
                    is_calibrated=is_cal,
                    heading_deg=round(heading, 2),
                    speed_mps=round(speed_mps, 3),
                    accel_mps2=round(accel, 3),
                    lane_id=lane_id,
                    lane_name=lane_name,
                    bbox=obs.bbox,
                )
            )

        result[t.track_code] = TrackKinematics(
            track_code=t.track_code,
            vehicle_class=t.vehicle_class,
            is_calibrated=is_cal,
            points=k_pts,
        )

    return result
