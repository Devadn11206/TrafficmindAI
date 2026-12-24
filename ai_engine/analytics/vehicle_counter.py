"""Angle-adaptive virtual counting-line & ROI gate analyzer with strict deduplication."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

from ai_engine.tracking.track_manager import TrackManager


@dataclass(frozen=True)
class CountingLine:
    lane_id: Optional[int]
    lane_name: str
    p1: Tuple[float, float]
    p2: Tuple[float, float]
    polygon_points: Optional[List[Tuple[float, float]]] = None


@dataclass(frozen=True)
class LineCrossingEvent:
    track_code: str
    lane_id: Optional[int]
    lane_name: str
    vehicle_class: str
    direction: str  # "incoming" or "outgoing"
    crossing_frame: int
    timestamp_sec: float


def _ccw(A: Tuple[float, float], B: Tuple[float, float], C: Tuple[float, float]) -> bool:
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def _segments_intersect(
    A: Tuple[float, float],
    B: Tuple[float, float],
    C: Tuple[float, float],
    D: Tuple[float, float],
) -> bool:
    return _ccw(A, C, D) != _ccw(B, C, D) and _ccw(A, B, C) != _ccw(A, B, D)


def _point_to_segment_dist(
    P: Tuple[float, float], A: Tuple[float, float], B: Tuple[float, float]
) -> float:
    vx, vy = B[0] - A[0], B[1] - A[1]
    wx, wy = P[0] - A[0], P[1] - A[1]
    c1 = vx * wx + vy * wy
    if c1 <= 0:
        return math.hypot(P[0] - A[0], P[1] - A[1])
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        return math.hypot(P[0] - B[0], P[1] - B[1])
    b = c1 / c2
    pb = (A[0] + b * vx, A[1] + b * vy)
    return math.hypot(P[0] - pb[0], P[1] - pb[1])


def _point_in_polygon(pt: Tuple[float, float], poly: List[Tuple[float, float]]) -> bool:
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


class VehicleCounter:
    """3-tier angle-robust vehicle counter with strict (track_code, lane_id) deduplication."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        counting_lines: Optional[List[CountingLine]] = None,
        hysteresis_px: float = 8.0,
    ) -> None:
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.hysteresis_px = hysteresis_px
        self._has_custom_lines = bool(counting_lines)
        self._auto_oriented = False

        if counting_lines:
            self.lines = counting_lines
        else:
            y = round(0.65 * frame_height, 1)
            self.lines = [
                CountingLine(
                    lane_id=None,
                    lane_name="Default Lane",
                    p1=(0.0, y),
                    p2=(float(frame_width), y),
                )
            ]
        self.counted_pairs: Set[Tuple[str, Optional[int]]] = set()
        self.events: List[LineCrossingEvent] = []

    def _maybe_auto_orient_default_line(self, track_manager: TrackManager) -> None:
        """Tier 3: Infer dominant traffic flow vector and orient default gate perpendicular."""
        if self._has_custom_lines or self._auto_oriented:
            return
        confirmed = [t for t in track_manager.tracks.values() if len(t.observations) >= 3]
        if len(confirmed) < 3:
            return

        sum_dx, sum_dy = 0.0, 0.0
        for t in confirmed:
            sum_dx += t.observations[-1].center_x - t.observations[0].center_x
            sum_dy += t.observations[-1].bottom_y - t.observations[0].bottom_y

        norm = math.hypot(sum_dx, sum_dy)
        if norm < 1e-3:
            return
        ux, uy = sum_dx / norm, sum_dy / norm
        # Perpendicular unit vector
        px, py = -uy, ux
        cx, cy = self.frame_width * 0.5, self.frame_height * 0.60
        half_len = max(self.frame_width, self.frame_height) * 0.45
        self.lines = [
            CountingLine(
                lane_id=None,
                lane_name="Auto-Oriented Gate",
                p1=(round(cx - px * half_len, 1), round(cy - py * half_len, 1)),
                p2=(round(cx + px * half_len, 1), round(cy + py * half_len, 1)),
            )
        ]
        self._auto_oriented = True

    def update(self, track_manager: TrackManager, frame_number: int) -> List[LineCrossingEvent]:
        self._maybe_auto_orient_default_line(track_manager)
        new_events: List[LineCrossingEvent] = []

        for track in track_manager.tracks.values():
            if len(track.observations) < 2:
                continue
            prev_obs = track.observations[-2]
            curr_obs = track.observations[-1]
            p_prev = (prev_obs.center_x, prev_obs.bottom_y)
            p_curr = (curr_obs.center_x, curr_obs.bottom_y)

            for line in self.lines:
                key = (track.track_code, line.lane_id)
                if key in self.counted_pairs:
                    continue

                # Tier 1: Direct segment intersection OR hysteresis band crossing
                crossed = _segments_intersect(p_prev, p_curr, line.p1, line.p2)
                if not crossed and _point_to_segment_dist(p_curr, line.p1, line.p2) <= self.hysteresis_px:
                    if len(track.observations) >= 3:
                        crossed = True

                # Tier 2: Polygon ROI gate fallback for fast frame-skipping
                if not crossed and line.polygon_points and len(track.observations) >= 3:
                    first_pt = (track.observations[0].center_x, track.observations[0].bottom_y)
                    if _point_in_polygon(first_pt, line.polygon_points) and not _point_in_polygon(
                        p_curr, line.polygon_points
                    ):
                        crossed = True

                if crossed:
                    self.counted_pairs.add(key)
                    direction = "incoming" if curr_obs.bottom_y >= prev_obs.bottom_y else "outgoing"
                    ev = LineCrossingEvent(
                        track_code=track.track_code,
                        lane_id=line.lane_id,
                        lane_name=line.lane_name,
                        vehicle_class=track.vehicle_class,
                        direction=direction,
                        crossing_frame=frame_number,
                        timestamp_sec=curr_obs.timestamp_sec,
                    )
                    self.events.append(ev)
                    new_events.append(ev)
        return new_events

    @property
    def total_count(self) -> int:
        return len(self.events)
