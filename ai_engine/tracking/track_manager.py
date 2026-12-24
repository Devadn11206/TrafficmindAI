"""Track lifecycle manager with EMA center smoothing, trajectory history, and class voting."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ai_engine.tracking.vehicle_tracker import TrackedDetection


@dataclass
class TrackObservation:
    frame_number: int
    timestamp_sec: float
    bbox: List[float]
    raw_center_x: float
    raw_center_y: float
    center_x: float  # EMA-smoothed
    center_y: float  # EMA-smoothed
    bottom_y: float  # EMA-smoothed ground contact y2
    confidence: float


@dataclass
class VehicleTrackState:
    track_code: str
    raw_track_id: int
    first_seen_frame: int
    last_seen_frame: int
    first_seen_ts: float
    last_seen_ts: float
    observations: List[TrackObservation] = field(default_factory=list)
    class_votes: Dict[str, float] = field(default_factory=lambda: defaultdict(float))
    is_active: bool = True

    @property
    def vehicle_class(self) -> str:
        if not self.class_votes:
            return "other"
        return max(self.class_votes.items(), key=lambda kv: kv[1])[0]

    @property
    def class_confidence(self) -> float:
        total = sum(self.class_votes.values())
        if total <= 0:
            return 0.0
        best = max(self.class_votes.values())
        return round(best / total, 4)

    def get_trajectory_summary(self, max_points: int = 30) -> Dict[str, object]:
        pts = [[round(o.center_x, 1), round(o.center_y, 1)] for o in self.observations]
        if len(pts) > max_points:
            step = (len(pts) - 1) / float(max_points - 1)
            pts = [pts[int(round(i * step))] for i in range(max_points)]

        total_disp = 0.0
        for i in range(1, len(self.observations)):
            dx = self.observations[i].center_x - self.observations[i - 1].center_x
            dy = self.observations[i].center_y - self.observations[i - 1].center_y
            total_disp += math.hypot(dx, dy)

        dom_dx = (
            round(self.observations[-1].center_x - self.observations[0].center_x, 2)
            if len(self.observations) >= 2
            else 0.0
        )
        dom_dy = (
            round(self.observations[-1].center_y - self.observations[0].center_y, 2)
            if len(self.observations) >= 2
            else 0.0
        )
        return {
            "points": pts,
            "total_pixel_displacement": round(total_disp, 2),
            "dominant_vector": [dom_dx, dom_dy],
            "frame_count": len(self.observations),
        }


class TrackManager:
    """Maintains per-vehicle track state, EMA smoothing, and noise filtering."""

    def __init__(self, ema_alpha: float = 0.4, min_track_frames: int = 3) -> None:
        self.ema_alpha = ema_alpha
        self.min_track_frames = min_track_frames
        self.tracks: Dict[str, VehicleTrackState] = {}

    def update(
        self,
        detections: List[TrackedDetection],
        frame_number: int,
        timestamp_sec: float,
    ) -> None:
        seen_codes = set()
        for det in detections:
            seen_codes.add(det.track_code)
            x1, y1, x2, y2 = det.bbox
            raw_cx = (x1 + x2) / 2.0
            raw_cy = (y1 + y2) / 2.0
            raw_by = y2

            if det.track_code not in self.tracks:
                state = VehicleTrackState(
                    track_code=det.track_code,
                    raw_track_id=det.raw_track_id,
                    first_seen_frame=frame_number,
                    last_seen_frame=frame_number,
                    first_seen_ts=timestamp_sec,
                    last_seen_ts=timestamp_sec,
                )
                self.tracks[det.track_code] = state
                ema_cx, ema_cy, ema_by = raw_cx, raw_cy, raw_by
            else:
                state = self.tracks[det.track_code]
                state.last_seen_frame = frame_number
                state.last_seen_ts = timestamp_sec
                state.is_active = True
                prev = state.observations[-1]
                ema_cx = self.ema_alpha * raw_cx + (1.0 - self.ema_alpha) * prev.center_x
                ema_cy = self.ema_alpha * raw_cy + (1.0 - self.ema_alpha) * prev.center_y
                ema_by = self.ema_alpha * raw_by + (1.0 - self.ema_alpha) * prev.bottom_y

            state.class_votes[det.vehicle_class] += det.confidence
            state.observations.append(
                TrackObservation(
                    frame_number=frame_number,
                    timestamp_sec=round(timestamp_sec, 3),
                    bbox=det.bbox,
                    raw_center_x=round(raw_cx, 2),
                    raw_center_y=round(raw_cy, 2),
                    center_x=round(ema_cx, 2),
                    center_y=round(ema_cy, 2),
                    bottom_y=round(ema_by, 2),
                    confidence=det.confidence,
                )
            )

        for code, state in self.tracks.items():
            if code not in seen_codes:
                state.is_active = False

    def get_valid_tracks(self) -> List[VehicleTrackState]:
        """Return tracks meeting minimum frame persistence."""
        return [
            t for t in self.tracks.values() if len(t.observations) >= self.min_track_frames
        ]

    def get_recent_trail(self, track_code: str, tail_len: int = 15) -> List[Tuple[int, int]]:
        state = self.tracks.get(track_code)
        if not state:
            return []
        return [(int(round(o.center_x)), int(round(o.center_y))) for o in state.observations[-tail_len:]]
