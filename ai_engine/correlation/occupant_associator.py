"""Associates riders & passengers with parent motorcycle tracks and aggregates helmet status."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from backend.app.schemas.enums import HelmetStatus, SeatbeltStatus, ViolationType


@dataclass
class TripleRidingCandidate:
    track_code: str
    violation_type: str  # "triple_riding"
    max_occupants: int
    persisted_frames: int
    best_frame_number: int
    best_timestamp_sec: float
    mean_confidence: float
    vehicle_bbox: List[float]


@dataclass
class HelmetViolationCandidate:
    track_code: str
    occupant_code: str
    role: str
    violation_type: str  # NO_HELMET | PASSENGER_NO_HELMET
    best_frame_number: int
    best_timestamp_sec: float
    mean_confidence: float
    best_confidence: float
    vehicle_bbox: List[float]
    head_bbox: Optional[List[float]]


@dataclass
class OccupantAggregate:
    track_code: str
    occupant_code: str
    role: str
    status_counts: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    status_confs: Dict[str, List[float]] = field(default_factory=lambda: defaultdict(list))
    best_violation_frame: Optional[int] = None
    best_violation_ts: float = 0.0
    best_violation_conf: float = 0.0
    best_vehicle_bbox: Optional[List[float]] = None
    best_head_bbox: Optional[List[float]] = None

    def add_observation(
        self,
        helmet_status: str,
        confidence: float,
        frame_number: int,
        timestamp_sec: float,
        vehicle_bbox: List[float],
        head_bbox: Optional[List[float]] = None,
    ) -> None:
        self.status_counts[helmet_status] += 1
        self.status_confs[helmet_status].append(confidence)
        if helmet_status == HelmetStatus.NOT_WORN.value and confidence >= self.best_violation_conf:
            self.best_violation_conf = confidence
            self.best_violation_frame = frame_number
            self.best_violation_ts = timestamp_sec
            self.best_vehicle_bbox = vehicle_bbox
            self.best_head_bbox = head_bbox

    @property
    def final_helmet_status(self) -> str:
        known = {
            k: v
            for k, v in self.status_counts.items()
            if k in (HelmetStatus.WORN.value, HelmetStatus.NOT_WORN.value)
        }
        if not known:
            return HelmetStatus.UNCERTAIN.value
        return max(known.items(), key=lambda kv: kv[1])[0]

    @property
    def final_confidence(self) -> float:
        st = self.final_helmet_status
        confs = self.status_confs.get(st, [])
        return round(sum(confs) / len(confs), 4) if confs else 0.0

    @property
    def final_seatbelt_status(self) -> str:
        known = {
            k: v
            for k, v in self.status_counts.items()
            if k in (SeatbeltStatus.WORN.value, SeatbeltStatus.NOT_WORN.value)
        }
        if not known:
            return SeatbeltStatus.UNCERTAIN.value
        return max(known.items(), key=lambda kv: kv[1])[0]

    @property
    def final_seatbelt_confidence(self) -> float:
        st = self.final_seatbelt_status
        confs = self.status_confs.get(st, [])
        return round(sum(confs) / len(confs), 4) if confs else 0.0


class OccupantAssociator:
    """Aggregates multi-frame occupant helmet predictions per motorcycle track."""

    def __init__(self, min_violation_frames: int = 3, min_confidence: float = 0.50) -> None:
        self.min_violation_frames = min_violation_frames
        self.min_confidence = min_confidence
        self.occupants: Dict[Tuple[str, str], OccupantAggregate] = {}
        self._frame_occupants: Dict[Tuple[str, int], Set[str]] = defaultdict(set)
        self._frame_confs: Dict[Tuple[str, int], List[float]] = defaultdict(list)
        self._frame_meta: Dict[Tuple[str, int], Tuple[float, List[float]]] = {}

    def record(
        self,
        track_code: str,
        occupant_code: str,
        role: str,
        helmet_status: str,
        confidence: float,
        frame_number: int,
        timestamp_sec: float,
        vehicle_bbox: List[float],
        head_bbox: Optional[List[float]] = None,
    ) -> None:
        key = (track_code, occupant_code)
        if key not in self.occupants:
            self.occupants[key] = OccupantAggregate(
                track_code=track_code, occupant_code=occupant_code, role=role
            )
        self.occupants[key].add_observation(
            helmet_status=helmet_status,
            confidence=confidence,
            frame_number=frame_number,
            timestamp_sec=timestamp_sec,
            vehicle_bbox=vehicle_bbox,
            head_bbox=head_bbox,
        )
        fkey = (track_code, frame_number)
        self._frame_occupants[fkey].add(occupant_code)
        self._frame_confs[fkey].append(confidence)
        self._frame_meta[fkey] = (timestamp_sec, vehicle_bbox)

    def get_triple_riding_candidates(
        self, min_frames: int = 4, min_confidence: float = 0.55
    ) -> List[TripleRidingCandidate]:
        """Detect >= 3 distinct occupants on a two-wheeler across >= min_frames."""
        by_track: Dict[str, List[Tuple[int, int, float, float, List[float]]]] = defaultdict(list)
        for (t_code, f_num), occ_set in self._frame_occupants.items():
            if len(occ_set) >= 3:
                confs = self._frame_confs.get((t_code, f_num), [])
                mean_f_conf = sum(confs) / len(confs) if confs else 0.0
                if mean_f_conf >= min_confidence:
                    ts, bbox = self._frame_meta[(t_code, f_num)]
                    by_track[t_code].append((f_num, len(occ_set), mean_f_conf, ts, bbox))

        results: List[TripleRidingCandidate] = []
        for t_code, frames in by_track.items():
            if len(frames) < min_frames:
                continue
            peak = max(frames, key=lambda x: (x[1], x[2]))
            overall_conf = sum(x[2] for x in frames) / len(frames)
            results.append(
                TripleRidingCandidate(
                    track_code=t_code,
                    violation_type=ViolationType.TRIPLE_RIDING.value,
                    max_occupants=max(x[1] for x in frames),
                    persisted_frames=len(frames),
                    best_frame_number=peak[0],
                    best_timestamp_sec=peak[3],
                    mean_confidence=round(overall_conf, 4),
                    vehicle_bbox=peak[4],
                )
            )
        return results

    def get_violation_candidates(self) -> List[HelmetViolationCandidate]:
        candidates: List[HelmetViolationCandidate] = []
        for occ in self.occupants.values():
            not_worn_confs = occ.status_confs.get(HelmetStatus.NOT_WORN.value, [])
            if len(not_worn_confs) < self.min_violation_frames:
                continue
            mean_conf = sum(not_worn_confs) / len(not_worn_confs)
            if mean_conf < self.min_confidence or occ.best_violation_frame is None:
                continue
            v_type = (
                ViolationType.NO_HELMET.value
                if occ.role == "rider"
                else "passenger_no_helmet"
            )
            candidates.append(
                HelmetViolationCandidate(
                    track_code=occ.track_code,
                    occupant_code=occ.occupant_code,
                    role=occ.role,
                    violation_type=v_type,
                    best_frame_number=occ.best_violation_frame,
                    best_timestamp_sec=occ.best_violation_ts,
                    mean_confidence=round(mean_conf, 4),
                    best_confidence=round(occ.best_violation_conf, 4),
                    vehicle_bbox=occ.best_vehicle_bbox or [0.0, 0.0, 100.0, 100.0],
                    head_bbox=occ.best_head_bbox,
                )
            )
        return candidates

    def get_seatbelt_violation_candidates(self) -> List[HelmetViolationCandidate]:
        candidates: List[HelmetViolationCandidate] = []
        for occ in self.occupants.values():
            not_worn_confs = occ.status_confs.get(SeatbeltStatus.NOT_WORN.value, [])
            if len(not_worn_confs) < self.min_violation_frames:
                continue
            mean_conf = sum(not_worn_confs) / len(not_worn_confs)
            if mean_conf < self.min_confidence or occ.best_violation_frame is None:
                continue
            v_type = (
                ViolationType.NO_SEATBELT.value
                if occ.role == "driver"
                else "passenger_no_seatbelt"
            )
            candidates.append(
                HelmetViolationCandidate(
                    track_code=occ.track_code,
                    occupant_code=occ.occupant_code,
                    role=occ.role,
                    violation_type=v_type,
                    best_frame_number=occ.best_violation_frame,
                    best_timestamp_sec=occ.best_violation_ts,
                    mean_confidence=round(mean_conf, 4),
                    best_confidence=round(occ.best_violation_conf, 4),
                    vehicle_bbox=occ.best_vehicle_bbox or [0.0, 0.0, 100.0, 100.0],
                    head_bbox=occ.best_head_bbox,
                )
            )
        return candidates
