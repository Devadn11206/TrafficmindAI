"""Central Vehicle Intelligence Engine: conflict resolution, deduplication, & unified records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from ai_engine.correlation.occupant_associator import OccupantAggregate
from ai_engine.correlation.vehicle_associator import AssociatedVehicle
from backend.app.schemas.enums import HelmetStatus, SeatbeltStatus

TWO_WHEELER_CLASSES = {"motorcycle", "scooter"}
FOUR_WHEELER_CLASSES = {"car", "van", "truck", "bus"}
HELMET_VIOLATIONS = {"no_helmet", "passenger_no_helmet"}
SEATBELT_VIOLATIONS = {"no_seatbelt", "passenger_no_seatbelt"}


@dataclass
class UnifiedViolationEvent:
    track_code: str
    occupant_code: Optional[str]
    violation_type: str
    frame_number: int
    timestamp_sec: float
    confidence: float
    estimated_speed_kmph: Optional[float] = None
    model_version: str = "central_correlator_v1"
    evidence: Optional[Any] = None
    clip: Optional[Any] = None


@dataclass
class VehicleIntelligenceRecord:
    track_id: str
    camera_id: str
    vehicle_type: str
    class_confidence: float
    registration_number: Optional[str]
    registration_confidence: Optional[float]
    plate_status: str
    occupants: List[Dict[str, Any]] = field(default_factory=list)
    estimated_speed_kmph: Optional[float] = None
    violations: List[str] = field(default_factory=list)
    unified_events: List[UnifiedViolationEvent] = field(default_factory=list)
    review_status: str = "pending"


class EventCorrelator:
    """Resolves cross-module conflicts, enforces domain rules, and deduplicates events."""

    def __init__(self, red_light_active_frames: Optional[Set[int]] = None) -> None:
        self.red_light_active_frames = red_light_active_frames or set()

    def correlate(
        self,
        vehicles: Dict[str, AssociatedVehicle],
        occupants: List[OccupantAggregate],
        raw_events: List[UnifiedViolationEvent],
    ) -> Tuple[List[VehicleIntelligenceRecord], List[UnifiedViolationEvent]]:
        # Enforce strict vehicle-class-to-occupant domain rules
        occ_by_track: Dict[str, List[Dict[str, Any]]] = {}
        for occ in occupants:
            veh = vehicles.get(occ.track_code)
            if not veh:
                continue
            v_cls = veh.vehicle_type
            if v_cls in TWO_WHEELER_CLASSES:
                occ_dict = {
                    "occupant_id": occ.occupant_code,
                    "role": occ.role,
                    "helmet_status": occ.final_helmet_status,
                    "helmet_confidence": occ.final_confidence,
                    "seatbelt_status": SeatbeltStatus.NOT_APPLICABLE.value,
                }
            elif v_cls in FOUR_WHEELER_CLASSES:
                occ_dict = {
                    "occupant_id": occ.occupant_code,
                    "role": occ.role,
                    "helmet_status": HelmetStatus.NOT_APPLICABLE.value,
                    "seatbelt_status": occ.final_seatbelt_status,
                    "seatbelt_confidence": occ.final_seatbelt_confidence,
                }
            else:
                occ_dict = {
                    "occupant_id": occ.occupant_code,
                    "role": occ.role,
                    "helmet_status": HelmetStatus.NOT_APPLICABLE.value,
                    "seatbelt_status": SeatbeltStatus.NOT_APPLICABLE.value,
                }
            occ_by_track.setdefault(occ.track_code, []).append(occ_dict)

        # Cross-module conflict resolution & deduplication
        deduped: Dict[Tuple[str, Optional[str], str], UnifiedViolationEvent] = {}
        red_light_violators = {
            ev.track_code for ev in raw_events if ev.violation_type == "red_light_jump"
        }

        for ev in raw_events:
            veh = vehicles.get(ev.track_code)
            if not veh:
                continue

            # Rule 1: Class vs. Violation Consistency
            if ev.violation_type in HELMET_VIOLATIONS and veh.vehicle_type not in TWO_WHEELER_CLASSES:
                continue
            if ev.violation_type in SEATBELT_VIOLATIONS and veh.vehicle_type not in FOUR_WHEELER_CLASSES:
                continue

            # Rule 2: Kinematic Suppression for stationary vehicles (< 2.0 km/h)
            if (
                ev.violation_type in ("wrong_way", "sudden_lane_change")
                and veh.estimated_speed_kmph is not None
                and veh.estimated_speed_kmph < 2.0
            ):
                continue

            # Rule 3: Safe compliance braking before a red light suppresses ABRUPT_DECELERATION
            if (
                ev.violation_type == "abrupt_deceleration"
                and ev.frame_number in self.red_light_active_frames
                and ev.track_code not in red_light_violators
            ):
                continue

            # Rule 4: Deduplicate per (track_code, occupant_code, violation_type), keeping highest confidence
            key = (ev.track_code, ev.occupant_code, ev.violation_type)
            existing = deduped.get(key)
            if existing is None or ev.confidence > existing.confidence:
                deduped[key] = ev

        resolved_events = list(deduped.values())
        events_by_track: Dict[str, List[UnifiedViolationEvent]] = {}
        for ev in resolved_events:
            events_by_track.setdefault(ev.track_code, []).append(ev)

        records: List[VehicleIntelligenceRecord] = []
        for code, veh in vehicles.items():
            t_events = events_by_track.get(code, [])
            records.append(
                VehicleIntelligenceRecord(
                    track_id=veh.track_code,
                    camera_id=veh.camera_code,
                    vehicle_type=veh.vehicle_type,
                    class_confidence=veh.class_confidence,
                    registration_number=veh.registration_number,
                    registration_confidence=veh.registration_confidence,
                    plate_status=veh.plate_status,
                    occupants=occ_by_track.get(code, []),
                    estimated_speed_kmph=veh.estimated_speed_kmph,
                    violations=[e.violation_type.upper() for e in t_events],
                    unified_events=t_events,
                    review_status="pending",
                )
            )

        return records, resolved_events
