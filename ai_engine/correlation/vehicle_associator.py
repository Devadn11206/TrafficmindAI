"""Vehicle-level signal associator binding plates, speeds, counts, and trajectories to VEH_XXX."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ai_engine.recognition.plate_validator import AggregatedPlateResult
from ai_engine.tracking.track_manager import VehicleTrackState


@dataclass
class AssociatedVehicle:
    track_code: str
    camera_code: str
    vehicle_type: str
    class_confidence: float
    registration_number: Optional[str] = None
    registration_confidence: Optional[float] = None
    plate_status: str = "unreadable"
    plate_crop: Optional[Any] = None
    estimated_speed_kmph: Optional[float] = None
    trajectory_summary: Dict[str, Any] = field(default_factory=dict)


def associate_vehicles(
    tracks: List[VehicleTrackState],
    camera_code: str,
    plates: Optional[List[AggregatedPlateResult]] = None,
    track_speeds: Optional[Dict[str, float]] = None,
) -> Dict[str, AssociatedVehicle]:
    """Bind majority class, consensus plate, and calibrated speed to each VEH_XXX track."""
    plate_map: Dict[str, AggregatedPlateResult] = {p.track_code: p for p in (plates or [])}
    speed_map = track_speeds or {}
    associated: Dict[str, AssociatedVehicle] = {}

    for t in tracks:
        p = plate_map.get(t.track_code)
        reg_num = (
            p.normalized_text
            if p and p.plate_status != "unreadable" and p.normalized_text
            else None
        )
        associated[t.track_code] = AssociatedVehicle(
            track_code=t.track_code,
            camera_code=camera_code,
            vehicle_type=t.vehicle_class,
            class_confidence=t.class_confidence,
            registration_number=reg_num,
            registration_confidence=p.ocr_confidence if p else None,
            plate_status=p.plate_status if p else "unreadable",
            plate_crop=p.best_plate_crop if p else None,
            estimated_speed_kmph=speed_map.get(t.track_code),
            trajectory_summary=t.get_trajectory_summary(),
        )
    return associated
