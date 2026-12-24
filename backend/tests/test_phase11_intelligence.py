"""Phase 11 Central Vehicle Intelligence Engine & Conflict Resolution Tests."""

from __future__ import annotations

import numpy as np

from ai_engine.correlation import (
    EventCorrelator,
    OccupantAssociator,
    UnifiedViolationEvent,
    associate_vehicles,
)
from ai_engine.recognition.plate_validator import PlateAggregator
from ai_engine.tracking.track_manager import TrackManager
from ai_engine.tracking.vehicle_tracker import TrackedDetection


def test_unified_vehicle_intelligence_and_conflict_resolution() -> None:
    tm = TrackManager(ema_alpha=1.0, min_track_frames=3)
    for f in range(5):
        tm.update(
            [
                TrackedDetection(1, "VEH_001", "motorcycle", 0.94, [100, 100 + f * 10, 180, 200 + f * 10], f),
                TrackedDetection(2, "VEH_002", "car", 0.92, [300, 100 + f * 10, 440, 240 + f * 10], f),
            ],
            frame_number=f,
            timestamp_sec=f / 10.0,
        )

    occ_assoc = OccupantAssociator(min_violation_frames=3, min_confidence=0.50)
    for f in range(3):
        occ_assoc.record("VEH_001", "OCC_001", "rider", "worn", 0.90, f, f / 10.0, [100, 100, 180, 200])
        occ_assoc.record("VEH_001", "OCC_002", "passenger", "not_worn", 0.88, f, f / 10.0, [100, 100, 180, 200])

    plate_agg = PlateAggregator(conf_threshold_ocr=0.70)
    plate_agg.record("VEH_001", "TN01AB1234", 0.93, np.zeros((32, 100, 3), dtype=np.uint8), 100.0)
    plate_agg.record("VEH_002", "", 0.0, np.zeros((32, 100, 3), dtype=np.uint8), 10.0)
    plates = [plate_agg.finalize_track("VEH_001"), plate_agg.finalize_track("VEH_002")]

    vehicles = associate_vehicles(
        tracks=tm.get_valid_tracks(),
        camera_code="CAM_001",
        plates=plates,
        track_speeds={"VEH_001": 42.5, "VEH_002": 1.0},
    )

    raw_events = [
        # Valid motorcycle passenger violation (duplicated twice -> must deduplicate to 1)
        UnifiedViolationEvent("VEH_001", "OCC_002", "passenger_no_helmet", 1, 0.1, 0.82),
        UnifiedViolationEvent("VEH_001", "OCC_002", "passenger_no_helmet", 2, 0.2, 0.91),
        # Stray NO_HELMET on a car -> must be suppressed
        UnifiedViolationEvent("VEH_002", "OCC_001", "no_helmet", 2, 0.2, 0.75),
        # Stationary car (< 2.0 km/h) -> WRONG_WAY must be suppressed
        UnifiedViolationEvent("VEH_002", None, "wrong_way", 2, 0.2, 0.80),
        # Safe compliance braking before red light (frame 3 in red_light_active_frames, no red_light_jump)
        UnifiedViolationEvent("VEH_002", None, "abrupt_deceleration", 3, 0.3, 0.85),
    ]

    correlator = EventCorrelator(red_light_active_frames={3, 4})
    records, resolved = correlator.correlate(
        vehicles=vehicles,
        occupants=list(occ_assoc.occupants.values()),
        raw_events=raw_events,
    )

    rec_map = {r.track_id: r for r in records}
    assert rec_map["VEH_001"].registration_number == "TN01AB1234"
    assert rec_map["VEH_001"].estimated_speed_kmph == 42.5
    assert rec_map["VEH_001"].violations == ["PASSENGER_NO_HELMET"]
    assert len(rec_map["VEH_001"].occupants) == 2

    # VEH_002: unreadable plate stays None, all 3 conflicting/false events suppressed
    assert rec_map["VEH_002"].registration_number is None
    assert rec_map["VEH_002"].violations == []
    assert len(resolved) == 1
    assert resolved[0].confidence == 0.91
