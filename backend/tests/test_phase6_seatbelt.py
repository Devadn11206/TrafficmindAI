"""Phase 6 Seatbelt Detection, Cabin Extraction, Glare Guardrail, and Compliance Tests."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ai_engine.correlation.occupant_associator import OccupantAssociator
from ai_engine.detection.seatbelt_detector import (
    extract_cabin_occupants,
    is_cabin_crop_visible,
    normalize_seatbelt_label,
)
from ai_engine.evidence.image_capture import capture_violation_evidence
from ai_engine.inference.inference_engine import CapturedViolation
from backend.app.models.infrastructure import Camera
from backend.app.models.intelligence import Evidence, Violation
from backend.app.models.tracking import Occupant, VehicleTrack
from backend.app.models.video import Video
from backend.app.services.violation_service import persist_seatbelt_results


def test_cabin_extraction_and_glare_guardrail() -> None:
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    occupants = extract_cabin_occupants(frame, [100.0, 80.0, 340.0, 280.0], driver_side="right")
    assert len(occupants) == 2
    assert occupants[0].role == "driver"
    assert occupants[1].role == "front_passenger"

    # Glare-saturated crop (mean > 240) and pitch-dark crop (mean < 20) -> rejected
    glare_crop = np.full((80, 80, 3), 252, dtype=np.uint8)
    dark_crop = np.full((80, 80, 3), 10, dtype=np.uint8)
    small_crop = np.full((30, 30, 3), 120, dtype=np.uint8)
    assert is_cabin_crop_visible(glare_crop) is False
    assert is_cabin_crop_visible(dark_crop) is False
    assert is_cabin_crop_visible(small_crop) is False
    assert normalize_seatbelt_label("no_seatbelt") == "not_worn"
    assert normalize_seatbelt_label("seat_belt") == "worn"


def test_seatbelt_persistence_and_compliance_api(
    client: TestClient, db_session: Session
) -> None:
    associator = OccupantAssociator(min_violation_frames=3, min_confidence=0.60)
    for f in (1, 2, 3):
        associator.record(
            track_code="VEH_001",
            occupant_code="OCC_001",
            role="driver",
            helmet_status="not_worn",
            confidence=0.85,
            frame_number=f,
            timestamp_sec=f / 15.0,
            vehicle_bbox=[100.0, 80.0, 340.0, 280.0],
            head_bbox=[220.0, 80.0, 340.0, 190.0],
        )
    associator.record(
        track_code="VEH_001",
        occupant_code="OCC_002",
        role="front_passenger",
        helmet_status="worn",
        confidence=0.90,
        frame_number=1,
        timestamp_sec=1 / 15.0,
        vehicle_bbox=[100.0, 80.0, 340.0, 280.0],
    )

    cands = associator.get_seatbelt_violation_candidates()
    assert len(cands) == 1
    assert cands[0].violation_type == "no_seatbelt"

    camera = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert camera is not None
    video = Video(
        camera_id=camera.id,
        filename="phase6_test.mp4",
        storage_path="traffic-videos/phase6_test.mp4",
        duration_sec=2.0,
        fps=15.0,
        width=640,
        height=360,
        file_size_bytes=1234,
    )
    db_session.add(video)
    db_session.flush()

    track = VehicleTrack(
        track_code="VEH_001",
        video_id=video.id,
        camera_id=camera.id,
        vehicle_class="car",
        class_confidence=0.95,
        first_seen_frame=1,
        last_seen_frame=3,
        first_seen_ts=0.06,
        last_seen_ts=0.20,
    )
    db_session.add(track)
    db_session.flush()

    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    ev_buf = capture_violation_evidence(dummy_frame, cands[0].vehicle_bbox, cands[0].head_bbox)
    persist_seatbelt_results(
        db=db_session,
        video=video,
        camera=camera,
        track_code_to_id={"VEH_001": track.id},
        occupants=list(associator.occupants.values()),
        captured_violations=[CapturedViolation(candidate=cands[0], evidence=ev_buf)],
    )
    db_session.commit()

    v_resp = client.get(f"/api/v1/violations?video_id={video.id}&violation_type=no_seatbelt")
    assert v_resp.status_code == 200
    assert v_resp.json()["total"] == 1
    vio_id = v_resp.json()["items"][0]["id"]

    c_resp = client.get("/api/v1/analytics/compliance")
    assert c_resp.status_code == 200
    comp = c_resp.json()
    assert comp["seatbelt_worn_count"] >= 1
    assert comp["seatbelt_not_worn_count"] >= 1
    assert comp["seatbelt_compliance_pct"] is not None

    # Cleanup
    db_session.query(Evidence).filter(Evidence.violation_id == vio_id).delete()
    db_session.query(Violation).filter(Violation.video_id == video.id).delete()
    db_session.query(Occupant).filter(Occupant.track_id == track.id).delete()
    db_session.query(VehicleTrack).filter(VehicleTrack.id == track.id).delete()
    db_session.query(Video).filter(Video.id == video.id).delete()
    db_session.commit()
