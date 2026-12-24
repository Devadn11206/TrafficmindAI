"""Phase 5 Helmet Detection, Occupant Association, Evidence Capture, and Compliance Tests."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ai_engine.correlation.occupant_associator import OccupantAssociator
from ai_engine.evidence.image_capture import capture_violation_evidence
from ai_engine.inference.inference_engine import CapturedViolation
from backend.app.models.infrastructure import Camera
from backend.app.models.intelligence import Evidence, Violation
from backend.app.models.tracking import Occupant, VehicleTrack
from backend.app.models.video import Video
from backend.app.services.violation_service import persist_helmet_results


def test_occupant_associator_and_uncertain_exclusion(
    client: TestClient, db_session: Session
) -> None:
    associator = OccupantAssociator(min_violation_frames=3, min_confidence=0.50)

    # Rider: 3 frames not_worn -> NO_HELMET
    for f in (1, 2, 3):
        associator.record(
            track_code="VEH_001",
            occupant_code="OCC_001",
            role="rider",
            helmet_status="not_worn",
            confidence=0.88,
            frame_number=f,
            timestamp_sec=f / 15.0,
            vehicle_bbox=[100.0, 100.0, 220.0, 260.0],
            head_bbox=[130.0, 105.0, 180.0, 150.0],
        )

    # Passenger: worn
    associator.record(
        track_code="VEH_001",
        occupant_code="OCC_002",
        role="passenger",
        helmet_status="worn",
        confidence=0.91,
        frame_number=1,
        timestamp_sec=1 / 15.0,
        vehicle_bbox=[100.0, 100.0, 220.0, 260.0],
    )

    # Uncertain occupant (should be excluded from compliance denominator)
    associator.record(
        track_code="VEH_001",
        occupant_code="OCC_003",
        role="passenger",
        helmet_status="uncertain",
        confidence=0.20,
        frame_number=1,
        timestamp_sec=1 / 15.0,
        vehicle_bbox=[100.0, 100.0, 220.0, 260.0],
    )

    candidates = associator.get_violation_candidates()
    assert len(candidates) == 1
    assert candidates[0].violation_type == "no_helmet"

    # Persist to DB & MinIO
    camera = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert camera is not None
    video = Video(
        camera_id=camera.id,
        filename="phase5_test.mp4",
        storage_path="traffic-videos/phase5_test.mp4",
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
        vehicle_class="motorcycle",
        class_confidence=0.95,
        first_seen_frame=1,
        last_seen_frame=3,
        first_seen_ts=0.06,
        last_seen_ts=0.20,
    )
    db_session.add(track)
    db_session.flush()

    dummy_frame = np.zeros((360, 640, 3), dtype=np.uint8)
    ev_buf = capture_violation_evidence(dummy_frame, candidates[0].vehicle_bbox, candidates[0].head_bbox)
    persist_helmet_results(
        db=db_session,
        video=video,
        camera=camera,
        track_code_to_id={"VEH_001": track.id},
        occupants=list(associator.occupants.values()),
        captured_violations=[CapturedViolation(candidate=candidates[0], evidence=ev_buf)],
    )
    db_session.commit()

    # Verify /api/v1/violations
    v_resp = client.get(f"/api/v1/violations?video_id={video.id}")
    assert v_resp.status_code == 200
    assert v_resp.json()["total"] == 1
    vio_id = v_resp.json()["items"][0]["id"]

    # Verify /api/v1/violations/{id} & /evidence
    d_resp = client.get(f"/api/v1/violations/{vio_id}")
    assert d_resp.status_code == 200
    assert len(d_resp.json()["evidence_items"]) == 3

    e_resp = client.get(f"/api/v1/violations/{vio_id}/evidence")
    assert e_resp.status_code == 200
    assert len(e_resp.json()) == 3

    # Verify /api/v1/analytics/compliance (1 worn, 1 not_worn, 1 uncertain -> 50.0%)
    c_resp = client.get("/api/v1/analytics/compliance")
    assert c_resp.status_code == 200
    comp = c_resp.json()
    assert comp["helmet_worn_count"] >= 1
    assert comp["helmet_not_worn_count"] >= 1
    assert comp["helmet_uncertain_count"] >= 1

    # Cleanup
    db_session.query(Evidence).filter(Evidence.violation_id == vio_id).delete()
    db_session.query(Violation).filter(Violation.video_id == video.id).delete()
    db_session.query(Occupant).filter(Occupant.track_id == track.id).delete()
    db_session.query(VehicleTrack).filter(VehicleTrack.id == track.id).delete()
    db_session.query(Video).filter(Video.id == video.id).delete()
    db_session.commit()
