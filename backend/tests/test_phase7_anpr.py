"""Phase 7 ANPR, Indian Plate Normalization, No-Fabrication Guardrail, and Correction API Tests."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ai_engine.recognition.plate_validator import (
    PlateAggregator,
    is_valid_indian_plate,
    normalize_plate_text,
)
from backend.app.models.infrastructure import Camera
from backend.app.models.intelligence import Evidence, NumberPlate, ReviewHistory, Violation
from backend.app.models.tracking import VehicleTrack
from backend.app.models.video import Video
from backend.app.services.plate_service import persist_plate_results


def test_indian_plate_normalization_and_consensus() -> None:
    assert normalize_plate_text("tn-01 ab.1234") == "TN01AB1234"
    assert is_valid_indian_plate("TN01AB1234") is True
    assert is_valid_indian_plate("22BH1234AB") is True
    assert is_valid_indian_plate("INVALID") is False

    agg = PlateAggregator(conf_threshold_ocr=0.70)
    dummy_crop = np.full((40, 140, 3), 200, dtype=np.uint8)

    # Noisy reads -> consensus picks TN01AB1234
    agg.record("VEH_001", "TN 01 AB 1234", 0.92, dummy_crop, sharpness=120.0)
    agg.record("VEH_001", "TN-01-AB-1234", 0.89, dummy_crop, sharpness=100.0)
    agg.record("VEH_001", "TN01A81234", 0.40, dummy_crop, sharpness=50.0)

    res1 = agg.finalize_track("VEH_001")
    assert res1.plate_status == "recognized"
    assert res1.normalized_text == "TN01AB1234"

    # Unreadable guardrail: empty/noise never fabricates a plate
    agg.record("VEH_002", "", 0.0, dummy_crop, sharpness=10.0)
    res2 = agg.finalize_track("VEH_002")
    assert res2.plate_status == "unreadable"
    assert res2.normalized_text is None


def test_plate_persistence_and_manual_correction_api(
    client: TestClient, db_session: Session
) -> None:
    agg = PlateAggregator(conf_threshold_ocr=0.70)
    dummy_crop = np.full((40, 140, 3), 200, dtype=np.uint8)
    agg.record("VEH_001", "TN01AB1234", 0.91, dummy_crop, sharpness=100.0)
    res1 = agg.finalize_track("VEH_001")

    camera = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert camera is not None
    video = Video(
        camera_id=camera.id,
        filename="phase7_test.mp4",
        storage_path="traffic-videos/phase7_test.mp4",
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
        last_seen_frame=5,
        first_seen_ts=0.06,
        last_seen_ts=0.33,
    )
    db_session.add(track)
    db_session.flush()

    vio = Violation(
        violation_code="VIO_9997",
        track_id=track.id,
        camera_id=camera.id,
        video_id=video.id,
        violation_type="no_seatbelt",
        event_timestamp=video.uploaded_at,
        frame_number=2,
        confidence=0.88,
        evidence_status="available",
        review_status="pending",
        model_version="seatbelt_v1",
    )
    db_session.add(vio)
    db_session.flush()

    persist_plate_results(
        db=db_session,
        video=video,
        camera=camera,
        track_code_to_id={"VEH_001": track.id},
        plates=[res1],
    )
    db_session.commit()

    # Verify GET /api/v1/plates
    p_resp = client.get(f"/api/v1/plates?video_id={video.id}&search=TN01")
    assert p_resp.status_code == 200
    assert p_resp.json()["total"] == 1
    plate_id = p_resp.json()["items"][0]["id"]

    # Verify PATCH /api/v1/plates/{id}/correct
    c_resp = client.patch(
        f"/api/v1/plates/{plate_id}/correct",
        json={"corrected_text": "KA-05-MJ-9999", "comments": "Verified by reviewer"},
    )
    assert c_resp.status_code == 200
    assert c_resp.json()["normalized_text"] == "KA05MJ9999"
    assert c_resp.json()["is_verified"] is True

    db_session.refresh(vio)
    assert vio.registration_number == "KA05MJ9999"

    # Cleanup
    db_session.query(ReviewHistory).filter(ReviewHistory.violation_id == vio.id).delete()
    db_session.query(Evidence).filter(Evidence.violation_id == vio.id).delete()
    db_session.query(Violation).filter(Violation.id == vio.id).delete()
    db_session.query(NumberPlate).filter(NumberPlate.track_id == track.id).delete()
    db_session.query(VehicleTrack).filter(VehicleTrack.id == track.id).delete()
    db_session.query(Video).filter(Video.id == video.id).delete()
    db_session.commit()
