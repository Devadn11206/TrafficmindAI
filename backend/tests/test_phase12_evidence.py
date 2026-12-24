"""Phase 12 tests: EvidencePackageBuilder, Human Review Audit Trail, Incident Reports & ZIP Export."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):
    return "JSON"

from ai_engine.evidence.evidence_manager import EvidencePackageBuilder
from backend.app.auth.dependencies import get_current_user
from backend.app.core.database import Base, get_db
from backend.app.main import app
from backend.app.models.infrastructure import Camera, Intersection
from backend.app.models.intelligence import Evidence, NumberPlate, ReviewHistory, Violation
from backend.app.models.tracking import VehicleTrack
from backend.app.models.user import User
from backend.app.models.video import Video


def _make_dummy_mp4(path: Path, frames: int = 30, fps: float = 10.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    for i in range(frames):
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.putText(img, f"F{i}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(img)
    writer.release()


def test_evidence_package_builder_and_sha256() -> None:
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)
    plate_img = np.full((40, 120, 3), 240, dtype=np.uint8)
    ts = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)

    with tempfile.TemporaryDirectory() as tmp:
        vid_path = Path(tmp) / "sample.mp4"
        _make_dummy_mp4(vid_path, frames=40, fps=10.0)

        artifacts = EvidencePackageBuilder.build(
            frame=frame,
            vehicle_bbox=[100.0, 80.0, 280.0, 260.0],
            violation_type="no_helmet",
            track_code="VEH_007",
            frame_number=20,
            event_timestamp_utc=ts,
            camera_code="CAM_01",
            intersection_code="INT_01",
            video_filename="sample.mp4",
            model_version="yolo26s",
            confidence=0.92,
            head_or_roi_bbox=[150.0, 80.0, 210.0, 140.0],
            plate_crop_img=plate_img,
            source_video_path=vid_path,
            event_sec=2.0,
        )

    types = {a.evidence_type for a in artifacts}
    assert {"full_frame", "vehicle_crop", "violation_crop", "plate_crop"}.issubset(types)

    for art in artifacts:
        assert len(art.data) > 0
        assert art.sha256_digest == hashlib.sha256(art.data).hexdigest()
        assert art.metadata_json["track_code"] == "VEH_007"
        assert art.metadata_json["camera_code"] == "CAM_01"
        assert art.metadata_json["sha256_digest"] == art.sha256_digest


def _setup_sqlite_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = TestingSessionLocal()

    user = User(
        email="reviewer@trafficmind.ai",
        full_name="Traffic Reviewer",
        hashed_password="x",
        role="reviewer",
    )
    inter = Intersection(
        name="Central Junction",
        code="INT_CEN",
        latitude=13.0827,
        longitude=80.2707,
        city="Chennai",
    )
    db.add_all([user, inter])
    db.flush()

    cam = Camera(
        intersection_id=inter.id,
        name="North Approach",
        camera_code="CAM_N1",
    )
    db.add(cam)
    db.flush()

    vid = Video(
        camera_id=cam.id,
        filename="north.mp4",
        storage_path="raw-videos/north.mp4",
        file_size_bytes=1024,
        fps=30.0,
        duration_sec=10.0,
        width=1280,
        height=720,
    )
    db.add(vid)
    db.flush()

    track = VehicleTrack(
        video_id=vid.id,
        camera_id=cam.id,
        track_code="VEH_012",
        vehicle_class="car",
        class_confidence=0.95,
        first_seen_frame=10,
        last_seen_frame=90,
        first_seen_ts=0.33,
        last_seen_ts=3.0,
    )
    db.add(track)
    db.flush()

    plate = NumberPlate(
        track_id=track.id,
        raw_text="TN01AB123",
        normalized_text="TN01AB123",
        ocr_confidence=0.78,
        plate_status="partial",
    )
    db.add(plate)
    db.flush()

    vio = Violation(
        violation_code="VIO_0012",
        track_id=track.id,
        camera_id=cam.id,
        video_id=vid.id,
        violation_type="no_seatbelt",
        registration_number="TN01AB123",
        estimated_speed_kmph=54.2,
        event_timestamp=datetime(2026, 12, 14, 10, 30, 0, tzinfo=timezone.utc),
        frame_number=45,
        confidence=0.88,
        review_status="pending",
        model_version="trafficmind_v1",
    )
    db.add(vio)
    db.flush()

    ev = Evidence(
        violation_id=vio.id,
        evidence_type="full_frame",
        storage_path="evidence-artifacts/full_frame.jpg",
        frame_number=45,
        metadata_json={"sha256_digest": hashlib.sha256(b"dummy-jpeg-bytes").hexdigest()},
    )
    db.add(ev)
    db.commit()
    return db, vio.id, user.id, track.id


def test_review_audit_trail_plate_sync_report_and_zip() -> None:
    db, vio_id, user_id, track_id = _setup_sqlite_session()

    def override_get_db():
        try:
            yield db
        finally:
            pass

    mock_storage = MagicMock()
    mock_storage.get_presigned_url.return_value = "http://localhost:9000/evidence-artifacts/full_frame.jpg"
    mock_obj = MagicMock()
    mock_obj.read.return_value = b"dummy-jpeg-bytes"
    mock_storage.client.get_object.return_value = mock_obj

    reviewer_user = db.query(User).filter(User.id == user_id).first()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: reviewer_user
    try:
        with patch("backend.app.services.evidence_service.get_storage", return_value=mock_storage):
            client = TestClient(app)

            # 1. Submit human review action + plate correction
            resp = client.patch(
                f"/api/v1/violations/{vio_id}/review",
                json={
                    "new_status": "verified",
                    "reviewer_id": user_id,
                    "corrected_plate": "tn01ab1234",
                    "comments": "Confirmed driver without seatbelt; corrected last digit.",
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["review_status"] == "verified"
            assert data["registration_number"] == "TN01AB1234"

            # Verify NumberPlate & ReviewHistory synced
            plate_row = db.query(NumberPlate).filter(NumberPlate.track_id == track_id).first()
            assert plate_row is not None
            assert plate_row.normalized_text == "TN01AB1234"
            assert plate_row.is_verified is True

            hist_rows = db.query(ReviewHistory).filter(ReviewHistory.violation_id == vio_id).all()
            assert len(hist_rows) == 1
            assert hist_rows[0].previous_status == "pending"
            assert hist_rows[0].new_status == "verified"

            # 2. Evidence catalog endpoint
            ev_resp = client.get("/api/v1/evidence")
            assert ev_resp.status_code == 200
            ev_data = ev_resp.json()
            assert ev_data["total"] == 1
            assert ev_data["items"][0]["violation_code"] == "VIO_0012"
            assert len(ev_data["items"][0]["review_history"]) == 1

            # 3. Incident report endpoint
            rep_resp = client.get(f"/api/v1/evidence/{vio_id}/report")
            assert rep_resp.status_code == 200
            rep_data = rep_resp.json()
            assert rep_data["violation_code"] == "VIO_0012"
            assert rep_data["review_status"] == "verified"
            assert "VIO_0012" in rep_data["html_summary"]

            # 4. ZIP bundle export endpoint
            zip_resp = client.get(f"/api/v1/evidence/{vio_id}/export-zip")
            assert zip_resp.status_code == 200
            assert zip_resp.headers["content-type"] == "application/zip"

            with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
                names = set(zf.namelist())
                assert "incident_report.json" in names
                assert "incident_report.html" in names
                assert "full_frame.jpg" in names
                parsed_json = json.loads(zf.read("incident_report.json").decode("utf-8"))
                assert parsed_json["registration_number"] == "TN01AB1234"
    finally:
        app.dependency_overrides.clear()
        db.close()
