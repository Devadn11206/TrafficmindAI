"""Phase 17 tests: Triple-Riding, QualityGate, 5-Frame Filmstrip, Watchlist, Hard Negatives & Shift Report."""

from __future__ import annotations

import hashlib
import json
import tempfile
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

from ai_engine.correlation.occupant_associator import OccupantAssociator
from ai_engine.detection.quality_gate import evaluate_crop_quality
from ai_engine.evidence.evidence_manager import EvidencePackageBuilder
from backend.app.core.database import Base, get_db
from backend.app.core.security import hash_password
from backend.app.main import app
from backend.app.models.infrastructure import Camera, Intersection
from backend.app.models.intelligence import Evidence, VehicleCount, Violation
from backend.app.models.tracking import VehicleTrack
from backend.app.models.user import User
from backend.app.models.video import Video
from backend.app.services.watchlist_service import check_plate_watchlist_or_repeat


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):
    return "JSON"


def test_triple_riding_detection() -> None:
    assoc = OccupantAssociator(min_violation_frames=3, min_confidence=0.50)
    for f in range(1, 6):
        for idx, occ_code in enumerate(("OCC_001", "OCC_002", "OCC_003")):
            assoc.record(
                track_code="VEH_009",
                occupant_code=occ_code,
                role="rider" if idx == 0 else "passenger",
                helmet_status="worn",
                confidence=0.80,
                frame_number=f,
                timestamp_sec=f * 0.1,
                vehicle_bbox=[100.0, 100.0, 220.0, 260.0],
            )
    triples = assoc.get_triple_riding_candidates(min_frames=4, min_confidence=0.55)
    assert len(triples) == 1
    assert triples[0].track_code == "VEH_009"
    assert triples[0].violation_type == "triple_riding"
    assert triples[0].max_occupants == 3
    assert triples[0].persisted_frames == 5


def test_quality_gate_rejects_blur_and_extreme_luminance() -> None:
    # Sharp well-lit synthetic crop
    sharp = np.full((120, 200, 3), 120, dtype=np.uint8)
    cv2.putText(sharp, "TN01AB1234", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    assert evaluate_crop_quality(sharp).is_acceptable is True

    # Blurry crop
    blur = cv2.GaussianBlur(sharp, (25, 25), 10.0)
    q_blur = evaluate_crop_quality(blur, min_sharpness=35.0)
    assert q_blur.is_acceptable is False
    assert q_blur.reason == "blurry"

    # Underexposed crop
    dark = np.full((120, 200, 3), 10, dtype=np.uint8)
    assert evaluate_crop_quality(dark).is_acceptable is False


def test_5_frame_filmstrip_capture() -> None:
    frame = np.full((240, 320, 3), 100, dtype=np.uint8)
    ts = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
    filmstrip = [(off, 20 + off, frame.copy()) for off in (-2, -1, 0, 1, 2)]

    artifacts = EvidencePackageBuilder.build(
        frame=frame,
        vehicle_bbox=[50.0, 50.0, 200.0, 200.0],
        violation_type="triple_riding",
        track_code="VEH_009",
        frame_number=20,
        event_timestamp_utc=ts,
        filmstrip_frames=filmstrip,
    )
    fs_items = [a for a in artifacts if a.evidence_type == "filmstrip_frame"]
    assert len(fs_items) == 5
    offsets = [a.metadata_json["sequence_offset"] for a in fs_items]
    assert offsets == [-2, -1, 0, 1, 2]
    for a in fs_items:
        assert a.sha256_digest == hashlib.sha256(a.data).hexdigest()


def test_watchlist_hard_negatives_and_shift_report() -> None:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = TestingSessionLocal()

    admin = User(
        email="admin@trafficmind.local",
        full_name="Admin",
        hashed_password=hash_password("Admin@2026"),
        role="admin",
        is_active=True,
    )
    inter = Intersection(
        code="INT_001", name="MG Road", latitude=12.97, longitude=77.60, city="Bengaluru"
    )
    db.add_all([admin, inter])
    db.flush()
    cam = Camera(intersection_id=inter.id, camera_code="CAM_001", name="North")
    db.add(cam)
    db.flush()
    vid = Video(
        camera_id=cam.id,
        filename="v.mp4",
        storage_path="traffic-videos/v.mp4",
        duration_sec=5.0,
        fps=30.0,
        width=640,
        height=360,
        file_size_bytes=512,
    )
    db.add(vid)
    db.flush()
    trk = VehicleTrack(
        video_id=vid.id,
        camera_id=cam.id,
        track_code="VEH_001",
        vehicle_class="car",
        class_confidence=0.95,
        first_seen_frame=1,
        last_seen_frame=20,
        first_seen_ts=0.0,
        last_seen_ts=1.0,
    )
    db.add(trk)
    db.flush()
    db.add(
        VehicleCount(
            video_id=vid.id,
            camera_id=cam.id,
            track_id=trk.id,
            vehicle_class="car",
            crossing_frame=10,
            crossing_timestamp=datetime.now(timezone.utc),
        )
    )
    vio = Violation(
        violation_code="VIO_REJ_1",
        track_id=trk.id,
        camera_id=cam.id,
        video_id=vid.id,
        violation_type="no_seatbelt",
        registration_number="TN01AB1234",
        event_timestamp=datetime.now(timezone.utc),
        frame_number=10,
        confidence=0.62,
        review_status="rejected",
        model_version="yolo26s",
    )
    db.add(vio)
    db.flush()
    db.add(
        Evidence(
            violation_id=vio.id,
            evidence_type="violation_crop",
            storage_path="traffic-evidence/rej.jpg",
            frame_number=10,
        )
    )
    db.commit()

    mock_storage = MagicMock()
    mock_obj = MagicMock()
    mock_obj.read.return_value = b"fake-jpg-bytes"
    mock_storage.client.get_object.return_value = mock_obj

    app.dependency_overrides[get_db] = lambda: db
    try:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "backend.app.services.active_learning_service.get_storage", return_value=mock_storage
        ), patch("backend.app.services.active_learning_service.ROOT_DIR", tmp):
            client = TestClient(app)
            tok = client.post(
                "/api/v1/auth/login",
                json={"email": "admin@trafficmind.local", "password": "Admin@2026"},
            ).json()["access_token"]

            # 1. Watchlist CRUD + match
            wl_res = client.post(
                "/api/v1/watchlist",
                headers={"Authorization": f"Bearer {tok}"},
                json={"plate_number": "tn01ab1234", "reason": "Stolen / BOLO", "severity": "critical"},
            )
            assert wl_res.status_code == 201
            assert wl_res.json()["plate_number"] == "TN01AB1234"

            alert = check_plate_watchlist_or_repeat(
                db=db, plate_number="TN01AB1234", ocr_confidence=0.90, camera_code="CAM_001", track_code="VEH_001"
            )
            assert alert is not None
            assert alert["severity"] == "critical"

            # 2. Active-Learning hard-negative export
            hn_res = client.post(
                "/api/v1/evidence/export-hard-negatives",
                headers={"Authorization": f"Bearer {tok}"},
            )
            assert hn_res.status_code == 200
            hn_data = hn_res.json()
            assert hn_data["total_exported"] == 1
            manifest = json.loads(Path(hn_data["manifest_path"]).read_text(encoding="utf-8"))
            assert manifest["total_exported"] == 1

            # 3. Shift Summary Report (JSON & HTML)
            sr_json = client.get("/api/v1/analytics/shift-report")
            assert sr_json.status_code == 200
            assert sr_json.json()["total_counted_volume"] == 1

            sr_html = client.get("/api/v1/analytics/shift-report?format=html")
            assert sr_html.status_code == 200
            assert "Shift Summary Report" in sr_html.text
    finally:
        app.dependency_overrides.clear()
        db.close()
