"""Phase 18 tests: Image Upload, Single-Frame AI Forensics, Evidence Review & ZIP Export."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ai_engine.evidence.evidence_manager import EvidencePackageBuilder
from ai_engine.inference.image_analyzer import (
    ImageAnalysisResult,
    ImageOccupantRecord,
    ImageVehicleRecord,
    ImageViolationRecord,
)
from ai_engine.recognition.plate_validator import AggregatedPlateResult
from backend.app.core.database import Base, get_db
from backend.app.core.security import hash_password
from backend.app.main import app
from backend.app.models.infrastructure import Camera, Intersection
from backend.app.models.intelligence import Evidence, NumberPlate, VehicleWatchlist, Violation
from backend.app.models.tracking import Occupant, VehicleTrack
from backend.app.models.user import User
from backend.app.models.video import Video


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):
    return "JSON"


def test_image_upload_forensics_review_zip_and_analytics() -> None:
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
    db.add(
        VehicleWatchlist(
            plate_number="TN01AB1234",
            reason="Repeat Offender",
            severity="high",
            is_active=True,
        )
    )
    db.commit()

    # Build a synthetic JPEG image
    img = np.full((360, 640, 3), 120, dtype=np.uint8)
    ok, jpg_buf = cv2.imencode(".jpg", img)
    assert ok
    jpg_bytes = jpg_buf.tobytes()
    plate_crop = np.full((40, 120, 3), 240, dtype=np.uint8)

    artifacts = EvidencePackageBuilder.build(
        frame=img,
        vehicle_bbox=[100.0, 80.0, 260.0, 280.0],
        violation_type="no_helmet",
        track_code="VEH_001",
        frame_number=1,
        event_timestamp_utc=datetime.now(timezone.utc),
        plate_crop_img=plate_crop,
        source_video_path=None,
    )
    assert all(a.evidence_type != "video_clip" for a in artifacts)

    fake_result = ImageAnalysisResult(
        width=640,
        height=360,
        annotated_image_jpg=jpg_bytes,
        vehicles=[
            ImageVehicleRecord(
                track_code="VEH_001",
                vehicle_class="motorcycle",
                confidence=0.93,
                bbox=[100.0, 80.0, 260.0, 280.0],
                estimated_speed_kmph=None,
            )
        ],
        occupants=[
            ImageOccupantRecord(
                track_code="VEH_001",
                occupant_code="OCC_001",
                role="rider",
                helmet_status="not_worn",
                helmet_confidence=0.91,
                seatbelt_status="not_applicable",
                seatbelt_confidence=None,
            )
        ],
        plates=[
            AggregatedPlateResult(
                track_code="VEH_001",
                raw_text="TN01AB1234",
                normalized_text="TN01AB1234",
                ocr_confidence=0.92,
                plate_status="recognized",
                best_plate_crop=plate_crop,
            )
        ],
        violations=[
            ImageViolationRecord(
                track_code="VEH_001",
                occupant_code="OCC_001",
                violation_type="no_helmet",
                confidence=0.91,
                frame_number=1,
                registration_number="TN01AB1234",
                vehicle_bbox=[100.0, 80.0, 260.0, 280.0],
                artifacts=artifacts,
            )
        ],
    )

    mock_storage = MagicMock()
    mock_storage.bucket_videos = "traffic-videos"
    mock_storage.bucket_evidence = "traffic-evidence"
    mock_storage.upload_bytes.side_effect = lambda bucket, obj, data, content_type="": f"{bucket}/{obj}"
    mock_storage.get_presigned_url.side_effect = lambda bucket, obj: f"http://localhost:9000/{bucket}/{obj}"
    mock_obj = MagicMock()
    mock_obj.read.return_value = jpg_bytes
    mock_storage.client.get_object.return_value = mock_obj

    app.dependency_overrides[get_db] = lambda: db
    try:
        with patch(
            "backend.app.services.image_ingestion_service.get_storage", return_value=mock_storage
        ), patch(
            "backend.app.services.evidence_service.get_storage", return_value=mock_storage
        ), patch(
            "ai_engine.inference.image_analyzer.ImageInferenceEngine.analyze_image",
            return_value=fake_result,
        ):
            client = TestClient(app)
            tok = client.post(
                "/api/v1/auth/login",
                json={"email": "admin@trafficmind.local", "password": "Admin@2026"},
            ).json()["access_token"]
            headers = {"Authorization": f"Bearer {tok}"}

            # 1. Upload image & auto-process
            up = client.post(
                "/api/v1/images/upload",
                headers=headers,
                data={"camera_id": str(cam.id), "auto_process": "true"},
                files=[("files", ("snap.jpg", jpg_bytes, "image/jpeg"))],
            )
            assert up.status_code == 201, up.text
            items = up.json()
            assert len(items) == 1
            assert items[0]["media_type"] == "image"
            assert items[0]["annotated_image_url"] is not None

            # 2. Verify DB records
            vid_row = db.query(Video).filter(Video.id == items[0]["id"]).first()
            assert vid_row is not None and vid_row.media_type == "image"
            trk_row = db.query(VehicleTrack).filter(VehicleTrack.video_id == vid_row.id).first()
            assert trk_row is not None and trk_row.estimated_speed_kmph is None
            occ_row = db.query(Occupant).filter(Occupant.track_id == trk_row.id).first()
            assert occ_row is not None and occ_row.helmet_status == "not_worn"
            plate_row = db.query(NumberPlate).filter(NumberPlate.track_id == trk_row.id).first()
            assert plate_row is not None and plate_row.normalized_text == "TN01AB1234"

            vios = db.query(Violation).filter(Violation.video_id == vid_row.id).all()
            v_types = {v.violation_type for v in vios}
            assert "no_helmet" in v_types
            assert "watchlist_alert" in v_types

            helmet_vio = next(v for v in vios if v.violation_type == "no_helmet")
            ev_rows = db.query(Evidence).filter(Evidence.violation_id == helmet_vio.id).all()
            assert all(e.evidence_type != "video_clip" for e in ev_rows)

            # 3. Review & ZIP export on image-sourced violation (no video_clip)
            rev = client.patch(
                f"/api/v1/violations/{helmet_vio.id}/review",
                headers=headers,
                json={"new_status": "verified", "comments": "Clear still-frame evidence"},
            )
            assert rev.status_code == 200
            assert rev.json()["review_status"] == "verified"

            zip_res = client.get(f"/api/v1/evidence/{helmet_vio.id}/export-zip")
            assert zip_res.status_code == 200
            with zipfile.ZipFile(io.BytesIO(zip_res.content), "r") as zf:
                assert "incident_report.json" in zf.namelist()
                assert "incident_report.html" in zf.namelist()

            # 4. Analytics overview reflects image detections
            ov = client.get("/api/v1/analytics/overview").json()
            assert ov["total_vehicles"] == 1
            assert ov["verified_violations"] == 1
            assert ov["helmet_compliance_pct"] == 0.0
    finally:
        app.dependency_overrides.clear()
        db.close()
