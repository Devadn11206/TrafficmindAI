"""Phase 19 tests: Strict RBAC enforcement across Operator, Reviewer, and Admin workspaces."""

from __future__ import annotations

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

from ai_engine.inference.image_analyzer import ImageAnalysisResult
from backend.app.core.database import Base, get_db
from backend.app.core.security import hash_password
from backend.app.main import app
from backend.app.models.infrastructure import Camera, Intersection
from backend.app.models.intelligence import NumberPlate, Violation
from backend.app.models.tracking import VehicleTrack
from backend.app.models.user import User
from backend.app.models.video import Video


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):
    return "JSON"


def _login(client: TestClient, email: str, password: str) -> dict:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_strict_rbac_operator_reviewer_admin_and_user_management() -> None:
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
    operator = User(
        email="operator@trafficmind.local",
        full_name="Operator",
        hashed_password=hash_password("Operator@2026"),
        role="operator",
        is_active=True,
    )
    reviewer = User(
        email="reviewer@trafficmind.local",
        full_name="Reviewer",
        hashed_password=hash_password("Reviewer@2026"),
        role="reviewer",
        is_active=True,
    )
    inter = Intersection(
        code="INT_001", name="MG Road", latitude=12.97, longitude=77.60, city="Bengaluru"
    )
    db.add_all([admin, operator, reviewer, inter])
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
    plate = NumberPlate(
        track_id=trk.id,
        raw_text="TN01AB123",
        normalized_text="TN01AB123",
        ocr_confidence=0.80,
        plate_status="partial",
    )
    vio = Violation(
        violation_code="VIO_RBAC_1",
        track_id=trk.id,
        camera_id=cam.id,
        video_id=vid.id,
        violation_type="no_seatbelt",
        registration_number="TN01AB123",
        event_timestamp=datetime.now(timezone.utc),
        frame_number=10,
        confidence=0.88,
        review_status="pending",
        model_version="yolo26s",
    )
    db.add_all([plate, vio])
    db.commit()

    img = np.full((120, 160, 3), 100, dtype=np.uint8)
    _, jpg_buf = cv2.imencode(".jpg", img)
    jpg_bytes = jpg_buf.tobytes()

    mock_storage = MagicMock()
    mock_storage.bucket_videos = "traffic-videos"
    mock_storage.bucket_evidence = "traffic-evidence"
    mock_storage.upload_bytes.side_effect = lambda b, o, d, content_type="": f"{b}/{o}"
    mock_storage.get_presigned_url.side_effect = lambda b, o: f"http://localhost:9000/{b}/{o}"

    app.dependency_overrides[get_db] = lambda: db
    try:
        with patch(
            "backend.app.services.image_ingestion_service.get_storage", return_value=mock_storage
        ), patch(
            "ai_engine.inference.image_analyzer.ImageInferenceEngine.analyze_image",
            return_value=ImageAnalysisResult(width=160, height=120, annotated_image_jpg=jpg_bytes),
        ):
            client = TestClient(app)
            admin_h = _login(client, "admin@trafficmind.local", "Admin@2026")
            op_h = _login(client, "operator@trafficmind.local", "Operator@2026")
            rev_h = _login(client, "reviewer@trafficmind.local", "Reviewer@2026")

            # 1. Operator: allowed to upload media, blocked (403) from review/calibration/users
            op_up = client.post(
                "/api/v1/images/upload",
                headers=op_h,
                data={"camera_id": str(cam.id), "auto_process": "true"},
                files=[("files", ("op.jpg", jpg_bytes, "image/jpeg"))],
            )
            assert op_up.status_code == 201

            assert (
                client.patch(
                    f"/api/v1/violations/{vio.id}/review",
                    headers=op_h,
                    json={"new_status": "verified"},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    f"/api/v1/cameras/{cam.id}/calibrate",
                    headers=op_h,
                    json={"image_points": [[0, 0], [1, 0], [1, 1], [0, 1]], "ground_points_m": [[0, 0], [3, 0], [3, 10], [0, 10]]},
                ).status_code
                == 403
            )
            assert client.get("/api/v1/auth/users", headers=op_h).status_code == 403

            # 2. Reviewer: allowed to review & correct plates, blocked (403) from upload/stream/calibrate
            assert (
                client.patch(
                    f"/api/v1/violations/{vio.id}/review",
                    headers=rev_h,
                    json={"new_status": "verified"},
                ).status_code
                == 200
            )
            assert (
                client.patch(
                    f"/api/v1/plates/{plate.id}/correct",
                    headers=rev_h,
                    json={"corrected_text": "TN01AB1234"},
                ).status_code
                == 200
            )
            assert (
                client.post(
                    "/api/v1/images/upload",
                    headers=rev_h,
                    data={"camera_id": str(cam.id), "auto_process": "true"},
                    files=[("files", ("rev.jpg", jpg_bytes, "image/jpeg"))],
                ).status_code
                == 403
            )
            assert (
                client.post(f"/api/v1/cameras/{cam.id}/stream/start", headers=rev_h).status_code
                == 403
            )
            assert (
                client.post(
                    f"/api/v1/cameras/{cam.id}/calibrate",
                    headers=rev_h,
                    json={"image_points": [[0, 0], [1, 0], [1, 1], [0, 1]], "ground_points_m": [[0, 0], [3, 0], [3, 10], [0, 10]]},
                ).status_code
                == 403
            )

            # 3. Admin: full user management (GET/POST/PATCH), self-demotion prevented, review override allowed
            users_res = client.get("/api/v1/auth/users", headers=admin_h)
            assert users_res.status_code == 200
            assert len(users_res.json()) == 3

            created = client.post(
                "/api/v1/auth/users",
                headers=admin_h,
                json={
                    "email": "newrev@trafficmind.local",
                    "full_name": "New Reviewer",
                    "password": "Password@123",
                    "role": "reviewer",
                },
            )
            assert created.status_code == 201
            new_uid = created.json()["id"]

            updated = client.patch(
                f"/api/v1/auth/users/{new_uid}",
                headers=admin_h,
                json={"role": "operator", "is_active": False},
            )
            assert updated.status_code == 200
            assert updated.json()["role"] == "operator"
            assert updated.json()["is_active"] is False

            # Cannot demote own admin account
            self_demote = client.patch(
                f"/api/v1/auth/users/{admin.id}",
                headers=admin_h,
                json={"role": "operator"},
            )
            assert self_demote.status_code == 400
    finally:
        app.dependency_overrides.clear()
        db.close()
