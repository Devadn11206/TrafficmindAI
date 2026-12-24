"""Phase 1 Foundation Tests: 16 tables, seed integrity, enums, and /api/v1/health."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from ai_engine.config import get_ai_config
from backend.app.core.database import engine
from backend.app.models.infrastructure import Camera, Intersection, LaneConfiguration
from backend.app.models.user import User
from backend.app.schemas.enums import (
    CameraAngle,
    EvidenceType,
    HelmetStatus,
    JobStatus,
    OccupantRole,
    ReviewStatus,
    SeatbeltStatus,
    SignalState,
    UserRole,
    VehicleClass,
    ViolationType,
)

EXPECTED_TABLES = {
    "users",
    "intersections",
    "cameras",
    "camera_calibrations",
    "lane_configurations",
    "videos",
    "processing_jobs",
    "vehicle_tracks",
    "vehicle_observations",
    "occupants",
    "detections",
    "number_plates",
    "violations",
    "evidence",
    "vehicle_counts",
    "review_history",
}


def test_all_16_tables_exist() -> None:
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    missing = EXPECTED_TABLES - tables
    assert not missing, f"Missing database tables: {sorted(missing)}"


def test_seed_data_integrity(db_session: Session) -> None:
    admin = db_session.query(User).filter(User.email == "admin@trafficmind.ai").first()
    assert admin is not None
    assert admin.role == UserRole.ADMIN.value

    intersection = db_session.query(Intersection).filter(Intersection.code == "INT_001").first()
    assert intersection is not None

    camera = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert camera is not None
    assert camera.intersection_id == intersection.id

    lanes = (
        db_session.query(LaneConfiguration).filter(LaneConfiguration.camera_id == camera.id).all()
    )
    assert len(lanes) >= 2


def test_domain_enums_and_ai_config() -> None:
    assert UserRole.ADMIN.value == "admin"
    assert CameraAngle.HYBRID.value == "hybrid"
    assert JobStatus.QUEUED.value == "queued"
    assert VehicleClass.MOTORCYCLE.value == "motorcycle"
    assert OccupantRole.RIDER.value == "rider"
    assert HelmetStatus.NOT_WORN.value == "not_worn"
    assert SeatbeltStatus.WORN.value == "worn"
    assert SignalState.RED.value == "red"
    assert ViolationType.NO_HELMET.value == "no_helmet"
    assert ReviewStatus.PENDING.value == "pending"
    assert EvidenceType.PLATE_CROP.value == "plate_crop"

    ai_cfg = get_ai_config()
    assert ai_cfg.max_vram_gb == 4.0
    assert ai_cfg.use_fp16 is True
    assert ai_cfg.get_torch_device() in ("cuda:0", "cpu")


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["postgres"] is True
    assert data["redis"] is True
    assert data["minio"] is True
    assert data["status"] == "healthy"
    assert "gpu" in data


def test_system_config_and_seeded_endpoints(client: TestClient) -> None:
    cfg_resp = client.get("/api/v1/system/config")
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["max_vram_gb"] == 4.0

    int_resp = client.get("/api/v1/intersections")
    assert int_resp.status_code == 200
    assert any(i["code"] == "INT_001" for i in int_resp.json())

    cam_resp = client.get("/api/v1/cameras")
    assert cam_resp.status_code == 200
    assert any(c["camera_code"] == "CAM_001" for c in cam_resp.json())
