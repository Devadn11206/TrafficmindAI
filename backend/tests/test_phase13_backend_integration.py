"""Phase 13 integration tests: JWT Auth, RBAC, Channel-Scoped WebSockets, 5 Analytics APIs & Retention."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.database import Base, get_db
from backend.app.core.security import hash_password
from backend.app.main import app
from backend.app.models.infrastructure import Camera, Intersection, LaneConfiguration
from backend.app.models.intelligence import Evidence, VehicleCount, Violation
from backend.app.models.tracking import Occupant, VehicleTrack
from backend.app.models.user import User
from backend.app.models.video import Video
from backend.app.websocket.manager import ws_manager


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):
    return "JSON"


def _build_test_db(populate: bool = True):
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
        full_name="Admin User",
        hashed_password=hash_password("Admin@2026"),
        role="admin",
        is_active=True,
    )
    operator = User(
        email="operator@trafficmind.local",
        full_name="Operator User",
        hashed_password=hash_password("Operator@2026"),
        role="operator",
        is_active=True,
    )
    reviewer = User(
        email="reviewer@trafficmind.local",
        full_name="Reviewer User",
        hashed_password=hash_password("Reviewer@2026"),
        role="reviewer",
        is_active=True,
    )
    db.add_all([admin, operator, reviewer])
    db.flush()

    ids = {"admin_id": admin.id, "operator_id": operator.id, "reviewer_id": reviewer.id}

    if populate:
        inter = Intersection(
            code="INT_001",
            name="MG Road Junction",
            latitude=12.97,
            longitude=77.60,
            city="Bengaluru",
        )
        db.add(inter)
        db.flush()

        cam = Camera(
            intersection_id=inter.id,
            camera_code="CAM_001",
            name="North Approach",
        )
        db.add(cam)
        db.flush()

        lane = LaneConfiguration(
            camera_id=cam.id,
            lane_number=1,
            lane_name="Lane 1",
            polygon_coords={"points": [[0, 0], [100, 0], [100, 100], [0, 100]]},
            allowed_direction_deg=180.0,
            speed_limit_kmph=40.0,
        )
        db.add(lane)
        db.flush()

        old_ts = datetime.now(timezone.utc) - timedelta(days=120)
        vid = Video(
            camera_id=cam.id,
            filename="old_clip.mp4",
            storage_path="traffic-videos/old_clip.mp4",
            duration_sec=10.0,
            fps=30.0,
            width=1280,
            height=720,
            file_size_bytes=2048,
            uploaded_at=old_ts,
        )
        db.add(vid)
        db.flush()

        track = VehicleTrack(
            video_id=vid.id,
            camera_id=cam.id,
            track_code="VEH_001",
            vehicle_class="motorcycle",
            class_confidence=0.92,
            first_seen_frame=1,
            last_seen_frame=30,
            first_seen_ts=0.0,
            last_seen_ts=1.0,
            estimated_speed_kmph=52.0,
        )
        db.add(track)
        db.flush()

        occ = Occupant(
            track_id=track.id,
            occupant_code="OCC_001",
            role="rider",
            helmet_status="not_worn",
            helmet_confidence=0.91,
            seatbelt_status="not_applicable",
        )
        db.add(occ)
        db.flush()

        vc = VehicleCount(
            video_id=vid.id,
            camera_id=cam.id,
            lane_id=lane.id,
            track_id=track.id,
            vehicle_class="motorcycle",
            crossing_frame=15,
            crossing_timestamp=datetime.now(timezone.utc),
        )
        db.add(vc)

        vio = Violation(
            violation_code="VIO_0001",
            track_id=track.id,
            occupant_id=occ.id,
            camera_id=cam.id,
            video_id=vid.id,
            violation_type="no_helmet",
            registration_number="KA01AB1234",
            event_timestamp=datetime.now(timezone.utc),
            frame_number=15,
            confidence=0.91,
            review_status="pending",
            model_version="yolo26s",
        )
        db.add(vio)
        db.flush()

        ev_old = Evidence(
            violation_id=vio.id,
            evidence_type="full_frame",
            storage_path="traffic-evidence/old.jpg",
            frame_number=15,
            created_at=old_ts,
        )
        db.add(ev_old)
        db.commit()
        ids.update({"camera_id": cam.id, "intersection_id": inter.id, "violation_id": vio.id})
    else:
        db.commit()

    return db, ids


def _login(client: TestClient, email: str, password: str) -> str:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def test_jwt_rbac_and_retention_cleanup() -> None:
    db, ids = _build_test_db(populate=True)

    def override_get_db():
        try:
            yield db
        finally:
            pass

    mock_storage = MagicMock()
    app.dependency_overrides[get_db] = override_get_db
    try:
        with patch("backend.app.services.retention_service.get_storage", return_value=mock_storage):
            client = TestClient(app)

            # Unauthenticated request rejected in strict mode
            unauth = client.get("/api/v1/auth/me")
            assert unauth.status_code == 401

            admin_tok = _login(client, "admin@trafficmind.local", "Admin@2026")
            op_tok = _login(client, "operator@trafficmind.local", "Operator@2026")
            rev_tok = _login(client, "reviewer@trafficmind.local", "Reviewer@2026")

            # Operator blocked from reviewing violations & calibrating cameras & retention cleanup
            r_op_review = client.patch(
                f"/api/v1/violations/{ids['violation_id']}/review",
                headers={"Authorization": f"Bearer {op_tok}"},
                json={"new_status": "verified"},
            )
            assert r_op_review.status_code == 403

            r_op_cal = client.post(
                f"/api/v1/cameras/{ids['camera_id']}/calibrate",
                headers={"Authorization": f"Bearer {op_tok}"},
                json={"image_points": [[0, 0], [1, 0], [1, 1], [0, 1]], "ground_points_m": [[0, 0], [3, 0], [3, 10], [0, 10]]},
            )
            assert r_op_cal.status_code == 403

            r_op_ret = client.post(
                "/api/v1/system/retention/cleanup",
                headers={"Authorization": f"Bearer {op_tok}"},
                json={"dry_run": True},
            )
            assert r_op_ret.status_code == 403

            # Reviewer allowed to review violations, blocked from camera calibration
            r_rev_review = client.patch(
                f"/api/v1/violations/{ids['violation_id']}/review",
                headers={"Authorization": f"Bearer {rev_tok}"},
                json={"new_status": "verified", "comments": "Clear evidence"},
            )
            assert r_rev_review.status_code == 200
            assert r_rev_review.json()["review_status"] == "verified"

            r_rev_cal = client.post(
                f"/api/v1/cameras/{ids['camera_id']}/calibrate",
                headers={"Authorization": f"Bearer {rev_tok}"},
                json={"image_points": [[0, 0], [1, 0], [1, 1], [0, 1]], "ground_points_m": [[0, 0], [3, 0], [3, 10], [0, 10]]},
            )
            assert r_rev_cal.status_code == 403

            # Admin can run retention cleanup; verified evidence is preserved while expired raw video is purged
            r_admin_ret = client.post(
                "/api/v1/system/retention/cleanup",
                headers={"Authorization": f"Bearer {admin_tok}"},
                json={"dry_run": True},
            )
            assert r_admin_ret.status_code == 200
            ret_data = r_admin_ret.json()
            assert ret_data["purged_videos"] == 1
            assert ret_data["preserved_verified"] == 1
            assert ret_data["purged_evidence"] == 0
    finally:
        app.dependency_overrides.clear()
        db.close()


def test_websocket_channel_subscriptions() -> None:
    client = TestClient(app)
    with client.websocket_connect("/api/v1/ws") as ws:
        ws.send_json({"action": "subscribe", "channel": "job:99"})
        assert ws.receive_json() == {"type": "subscribed", "channel": "job:99"}

        ws.send_json({"action": "subscribe", "channel": "violations:all"})
        assert ws.receive_json() == {"type": "subscribed", "channel": "violations:all"}

        ws.send_json({"action": "ping"})
        assert ws.receive_json() == {"type": "pong"}

        # Broadcast directly to subscribed channel
        asyncio.get_event_loop().run_until_complete(
            ws_manager.broadcast_channel(
                "violations:all",
                {
                    "channel": "violations:all",
                    "type": "new_violation_candidate",
                    "data": {"violation_code": "VIO_999"},
                },
            )
        )
        msg = ws.receive_json()
        assert msg["channel"] == "violations:all"
        assert msg["type"] == "new_violation_candidate"
        assert msg["data"]["violation_code"] == "VIO_999"


def test_all_5_analytics_endpoints_populated_and_empty() -> None:
    # 1. Populated dataset
    db_pop, _ = _build_test_db(populate=True)
    app.dependency_overrides[get_db] = lambda: db_pop
    try:
        client = TestClient(app)
        ov = client.get("/api/v1/analytics/overview").json()
        assert ov["total_vehicles"] == 1
        assert ov["potential_violations"] == 1
        assert ov["verified_violations"] == 0
        assert ov["helmet_compliance_pct"] == 0.0

        veh = client.get("/api/v1/analytics/vehicles").json()
        assert veh["total_counted"] == 1
        assert veh["by_class"]["motorcycle"] == 1

        vio = client.get("/api/v1/analytics/violations").json()
        assert vio["total_violations"] == 1
        assert vio["by_type"]["no_helmet"] == 1

        comp = client.get("/api/v1/analytics/compliance").json()
        assert comp["helmet_not_worn_count"] == 1
        assert comp["helmet_compliance_pct"] == 0.0

        traf = client.get("/api/v1/analytics/traffic").json()
        assert traf["total_counted_volume"] == 1
        assert traf["speed_distribution_bins"]["40-60"] == 1
    finally:
        app.dependency_overrides.clear()
        db_pop.close()

    # 2. Empty dataset (no division-by-zero / NaN)
    db_empty, _ = _build_test_db(populate=False)
    app.dependency_overrides[get_db] = lambda: db_empty
    try:
        client = TestClient(app)
        for ep in ("overview", "vehicles", "violations", "compliance", "traffic"):
            resp = client.get(f"/api/v1/analytics/{ep}")
            assert resp.status_code == 200
    finally:
        app.dependency_overrides.clear()
        db_empty.close()
