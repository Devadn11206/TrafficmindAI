"""Phase 15 Release 3 tests: RTSPStreamReader, Stream APIs, and Grounded Traffic Assistant."""

from __future__ import annotations

import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from ai_engine.ingestion.rtsp_stream import RTSPStreamReader
from backend.app.core.database import Base, get_db
from backend.app.core.security import hash_password
from backend.app.main import app
from backend.app.models.infrastructure import Camera, Intersection
from backend.app.models.intelligence import NumberPlate, VehicleCount, Violation
from backend.app.models.tracking import Occupant, VehicleTrack
from backend.app.models.user import User
from backend.app.models.video import Video


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):
    return "JSON"


def _make_sample_mp4(path: Path, frames: int = 20) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for i in range(frames):
        img = np.full((240, 320, 3), 80, dtype=np.uint8)
        cv2.putText(img, f"RTSP {i}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(img)
    writer.release()


def test_rtsp_stream_reader_local_mp4_and_reconnect() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "loop.mp4"
        _make_sample_mp4(mp4)

        reader = RTSPStreamReader(source=str(mp4), max_buffer_frames=30, target_fps=15.0)
        reader.start()
        deadline = time.monotonic() + 3.0
        while reader.frames_read < 3 and time.monotonic() < deadline:
            time.sleep(0.05)

        assert reader.status == "online"
        assert reader.frames_read >= 3
        jpg = reader.get_latest_jpeg()
        assert jpg is not None and len(jpg) > 100
        reader.stop()
        assert reader.status == "stopped"

    # Non-existent stream should transition to degraded/offline without crashing
    bad_reader = RTSPStreamReader(source="rtsp://127.0.0.1:59999/invalid", target_fps=5.0)
    bad_reader.start()
    time.sleep(0.4)
    assert bad_reader.status in {"starting", "degraded", "offline"}
    bad_reader.stop()


def _setup_release3_db(mp4_path: str):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = TestingSessionLocal()

    op = User(
        email="operator@trafficmind.local",
        full_name="Operator",
        hashed_password=hash_password("Operator@2026"),
        role="operator",
        is_active=True,
    )
    inter = Intersection(
        code="INT_001",
        name="MG Road Junction",
        latitude=12.97,
        longitude=77.60,
        city="Bengaluru",
    )
    db.add_all([op, inter])
    db.flush()

    cam = Camera(
        intersection_id=inter.id,
        camera_code="CAM_001",
        name="North Approach",
        stream_url=mp4_path,
    )
    db.add(cam)
    db.flush()

    vid = Video(
        camera_id=cam.id,
        filename="sample.mp4",
        storage_path="traffic-videos/sample.mp4",
        duration_sec=10.0,
        fps=30.0,
        width=1280,
        height=720,
        file_size_bytes=1024,
    )
    db.add(vid)
    db.flush()

    track = VehicleTrack(
        video_id=vid.id,
        camera_id=cam.id,
        track_code="VEH_001",
        vehicle_class="motorcycle",
        class_confidence=0.94,
        first_seen_frame=1,
        last_seen_frame=30,
        first_seen_ts=0.0,
        last_seen_ts=1.0,
        estimated_speed_kmph=64.5,
    )
    db.add(track)
    db.flush()

    db.add(
        NumberPlate(
            track_id=track.id,
            raw_text="KA01AB1234",
            normalized_text="KA01AB1234",
            ocr_confidence=0.92,
            plate_status="recognized",
        )
    )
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

    db.add(
        VehicleCount(
            video_id=vid.id,
            camera_id=cam.id,
            track_id=track.id,
            vehicle_class="motorcycle",
            crossing_frame=12,
            crossing_timestamp=datetime.now(timezone.utc),
        )
    )
    db.add(
        Violation(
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
    )
    db.commit()
    return db, cam.id


def test_stream_endpoints_and_grounded_assistant() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "cam.mp4"
        _make_sample_mp4(mp4)
        db, cam_id = _setup_release3_db(str(mp4))

        app.dependency_overrides[get_db] = lambda: db
        try:
            client = TestClient(app)
            tok = client.post(
                "/api/v1/auth/login",
                json={"email": "operator@trafficmind.local", "password": "Operator@2026"},
            ).json()["access_token"]

            # 1. Start stream, fetch snapshot, stop stream
            with patch("backend.app.workers.stream_worker.SessionLocal", return_value=db):
                st = client.post(
                    f"/api/v1/cameras/{cam_id}/stream/start",
                    headers={"Authorization": f"Bearer {tok}"},
                )
                assert st.status_code == 200
                time.sleep(0.4)

                status_res = client.get(f"/api/v1/cameras/{cam_id}/stream/status")
                assert status_res.status_code == 200
                assert status_res.json()["frames_read"] >= 1

                snap = client.get(f"/api/v1/cameras/{cam_id}/stream/snapshot")
                assert snap.status_code == 200
                assert snap.headers["content-type"] == "image/jpeg"

                stop_res = client.post(
                    f"/api/v1/cameras/{cam_id}/stream/stop",
                    headers={"Authorization": f"Bearer {tok}"},
                )
                assert stop_res.status_code == 200
                assert stop_res.json()["stream_status"] == "stopped"

            # 2. Grounded Traffic Assistant queries (Ollama forced offline -> deterministic_sql)
            with patch(
                "backend.app.assistant.assistant_service._synthesize_with_ollama",
                return_value=None,
            ):
                q1 = client.post(
                    "/api/v1/assistant/query",
                    json={"query": "Show violations and speed for plate KA01AB1234"},
                )
                assert q1.status_code == 200
                d1 = q1.json()
                assert d1["intent"] == "plate_lookup"
                assert d1["data_source_mode"] == "deterministic_sql"
                assert d1["metrics"]["total_violations"] == 1
                assert d1["metrics"]["max_speed_kmph"] == 64.5

                q2 = client.post(
                    "/api/v1/assistant/query",
                    json={"query": "Compare helmet compliance vs seatbelt compliance"},
                )
                assert q2.status_code == 200
                assert q2.json()["intent"] == "compliance_comparison"
                assert q2.json()["metrics"]["helmet_not_worn_count"] == 1

                q3 = client.post(
                    "/api/v1/assistant/query",
                    json={"query": "Which intersection had the highest traffic volume today?"},
                )
                assert q3.status_code == 200
                assert q3.json()["intent"] == "traffic_volume"
                assert q3.json()["metrics"]["total_counted_volume"] == 1
        finally:
            app.dependency_overrides.clear()
            db.close()
