"""Phase 2 Video Ingestion, Metadata Extraction, and Job Lifecycle Tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.app.models.infrastructure import Camera
from backend.app.models.video import ProcessingJob, Video


def _create_synthetic_mp4(path: Path, width: int = 640, height: int = 360, fps: float = 15.0, frames: int = 30) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to initialize OpenCV VideoWriter"
    try:
        for i in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (30, 60 + (i * 4) % 150, 120)
            cv2.putText(frame, f"Frame {i}", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()


def test_upload_valid_mp4_and_inspect_frames(client: TestClient, db_session: Session) -> None:
    camera = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert camera is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / "synthetic_traffic.mp4"
        _create_synthetic_mp4(video_path)

        with video_path.open("rb") as f:
            resp = client.post(
                "/api/v1/videos/upload",
                data={"camera_id": str(camera.id)},
                files={"file": ("synthetic_traffic.mp4", f, "video/mp4")},
            )

    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["filename"] == "synthetic_traffic.mp4"
    assert data["width"] == 640
    assert data["height"] == 360
    assert 14.0 <= data["fps"] <= 16.0
    assert data["duration_sec"] > 1.5
    assert data["thumbnail_url"] is not None
    assert len(data["preview_frames"]) >= 2
    assert len(data["jobs"]) == 1
    assert data["jobs"][0]["status"] == "queued"

    video_id = data["id"]

    # Verify DB persistence
    db_video = db_session.query(Video).filter(Video.id == video_id).first()
    assert db_video is not None

    # Verify GET /api/v1/videos
    list_resp = client.get(f"/api/v1/videos?camera_id={camera.id}")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] >= 1
    assert any(v["id"] == video_id for v in list_resp.json()["items"])

    # Verify GET /api/v1/videos/{id}
    detail_resp = client.get(f"/api/v1/videos/{video_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["video_url"] is not None
    assert len(detail["preview_frames"]) >= 2

    # Verify POST /api/v1/videos/{id}/process (ingestion_check mode)
    proc_resp = client.post(
        f"/api/v1/videos/{video_id}/process",
        json={"mode": "ingestion_check"},
    )
    assert proc_resp.status_code == 200
    job_data = proc_resp.json()
    assert job_data["status"] == "completed"
    assert job_data["progress_pct"] == 100.0

    # Verify GET /api/v1/jobs/{id}
    job_resp = client.get(f"/api/v1/jobs/{job_data['id']}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "completed"

    # Cleanup test DB rows
    db_session.query(ProcessingJob).filter(ProcessingJob.video_id == video_id).delete()
    db_session.query(Video).filter(Video.id == video_id).delete()
    db_session.commit()


def test_reject_unsupported_and_corrupted_uploads(client: TestClient, db_session: Session) -> None:
    camera = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert camera is not None
    initial_count = db_session.query(Video).count()

    # 1. Unsupported extension (.txt)
    resp_txt = client.post(
        "/api/v1/videos/upload",
        data={"camera_id": str(camera.id)},
        files={"file": ("not_a_video.txt", b"hello world", "text/plain")},
    )
    assert resp_txt.status_code == 400

    # 2. Corrupted .mp4
    resp_corrupt = client.post(
        "/api/v1/videos/upload",
        data={"camera_id": str(camera.id)},
        files={"file": ("corrupt.mp4", b"not_valid_mp4_bytes", "video/mp4")},
    )
    assert resp_corrupt.status_code == 422

    assert db_session.query(Video).count() == initial_count
