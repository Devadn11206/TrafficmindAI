"""Phase 3 Vehicle Detection, Managed Inference, and Annotated Video Tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ai_engine.detection.vehicle_detector import (
    VehicleDetection,
    VehicleDetector,
    draw_vehicle_detections,
    normalize_vehicle_class,
)
from ai_engine.inference.model_registry import get_model_registry
from backend.app.models.infrastructure import Camera
from backend.app.models.intelligence import Detection
from backend.app.models.video import ProcessingJob, Video


def _create_short_mp4(path: Path, frames: int = 12) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 12.0, (640, 360))
    try:
        for i in range(frames):
            frame = np.full((360, 640, 3), (40, 45, 50), dtype=np.uint8)
            cv2.putText(frame, f"Frame {i}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()


def test_vehicle_detector_class_mapping_and_drawing() -> None:
    assert normalize_vehicle_class("car") == "car"
    assert normalize_vehicle_class("motorcycle") == "motorcycle"
    assert normalize_vehicle_class("bus") == "bus"
    assert normalize_vehicle_class("truck") == "truck"
    assert normalize_vehicle_class("auto_rickshaw") == "auto_rickshaw"
    assert normalize_vehicle_class("person") is None
    assert normalize_vehicle_class("traffic light") is None

    registry = get_model_registry()
    model = registry.load_vehicle_detector()
    detector = VehicleDetector(model=model, device="cpu", conf_threshold=0.45)

    dummy = np.zeros((360, 640, 3), dtype=np.uint8)
    dets = detector.predict_frame(dummy, frame_number=0)
    assert isinstance(dets, list)
    for d in dets:
        assert d.vehicle_id is None

    sample_det = VehicleDetection(
        vehicle_id=None,
        vehicle_class="car",
        confidence=0.92,
        bbox=[100.0, 120.0, 260.0, 220.0],
        frame_number=0,
    )
    annotated = draw_vehicle_detections(dummy, [sample_det])
    assert annotated.shape == dummy.shape


def test_end_to_end_phase3_pipeline_and_apis(client: TestClient, db_session: Session) -> None:
    camera = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert camera is not None

    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / "phase3_test.mp4"
        _create_short_mp4(video_path, frames=12)

        with video_path.open("rb") as f:
            upload_resp = client.post(
                "/api/v1/videos/upload",
                data={"camera_id": str(camera.id)},
                files={"file": ("phase3_test.mp4", f, "video/mp4")},
            )

    assert upload_resp.status_code == 201, upload_resp.text
    video_id = upload_resp.json()["id"]

    # Trigger Phase 3 AI pipeline (TestClient runs BackgroundTasks synchronously)
    proc_resp = client.post(
        f"/api/v1/videos/{video_id}/process",
        json={"mode": "ai_pipeline"},
    )
    assert proc_resp.status_code == 200
    job_id = proc_resp.json()["id"]

    job_resp = client.get(f"/api/v1/jobs/{job_id}")
    assert job_resp.status_code == 200
    assert job_resp.json()["status"] == "completed"
    assert job_resp.json()["progress_pct"] == 100.0

    # Verify detection-summary endpoint
    sum_resp = client.get(f"/api/v1/videos/{video_id}/detection-summary")
    assert sum_resp.status_code == 200
    summary = sum_resp.json()
    assert summary["video_id"] == video_id
    assert summary["annotated_video_url"] is not None

    # Verify /api/v1/detections endpoint
    det_resp = client.get(f"/api/v1/detections?video_id={video_id}")
    assert det_resp.status_code == 200
    assert "total" in det_resp.json()
    assert "items" in det_resp.json()

    # Cleanup
    db_session.query(Detection).filter(Detection.video_id == video_id).delete()
    db_session.query(ProcessingJob).filter(ProcessingJob.video_id == video_id).delete()
    db_session.query(Video).filter(Video.id == video_id).delete()
    db_session.commit()
