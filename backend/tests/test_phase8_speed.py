"""Phase 8 Camera Homography Calibration, Speed Estimation, and Overspeeding Tests."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ai_engine.analytics.camera_calibrator import compute_homography
from ai_engine.analytics.speed_estimator import estimate_track_speeds
from ai_engine.tracking.track_manager import TrackManager
from ai_engine.tracking.vehicle_tracker import TrackedDetection
from backend.app.models.infrastructure import Camera, CameraCalibration


def test_homography_and_known_speed_accuracy() -> None:
    # 100 px = 1 meter (clean 1:100 scale homography)
    img_pts = [[100.0, 100.0], [450.0, 100.0], [450.0, 1100.0], [100.0, 1100.0]]
    gnd_pts = [[0.0, 0.0], [3.5, 0.0], [3.5, 10.0], [0.0, 10.0]]
    cal = compute_homography(img_pts, gnd_pts)
    assert cal.is_valid is True
    assert cal.reprojection_error_m < 0.05

    tm = TrackManager(ema_alpha=1.0, min_track_frames=3)
    fps = 20.0
    # VEH_001: 36.0 km/h = 10.0 m/s = 0.5 m/frame = 50 px/frame
    # VEH_002: 67.0 km/h = 18.611 m/s = 0.93055 m/frame = 93.055 px/frame
    for f in range(15):
        y1 = 100.0 + f * 50.0
        y2 = 100.0 + f * 93.055
        tm.update(
            [
                TrackedDetection(1, "VEH_001", "car", 0.9, [150.0, y1 - 40, 210.0, y1], f),
                TrackedDetection(2, "VEH_002", "car", 0.9, [250.0, y2 - 40, 310.0, y2], f),
            ],
            frame_number=f,
            timestamp_sec=f / fps,
        )

    speeds, _obs_g, vios = estimate_track_speeds(
        tracks=tm.get_valid_tracks(),
        homography_matrix=cal.homography_matrix,
        fps=fps,
        speed_limit_kmph=50.0,
        speed_tolerance_kmph=5.0,
    )
    assert abs(speeds["VEH_001"] - 36.0) <= 1.0
    assert abs(speeds["VEH_002"] - 67.0) <= 1.0
    assert len(vios) == 1
    assert vios[0].track_code == "VEH_002"

    # Uncalibrated camera safely skips speed estimation
    s_uncal, _, v_uncal = estimate_track_speeds(tm.get_valid_tracks(), None, fps)
    assert s_uncal == {}
    assert v_uncal == []


def test_camera_calibration_api(client: TestClient, db_session: Session) -> None:
    cam = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert cam is not None

    resp = client.post(
        f"/api/v1/cameras/{cam.id}/calibrate",
        json={
            "image_points": [[100, 100], [450, 100], [450, 1100], [100, 1100]],
            "ground_points_m": [[0, 0], [3.5, 0], [3.5, 10.0], [0, 10.0]],
            "speed_tolerance_kmph": 5.0,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["is_calibrated"] is True

    detail_resp = client.get(f"/api/v1/cameras/{cam.id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["calibration"]["is_calibrated"] is True

    # Cleanup calibration row
    db_session.query(CameraCalibration).filter(CameraCalibration.camera_id == cam.id).delete()
    db_session.commit()
