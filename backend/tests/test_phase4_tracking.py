"""Phase 4 Multi-Object Tracking, Trajectory, Counting, and Analytics Tests."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from ai_engine.analytics.vehicle_counter import CountingLine, VehicleCounter
from ai_engine.tracking.track_manager import TrackManager
from ai_engine.tracking.vehicle_tracker import TrackedDetection
from backend.app.models.infrastructure import Camera
from backend.app.models.intelligence import VehicleCount
from backend.app.models.tracking import VehicleObservation, VehicleTrack
from backend.app.models.video import Video
from backend.app.services.tracking_service import persist_tracking_results


def test_track_manager_and_deduplicated_line_counting() -> None:
    tm = TrackManager(ema_alpha=0.5, min_track_frames=3)
    counter = VehicleCounter(
        frame_width=640,
        frame_height=360,
        counting_lines=[CountingLine(lane_id=1, lane_name="Lane 1", p1=(0.0, 200.0), p2=(640.0, 200.0))],
    )

    # Simulate VEH_001 moving down across y=200 with a 2-frame occlusion gap
    y_positions = [140.0, 170.0, 210.0, None, None, 230.0, 260.0]
    for f_idx, y in enumerate(y_positions):
        dets = []
        if y is not None:
            dets.append(
                TrackedDetection(
                    raw_track_id=7,
                    track_code="VEH_001",
                    vehicle_class="car",
                    confidence=0.92,
                    bbox=[200.0, y - 40.0, 300.0, y],
                    frame_number=f_idx,
                )
            )
        tm.update(dets, frame_number=f_idx, timestamp_sec=f_idx / 15.0)
        counter.update(tm, frame_number=f_idx)

    valid_tracks = tm.get_valid_tracks()
    assert len(valid_tracks) == 1
    assert valid_tracks[0].track_code == "VEH_001"
    assert valid_tracks[0].vehicle_class == "car"
    assert counter.total_count == 1  # Counted exactly once!


def test_tracking_persistence_and_api_endpoints(client: TestClient, db_session: Session) -> None:
    camera = db_session.query(Camera).filter(Camera.camera_code == "CAM_001").first()
    assert camera is not None

    video = Video(
        camera_id=camera.id,
        filename="phase4_synthetic.mp4",
        storage_path="traffic-videos/phase4_synthetic.mp4",
        duration_sec=2.0,
        fps=15.0,
        width=640,
        height=360,
        file_size_bytes=12345,
    )
    db_session.add(video)
    db_session.flush()

    tm = TrackManager(ema_alpha=0.5, min_track_frames=3)
    counter = VehicleCounter(frame_width=640, frame_height=360)
    for f_idx, y in enumerate([180.0, 210.0, 240.0, 270.0]):
        tm.update(
            [
                TrackedDetection(
                    raw_track_id=1,
                    track_code="VEH_001",
                    vehicle_class="motorcycle",
                    confidence=0.88,
                    bbox=[100.0, y - 30.0, 160.0, y],
                    frame_number=f_idx,
                )
            ],
            frame_number=f_idx,
            timestamp_sec=f_idx / 15.0,
        )
        counter.update(tm, frame_number=f_idx)

    code_map = persist_tracking_results(db_session, video, tm.get_valid_tracks(), counter.events)
    db_session.commit()
    assert "VEH_001" in code_map
    track_id = code_map["VEH_001"]

    # Test GET /api/v1/tracks
    tracks_resp = client.get(f"/api/v1/tracks?video_id={video.id}&search=VEH_001")
    assert tracks_resp.status_code == 200
    assert tracks_resp.json()["total"] == 1

    # Test GET /api/v1/tracks/{id}
    detail_resp = client.get(f"/api/v1/tracks/{track_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["track_code"] == "VEH_001"
    assert len(detail["observations"]) == 4

    # Test GET /api/v1/analytics/vehicles & /overview
    veh_resp = client.get(f"/api/v1/analytics/vehicles?video_id={video.id}")
    assert veh_resp.status_code == 200
    assert veh_resp.json()["total_counted"] == 1
    assert veh_resp.json()["by_class"]["motorcycle"] == 1

    ov_resp = client.get("/api/v1/analytics/overview")
    assert ov_resp.status_code == 200
    assert ov_resp.json()["total_vehicles"] >= 1

    # Cleanup
    db_session.query(VehicleCount).filter(VehicleCount.video_id == video.id).delete()
    db_session.query(VehicleObservation).filter(VehicleObservation.track_id == track_id).delete()
    db_session.query(VehicleTrack).filter(VehicleTrack.video_id == video.id).delete()
    db_session.query(Video).filter(Video.id == video.id).delete()
    db_session.commit()


def test_diagonal_traffic_tall_vs_small_and_fast_skip() -> None:
    tm = TrackManager(ema_alpha=0.5, min_track_frames=3)
    angled_line = CountingLine(
        lane_id=1,
        lane_name="Angled Lane",
        p1=(100.0, 300.0),
        p2=(500.0, 150.0),
        polygon_points=[(50.0, 100.0), (550.0, 100.0), (550.0, 260.0), (50.0, 260.0)],
    )
    counter = VehicleCounter(frame_width=640, frame_height=360, counting_lines=[angled_line])

    # (a) Tall truck & (b) low motorcycle crossing the same angled gate
    for f_idx, (tx, ty, mx, my) in enumerate(
        [(200, 180, 320, 150), (230, 215, 350, 185), (260, 250, 380, 220), (290, 285, 410, 255)]
    ):
        tm.update(
            [
                TrackedDetection(
                    raw_track_id=1,
                    track_code="VEH_001",
                    vehicle_class="truck",
                    confidence=0.9,
                    bbox=[tx - 40.0, ty - 140.0, tx + 40.0, float(ty)],
                    frame_number=f_idx,
                ),
                TrackedDetection(
                    raw_track_id=2,
                    track_code="VEH_002",
                    vehicle_class="motorcycle",
                    confidence=0.88,
                    bbox=[mx - 15.0, my - 45.0, mx + 15.0, float(my)],
                    frame_number=f_idx,
                ),
            ],
            frame_number=f_idx,
            timestamp_sec=f_idx / 15.0,
        )
        counter.update(tm, frame_number=f_idx)

    # (c) Fast vehicle skipping across the ROI/line between frames
    for f_idx, fy in enumerate([120.0, 140.0, 320.0]):
        tm.update(
            [
                TrackedDetection(
                    raw_track_id=3,
                    track_code="VEH_003",
                    vehicle_class="car",
                    confidence=0.95,
                    bbox=[280.0, fy - 40.0, 340.0, fy],
                    frame_number=f_idx + 10,
                )
            ],
            frame_number=f_idx + 10,
            timestamp_sec=(f_idx + 10) / 15.0,
        )
        counter.update(tm, frame_number=f_idx + 10)

    assert counter.total_count == 3
