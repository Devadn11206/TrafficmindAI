"""Phase 9 Rash Driving & Unsafe Behavior Analysis Tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from ai_engine.analytics.camera_calibrator import compute_homography
from ai_engine.behavior import (
    LaneZone,
    analyze_proximity,
    analyze_trajectories,
    detect_rash_driving_behaviors,
    detect_wrong_way,
)
from ai_engine.evidence.video_clipper import extract_context_clip
from ai_engine.tracking.track_manager import TrackManager
from ai_engine.tracking.vehicle_tracker import TrackedDetection


def _make_lanes() -> list[LaneZone]:
    return [
        LaneZone(
            lane_id=1,
            lane_name="Lane 1",
            polygon_points=[(0.0, 0.0), (300.0, 0.0), (300.0, 1200.0), (0.0, 1200.0)],
            allowed_direction_deg=90.0,  # South (+Y)
        ),
        LaneZone(
            lane_id=2,
            lane_name="Lane 2",
            polygon_points=[(300.0, 0.0), (600.0, 0.0), (600.0, 1200.0), (300.0, 1200.0)],
            allowed_direction_deg=90.0,
        ),
    ]


def test_wrong_way_and_zero_false_positives() -> None:
    lanes = _make_lanes()
    cal = compute_homography(
        [[0.0, 0.0], [600.0, 0.0], [600.0, 1200.0], [0.0, 1200.0]],
        [[0.0, 0.0], [6.0, 0.0], [6.0, 12.0], [0.0, 12.0]],
    )
    tm = TrackManager(ema_alpha=1.0, min_track_frames=3)
    fps = 15.0

    # VEH_001 moves South (+Y, 90 deg -> compliant)
    # VEH_002 moves North (-Y, 270 deg -> WRONG_WAY!)
    for f in range(14):
        y_ok = 100.0 + f * 60.0
        y_bad = 1000.0 - f * 60.0
        tm.update(
            [
                TrackedDetection(1, "VEH_001", "car", 0.9, [100.0, y_ok - 30, 160.0, y_ok], f),
                TrackedDetection(2, "VEH_002", "car", 0.9, [100.0, y_bad - 30, 160.0, y_bad], f),
            ],
            frame_number=f,
            timestamp_sec=f / fps,
        )

    kin = analyze_trajectories(tm.get_valid_tracks(), lanes, cal.homography_matrix, fps)
    ww = detect_wrong_way(kin, lanes)
    assert len(ww) == 1
    assert ww[0].track_code == "VEH_002"
    assert ww[0].violation_type == "wrong_way"


def test_weaving_sudden_lane_change_and_harsh_braking() -> None:
    lanes = _make_lanes()
    cal = compute_homography(
        [[0.0, 0.0], [600.0, 0.0], [600.0, 1200.0], [0.0, 1200.0]],
        [[0.0, 0.0], [6.0, 0.0], [6.0, 12.0], [0.0, 12.0]],
    )
    tm = TrackManager(ema_alpha=1.0, min_track_frames=3)
    fps = 15.0

    # Zig-zag across x=300 boundary + rapid deceleration
    xs = [150, 180, 350, 360, 180, 160, 160, 160, 160, 160, 160, 160]
    ys = [100, 220, 340, 460, 580, 700, 705, 706, 706, 706, 706, 706]
    for f, (x, y) in enumerate(zip(xs, ys)):
        tm.update(
            [TrackedDetection(1, "VEH_001", "car", 0.9, [x - 20.0, y - 30.0, x + 20.0, float(y)], f)],
            frame_number=f,
            timestamp_sec=f / fps,
        )

    kin = analyze_trajectories(tm.get_valid_tracks(), lanes, cal.homography_matrix, fps)
    behaviors = detect_rash_driving_behaviors(kin)
    v_types = {b.violation_type for b in behaviors}
    assert "sudden_lane_change" in v_types
    assert "dangerous_weaving" in v_types
    assert "abrupt_deceleration" in v_types


def test_unsafe_proximity_ttc() -> None:
    lanes = _make_lanes()
    cal = compute_homography(
        [[0.0, 0.0], [600.0, 0.0], [600.0, 1200.0], [0.0, 1200.0]],
        [[0.0, 0.0], [6.0, 0.0], [6.0, 12.0], [0.0, 12.0]],
    )
    tm = TrackManager(ema_alpha=1.0, min_track_frames=3)
    fps = 15.0

    # VEH_001 (fast, 12 m/s = 80 px/frame) closing on VEH_002 (slow, 1 m/s = 6.6 px/frame)
    for f in range(12):
        y1 = 100.0 + f * 75.0
        y2 = 600.0 + f * 5.0
        tm.update(
            [
                TrackedDetection(1, "VEH_001", "car", 0.9, [120.0, y1 - 30, 180.0, y1], f),
                TrackedDetection(2, "VEH_002", "car", 0.9, [120.0, y2 - 30, 180.0, y2], f),
            ],
            frame_number=f,
            timestamp_sec=f / fps,
        )

    kin = analyze_trajectories(tm.get_valid_tracks(), lanes, cal.homography_matrix, fps)
    prox = analyze_proximity(kin)
    assert len(prox) >= 1
    assert prox[0].min_ttc_sec < 1.5


def test_extract_context_clip_ffmpeg() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        src = Path(tmpdir) / "sample.mp4"
        writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
        for i in range(45):
            writer.write(np.full((240, 320, 3), (30 + i, 80, 120), dtype=np.uint8))
        writer.release()

        res = extract_context_clip(src, event_sec=1.5, pre_sec=1.0, post_sec=1.0)
        assert res is not None
        clip_bytes, start_s, end_s = res
        assert len(clip_bytes) > 500
        assert start_s == 0.5
        assert end_s == 2.5
