"""Phase 10 Traffic Signal State Recognition, Grace Buffer, and Red-Light Violation Tests."""

from __future__ import annotations

import cv2
import numpy as np

from ai_engine.behavior.signal_violation_detector import StopLineConfig, detect_signal_violations
from ai_engine.detection.traffic_light_detector import SignalStateTracker, classify_signal_roi
from ai_engine.tracking.track_manager import TrackManager
from ai_engine.tracking.vehicle_tracker import TrackedDetection


def _make_signal_frame(active_lamp: str) -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    # Signal housing at [20, 20, 80, 200] (60x180 vertical -> 3 zones of 60px height)
    cv2.rectangle(frame, (20, 20), (80, 200), (40, 40, 40), -1)
    if active_lamp == "red":
        cv2.circle(frame, (50, 50), 20, (0, 0, 255), -1)
    elif active_lamp == "yellow":
        cv2.circle(frame, (50, 110), 20, (0, 220, 255), -1)
    elif active_lamp == "green":
        cv2.circle(frame, (50, 170), 20, (0, 255, 0), -1)
    return frame


def test_signal_roi_classification_and_unknown_safeguard() -> None:
    roi = [20, 20, 80, 200]
    assert classify_signal_roi(_make_signal_frame("red"), roi).state == "red"
    assert classify_signal_roi(_make_signal_frame("yellow"), roi).state == "yellow"
    assert classify_signal_roi(_make_signal_frame("green"), roi).state == "green"
    assert classify_signal_roi(_make_signal_frame("dark"), roi).state == "unknown"


def test_stop_line_grace_buffer_and_deduplication() -> None:
    sl = StopLineConfig(
        lane_id=1,
        lane_name="Lane 1",
        p1=(0.0, 200.0),
        p2=(640.0, 200.0),
        allowed_direction_deg=90.0,
    )
    tm = TrackManager(ema_alpha=1.0, min_track_frames=3)
    fps = 10.0

    # Signal timeline:
    # frames 0..4 (0.0s..0.4s): green
    # frames 5..9 (0.5s..0.9s): red (red_dur = 0.0s..0.4s -> inside 0.5s grace buffer!)
    # frames 10..19 (1.0s..1.9s): red (red_dur = 0.5s..1.4s -> steady RED past grace buffer!)
    tracker = SignalStateTracker(window_size=1)
    timeline = {}
    for f in range(20):
        raw = "green" if f < 5 else "red"
        st = tracker.update(raw, f, f / fps)
        timeline[f] = (st, tracker.red_duration_at(f / fps))

    # VEH_001 crosses y=200 at frame 2 (green -> 0 violations)
    # VEH_002 crosses y=200 at frame 7 (red_dur=0.2s < 0.5s grace -> 0 violations)
    # VEH_003 crosses y=200 at frame 14 (red_dur=0.9s >= 0.5s -> 1 RED_LIGHT_VIOLATION)
    for f in range(20):
        dets = [
            TrackedDetection(1, "VEH_001", "car", 0.9, [100, 150 + f * 20 - 30, 150, 150 + f * 20], f),
            TrackedDetection(2, "VEH_002", "car", 0.9, [250, 50 + f * 20 - 30, 300, 50 + f * 20], f),
            TrackedDetection(3, "VEH_003", "car", 0.9, [400, -80 + f * 20 - 30, 450, -80 + f * 20], f),
        ]
        tm.update(dets, frame_number=f, timestamp_sec=f / fps)

    vios = detect_signal_violations(
        tracks=tm.get_valid_tracks(),
        stop_lines=[sl],
        signal_timeline=timeline,
        red_light_grace_sec=0.5,
    )
    assert len(vios) == 1
    assert vios[0].track_code == "VEH_003"
