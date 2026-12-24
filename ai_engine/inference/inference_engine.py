"""Video-level detection & tracking runner generating structured tracks, counts, and H.264 annotated MP4."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import cv2
import numpy as np

from ai_engine.analytics.speed_estimator import (
    SpeedViolationCandidate,
    estimate_track_speeds,
)
from ai_engine.analytics.vehicle_counter import (
    CountingLine,
    LineCrossingEvent,
    VehicleCounter,
)
from ai_engine.behavior import (
    BehaviorCandidate,
    LaneZone,
    analyze_proximity,
    analyze_trajectories,
    detect_rash_driving_behaviors,
    detect_wrong_way,
)
from ai_engine.behavior.signal_violation_detector import (
    SignalViolationCandidate,
    StopLineConfig,
    detect_signal_violations,
)
from ai_engine.config import get_ai_config
from ai_engine.correlation import (
    EventCorrelator,
    HelmetViolationCandidate,
    OccupantAggregate,
    OccupantAssociator,
    UnifiedViolationEvent,
    VehicleIntelligenceRecord,
    associate_vehicles,
)
from ai_engine.detection.helmet_detector import HelmetDetector
from ai_engine.detection.plate_detector import PlateDetector
from ai_engine.detection.rider_detector import detect_two_wheeler_occupants
from ai_engine.detection.seatbelt_detector import SeatbeltDetector, extract_cabin_occupants
from ai_engine.detection.traffic_light_detector import SignalStateTracker, classify_signal_roi
from ai_engine.detection.vehicle_detector import CLASS_COLORS
from ai_engine.evidence.image_capture import (
    ViolationEvidenceBuffers,
    capture_violation_evidence,
)
from ai_engine.evidence.video_clipper import extract_context_clip
from ai_engine.inference.model_registry import get_model_registry
from ai_engine.recognition.plate_ocr import PlateOCRRunner
from ai_engine.recognition.plate_validator import AggregatedPlateResult, PlateAggregator
from ai_engine.tracking.track_manager import TrackManager, VehicleTrackState
from ai_engine.tracking.vehicle_tracker import TrackedDetection, VehicleTracker


@dataclass
class CapturedViolation:
    candidate: HelmetViolationCandidate
    evidence: ViolationEvidenceBuffers


@dataclass
class InferenceResult:
    detections: List[TrackedDetection]
    tracks: List[VehicleTrackState]
    counting_events: List[LineCrossingEvent]
    occupants: List[OccupantAggregate]
    violations: List[CapturedViolation]
    seatbelt_occupants: List[OccupantAggregate]
    seatbelt_violations: List[CapturedViolation]
    plates: List[AggregatedPlateResult]
    track_speeds: Dict[str, float]
    obs_ground: Dict[tuple, tuple]
    speed_violations: List[tuple]
    behavior_violations: List[tuple]
    signal_violations: List[tuple]
    intelligence_records: List[VehicleIntelligenceRecord]
    annotated_video_path: Path
    total_frames_processed: int
    model_version: str


def _draw_tracking_annotations(
    frame: np.ndarray,
    tracked_dets: List[TrackedDetection],
    track_manager: TrackManager,
    counter: VehicleCounter,
) -> np.ndarray:
    annotated = frame.copy()

    # Draw virtual counting lines
    for line in counter.lines:
        p1 = (int(round(line.p1[0])), int(round(line.p1[1])))
        p2 = (int(round(line.p2[0])), int(round(line.p2[1])))
        cv2.line(annotated, p1, p2, (16, 185, 129), 2, cv2.LINE_AA)

    # Draw trajectory tails & vehicle badges
    for det in tracked_dets:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        color = CLASS_COLORS.get(det.vehicle_class, CLASS_COLORS["other"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        trail = track_manager.get_recent_trail(det.track_code, tail_len=15)
        if len(trail) >= 2:
            pts = np.array(trail, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], False, color, 2, cv2.LINE_AA)

        label = f"{det.track_code} | {det.vehicle_class.upper()} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_top = max(0, y1 - th - 8)
        cv2.rectangle(annotated, (x1, y_top), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(th + 2, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Live cumulative count overlay (Incoming vs Outgoing)
    inc = sum(1 for e in counter.events if e.direction == "incoming")
    out = sum(1 for e in counter.events if e.direction == "outgoing")
    count_text = f"IN: {inc} | OUT: {out} | TOTAL: {counter.total_count} | TRACKS: {len(tracked_dets)}"
    cv2.rectangle(annotated, (12, 12), (430, 44), (15, 23, 42), -1)
    cv2.putText(
        annotated,
        count_text,
        (20, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


class VideoInferenceEngine:
    """Runs sequential vehicle detection + ByteTrack + counting and encodes H.264 output."""

    def __init__(self, frame_stride: int = 1) -> None:
        self.frame_stride = max(1, frame_stride)

    def run_vehicle_detection(
        self,
        video_path: str | Path,
        output_mp4_path: str | Path,
        counting_lines: Optional[List[CountingLine]] = None,
        lanes: Optional[List[LaneZone]] = None,
        stop_lines: Optional[List[StopLineConfig]] = None,
        signal_roi: Optional[List[int]] = None,
        signal_orientation: str = "vertical",
        red_light_grace_sec: float = 0.5,
        homography_matrix: Optional[List[List[float]]] = None,
        speed_limit_kmph: float = 40.0,
        speed_tolerance_kmph: float = 5.0,
        progress_callback: Optional[Callable[[float, str], None]] = None,
    ) -> InferenceResult:
        ai_cfg = get_ai_config()
        device = ai_cfg.get_torch_device()
        registry = get_model_registry()
        model = registry.load_vehicle_detector()
        model_version = Path(registry.resolve_vehicle_model_path()).stem

        tracker_type = str(ai_cfg.tracking.get("tracker_type", "bytetrack"))
        tracker = VehicleTracker(
            model=model,
            device=device,
            conf_threshold=ai_cfg.conf_threshold_vehicle,
            imgsz=ai_cfg.default_imgsz,
            use_fp16=ai_cfg.use_fp16,
            tracker_type=tracker_type,
        )
        track_manager = TrackManager(ema_alpha=0.4, min_track_frames=3)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for inference: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))

        counter = VehicleCounter(
            frame_width=width,
            frame_height=height,
            counting_lines=counting_lines,
        )

        out_path = Path(output_mp4_path)
        raw_out_path = out_path.with_suffix(".raw.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out_path), fourcc, fps, (width, height))

        all_detections: List[TrackedDetection] = []
        frame_idx = 0
        last_tracked: List[TrackedDetection] = []
        signal_tracker = SignalStateTracker(window_size=3)
        signal_timeline: Dict[int, tuple] = {}

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % self.frame_stride == 0:
                    last_tracked = tracker.track_frame(frame, frame_number=frame_idx)
                    ts_sec = frame_idx / fps
                    track_manager.update(last_tracked, frame_number=frame_idx, timestamp_sec=ts_sec)
                    counter.update(track_manager, frame_number=frame_idx)
                    all_detections.extend(last_tracked)

                    if signal_roi and len(signal_roi) == 4:
                        sig_read = classify_signal_roi(frame, signal_roi, orientation=signal_orientation)
                        debounced = signal_tracker.update(sig_read.state, frame_idx, ts_sec)
                        signal_timeline[frame_idx] = (debounced, signal_tracker.red_duration_at(ts_sec))

                annotated_frame = _draw_tracking_annotations(
                    frame, last_tracked, track_manager, counter
                )
                if signal_roi and len(signal_roi) == 4:
                    sx1, sy1, sx2, sy2 = signal_roi
                    sig_st = signal_tracker.current_state
                    sig_color = (0, 0, 220) if sig_st == "red" else ((0, 180, 0) if sig_st == "green" else (0, 180, 220))
                    cv2.rectangle(annotated_frame, (sx1, sy1), (sx2, sy2), sig_color, 2)
                    cv2.putText(
                        annotated_frame,
                        f"SIGNAL: {sig_st.upper()}",
                        (12, 68),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        sig_color,
                        2,
                        cv2.LINE_AA,
                    )
                if stop_lines:
                    for sl in stop_lines:
                        cv2.line(
                            annotated_frame,
                            (int(round(sl.p1[0])), int(round(sl.p1[1]))),
                            (int(round(sl.p2[0])), int(round(sl.p2[1]))),
                            (0, 0, 220),
                            2,
                        )
                writer.write(annotated_frame)

                frame_idx += 1
                if progress_callback and (frame_idx % 10 == 0 or frame_idx == total_frames):
                    pct = min(95.0, 5.0 + (frame_idx / total_frames) * 85.0)
                    progress_callback(round(pct, 1), "running_vehicle_tracking")
        finally:
            cap.release()
            writer.release()

        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe:
            if progress_callback:
                progress_callback(96.0, "encoding_annotated_video")
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(raw_out_path),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and out_path.exists():
                raw_out_path.unlink(missing_ok=True)
            else:
                shutil.move(str(raw_out_path), str(out_path))
        else:
            shutil.move(str(raw_out_path), str(out_path))

        # Pass 2: Sequential 4 GB VRAM Helmet Detection on tracked two-wheeler crops
        associator = OccupantAssociator(
            min_violation_frames=int(os.getenv("MIN_HELMET_VIOLATION_FRAMES", "3")),
            min_confidence=float(os.getenv("CONF_THRESHOLD_HELMET", "0.50")),
        )
        valid_tracks = track_manager.get_valid_tracks()
        two_wheeler_tracks = {
            t.track_code: t
            for t in valid_tracks
            if t.vehicle_class in ("motorcycle", "scooter")
        }
        captured_violations: List[CapturedViolation] = []

        if two_wheeler_tracks:
            if progress_callback:
                progress_callback(91.0, "running_helmet_detection")
            helmet_model = registry.load_helmet_detector()
            helmet_detector = HelmetDetector(
                model=helmet_model,
                device=device,
                conf_threshold=float(os.getenv("CONF_THRESHOLD_HELMET", "0.50")),
                imgsz=320,
                use_fp16=ai_cfg.use_fp16,
            )

            # Group detections by frame_number for two-wheelers (sample up to 15 frames per track for speed)
            per_track_count: Dict[str, int] = {}
            dets_by_frame: Dict[int, List[TrackedDetection]] = {}
            for d in all_detections:
                if d.track_code in two_wheeler_tracks:
                    cnt = per_track_count.get(d.track_code, 0)
                    if cnt < 15:
                        per_track_count[d.track_code] = cnt + 1
                        dets_by_frame.setdefault(d.frame_number, []).append(d)

            cap2 = cv2.VideoCapture(str(video_path))
            try:
                for f_num, f_dets in sorted(dets_by_frame.items()):
                    cap2.set(cv2.CAP_PROP_POS_FRAMES, f_num)
                    ret2, frame2 = cap2.read()
                    if not ret2 or frame2 is None:
                        continue
                    ts2 = f_num / fps
                    for td in f_dets:
                        occ_crops = detect_two_wheeler_occupants(frame2, td.bbox)
                        for oc in occ_crops:
                            pred = helmet_detector.predict_crop(
                                oc.image, crop_offset_xy=(oc.crop_bbox[0], oc.crop_bbox[1])
                            )
                            associator.record(
                                track_code=td.track_code,
                                occupant_code=oc.occupant_code,
                                role=oc.role,
                                helmet_status=pred.status,
                                confidence=pred.confidence,
                                frame_number=f_num,
                                timestamp_sec=ts2,
                                vehicle_bbox=td.bbox,
                                head_bbox=pred.head_bbox,
                            )
            finally:
                cap2.release()

            # Capture JPEG evidence for confirmed violation candidates
            candidates = associator.get_violation_candidates()
            if candidates:
                cap3 = cv2.VideoCapture(str(video_path))
                try:
                    for cand in candidates:
                        cap3.set(cv2.CAP_PROP_POS_FRAMES, cand.best_frame_number)
                        ret3, frame3 = cap3.read()
                        if not ret3 or frame3 is None:
                            continue
                        ev_buf = capture_violation_evidence(
                            frame=frame3,
                            vehicle_bbox=cand.vehicle_bbox,
                            head_bbox=cand.head_bbox,
                            label_text=f"{cand.track_code} {cand.violation_type.upper()}",
                        )
                        captured_violations.append(
                            CapturedViolation(candidate=cand, evidence=ev_buf)
                        )
                finally:
                    cap3.release()

            registry.unload_all()

        # Pass 3: Sequential 4 GB VRAM Seatbelt Detection on tracked car/van/truck crops
        sb_associator = OccupantAssociator(
            min_violation_frames=int(os.getenv("MIN_SEATBELT_VIOLATION_FRAMES", "3")),
            min_confidence=float(os.getenv("CONF_THRESHOLD_SEATBELT", "0.60")),
        )
        four_wheeler_tracks = {
            t.track_code: t
            for t in valid_tracks
            if t.vehicle_class in ("car", "van", "truck")
        }
        captured_sb_violations: List[CapturedViolation] = []

        if four_wheeler_tracks:
            if progress_callback:
                progress_callback(93.0, "running_seatbelt_detection")
            sb_model = registry.load_seatbelt_detector()
            sb_detector = SeatbeltDetector(
                model=sb_model,
                device=device,
                conf_threshold=float(os.getenv("CONF_THRESHOLD_SEATBELT", "0.60")),
                imgsz=320,
                use_fp16=ai_cfg.use_fp16,
            )

            sb_per_track: Dict[str, int] = {}
            sb_by_frame: Dict[int, List[TrackedDetection]] = {}
            for d in all_detections:
                if d.track_code in four_wheeler_tracks:
                    cnt = sb_per_track.get(d.track_code, 0)
                    if cnt < 15:
                        sb_per_track[d.track_code] = cnt + 1
                        sb_by_frame.setdefault(d.frame_number, []).append(d)

            cap_sb = cv2.VideoCapture(str(video_path))
            try:
                for f_num, f_dets in sorted(sb_by_frame.items()):
                    cap_sb.set(cv2.CAP_PROP_POS_FRAMES, f_num)
                    ret_sb, frame_sb = cap_sb.read()
                    if not ret_sb or frame_sb is None:
                        continue
                    ts_sb = f_num / fps
                    for td in f_dets:
                        for oc in extract_cabin_occupants(frame_sb, td.bbox):
                            pred = sb_detector.predict_crop(oc.image, oc.crop_bbox)
                            sb_associator.record(
                                track_code=td.track_code,
                                occupant_code=oc.occupant_code,
                                role=oc.role,
                                helmet_status=pred.status,
                                confidence=pred.confidence,
                                frame_number=f_num,
                                timestamp_sec=ts_sb,
                                vehicle_bbox=td.bbox,
                                head_bbox=pred.crop_bbox,
                            )
            finally:
                cap_sb.release()

            sb_cands = sb_associator.get_seatbelt_violation_candidates()
            if sb_cands:
                cap_sb2 = cv2.VideoCapture(str(video_path))
                try:
                    for cand in sb_cands:
                        cap_sb2.set(cv2.CAP_PROP_POS_FRAMES, cand.best_frame_number)
                        ret_sb2, frame_sb2 = cap_sb2.read()
                        if not ret_sb2 or frame_sb2 is None:
                            continue
                        ev_buf = capture_violation_evidence(
                            frame=frame_sb2,
                            vehicle_bbox=cand.vehicle_bbox,
                            head_bbox=cand.head_bbox,
                            label_text=f"{cand.track_code} {cand.violation_type.upper()}",
                        )
                        captured_sb_violations.append(
                            CapturedViolation(candidate=cand, evidence=ev_buf)
                        )
                finally:
                    cap_sb2.release()

            registry.unload_all()

        # Pass 4: Sequential 4 GB VRAM ANPR (Plate Detection + CPU PaddleOCR)
        plate_aggregator = PlateAggregator(
            conf_threshold_ocr=float(os.getenv("CONF_THRESHOLD_OCR", "0.70"))
        )
        max_attempts = int(os.getenv("ANPR_MAX_ATTEMPTS_PER_TRACK", "5"))
        plate_results: List[AggregatedPlateResult] = []

        if valid_tracks:
            if progress_callback:
                progress_callback(95.0, "running_anpr_plate_ocr")
            plate_model = registry.load_plate_detector()
            plate_detector = PlateDetector(
                model=plate_model,
                device=device,
                conf_threshold=float(os.getenv("CONF_THRESHOLD_PLATE", "0.50")),
                imgsz=320,
                use_fp16=ai_cfg.use_fp16,
            )
            ocr_runner = PlateOCRRunner()

            anpr_per_track: Dict[str, int] = {}
            anpr_by_frame: Dict[int, List[TrackedDetection]] = {}
            valid_codes = {t.track_code for t in valid_tracks}
            for d in all_detections:
                if d.track_code in valid_codes:
                    cnt = anpr_per_track.get(d.track_code, 0)
                    if cnt < max_attempts:
                        anpr_per_track[d.track_code] = cnt + 1
                        anpr_by_frame.setdefault(d.frame_number, []).append(d)

            cap_anpr = cv2.VideoCapture(str(video_path))
            try:
                for f_num, f_dets in sorted(anpr_by_frame.items()):
                    cap_anpr.set(cv2.CAP_PROP_POS_FRAMES, f_num)
                    ret_a, frame_a = cap_anpr.read()
                    if not ret_a or frame_a is None:
                        continue
                    for td in f_dets:
                        p_det = plate_detector.detect_in_vehicle(frame_a, td.bbox)
                        if p_det is None:
                            continue
                        ocr_res = ocr_runner.read_plate(p_det.crop_img)
                        plate_aggregator.record(
                            track_code=td.track_code,
                            raw_text=ocr_res.raw_text,
                            ocr_confidence=ocr_res.confidence,
                            plate_crop=p_det.crop_img,
                            sharpness=p_det.sharpness,
                        )
            finally:
                cap_anpr.release()

            for t in valid_tracks:
                res_p = plate_aggregator.finalize_track(t.track_code)
                if res_p.best_plate_crop is not None or res_p.raw_text is not None:
                    plate_results.append(res_p)

            registry.unload_all()

        # Pass 5: Ground-Plane Speed Estimation & Overspeeding
        track_speeds, obs_ground, speed_cands = estimate_track_speeds(
            tracks=valid_tracks,
            homography_matrix=homography_matrix,
            fps=fps,
            speed_limit_kmph=speed_limit_kmph,
            speed_tolerance_kmph=speed_tolerance_kmph,
        )
        captured_speed_violations: List[tuple] = []
        if speed_cands:
            cap_sp = cv2.VideoCapture(str(video_path))
            try:
                for sc in speed_cands:
                    cap_sp.set(cv2.CAP_PROP_POS_FRAMES, sc.peak_frame_number)
                    ret_s, frame_s = cap_sp.read()
                    if not ret_s or frame_s is None:
                        continue
                    ev_buf = capture_violation_evidence(
                        frame=frame_s,
                        vehicle_bbox=sc.vehicle_bbox,
                        head_bbox=None,
                        label_text=f"{sc.track_code} {sc.estimated_speed_kmph:.0f} km/h (LIMIT {sc.speed_limit_kmph:.0f})",
                    )
                    captured_speed_violations.append((sc, ev_buf))
            finally:
                cap_sp.release()

        # Pass 6: Rash Driving & Trajectory Behavior Analysis
        lane_zones = lanes or []
        kinematics = analyze_trajectories(
            tracks=valid_tracks,
            lanes=lane_zones,
            homography_matrix=homography_matrix,
            fps=fps,
        )
        behavior_cands: List[BehaviorCandidate] = []
        behavior_cands.extend(detect_wrong_way(kinematics, lane_zones))
        behavior_cands.extend(detect_rash_driving_behaviors(kinematics))
        for pc in analyze_proximity(kinematics):
            behavior_cands.append(
                BehaviorCandidate(
                    track_code=pc.track_code,
                    violation_type="unsafe_proximity",
                    event_frame=pc.event_frame,
                    event_timestamp_sec=pc.event_timestamp_sec,
                    confidence=pc.confidence,
                    vehicle_bbox=pc.vehicle_bbox,
                    metadata={"other_track": pc.other_track_code, "min_ttc_sec": pc.min_ttc_sec},
                )
            )

        captured_behavior_violations: List[tuple] = []
        if behavior_cands:
            cap_bh = cv2.VideoCapture(str(video_path))
            try:
                for bc in behavior_cands:
                    cap_bh.set(cv2.CAP_PROP_POS_FRAMES, bc.event_frame)
                    ret_b, frame_b = cap_bh.read()
                    if not ret_b or frame_b is None:
                        continue
                    ev_buf = capture_violation_evidence(
                        frame=frame_b,
                        vehicle_bbox=bc.vehicle_bbox,
                        head_bbox=None,
                        label_text=f"{bc.track_code} {bc.violation_type.upper()}",
                    )
                    clip_res = extract_context_clip(video_path, bc.event_timestamp_sec)
                    captured_behavior_violations.append((bc, ev_buf, clip_res))
            finally:
                cap_bh.release()

        # Pass 7: Red-Light Signal Violation Detection
        signal_cands = detect_signal_violations(
            tracks=valid_tracks,
            stop_lines=stop_lines or [],
            signal_timeline=signal_timeline,
            red_light_grace_sec=red_light_grace_sec,
        )
        captured_signal_violations: List[tuple] = []
        if signal_cands:
            cap_sig = cv2.VideoCapture(str(video_path))
            try:
                for sg in signal_cands:
                    cap_sig.set(cv2.CAP_PROP_POS_FRAMES, sg.crossing_frame)
                    ret_sg, frame_sg = cap_sig.read()
                    if not ret_sg or frame_sg is None:
                        continue
                    ev_buf = capture_violation_evidence(
                        frame=frame_sg,
                        vehicle_bbox=sg.vehicle_bbox,
                        head_bbox=signal_roi if signal_roi and len(signal_roi) == 4 else None,
                        label_text=f"{sg.track_code} RED LIGHT ({sg.red_duration_sec:.1f}s)",
                    )
                    clip_res = extract_context_clip(video_path, sg.crossing_timestamp_sec)
                    captured_signal_violations.append((sg, ev_buf, clip_res))
            finally:
                cap_sig.release()

        # Pass 8: Central Vehicle Intelligence Correlation & Conflict Resolution
        associated_vehicles = associate_vehicles(
            tracks=valid_tracks,
            camera_code="CAM",
            plates=plate_results,
            track_speeds=track_speeds,
        )
        raw_unified: List[UnifiedViolationEvent] = []
        for cv_item in captured_violations:
            c = cv_item.candidate
            raw_unified.append(
                UnifiedViolationEvent(
                    track_code=c.track_code,
                    occupant_code=c.occupant_code,
                    violation_type=c.violation_type,
                    frame_number=c.best_frame_number,
                    timestamp_sec=c.best_timestamp_sec,
                    confidence=c.mean_confidence,
                    model_version="helmet_v1",
                    evidence=cv_item.evidence,
                )
            )
        for cv_item in captured_sb_violations:
            c = cv_item.candidate
            raw_unified.append(
                UnifiedViolationEvent(
                    track_code=c.track_code,
                    occupant_code=c.occupant_code,
                    violation_type=c.violation_type,
                    frame_number=c.best_frame_number,
                    timestamp_sec=c.best_timestamp_sec,
                    confidence=c.mean_confidence,
                    model_version="seatbelt_v1",
                    evidence=cv_item.evidence,
                )
            )
        for sc, ev_buf in captured_speed_violations:
            raw_unified.append(
                UnifiedViolationEvent(
                    track_code=sc.track_code,
                    occupant_code=None,
                    violation_type="overspeeding",
                    frame_number=sc.peak_frame_number,
                    timestamp_sec=sc.peak_timestamp_sec,
                    confidence=0.95,
                    estimated_speed_kmph=sc.estimated_speed_kmph,
                    model_version="homography_speed_v1",
                    evidence=ev_buf,
                )
            )
        for bc, ev_buf, clip_res in captured_behavior_violations:
            raw_unified.append(
                UnifiedViolationEvent(
                    track_code=bc.track_code,
                    occupant_code=None,
                    violation_type=bc.violation_type,
                    frame_number=bc.event_frame,
                    timestamp_sec=bc.event_timestamp_sec,
                    confidence=bc.confidence,
                    model_version="trajectory_behavior_v1",
                    evidence=ev_buf,
                    clip=clip_res,
                )
            )
        for sg, ev_buf, clip_res in captured_signal_violations:
            raw_unified.append(
                UnifiedViolationEvent(
                    track_code=sg.track_code,
                    occupant_code=None,
                    violation_type="red_light_jump",
                    frame_number=sg.crossing_frame,
                    timestamp_sec=sg.crossing_timestamp_sec,
                    confidence=sg.confidence,
                    model_version="signal_stopline_v1",
                    evidence=ev_buf,
                    clip=clip_res,
                )
            )

        red_frames = {f for f, (st, _d) in signal_timeline.items() if st == "red"}
        correlator = EventCorrelator(red_light_active_frames=red_frames)
        intel_records, _resolved = correlator.correlate(
            vehicles=associated_vehicles,
            occupants=list(associator.occupants.values()) + list(sb_associator.occupants.values()),
            raw_events=raw_unified,
        )

        return InferenceResult(
            detections=all_detections,
            tracks=valid_tracks,
            counting_events=counter.events,
            occupants=list(associator.occupants.values()),
            violations=captured_violations,
            seatbelt_occupants=list(sb_associator.occupants.values()),
            seatbelt_violations=captured_sb_violations,
            plates=plate_results,
            track_speeds=track_speeds,
            obs_ground=obs_ground,
            speed_violations=captured_speed_violations,
            behavior_violations=captured_behavior_violations,
            signal_violations=captured_signal_violations,
            intelligence_records=intel_records,
            annotated_video_path=out_path,
            total_frames_processed=frame_idx,
            model_version=model_version,
        )
