"""Single-frame & batch-image sequential AI inference engine (4 GB VRAM safe)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ai_engine.config import get_ai_config
from ai_engine.detection.helmet_detector import HelmetDetector
from ai_engine.detection.plate_detector import PlateDetector
from ai_engine.detection.quality_gate import evaluate_crop_quality
from ai_engine.detection.rider_detector import detect_two_wheeler_occupants
from ai_engine.detection.seatbelt_detector import (
    SeatbeltDetector,
    extract_cabin_occupants,
    is_cabin_crop_visible,
)
from ai_engine.detection.traffic_light_detector import classify_signal_roi
from ai_engine.detection.vehicle_detector import VehicleDetection, VehicleDetector
from ai_engine.evidence.evidence_manager import EvidenceArtifact, EvidencePackageBuilder
from ai_engine.inference.model_registry import get_model_registry
from ai_engine.recognition.plate_ocr import PlateOCRRunner
from ai_engine.recognition.plate_validator import AggregatedPlateResult, PlateAggregator
from backend.app.schemas.enums import HelmetStatus, SeatbeltStatus, ViolationType

TWO_WHEELER_CLASSES = {"motorcycle", "scooter"}
FOUR_WHEELER_CLASSES = {"car", "van"}


@dataclass
class ImageOccupantRecord:
    track_code: str
    occupant_code: str
    role: str
    helmet_status: str
    helmet_confidence: Optional[float]
    seatbelt_status: str
    seatbelt_confidence: Optional[float]
    head_bbox: Optional[List[float]] = None


@dataclass
class ImageViolationRecord:
    track_code: str
    occupant_code: Optional[str]
    violation_type: str
    confidence: float
    frame_number: int
    registration_number: Optional[str]
    vehicle_bbox: List[float]
    artifacts: List[EvidenceArtifact] = field(default_factory=list)


@dataclass
class ImageVehicleRecord:
    track_code: str
    vehicle_class: str
    confidence: float
    bbox: List[float]
    estimated_speed_kmph: Optional[float] = None


@dataclass
class ImageAnalysisResult:
    width: int
    height: int
    annotated_image_jpg: bytes
    vehicles: List[ImageVehicleRecord] = field(default_factory=list)
    occupants: List[ImageOccupantRecord] = field(default_factory=list)
    plates: List[AggregatedPlateResult] = field(default_factory=list)
    violations: List[ImageViolationRecord] = field(default_factory=list)
    signal_state: str = "unknown"
    temporal_modules_note: str = (
        "Single-frame image analysis: speed & trajectory kinematics skipped (N/A)."
    )


_CACHED_OCR_RUNNER: Optional[PlateOCRRunner] = None


def _get_cached_ocr_runner() -> PlateOCRRunner:
    global _CACHED_OCR_RUNNER
    if _CACHED_OCR_RUNNER is None:
        _CACHED_OCR_RUNNER = PlateOCRRunner()
    return _CACHED_OCR_RUNNER


class ImageInferenceEngine:
    """Runs all single-frame compatible AI modules sequentially on a BGR image."""

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        filename: str = "image.jpg",
        camera_code: str = "CAM_001",
        intersection_code: str = "INT_001",
        signal_roi: Optional[List[int]] = None,
        signal_orientation: str = "vertical",
        stop_lines: Optional[List[List[float]]] = None,
        event_timestamp_utc: Optional[datetime] = None,
        progress_cb: Optional[Any] = None,
    ) -> ImageAnalysisResult:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image provided to ImageInferenceEngine.")

        h, w = image_bgr.shape[:2]
        ts_utc = event_timestamp_utc or datetime.now(timezone.utc)
        ai_cfg = get_ai_config()
        device = ai_cfg.get_torch_device()
        registry = get_model_registry()

        # 1. Vehicle Detection
        if progress_cb:
            progress_cb(25.0, "vehicle_detection")
        veh_model = registry.load_vehicle_detector()
        veh_detector = VehicleDetector(
            model=veh_model,
            device=device,
            conf_threshold=ai_cfg.conf_threshold_vehicle,
            imgsz=ai_cfg.default_imgsz,
            use_fp16=ai_cfg.use_fp16,
        )
        raw_dets: List[VehicleDetection] = veh_detector.predict_frame(image_bgr, frame_number=1)
        vehicles: List[ImageVehicleRecord] = []
        for idx, d in enumerate(raw_dets, start=1):
            vehicles.append(
                ImageVehicleRecord(
                    track_code=f"VEH_{idx:03d}",
                    vehicle_class=d.vehicle_class,
                    confidence=round(float(d.confidence), 4),
                    bbox=list(d.bbox),
                    estimated_speed_kmph=None,
                )
            )
        registry.unload_all()

        # 2. Traffic Signal State Inspection (optional ROI)
        signal_state = "unknown"
        if signal_roi and len(signal_roi) == 4:
            sig_reading = classify_signal_roi(image_bgr, signal_roi, orientation=signal_orientation)
            signal_state = sig_reading.state

        # 3. Two-Wheeler Helmet & Triple-Riding
        if progress_cb:
            progress_cb(45.0, "helmet_and_seatbelt")
        occupants: List[ImageOccupantRecord] = []
        raw_violations: List[Tuple[ImageVehicleRecord, Optional[str], str, float, Optional[List[float]]]] = []

        two_wheelers = [v for v in vehicles if v.vehicle_class in TWO_WHEELER_CLASSES]
        if two_wheelers:
            try:
                helmet_model = registry.load_helmet_detector()
                helmet_det = HelmetDetector(
                    model=helmet_model,
                    device=device,
                    conf_threshold=ai_cfg.conf_threshold_vehicle,
                    use_fp16=ai_cfg.use_fp16,
                )
            except Exception:
                helmet_det = None

            for v in two_wheelers:
                rider_crops = detect_two_wheeler_occupants(image_bgr, v.bbox)
                for r_idx, rc in enumerate(rider_crops, start=1):
                    occ_code = f"OCC_{r_idx:03d}"
                    h_status = HelmetStatus.UNCERTAIN.value
                    h_conf = 0.0
                    if helmet_det is not None:
                        pred = helmet_det.predict_crop(
                            rc.image, crop_offset_xy=(rc.crop_bbox[0], rc.crop_bbox[1])
                        )
                        h_status = pred.status
                        h_conf = float(pred.confidence)
                    occupants.append(
                        ImageOccupantRecord(
                            track_code=v.track_code,
                            occupant_code=occ_code,
                            role=rc.role,
                            helmet_status=h_status,
                            helmet_confidence=round(h_conf, 4) if h_conf > 0 else None,
                            seatbelt_status=SeatbeltStatus.NOT_APPLICABLE.value,
                            seatbelt_confidence=None,
                            head_bbox=[float(x) for x in rc.crop_bbox],
                        )
                    )
                    if h_status == HelmetStatus.NOT_WORN.value and h_conf >= 0.50:
                        vtype = (
                            ViolationType.NO_HELMET.value
                            if rc.role == "rider"
                            else "passenger_no_helmet"
                        )
                        raw_violations.append((v, occ_code, vtype, h_conf, [float(x) for x in rc.crop_bbox]))

                if len(rider_crops) >= 3:
                    raw_violations.append(
                        (v, None, ViolationType.TRIPLE_RIDING.value, 0.80, v.bbox)
                    )
            registry.unload_all()

        # 4. Four-Wheeler Seatbelt & Cabin QualityGate
        four_wheelers = [v for v in vehicles if v.vehicle_class in FOUR_WHEELER_CLASSES]
        if four_wheelers:
            try:
                sb_model = registry.load_seatbelt_detector()
                sb_det = SeatbeltDetector(
                    model=sb_model,
                    device=device,
                    conf_threshold=0.60,
                    use_fp16=ai_cfg.use_fp16,
                )
            except Exception:
                sb_det = None

            for v in four_wheelers:
                cabin_crops = extract_cabin_occupants(image_bgr, v.bbox)
                for c_idx, cc in enumerate(cabin_crops, start=1):
                    occ_code = f"OCC_{c_idx:03d}"
                    s_status = SeatbeltStatus.UNCERTAIN.value
                    s_conf = 0.0
                    # Skip seatbelt classification if a foreground vehicle (e.g. motorcycle) occludes the windshield
                    cx1, cy1, cx2, cy2 = cc.crop_bbox
                    c_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
                    occluded = False
                    for other in vehicles:
                        if other.track_code == v.track_code:
                            continue
                        ox1, oy1, ox2, oy2 = other.bbox
                        ix1, iy1 = max(cx1, ox1), max(cy1, oy1)
                        ix2, iy2 = min(cx2, ox2), min(cy2, oy2)
                        if ix2 > ix1 and iy2 > iy1:
                            if ((ix2 - ix1) * (iy2 - iy1)) / c_area >= 0.25:
                                occluded = True
                                break
                    qm = evaluate_crop_quality(cc.image)
                    if not occluded and qm.is_acceptable and is_cabin_crop_visible(cc.image) and sb_det is not None:
                        pred = sb_det.predict_crop(cc.image, cc.crop_bbox)
                        s_status = pred.status
                        s_conf = float(pred.confidence)
                    occupants.append(
                        ImageOccupantRecord(
                            track_code=v.track_code,
                            occupant_code=occ_code,
                            role=cc.role,
                            helmet_status=HelmetStatus.NOT_APPLICABLE.value,
                            helmet_confidence=None,
                            seatbelt_status=s_status,
                            seatbelt_confidence=round(s_conf, 4) if s_conf > 0 else None,
                            head_bbox=[float(x) for x in cc.crop_bbox],
                        )
                    )
                    if s_status == SeatbeltStatus.NOT_WORN.value and s_conf >= 0.70:
                        vtype = (
                            ViolationType.NO_SEATBELT.value
                            if cc.role == "driver"
                            else "passenger_no_seatbelt"
                        )
                        raw_violations.append((v, occ_code, vtype, s_conf, [float(x) for x in cc.crop_bbox]))
            registry.unload_all()

        # 5. ANPR (Plate Detection + QualityGate + PaddleOCR)
        if progress_cb:
            progress_cb(70.0, "anpr_ocr")
        plates_by_track: Dict[str, AggregatedPlateResult] = {}
        plate_crops_by_track: Dict[str, np.ndarray] = {}
        if vehicles:
            plate_agg = PlateAggregator(conf_threshold_ocr=0.70)
            try:
                plate_model = registry.load_plate_detector()
                plate_det = PlateDetector(
                    model=plate_model,
                    device=device,
                    conf_threshold=ai_cfg.conf_threshold_plate,
                    use_fp16=ai_cfg.use_fp16,
                )
            except Exception:
                plate_det = None

            ocr_runner = _get_cached_ocr_runner()
            for v in vehicles:
                if plate_det is None:
                    continue
                pc = plate_det.detect_in_vehicle(image_bgr, v.bbox)
                if pc is not None:
                    qm = evaluate_crop_quality(pc.crop_img, min_sharpness=25.0)
                    if qm.is_acceptable:
                        ocr_res = ocr_runner.read_plate(pc.crop_img)
                        plate_agg.record(
                            track_code=v.track_code,
                            raw_text=ocr_res.raw_text,
                            ocr_confidence=ocr_res.confidence,
                            plate_crop=pc.crop_img,
                            sharpness=qm.sharpness,
                        )
                        plate_crops_by_track[v.track_code] = pc.crop_img
                agg_res = plate_agg.finalize_track(v.track_code)
                if agg_res.plate_status != "unreadable" or v.track_code in plate_crops_by_track:
                    plates_by_track[v.track_code] = agg_res
            registry.unload_all()

        # 6. Static Red-Light Stop-Line Check (only when signal is strictly RED)
        if signal_state == "red" and stop_lines:
            for sl in stop_lines:
                if len(sl) == 4:
                    sl_y = (sl[1] + sl[3]) / 2.0
                    for v in vehicles:
                        if v.bbox[3] > sl_y + 8.0:
                            raw_violations.append(
                                (v, None, ViolationType.RED_LIGHT_JUMP.value, 0.85, v.bbox)
                            )

        # 7. Build Evidence Packages (no video_clip for still images) & Render Annotated JPEG
        violations: List[ImageViolationRecord] = []
        for v, occ_code, vtype, conf, roi_bbox in raw_violations:
            p_res = plates_by_track.get(v.track_code)
            reg_num = (
                p_res.normalized_text
                if p_res and p_res.plate_status in {"recognized", "partial"}
                else None
            )
            artifacts = EvidencePackageBuilder.build(
                frame=image_bgr,
                vehicle_bbox=v.bbox,
                violation_type=vtype,
                track_code=v.track_code,
                frame_number=1,
                event_timestamp_utc=ts_utc,
                camera_code=camera_code,
                intersection_code=intersection_code,
                video_filename=filename,
                model_version="image_analyzer_v1",
                confidence=conf,
                head_or_roi_bbox=roi_bbox,
                plate_crop_img=plate_crops_by_track.get(v.track_code),
                source_video_path=None,
            )
            violations.append(
                ImageViolationRecord(
                    track_code=v.track_code,
                    occupant_code=occ_code,
                    violation_type=vtype,
                    confidence=round(conf, 4),
                    frame_number=1,
                    registration_number=reg_num,
                    vehicle_bbox=v.bbox,
                    artifacts=artifacts,
                )
            )

        annotated = self._render_annotated_image(
            image_bgr=image_bgr,
            vehicles=vehicles,
            plates_by_track=plates_by_track,
            violations=violations,
            signal_state=signal_state,
        )
        ok, jpg_buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            raise RuntimeError("Failed to encode annotated JPEG image.")

        return ImageAnalysisResult(
            width=w,
            height=h,
            annotated_image_jpg=jpg_buf.tobytes(),
            vehicles=vehicles,
            occupants=occupants,
            plates=list(plates_by_track.values()),
            violations=violations,
            signal_state=signal_state,
        )

    @staticmethod
    def _render_annotated_image(
        image_bgr: np.ndarray,
        vehicles: List[ImageVehicleRecord],
        plates_by_track: Dict[str, AggregatedPlateResult],
        violations: List[ImageViolationRecord],
        signal_state: str,
    ) -> np.ndarray:
        canvas = image_bgr.copy()
        vio_by_track: Dict[str, List[str]] = {}
        for vio in violations:
            vio_by_track.setdefault(vio.track_code, []).append(vio.violation_type.upper())

        for v in vehicles:
            x1, y1, x2, y2 = [int(c) for c in v.bbox]
            has_vio = v.track_code in vio_by_track
            color = (38, 38, 220) if has_vio else (235, 99, 37)  # Red for violation, Blue normal
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            p_res = plates_by_track.get(v.track_code)
            plate_tag = f" | {p_res.normalized_text}" if p_res and p_res.normalized_text else ""
            vio_tag = f" | {','.join(vio_by_track[v.track_code])}" if has_vio else ""
            label = f"{v.track_code} {v.vehicle_class.upper()} {v.confidence:.2f}{plate_tag}{vio_tag}"

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_bottom = y1 if y1 >= 44 + th + 10 else min(y2, 44 + th + 10)
            label_top = max(0, label_bottom - th - 10)
            cv2.rectangle(canvas, (x1, label_top), (x1 + tw + 8, label_bottom), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, label_bottom - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        hud = f"VEHICLES: {len(vehicles)} | VIOLATIONS: {len(violations)} | SIGNAL: {signal_state.upper()}"
        cv2.rectangle(canvas, (10, 10), (460, 38), (15, 23, 42), -1)
        cv2.putText(canvas, hud, (18, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas
