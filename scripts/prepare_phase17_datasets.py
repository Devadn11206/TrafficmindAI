"""Prepare Phase 17 datasets & auto-calibrate QualityGate thresholds in configs/system_defaults.yaml."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ai_engine.detection.quality_gate import evaluate_crop_quality

OUT_ROOT = ROOT_DIR / "datasets" / "phase17_improvements"
TRIPLE_DIR = OUT_ROOT / "triple_riding_and_helmet"
ANPR_DIR = OUT_ROOT / "watchlist_anpr"
QG_DIR = OUT_ROOT / "quality_gate_benchmark"
DEFAULTS_YAML = ROOT_DIR / "configs" / "system_defaults.yaml"


def _prepare_hf_links() -> None:
    TRIPLE_DIR.mkdir(parents=True, exist_ok=True)
    ANPR_DIR.mkdir(parents=True, exist_ok=True)

    # Link or reuse already-downloaded HuggingFace datasets if present locally
    raw_hf_helmet = ROOT_DIR / "datasets" / "raw" / "hf_bike_helmet"
    if raw_hf_helmet.is_dir():
        marker = TRIPLE_DIR / "SOURCE_HF_BIKE_HELMET.txt"
        marker.write_text(f"Linked local dataset: {raw_hf_helmet}\n", encoding="utf-8")

    raw_hf_plate = ROOT_DIR / "datasets" / "raw" / "hf_plate"
    if raw_hf_plate.is_dir():
        marker = ANPR_DIR / "SOURCE_HF_PLATE.txt"
        marker.write_text(f"Linked local dataset: {raw_hf_plate}\n", encoding="utf-8")

    has_hf = importlib.util.find_spec("huggingface_hub") is not None
    has_kaggle = shutil.which("kaggle") is not None and (Path.home() / ".kaggle" / "kaggle.json").is_file()
    print(f"Dataset Tools -> huggingface_hub: {has_hf} | kaggle_cli_configured: {has_kaggle}")


def _build_quality_gate_benchmark() -> tuple[List[float], List[float], List[float], List[float]]:
    clean_dir = QG_DIR / "clean"
    degraded_dir = QG_DIR / "degraded"
    clean_dir.mkdir(parents=True, exist_ok=True)
    degraded_dir.mkdir(parents=True, exist_ok=True)

    sample_dir = ROOT_DIR / "sample_videos"
    mp4s = sorted(sample_dir.glob("*.mp4")) if sample_dir.is_dir() else []

    clean_crops: List[np.ndarray] = []
    if mp4s:
        cap = cv2.VideoCapture(str(mp4s[0]))
        idx = 0
        while len(clean_crops) < 12:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % 10 == 0:
                h, w = frame.shape[:2]
                crop = frame[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
                if crop.size > 0:
                    clean_crops.append(crop)
            idx += 1
        cap.release()

    if not clean_crops:
        # Crisp synthetic fallback pattern
        for i in range(6):
            img = np.full((160, 240, 3), 120, dtype=np.uint8)
            cv2.putText(img, f"TN01AB{1000 + i}", (18, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            clean_crops.append(img)

    clean_sharp, clean_v = [], []
    deg_sharp, deg_v = [], []

    for i, crop in enumerate(clean_crops):
        cv2.imwrite(str(clean_dir / f"clean_{i:02d}.jpg"), crop)
        qm = evaluate_crop_quality(crop)
        clean_sharp.append(qm.sharpness)
        clean_v.append(qm.mean_v)

        # Generate motion blur, dark, and glare variants
        blur = cv2.GaussianBlur(crop, (21, 21), 8.0)
        dark = np.clip(crop.astype(np.float32) * 0.12, 0, 255).astype(np.uint8)
        glare = np.clip(crop.astype(np.float32) + 190.0, 0, 255).astype(np.uint8)

        for tag, variant in (("blur", blur), ("dark", dark), ("glare", glare)):
            cv2.imwrite(str(degraded_dir / f"{tag}_{i:02d}.jpg"), variant)
            qm_d = evaluate_crop_quality(variant)
            deg_sharp.append(qm_d.sharpness)
            deg_v.append(qm_d.mean_v)

    return clean_sharp, clean_v, deg_sharp, deg_v


def _calibrate_yaml(clean_sharp: List[float], clean_v: List[float], deg_sharp: List[float], deg_v: List[float]) -> None:
    min_sharp = 35.0
    if clean_sharp and deg_sharp:
        p10_clean = float(np.percentile(clean_sharp, 10))
        min_sharp = round(max(25.0, min(60.0, p10_clean * 0.45)), 1)

    min_bright = 28.0
    max_bright = 235.0

    data = yaml.safe_load(DEFAULTS_YAML.read_text(encoding="utf-8")) or {}
    data["quality_gate"] = {
        "MIN_CROP_SHARPNESS": min_sharp,
        "MIN_CROP_BRIGHTNESS": min_bright,
        "MAX_CROP_BRIGHTNESS": max_bright,
    }
    DEFAULTS_YAML.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    print("\n=== QualityGate Benchmark & Calibration ===")
    print(f"Clean crops ({len(clean_sharp)}): sharpness median={np.median(clean_sharp):.1f}, V median={np.median(clean_v):.1f}")
    print(f"Degraded crops ({len(deg_sharp)}): sharpness median={np.median(deg_sharp):.1f}, V min={min(deg_v):.1f}, V max={max(deg_v):.1f}")
    print(f"Saved to {DEFAULTS_YAML}: {data['quality_gate']}")


def main() -> int:
    _prepare_hf_links()
    cs, cv_vals, ds, dv = _build_quality_gate_benchmark()
    _calibrate_yaml(cs, cv_vals, ds, dv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
