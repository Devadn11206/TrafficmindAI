"""Evaluate model_weights/vehicle_best.pt per-class mAP50 and RTX 3050 FP16 VRAM/speed."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> int:
    import torch
    from ultralytics import YOLO

    weights = ROOT_DIR / "model_weights" / "vehicle_best.pt"
    if not weights.is_file():
        print(f"Missing {weights}. Run train_vehicle.py first.")
        return 1

    data_yaml = ROOT_DIR / "model_training" / "vehicle" / "dataset.yaml"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))

    if data_yaml.is_file():
        metrics = model.val(data=str(data_yaml), split="test", device=device)
        print(f"\nOverall -> mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
        names = model.names or {}
        for idx, ap50 in enumerate(getattr(metrics.box, "ap50", [])):
            cls_name = names.get(idx, str(idx))
            print(f"  Class [{idx}] {cls_name:<15} -> AP50: {float(ap50):.4f}")

    # RTX 3050 FP16 speed & VRAM benchmark
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    model.predict(dummy, imgsz=640, device=device, half=(device != "cpu"), verbose=False)
    t0 = time.perf_counter()
    for _ in range(10):
        model.predict(dummy, imgsz=640, device=device, half=(device != "cpu"), verbose=False)
    avg_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2) if torch.cuda.is_available() else 0.0
    )
    print(f"\nRTX 3050 FP16 Benchmark -> {avg_ms:.1f} ms/frame ({1000.0/avg_ms:.1f} FPS) | Peak VRAM: {vram_mb:.1f} MB")
    return 1 if vram_mb > 2500.0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
