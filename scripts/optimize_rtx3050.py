"""Local RTX 3050 FP16 ONNX/TensorRT export and sequential VRAM benchmark."""

from __future__ import annotations

import gc
import importlib.util
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _export_and_benchmark(pt_path: Path, has_onnx: bool, has_trt: bool) -> Tuple[str, str, float, float, float, float]:
    import torch
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_half = device == "cuda"
    model = YOLO(str(pt_path))
    imgsz = 640

    # Export FP16 ONNX alongside .pt only if onnx is installed (avoids Ultralytics AutoUpdate pip hang)
    onnx_path = pt_path.with_suffix(".onnx")
    if has_onnx and not onnx_path.is_file():
        try:
            model.export(format="onnx", half=use_half, imgsz=imgsz, simplify=True, device=0 if use_half else "cpu")
        except Exception as exc:
            print(f"[WARN] ONNX export failed for {pt_path.name}: {exc}")

    # Optional TensorRT .engine if tensorrt is installed
    if has_trt and use_half:
        eng_path = pt_path.with_suffix(".engine")
        if not eng_path.is_file():
            try:
                model.export(format="engine", half=True, imgsz=imgsz, device=0)
            except Exception as exc:
                print(f"[WARN] TensorRT export failed for {pt_path.name}: {exc}")

    # Benchmark .pt with FP16 on CUDA (or CPU)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    t_warm0 = time.perf_counter()
    model.predict(dummy, imgsz=imgsz, device=device, half=use_half, verbose=False)
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0

    runs = 10
    t0 = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy, imgsz=imgsz, device=device, half=use_half, verbose=False)
    avg_ms = ((time.perf_counter() - t0) / runs) * 1000.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 ** 2) if torch.cuda.is_available() else 0.0
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    runtime_avail = "ONNX+PT" if onnx_path.is_file() else "PT"
    return (pt_path.name, runtime_avail, warmup_ms, avg_ms, fps, peak_vram_mb)


def main() -> int:
    weights_dir = ROOT_DIR / "model_weights"
    candidates: List[Path] = []
    for name in ("vehicle_best.pt", "yolo26s.pt", "helmet_best.pt", "seatbelt_best.pt", "plate_best.pt"):
        p = weights_dir / name
        if p.is_file():
            candidates.append(p)

    if not candidates:
        print("No .pt weights found in model_weights/.")
        return 1

    has_onnx = importlib.util.find_spec("onnx") is not None
    has_trt = importlib.util.find_spec("tensorrt") is not None
    print(f"RTX 3050 Optimizer | ONNX: {has_onnx} | TensorRT: {has_trt} | Checkpoints: {len(candidates)}")
    print("-" * 86)
    print(f"{'Model':<18} {'Export':<10} {'Warmup(ms)':>12} {'Infer(ms)':>12} {'Eff FPS':>10} {'PeakVRAM(MB)':>14}")
    print("-" * 86)

    max_vram = 0.0
    for pt in candidates:
        name, rt, warm, avg, fps, vram = _export_and_benchmark(pt, has_onnx, has_trt)
        max_vram = max(max_vram, vram)
        print(f"{name:<18} {rt:<10} {warm:>12.1f} {avg:>12.1f} {fps:>10.1f} {vram:>14.1f}")

    print("-" * 86)
    print(f"Peak Sequential VRAM: {max_vram:.1f} MB (Limit: 2500.0 MB)")
    return 1 if max_vram > 2500.0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
