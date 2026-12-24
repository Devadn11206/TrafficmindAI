"""Phase 3 Assets, Weights, Sample Videos, and GPU Inference Verification Script."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_env(env_path: Path) -> Dict[str, str]:
    env_vars: Dict[str, str] = {}
    if not env_path.is_file():
        return env_vars
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env_vars[k.strip()] = v.strip()
    return env_vars


def check_model_weights(env: Dict[str, str]) -> Tuple[bool, str, Path | None]:
    rel_path = env.get("VEHICLE_MODEL_PATH", "model_weights/yolo26s.pt")
    model_path = ROOT_DIR / rel_path
    if not model_path.is_file():
        return False, f"Configured VEHICLE_MODEL_PATH not found: {model_path}", None

    size_mb = model_path.stat().st_size / (1024**2)
    if size_mb <= 5.0:
        return False, f"{model_path.name} too small ({size_mb:.2f} MB <= 5 MB)", None

    return True, f"{rel_path} ({size_mb:.2f} MB)", model_path


def check_yolo_and_cuda(model_path: Path | None) -> Tuple[bool, str, bool, str]:
    if model_path is None:
        return False, "Skipped (no model)", False, "Skipped (no model)"

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        return False, f"Import error: {exc}", False, f"Import error: {exc}"

    try:
        model = YOLO(str(model_path))
        task_ok = getattr(model, "task", None) == "detect"
        names = getattr(model, "names", {})
        ckpt_msg = f"task={model.task} | {len(names)} classes | sample={dict(list(names.items())[:5])}"
        if not task_ok:
            return False, f"Expected task='detect', got {model.task}", False, "Skipped"
    except Exception as exc:
        return False, f"Failed to load YOLO checkpoint: {exc}", False, "Skipped"

    if not torch.cuda.is_available():
        return True, ckpt_msg, False, "CUDA is NOT available"

    try:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(0)
        gpu_name = torch.cuda.get_device_name(0)
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = model.predict(dummy, imgsz=640, device="cuda:0", half=True, verbose=False)
        peak_mb = torch.cuda.max_memory_allocated(0) / (1024**2)
        if peak_mb > 2048.0:
            return True, ckpt_msg, False, f"{gpu_name} | Peak VRAM {peak_mb:.1f} MB > 2048 MB limit"
        return True, ckpt_msg, True, f"{gpu_name} | FP16 640x640 OK | Peak VRAM: {peak_mb:.1f} MB"
    except Exception as exc:
        return True, ckpt_msg, False, f"CUDA inference failed: {exc}"


def check_sample_videos() -> Tuple[bool, str]:
    sample_dir = ROOT_DIR / "sample_videos"
    if not sample_dir.is_dir():
        return False, "sample_videos/ directory missing"

    mp4s = sorted(sample_dir.glob("*.mp4"))
    if not mp4s:
        return False, "No .mp4 files found in sample_videos/"

    details: List[str] = []
    for p in mp4s:
        cap = cv2.VideoCapture(str(p))
        try:
            if not cap.isOpened():
                return False, f"Cannot open {p.name}"
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if w <= 0 or h <= 0 or frames <= 0:
                return False, f"Invalid stream in {p.name}"
            details.append(f"{p.name} ({w}x{h}, {fps:.1f}fps, {frames}f)")
        finally:
            cap.release()

    return True, "; ".join(details)


def check_ffmpeg() -> Tuple[bool, str]:
    exe = shutil.which("ffmpeg")
    if not exe:
        return False, "ffmpeg not found in PATH"
    res = subprocess.run([exe, "-version"], capture_output=True, text=True, check=False)
    first_line = (res.stdout or res.stderr).strip().splitlines()[0]
    return res.returncode == 0, first_line


def main() -> int:
    env = _load_env(ROOT_DIR / ".env")
    w_ok, w_msg, model_path = check_model_weights(env)
    c_ok, c_msg, g_ok, g_msg = check_yolo_and_cuda(model_path)
    v_ok, v_msg = check_sample_videos()
    f_ok, f_msg = check_ffmpeg()

    results = [
        ("1. Model Weights (.env)", w_ok, w_msg),
        ("2. YOLO Checkpoint & Classes", c_ok, c_msg),
        ("3. RTX 3050 CUDA & FP16", g_ok, g_msg),
        ("4. Sample Videos", v_ok, v_msg),
        ("5. FFmpeg H.264 CLI", f_ok, f_msg),
    ]

    print("=" * 78)
    print("TRAFFICMIND AI — Phase 3 Assets & GPU Verification Report")
    print("=" * 78)
    all_passed = True
    for name, ok, detail in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_passed = False
        print(f"[{status}] {name:<28} -> {detail}")
    print("=" * 78)
    if all_passed:
        print("RESULT: ALL PHASE 3 ASSETS & GPU CHECKS PASSED.")
        return 0
    print("RESULT: SOME CHECKS FAILED.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
