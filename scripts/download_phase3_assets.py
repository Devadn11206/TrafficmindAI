"""Download pretrained vehicle detection weights and sample traffic videos for Phase 3."""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_WEIGHTS_DIR = ROOT_DIR / "model_weights"
SAMPLE_VIDEOS_DIR = ROOT_DIR / "sample_videos"


def ensure_dirs() -> None:
    MODEL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)


def download_weights() -> Path:
    from huggingface_hub import HfApi, hf_hub_download
    from ultralytics import YOLO

    # 1. Base Model: yolo26s.pt
    yolo26_dest = MODEL_WEIGHTS_DIR / "yolo26s.pt"
    if not yolo26_dest.exists():
        print("Downloading base model yolo26s.pt...")
        try:
            cached = hf_hub_download(repo_id="Ultralytics/YOLO26", filename="yolo26s.pt")
            shutil.copy2(cached, yolo26_dest)
            print(f"Saved {yolo26_dest}")
        except Exception as exc:
            print(f"HF download for yolo26s.pt failed ({exc}), trying ultralytics.YOLO('yolo26s.pt')...")
            try:
                _ = YOLO("yolo26s.pt")
                if Path("yolo26s.pt").exists():
                    shutil.move("yolo26s.pt", yolo26_dest)
            except Exception as exc2:
                print(f"Fallback yolo26s.pt failed: {exc2}")

    # 2. Fine-grained Traffic Model: Perception365/VehicleNet-Y26s -> vehicle_best.pt
    vehicle_best_dest = MODEL_WEIGHTS_DIR / "vehicle_best.pt"
    if not vehicle_best_dest.exists():
        print("Locating checkpoint in Perception365/VehicleNet-Y26s...")
        try:
            api = HfApi()
            files = api.list_repo_files("Perception365/VehicleNet-Y26s")
            pt_files = [f for f in files if f.endswith(".pt")]
            if pt_files:
                target_pt = pt_files[0]
                print(f"Downloading {target_pt} from Perception365/VehicleNet-Y26s...")
                cached = hf_hub_download(repo_id="Perception365/VehicleNet-Y26s", filename=target_pt)
                shutil.copy2(cached, vehicle_best_dest)
                print(f"Saved {vehicle_best_dest}")
            else:
                print("No .pt file found in Perception365/VehicleNet-Y26s.")
        except Exception as exc:
            print(f"Could not download Perception365/VehicleNet-Y26s: {exc}")

    if vehicle_best_dest.exists():
        return vehicle_best_dest
    if yolo26_dest.exists():
        return yolo26_dest
    raise RuntimeError("Failed to download any vehicle detection weights.")


def _generate_fallback_video(path: Path, width: int = 960, height: int = 540, fps: float = 20.0, frames: int = 80) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for i in range(frames):
            frame = np.full((height, width, 3), (45, 50, 55), dtype=np.uint8)
            # Road markings
            cv2.line(frame, (0, 270), (width, 270), (200, 200, 200), 2)
            # Moving vehicle-like rectangles
            x1 = (i * 10) % (width - 120)
            cv2.rectangle(frame, (x1, 180), (x1 + 110, 240), (30, 140, 220), -1)
            x2 = width - 140 - ((i * 8) % (width - 140))
            cv2.rectangle(frame, (x2, 300), (x2 + 120, 365), (60, 180, 90), -1)
            cv2.putText(frame, f"TRAFFICMIND SAMPLE FRAME {i}", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()


def download_sample_videos() -> None:
    samples = [
        (
            SAMPLE_VIDEOS_DIR / "intersection_sample_1.mp4",
            "https://github.com/ultralytics/assets/releases/download/v0.0.0/traffic.mp4",
        ),
        (
            SAMPLE_VIDEOS_DIR / "traffic_sample_2.mp4",
            "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4",
        ),
    ]
    for dest, url in samples:
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"Sample video already exists: {dest.name}")
            continue
        try:
            print(f"Downloading {dest.name} from {url}...")
            req = urllib.request.Request(url, headers={"User-Agent": "TRAFFICMIND-AI/1.0"})
            with urllib.request.urlopen(req, timeout=25) as resp, dest.open("wb") as out:
                out.write(resp.read())
            if dest.stat().st_size <= 100_000:
                raise ValueError("Downloaded file too small")
            print(f"Downloaded {dest.name} ({dest.stat().st_size} bytes)")
        except Exception as exc:
            print(f"Download failed for {dest.name} ({exc}); generating OpenCV fallback...")
            _generate_fallback_video(dest)
            print(f"Generated fallback {dest.name} ({dest.stat().st_size} bytes)")


def update_env_model_path(rel_model_path: str) -> None:
    for env_name in (".env", ".env.example"):
        env_path = ROOT_DIR / env_name
        if not env_path.exists():
            continue
        lines = env_path.read_text(encoding="utf-8").splitlines()
        updated = False
        new_lines = []
        for line in lines:
            if line.startswith("VEHICLE_MODEL_PATH="):
                new_lines.append(f"VEHICLE_MODEL_PATH={rel_model_path}")
                updated = True
            else:
                new_lines.append(line)
        if not updated:
            new_lines.append(f"VEHICLE_MODEL_PATH={rel_model_path}")
        env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"Updated .env and .env.example with VEHICLE_MODEL_PATH={rel_model_path}")


def verify_cuda_inference(model_path: Path) -> None:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    print(f"Loaded {model_path.name} | Classes: {model.names}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _ = model.predict(dummy, imgsz=640, device=device, half=(device != "cpu"), verbose=False)
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
        print(f"CUDA inference OK on {torch.cuda.get_device_name(0)} | VRAM allocated: {alloc_mb:.1f} MB")
    else:
        print("CPU inference OK (CUDA not available)")


def main() -> int:
    ensure_dirs()
    selected_model = download_weights()
    rel_path = selected_model.relative_to(ROOT_DIR).as_posix()
    update_env_model_path(rel_path)
    download_sample_videos()
    verify_cuda_inference(selected_model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
