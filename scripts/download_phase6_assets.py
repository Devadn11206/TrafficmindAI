"""Download pretrained seatbelt detection weights and sample car video for Phase 6."""

from __future__ import annotations

import shutil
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


def download_seatbelt_weights() -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    dest = MODEL_WEIGHTS_DIR / "seatbelt_best.pt"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Seatbelt weights already exist: {dest}")
        return dest

    api = HfApi()
    for repo in ("RISEF/yolov11s-seatbelt",):
        try:
            files = api.list_repo_files(repo)
            pt_files = [f for f in files if f.endswith(".pt")]
            if pt_files:
                print(f"Downloading {pt_files[0]} from {repo}...")
                cached = hf_hub_download(repo_id=repo, filename=pt_files[0])
                shutil.copy2(cached, dest)
                print(f"Saved {dest}")
                return dest
        except Exception as exc:
            print(f"Skipping {repo}: {exc}")

    try:
        for m in api.list_models(search="seatbelt yolo", limit=10):
            try:
                files = api.list_repo_files(m.id)
                pt_files = [f for f in files if f.endswith(".pt")]
                if pt_files:
                    print(f"Downloading {pt_files[0]} from {m.id}...")
                    cached = hf_hub_download(repo_id=m.id, filename=pt_files[0])
                    shutil.copy2(cached, dest)
                    print(f"Saved {dest}")
                    return dest
            except Exception:
                continue
    except Exception as exc:
        print(f"HF search failed: {exc}")

    fallback = MODEL_WEIGHTS_DIR / "yolo26s.pt"
    if fallback.exists():
        shutil.copy2(fallback, dest)
        print(f"Used fallback {fallback.name} -> {dest}")
        return dest
    raise RuntimeError("Could not download or locate seatbelt weights.")


def _generate_car_fallback(path: Path, width: int = 960, height: int = 540, fps: float = 15.0, frames: int = 60) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for i in range(frames):
            frame = np.full((height, width, 3), (45, 50, 55), dtype=np.uint8)
            cv2.line(frame, (0, 360), (width, 360), (200, 200, 200), 2)
            x = (i * 10) % (width - 180)
            cv2.rectangle(frame, (x, 210), (x + 160, 340), (30, 110, 200), -1)
            cv2.putText(frame, f"CAR SEATBELT SAMPLE {i}", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()


def download_sample_video() -> None:
    dest = SAMPLE_VIDEOS_DIR / "car_seatbelt_sample.mp4"
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Sample video already exists: {dest.name}")
        return
    url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/car-detection.mp4"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "TRAFFICMIND-AI/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp, dest.open("wb") as out:
            out.write(resp.read())
        if dest.stat().st_size <= 100_000:
            raise ValueError("File too small")
        print(f"Downloaded {dest.name} ({dest.stat().st_size} bytes)")
    except Exception as exc:
        print(f"Download failed ({exc}); generating OpenCV fallback...")
        _generate_car_fallback(dest)
        print(f"Generated {dest.name} ({dest.stat().st_size} bytes)")


def update_env() -> None:
    updates = {
        "SEATBELT_MODEL_PATH": "model_weights/seatbelt_best.pt",
        "CONF_THRESHOLD_SEATBELT": "0.60",
        "MIN_SEATBELT_VIOLATION_FRAMES": "3",
        "DRIVER_SIDE": "right",
    }
    for env_name in (".env", ".env.example"):
        env_path = ROOT_DIR / env_name
        if not env_path.exists():
            continue
        lines = env_path.read_text(encoding="utf-8").splitlines()
        seen = set()
        new_lines = []
        for line in lines:
            key = line.split("=", 1)[0].strip() if "=" in line else ""
            if key in updates:
                new_lines.append(f"{key}={updates[key]}")
                seen.add(key)
            else:
                new_lines.append(line)
        for k, v in updates.items():
            if k not in seen:
                new_lines.append(f"{k}={v}")
        env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print("Updated .env and .env.example with Phase 6 seatbelt settings.")


def verify_cuda_inference(model_path: Path) -> None:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    print(f"Loaded {model_path.name} | Task: {model.task} | Classes: {model.names}")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    _ = model.predict(dummy, imgsz=320, device=device, half=(device != "cpu"), verbose=False)
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
        print(f"CUDA seatbelt inference OK on {torch.cuda.get_device_name(0)} | VRAM: {alloc_mb:.1f} MB")


def main() -> int:
    ensure_dirs()
    model_path = download_seatbelt_weights()
    download_sample_video()
    update_env()
    verify_cuda_inference(model_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
