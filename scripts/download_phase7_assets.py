"""Download pretrained license plate weights, pre-cache PaddleOCR, and create sample ANPR video."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_WEIGHTS_DIR = ROOT_DIR / "model_weights"
SAMPLE_VIDEOS_DIR = ROOT_DIR / "sample_videos"


def ensure_dirs() -> None:
    MODEL_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)


def download_plate_weights() -> Path:
    from huggingface_hub import HfApi, hf_hub_download

    dest = MODEL_WEIGHTS_DIR / "plate_best.pt"
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Plate weights already exist: {dest}")
        return dest

    api = HfApi()
    for repo in ("morsetechlab/yolov11-license-plate-detection",):
        try:
            files = api.list_repo_files(repo)
            pt_files = [f for f in files if f.endswith(".pt")]
            preferred = next((f for f in pt_files if "v1s" in f or "v1n" in f), pt_files[0] if pt_files else None)
            if preferred:
                print(f"Downloading {preferred} from {repo}...")
                cached = hf_hub_download(repo_id=repo, filename=preferred)
                shutil.copy2(cached, dest)
                print(f"Saved {dest}")
                return dest
        except Exception as exc:
            print(f"Skipping {repo}: {exc}")

    try:
        for m in api.list_models(search="license plate yolo", limit=10):
            try:
                files = api.list_repo_files(m.id)
                pt_files = [f for f in files if f.endswith(".pt")]
                if pt_files:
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
    raise RuntimeError("Could not download or locate plate weights.")


def verify_paddleocr() -> None:
    from paddleocr import PaddleOCR

    ocr = PaddleOCR(use_textline_orientation=True, lang="en")
    img = np.full((80, 260, 3), 255, dtype=np.uint8)
    cv2.putText(img, "TN01AB1234", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
    res = ocr.predict(img)
    print(f"PaddleOCR initialized & verified -> sample read: {res}")


def generate_sample_anpr_video() -> None:
    dest = SAMPLE_VIDEOS_DIR / "anpr_plate_sample.mp4"
    if dest.exists() and dest.stat().st_size > 50_000:
        print(f"Sample video already exists: {dest.name}")
        return
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dest), fourcc, 15.0, (960, 540))
    try:
        for i in range(45):
            frame = np.full((540, 960, 3), (45, 50, 55), dtype=np.uint8)
            x = 120 + (i * 10) % 500
            cv2.rectangle(frame, (x, 200), (x + 220, 340), (30, 100, 180), -1)
            cv2.rectangle(frame, (x + 55, 295), (x + 165, 325), (255, 255, 255), -1)
            cv2.putText(frame, "TN01AB1234", (x + 60, 317), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            writer.write(frame)
    finally:
        writer.release()
    print(f"Generated {dest.name} ({dest.stat().st_size} bytes)")


def update_env() -> None:
    updates = {
        "PLATE_MODEL_PATH": "model_weights/plate_best.pt",
        "CONF_THRESHOLD_PLATE": "0.50",
        "CONF_THRESHOLD_OCR": "0.70",
        "ANPR_MAX_ATTEMPTS_PER_TRACK": "5",
        "PLATE_REGION": "IN",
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
    print("Updated .env and .env.example with Phase 7 ANPR settings.")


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
        print(f"CUDA plate inference OK on {torch.cuda.get_device_name(0)} | VRAM: {alloc_mb:.1f} MB")


def main() -> int:
    ensure_dirs()
    model_path = download_plate_weights()
    generate_sample_anpr_video()
    update_env()
    verify_cuda_inference(model_path)
    verify_paddleocr()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
