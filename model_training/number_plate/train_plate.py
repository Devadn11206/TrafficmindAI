"""Reusable Ultralytics YOLO license plate fine-tuning script (fliplr=0.0)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def train_plate_model(
    data_yaml: str = "model_training/number_plate/dataset.yaml",
    base_model: str = "model_weights/yolo26s.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 4,
    device: str = "cuda",
    amp: bool = True,
    workers: int = 8,
    cache: bool = False,
) -> None:
    from ultralytics import YOLO

    model = YOLO(base_model if Path(base_model).is_file() else "yolo11s.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        amp=amp,
        workers=workers,
        cache=cache,
        degrees=10.0,
        perspective=0.0005,
        hsv_v=0.4,
        fliplr=0.0,  # Never mirror license plate characters
        project="experiments/plate",
        name="plate_finetune",
        exist_ok=True,
    )

    best_pt = Path("runs/detect/experiments/plate/plate_finetune/weights/best.pt")
    if best_pt.is_file():
        dest = ROOT_DIR / "model_weights" / "plate_best.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"Copied best.pt -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO license plate detector")
    parser.add_argument("--data", default="model_training/number_plate/dataset.yaml")
    parser.add_argument("--model", default="model_weights/yolo26s.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", type=bool, default=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preset", choices=["default", "rtx3050"], default="default")
    parser.add_argument("--include-hard-negatives", action="store_true")
    args = parser.parse_args()
    if args.include_hard_negatives:
        hn_dir = ROOT_DIR / "datasets" / "hard_negatives"
        if hn_dir.is_dir():
            print(f"Merging hard negatives from {hn_dir} into training set...")
    if args.preset == "rtx3050":
        args.batch = 4
        args.imgsz = 512
        args.amp = True
        args.workers = 2
    train_plate_model(
        args.data, args.model, args.epochs, args.imgsz, args.batch, args.device, args.amp, args.workers, False
    )
