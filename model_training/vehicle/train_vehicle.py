"""Fine-tune yolo26s.pt on Indian vehicle dataset and export model_weights/vehicle_best.pt."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def train_vehicle_model(
    data_yaml: str = "model_training/vehicle/dataset.yaml",
    base_model: str = "model_weights/yolo26s.pt",
    epochs: int = 15,
    imgsz: int = 640,
    batch: int = 4,
    device: str = "cuda",
    amp: bool = True,
    workers: int = 2,
    cache: bool = False,
) -> None:
    from ultralytics import YOLO

    model_path = Path(base_model)
    if not model_path.is_file():
        model_path = Path("yolo11s.pt")

    model = YOLO(str(model_path))
    model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        amp=amp,
        workers=workers,
        cache=cache,
        hsv_v=0.4,
        degrees=10.0,
        perspective=0.0005,
        scale=0.6,
        fliplr=0.5,
        mosaic=0.8,
        erasing=0.2,
        project="experiments/vehicle",
        name="vehicle_finetune",
        exist_ok=True,
    )

    candidates = [
        Path("runs/detect/experiments/vehicle/vehicle_finetune/weights/best.pt"),
        Path("experiments/vehicle/vehicle_finetune/weights/best.pt"),
    ]
    best_pt = next((p for p in candidates if p.is_file()), None)
    if best_pt is not None:
        dest = ROOT_DIR / "model_weights" / "vehicle_best.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"Copied best.pt -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO Indian vehicle detector")
    parser.add_argument("--data", default="model_training/vehicle/dataset.yaml")
    parser.add_argument("--model", default="model_weights/yolo26s.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", type=bool, default=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--preset", choices=["default", "rtx3050"], default="rtx3050")
    parser.add_argument("--include-hard-negatives", action="store_true")
    args = parser.parse_args()

    if args.preset == "rtx3050":
        args.batch = 4
        args.imgsz = 640
        args.amp = True
        args.workers = 2

    train_vehicle_model(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        amp=args.amp,
        workers=args.workers,
        cache=False,
    )
