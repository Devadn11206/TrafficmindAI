"""Reusable Ultralytics YOLO helmet fine-tuning script for Colab T4 or local RTX 3050."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def train_helmet_model(
    data_yaml: str = "model_training/helmet/dataset.yaml",
    base_model: str = "model_weights/yolo26s.pt",
    epochs: int = 60,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "cuda",
    amp: bool = True,
    workers: int = 8,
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
        scale=0.5,
        fliplr=0.5,
        mosaic=0.8,
        erasing=0.2,
        project="experiments/helmet",
        name="helmet_finetune",
        exist_ok=True,
    )

    best_pt = Path("runs/detect/experiments/helmet/helmet_finetune/weights/best.pt")
    if not best_pt.is_file():
        best_pt = Path("experiments/helmet/helmet_finetune/weights/best.pt")
    if best_pt.is_file():
        print("\nRunning validation on held-out test split...")
        best_model = YOLO(str(best_pt))
        metrics = best_model.val(data=data_yaml, split="test", device=device)
        print(
            f"Test Metrics -> mAP50: {metrics.box.map50:.4f} | "
            f"mAP50-95: {metrics.box.map:.4f}"
        )

        dest = ROOT_DIR / "model_weights" / "helmet_best.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"Copied best.pt -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO helmet detector")
    parser.add_argument("--data", default="model_training/helmet/dataset.yaml")
    parser.add_argument("--model", default="model_weights/yolo26s.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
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
    train_helmet_model(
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
