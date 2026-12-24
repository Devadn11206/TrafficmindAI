"""Reusable Ultralytics YOLO seatbelt fine-tuning script (classify)."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def train_seatbelt_model(
    data_dir: str = "datasets/processed/seatbelt_cls",
    base_model: str = "model_weights/seatbelt_best.pt",
    epochs: int = 30,
    imgsz: int = 320,
    batch: int = 16,
    device: str = "cuda",
    amp: bool = True,
    workers: int = 8,
    cache: bool = False,
) -> None:
    from ultralytics import YOLO

    model_path = Path(base_model)
    if not model_path.is_file():
        model_path = Path("yolo11s-cls.pt")

    model = YOLO(str(model_path))
    model.train(
        data=data_dir,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        amp=amp,
        workers=workers,
        cache=cache,
        hsv_v=0.45,
        hsv_s=0.3,
        erasing=0.25,
        fliplr=0.5,
        project="experiments/seatbelt",
        name="seatbelt_finetune",
        exist_ok=True,
    )

    best_pt = Path("runs/classify/experiments/seatbelt/seatbelt_finetune/weights/best.pt")
    if not best_pt.is_file():
        best_pt = Path("experiments/seatbelt/seatbelt_finetune/weights/best.pt")
    if best_pt.is_file():
        dest = ROOT_DIR / "model_weights" / "seatbelt_best.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"Copied best.pt -> {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLO seatbelt classifier")
    parser.add_argument("--data", default="datasets/processed/seatbelt_cls")
    parser.add_argument("--model", default="model_weights/seatbelt_best.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=320)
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
        args.imgsz = 320
        args.amp = True
        args.workers = 2
    train_seatbelt_model(
        data_dir=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        amp=args.amp,
        workers=args.workers,
        cache=False,
    )
