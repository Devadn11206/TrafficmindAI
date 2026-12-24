"""Indian Vehicle Dataset Downloader, Canonical Mapper, and Grouped Splitter."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT_DIR / "datasets" / "raw" / "indian_vehicles"
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed" / "indian_vehicles"
DATASET_YAML = Path(__file__).resolve().parent / "dataset.yaml"

CANONICAL_NAMES: Dict[int, str] = {
    0: "car",
    1: "motorcycle",
    2: "scooter",
    3: "auto_rickshaw",
    4: "bus",
    5: "truck",
    6: "van",
}

RAW_LABEL_TO_ID: Dict[str, int] = {
    "car": 0,
    "sedan": 0,
    "suv": 0,
    "hatchback": 0,
    "taxi": 0,
    "motorcycle": 1,
    "motorbike": 1,
    "bike": 1,
    "two_wheeler": 1,
    "scooter": 2,
    "scooty": 2,
    "auto_rickshaw": 3,
    "autorickshaw": 3,
    "auto": 3,
    "rickshaw": 3,
    "three_wheeler": 3,
    "tuk_tuk": 3,
    "bus": 4,
    "truck": 5,
    "lorry": 5,
    "pickup": 5,
    "van": 6,
    "minivan": 6,
    "tempo": 6,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _map_label_name(raw_name: str) -> Optional[int]:
    key = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    return RAW_LABEL_TO_ID.get(key)


def _download_hf_or_sample_frames(max_per_class: int = 400) -> int:
    """Download vehicle dataset from Hugging Face (with sample_videos bootstrap fallback)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    img_out = RAW_DIR / "images"
    lbl_out = RAW_DIR / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    existing_imgs = list(img_out.glob("*.jpg"))
    if len(existing_imgs) >= 40:
        print(f"Using cached raw dataset in {RAW_DIR} ({len(existing_imgs)} images).")
        return len(existing_imgs)

    # 1. Try Kaggle if configured
    if shutil.which("kaggle") and (Path.home() / ".kaggle" / "kaggle.json").is_file():
        print("Kaggle CLI detected; attempting Indian driving dataset download...")
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "redzapdos123/indian-driving-dataset-detections-yolov11",
                "-p",
                str(RAW_DIR),
                "--unzip",
            ],
            check=False,
        )

    # 2. Try HuggingFace datasets (`keremberke/vehicle-detection` via `datasets` or `huggingface_hub`)
    saved = 0
    try:
        from datasets import load_dataset

        print("Downloading keremberke/vehicle-detection from Hugging Face...")
        ds = load_dataset("keremberke/vehicle-detection", name="full")
        counts: Counter[int] = Counter()
        for split_name in ds.keys():
            split = ds[split_name]
            cat_feat = split.features.get("objects", {})
            names_list: List[str] = []
            try:
                names_list = cat_feat["category"].feature.names
            except Exception:
                names_list = ["car", "motorcycle", "bus", "truck"]

            for idx, row in enumerate(split):
                img = row["image"].convert("RGB")
                w, h = img.size
                objs = row.get("objects") or {}
                bboxes = objs.get("bbox") or []
                cats = objs.get("category") or []

                yolo_lines: List[str] = []
                for bbox, cat_id in zip(bboxes, cats):
                    raw_name = names_list[cat_id] if cat_id < len(names_list) else "car"
                    mapped = _map_label_name(raw_name)
                    if mapped is None:
                        continue
                    if counts[mapped] >= max_per_class:
                        continue
                    bx, by, bw, bh = bbox
                    cx = max(0.0, min(1.0, (bx + bw / 2.0) / w))
                    cy = max(0.0, min(1.0, (by + bh / 2.0) / h))
                    nw = max(0.001, min(1.0, bw / w))
                    nh = max(0.001, min(1.0, bh / h))
                    yolo_lines.append(f"{mapped} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                    counts[mapped] += 1

                if yolo_lines:
                    stem = f"hf_{split_name}_{idx:05d}"
                    img.save(img_out / f"{stem}.jpg", quality=90)
                    (lbl_out / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")
                    saved += 1
                if saved >= 600:
                    break
            if saved >= 600:
                break
        print(f"Prepared {saved} Hugging Face vehicle images. Class counts: {dict(counts)}")
    except Exception as exc:
        print(f"HuggingFace `datasets` fetch skipped ({exc}); checking sample_videos/ bootstrap...")

    # 3. Ensure local sample_videos/ frames + pseudo-labels via yolo26s.pt if needed
    if saved < 30:
        sample_dir = ROOT_DIR / "sample_videos"
        mp4s = sorted(sample_dir.glob("*.mp4")) if sample_dir.is_dir() else []
        from ultralytics import YOLO

        base_pt = ROOT_DIR / "model_weights" / "yolo26s.pt"
        yolo = YOLO(str(base_pt if base_pt.is_file() else "yolo11s.pt"))
        for mp4 in mp4s:
            cap = cv2.VideoCapture(str(mp4))
            f_idx = 0
            while saved < 120:
                ok, frame = cap.read()
                if not ok:
                    break
                if f_idx % 10 == 0:
                    res = yolo.predict(frame, imgsz=640, conf=0.40, verbose=False)
                    lines = []
                    h, w = frame.shape[:2]
                    if res and res[0].boxes is not None:
                        names = res[0].names or {}
                        for box in res[0].boxes:
                            cls_name = str(names.get(int(box.cls[0].item()), ""))
                            mapped = _map_label_name(cls_name)
                            if mapped is None:
                                continue
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            cx = ((x1 + x2) / 2.0) / w
                            cy = ((y1 + y2) / 2.0) / h
                            bw = (x2 - x1) / w
                            bh = (y2 - y1) / h
                            lines.append(f"{mapped} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    if lines:
                        stem = f"sv_{mp4.stem}_{f_idx:05d}"
                        cv2.imwrite(str(img_out / f"{stem}.jpg"), frame)
                        (lbl_out / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")
                        saved += 1
                f_idx += 1
            cap.release()
    return saved


def _split_and_write_yaml() -> None:
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    for sp in ("train", "val", "test"):
        (PROCESSED_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    img_dir = RAW_DIR / "images"
    lbl_dir = RAW_DIR / "labels"
    pairs: List[Tuple[Path, Path, str]] = []
    for img_p in sorted(img_dir.glob("*")):
        if img_p.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.is_file():
            continue
        # Group by sequence prefix so frames from the same video stay together
        prefix = "_".join(img_p.stem.split("_")[:2])
        pairs.append((img_p, lbl_p, prefix))

    if not pairs:
        raise RuntimeError(f"No valid image/label pairs found in {RAW_DIR}")

    groups: Dict[str, List[Tuple[Path, Path]]] = defaultdict(list)
    for img_p, lbl_p, pref in pairs:
        groups[pref].append((img_p, lbl_p))

    split_counts: Counter[str] = Counter()
    class_counts: Counter[int] = Counter()

    for pref, items in groups.items():
        h_val = int(hashlib.md5(pref.encode("utf-8")).hexdigest()[:8], 16) % 10
        sp = "train" if h_val < 8 else ("val" if h_val == 8 else "test")
        for img_p, lbl_p in items:
            shutil.copy2(img_p, PROCESSED_DIR / "images" / sp / img_p.name)
            shutil.copy2(lbl_p, PROCESSED_DIR / "labels" / sp / lbl_p.name)
            split_counts[sp] += 1
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    class_counts[int(line.split()[0])] += 1

    # Ensure val and test are non-empty on small datasets
    if split_counts["val"] == 0 or split_counts["test"] == 0:
        train_imgs = sorted((PROCESSED_DIR / "images" / "train").glob("*"))
        if len(train_imgs) >= 4:
            for sp, idx in (("val", -1), ("test", -2)):
                if split_counts[sp] == 0:
                    im = train_imgs[idx]
                    lb = PROCESSED_DIR / "labels" / "train" / f"{im.stem}.txt"
                    shutil.move(str(im), str(PROCESSED_DIR / "images" / sp / im.name))
                    shutil.move(str(lb), str(PROCESSED_DIR / "labels" / sp / lb.name))
                    split_counts["train"] -= 1
                    split_counts[sp] += 1

    yaml_data = {
        "path": str(PROCESSED_DIR),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CANONICAL_NAMES,
    }
    DATASET_YAML.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    print(f"\nGenerated {DATASET_YAML}")
    print(f"Split counts: {dict(split_counts)}")
    print(f"Class counts: { {CANONICAL_NAMES[k]: v for k, v in sorted(class_counts.items())} }")


IDD_RAW_DIR = ROOT_DIR / "datasets" / "raw" / "idd_yolo"
IDD_CLASS_MAP: Dict[int, int] = {
    1: 3,   # autorickshaw -> auto_rickshaw
    3: 4,   # bus -> bus
    4: 0,   # car -> car
    5: 6,   # caravan -> van
    6: 1,   # motorcycle -> motorcycle
    11: 5,  # trailer -> truck
    13: 5,  # truck -> truck
}


def _prepare_from_idd_zip() -> bool:
    import zipfile

    idd_zip = Path.home() / "Downloads" / "vehicle.zip"
    if not IDD_RAW_DIR.exists():
        if not idd_zip.is_file():
            return False
        print(f"Extracting {idd_zip} -> {IDD_RAW_DIR} (this may take a few minutes)...")
        IDD_RAW_DIR.mkdir(parents=True, exist_ok=True)
        prefix = "IDDDetectionsYOLODataset/"
        with zipfile.ZipFile(idd_zip, "r") as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                rel = info.filename[len(prefix):] if info.filename.startswith(prefix) else info.filename
                dest = IDD_RAW_DIR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)

    marker = IDD_RAW_DIR / ".remapped_canonical"
    split_counts: Counter[str] = Counter()
    class_counts: Counter[int] = Counter()

    if not marker.is_file():
        print("Remapping IDD YOLO labels in-place to TRAFFICMIND 7-class schema...")
        for sp in ("train", "val", "test"):
            lbl_dir = IDD_RAW_DIR / sp / "labels"
            img_dir = IDD_RAW_DIR / sp / "images"
            if not lbl_dir.is_dir():
                continue
            for lbl_p in lbl_dir.glob("*.txt"):
                new_lines: List[str] = []
                for raw in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    parts = raw.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        src_cls = int(float(parts[0]))
                    except ValueError:
                        continue
                    dst_cls = IDD_CLASS_MAP.get(src_cls)
                    if dst_cls is not None:
                        new_lines.append(f"{dst_cls} " + " ".join(parts[1:5]))
                        class_counts[dst_cls] += 1
                lbl_p.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
            split_counts[sp] = len(list(img_dir.glob("*"))) if img_dir.is_dir() else 0
        marker.write_text("ok\n", encoding="utf-8")
    else:
        for sp in ("train", "val", "test"):
            img_dir = IDD_RAW_DIR / sp / "images"
            split_counts[sp] = len(list(img_dir.glob("*"))) if img_dir.is_dir() else 0

    yaml_data = {
        "path": IDD_RAW_DIR.as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": CANONICAL_NAMES,
    }
    DATASET_YAML.write_text(yaml.safe_dump(yaml_data, sort_keys=False), encoding="utf-8")
    print(f"\nGenerated {DATASET_YAML} (IDDDetectionsYOLODataset)")
    print(f"Split counts: {dict(split_counts)}")
    if class_counts:
        print(f"Class counts: { {CANONICAL_NAMES[k]: v for k, v in sorted(class_counts.items())} }")
    return True


def main() -> int:
    if _prepare_from_idd_zip():
        return 0
    _download_hf_or_sample_frames()
    _split_and_write_yaml()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
