"""License Plate Dataset Preparer: merges local Kaggle/Roboflow zips & converts VOC XML -> YOLO."""

from __future__ import annotations

import hashlib
import shutil
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT_DIR / "datasets" / "raw" / "indian_plates_combined"
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed" / "plate_yolo"
DATASET_YAML = Path(__file__).resolve().parent / "dataset.yaml"
DOWNLOADS_DIR = Path.home() / "Downloads"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _safe_extract(zip_path: Path, dest_dir: Path) -> None:
    if not zip_path.is_file():
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            p = Path(info.filename)
            stem, suf = p.stem, p.suffix
            if len(stem) > 80:
                stem = stem[:40] + "_" + hashlib.md5(stem.encode()).hexdigest()[:12]
            out = dest_dir / p.parent / f"{stem}{suf}"
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)


def _voc_xml_to_yolo(xml_path: Path, img_path: Path) -> List[str]:
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception:
        return []

    size_node = root.find("size")
    w = float(size_node.findtext("width", "0")) if size_node is not None else 0.0
    h = float(size_node.findtext("height", "0")) if size_node is not None else 0.0
    if w <= 0 or h <= 0:
        img = cv2.imread(str(img_path))
        if img is None:
            return []
        h, w = img.shape[:2]

    lines: List[str] = []
    for obj in root.findall("object"):
        bbox = obj.find("bndbox")
        if bbox is None:
            continue
        try:
            xmin = max(0.0, min(w, float(bbox.findtext("xmin", "0"))))
            ymin = max(0.0, min(h, float(bbox.findtext("ymin", "0"))))
            xmax = max(0.0, min(w, float(bbox.findtext("xmax", "0"))))
            ymax = max(0.0, min(h, float(bbox.findtext("ymax", "0"))))
        except ValueError:
            continue
        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 1 or bh <= 1:
            continue
        cx = (xmin + xmax) / (2.0 * w)
        cy = (ymin + ymax) / (2.0 * h)
        nw = bw / w
        nh = bh / h
        lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    return lines


def _normalize_yolo_lines(txt_path: Path) -> List[str]:
    lines: List[str] = []
    for raw in txt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        if bw <= 0 or bh <= 0:
            continue
        lines.append(f"0 {min(max(cx, 0.0), 1.0):.6f} {min(max(cy, 0.0), 1.0):.6f} {min(bw, 1.0):.6f} {min(bh, 1.0):.6f}")
    return lines


def _collect_pairs() -> List[Tuple[Path, List[str], str]]:
    pairs: List[Tuple[Path, List[str], str]] = []

    # 1. license.zip -> License-Plate-Data/{train,valid,test}/{images,labels}
    lic_dir = RAW_DIR / "license_zip"
    for img_path in lic_dir.rglob("*"):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        if lbl_path.is_file():
            lines = _normalize_yolo_lines(lbl_path)
            if lines:
                group = f"lic_{img_path.parent.parent.name}_{img_path.stem[:12]}"
                pairs.append((img_path, lines, group))

    # 2. licenseplate.zip -> State-wise_OLX/<STATE>/<img.jpg + img.xml>
    olx_dir = RAW_DIR / "licenseplate_zip"
    for img_path in olx_dir.rglob("*"):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        xml_path = img_path.with_suffix(".xml")
        if xml_path.is_file():
            lines = _voc_xml_to_yolo(xml_path, img_path)
            if lines:
                group = f"olx_{img_path.parent.name}_{img_path.stem[:10]}"
                pairs.append((img_path, lines, group))

    # 3. number_plate.zip -> vid-1/frame-xxx.jpg + .txt
    np_dir = RAW_DIR / "number_plate_zip"
    for img_path in np_dir.rglob("*"):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        txt_path = img_path.with_suffix(".txt")
        if txt_path.is_file():
            lines = _normalize_yolo_lines(txt_path)
            if lines:
                group = f"np_{img_path.parent.name}"
                pairs.append((img_path, lines, group))

    return pairs


def main() -> int:
    zips = {
        "license_zip": DOWNLOADS_DIR / "license.zip",
        "licenseplate_zip": DOWNLOADS_DIR / "licenseplate.zip",
        "number_plate_zip": DOWNLOADS_DIR / "number_plate.zip",
    }
    for sub, zp in zips.items():
        target = RAW_DIR / sub
        if zp.is_file() and not target.exists():
            print(f"Extracting {zp.name} -> {target}...")
            _safe_extract(zp, target)

    pairs = _collect_pairs()
    if not pairs:
        print("No local plate pairs found; falling back to Hugging Face keremberke/license-plate-object-detection...")
        from huggingface_hub import snapshot_download
        hf_raw = ROOT_DIR / "datasets" / "raw" / "hf_plate"
        hf_raw.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id="keremberke/license-plate-object-detection", repo_type="dataset", local_dir=str(hf_raw))

    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    for split in ("train", "val", "test"):
        (PROCESSED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    grouped: Dict[str, List[Tuple[Path, List[str]]]] = defaultdict(list)
    for img_path, lines, group in pairs:
        grouped[group].append((img_path, lines))

    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    idx = 0
    for group in sorted(grouped.keys()):
        bucket = int(hashlib.md5(group.encode()).hexdigest()[:8], 16) % 10
        split = "train" if bucket < 8 else ("val" if bucket == 8 else "test")
        for img_path, lines in grouped[group]:
            out_stem = f"plate_{idx:05d}"
            shutil.copy2(img_path, PROCESSED_DIR / "images" / split / f"{out_stem}{img_path.suffix.lower()}")
            (PROCESSED_DIR / "labels" / split / f"{out_stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            split_counts[split] += 1
            idx += 1

    DATASET_YAML.write_text(
        f"path: {PROCESSED_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: license_plate\n",
        encoding="utf-8",
    )
    print(f"Generated {DATASET_YAML}")
    print(f"Plate dataset split counts: {split_counts} (total={sum(split_counts.values())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
