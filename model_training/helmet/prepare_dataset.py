"""Automated Helmet Dataset Downloader, Normalizer, and Session-Aware Splitter."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RAW_HF_DIR = ROOT_DIR / "datasets" / "raw" / "hf_bike_helmet"
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed" / "helmet_yolo"
DATASET_YAML = Path(__file__).resolve().parent / "dataset.yaml"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Unified schema: 0: helmet_worn, 1: no_helmet, 2: rider
UNIFIED_NAMES = {0: "helmet_worn", 1: "no_helmet", 2: "rider"}


def download_hf_dataset() -> None:
    from huggingface_hub import snapshot_download

    RAW_HF_DIR.mkdir(parents=True, exist_ok=True)
    if len(list(RAW_HF_DIR.rglob("*.jpg"))) > 500 and len(list(RAW_HF_DIR.rglob("*.txt"))) > 500:
        print(f"HF dataset already present in {RAW_HF_DIR}")
        return

    print("Downloading shravya11/bike-helmet-dataset from Hugging Face...")
    snapshot_download(
        repo_id="shravya11/bike-helmet-dataset",
        repo_type="dataset",
        local_dir=str(RAW_HF_DIR),
        ignore_patterns=["google_search_helmets/**"],
    )
    print("HF dataset download complete.")


def _map_class_id(raw_cls: int, src_names: Dict[int, str]) -> int | None:
    label = src_names.get(raw_cls, str(raw_cls)).lower().replace("-", "_").replace(" ", "_")
    if "no_helmet" in label or "without" in label or label == "1":
        return 1
    if "helmet" in label or "with" in label or label == "0":
        return 0
    if "rider" in label or "person" in label or "motorcyclist" in label or label == "2":
        return 2
    return 0 if raw_cls == 0 else (1 if raw_cls == 1 else None)


def _infer_src_names() -> Dict[int, str]:
    for yaml_path in RAW_HF_DIR.rglob("*.yaml"):
        try:
            import yaml

            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            names = data.get("names")
            if isinstance(names, list):
                return {i: str(n) for i, n in enumerate(names)}
            if isinstance(names, dict):
                return {int(k): str(v) for k, v in names.items()}
        except Exception:
            pass
    return {0: "helmet", 1: "no_helmet"}


def _validate_and_normalize_label(
    label_path: Path, src_names: Dict[int, str]
) -> List[str]:
    valid_lines: List[str] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        try:
            raw_cls = int(float(parts[0]))
            x, y, w, h = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            continue
        mapped = _map_class_id(raw_cls, src_names)
        if mapped is None:
            continue
        valid_lines.append(f"{mapped} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    return valid_lines


def _session_key(stem: str) -> str:
    # Group frames by sequence prefix (strip trailing frame numbers/hashes)
    cleaned = re.sub(r"(_frame_?\d+|_\d+|\.rf\.[a-zA-Z0-9]+)$", "", stem)
    return cleaned[:24] or stem[:12]


def _collect_coco_pairs() -> List[Tuple[Path, List[str]]]:
    import json

    pairs: List[Tuple[Path, List[str]]] = []
    for coco_json in RAW_HF_DIR.rglob("_annotations.coco.json"):
        data = json.loads(coco_json.read_text(encoding="utf-8"))
        cat_map: Dict[int, str] = {c["id"]: c["name"] for c in data.get("categories", [])}
        img_map: Dict[int, dict] = {img["id"]: img for img in data.get("images", [])}
        anns_by_img: Dict[int, List[dict]] = defaultdict(list)
        for ann in data.get("annotations", []):
            anns_by_img[ann["image_id"]].append(ann)

        parent_dir = coco_json.parent
        for img_id, img_info in img_map.items():
            img_path = parent_dir / img_info["file_name"]
            if not img_path.is_file():
                continue
            iw = float(img_info.get("width") or 0)
            ih = float(img_info.get("height") or 0)
            if iw <= 0 or ih <= 0:
                continue
            lines: List[str] = []
            for ann in anns_by_img.get(img_id, []):
                bbox = ann.get("bbox", [])
                if len(bbox) != 4:
                    continue
                bx, by, bw, bh = [float(v) for v in bbox]
                xc = (bx + bw / 2.0) / iw
                yc = (by + bh / 2.0) / ih
                wn = bw / iw
                hn = bh / ih
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < wn <= 1.0 and 0.0 < hn <= 1.0):
                    continue
                cat_name = cat_map.get(ann["category_id"], "")
                mapped = _map_class_id(ann["category_id"], {ann["category_id"]: cat_name})
                if mapped is None:
                    continue
                lines.append(f"{mapped} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            if lines:
                pairs.append((img_path, lines))
    return pairs


def prepare_and_split() -> None:
    src_names = _infer_src_names()
    print(f"Detected source class map: {src_names}")

    # Pair images with YOLO .txt labels or COCO JSON
    pairs: List[Tuple[Path, List[str]]] = _collect_coco_pairs()
    if not pairs:
        for img_path in RAW_HF_DIR.rglob("*"):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_candidates = [
                img_path.with_suffix(".txt"),
                Path(str(img_path).replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")).with_suffix(".txt"),
            ]
            lbl_path = next((p for p in lbl_candidates if p.is_file()), None)
            if not lbl_path:
                continue
            norm_lines = _validate_and_normalize_label(lbl_path, src_names)
            if norm_lines:
                pairs.append((img_path, norm_lines))

    if not pairs:
        raise RuntimeError(f"No valid image/label pairs found in {RAW_HF_DIR}")

    # Grouped/session-aware 80/10/10 split
    groups: Dict[str, List[Tuple[Path, List[str]]]] = defaultdict(list)
    for img_path, lines in pairs:
        groups[_session_key(img_path.stem)].append((img_path, lines))

    sorted_keys = sorted(groups.keys())
    n = len(sorted_keys)
    train_end = max(1, int(n * 0.8))
    val_end = max(train_end + 1, int(n * 0.9)) if n >= 3 else n

    split_map = {}
    for idx, k in enumerate(sorted_keys):
        if idx < train_end:
            split_map[k] = "train"
        elif idx < val_end:
            split_map[k] = "val"
        else:
            split_map[k] = "test"

    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    for split in ("train", "val", "test"):
        (PROCESSED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts: Dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    img_counts: Counter = Counter()

    for k, items in groups.items():
        split = split_map[k]
        for img_path, lines in items:
            dest_img = PROCESSED_DIR / "images" / split / img_path.name
            dest_lbl = PROCESSED_DIR / "labels" / split / f"{img_path.stem}.txt"
            shutil.copy2(img_path, dest_img)
            dest_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            img_counts[split] += 1
            for ln in lines:
                cid = int(ln.split()[0])
                counts[split][cid] += 1

    # Write dataset.yaml
    yaml_content = (
        f"path: {PROCESSED_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: helmet_worn\n"
        "  1: no_helmet\n"
        "  2: rider\n"
    )
    DATASET_YAML.write_text(yaml_content, encoding="utf-8")

    print("\n" + "=" * 60)
    print("Helmet Dataset Summary (80% / 10% / 10% Session-Aware Split)")
    print("=" * 60)
    for split in ("train", "val", "test"):
        c = counts[split]
        print(
            f"{split:<6} | images: {img_counts[split]:<5} | "
            f"helmet_worn: {c[0]:<5} | no_helmet: {c[1]:<5} | rider: {c[2]:<5}"
        )
    print("=" * 60)
    print(f"Generated {DATASET_YAML}")


def main() -> int:
    download_hf_dataset()
    prepare_and_split()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
