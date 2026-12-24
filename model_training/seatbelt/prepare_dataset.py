"""Seatbelt Dataset Downloader and Splitter (Ultralytics Classify Format)."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT_DIR / "datasets" / "raw" / "hf_seatbelt"
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed" / "seatbelt_cls"


def main() -> int:
    from huggingface_hub import snapshot_download

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not (RAW_DIR / "seatbelt").is_dir():
        print("Downloading c3rl/seatbelt-detection-v2 from Hugging Face...")
        snapshot_download(
            repo_id="c3rl/seatbelt-detection-v2",
            repo_type="dataset",
            local_dir=str(RAW_DIR),
        )

    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    class_dirs = {
        "seatbelt_worn": RAW_DIR / "seatbelt",
        "no_seatbelt": RAW_DIR / "noseatbelt",
    }

    for cls_name, src_dir in class_dirs.items():
        imgs = sorted(src_dir.glob("*.png")) + sorted(src_dir.glob("*.jpg"))
        n = len(imgs)
        t_end = int(n * 0.8)
        v_end = int(n * 0.9)
        splits = {
            "train": imgs[:t_end],
            "val": imgs[t_end:v_end],
            "test": imgs[v_end:],
        }
        for sp, sp_imgs in splits.items():
            out_dir = PROCESSED_DIR / sp / cls_name
            out_dir.mkdir(parents=True, exist_ok=True)
            for p in sp_imgs:
                shutil.copy2(p, out_dir / p.name)
        print(f"{cls_name}: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

    print(f"Prepared classification dataset at {PROCESSED_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
