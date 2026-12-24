"""Active-Learning Hard-Negative Dataset Exporter for reviewer-rejected false positives."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy.orm import Session

from backend.app.core.config import ROOT_DIR
from backend.app.core.storage import get_storage
from backend.app.models.intelligence import Evidence, Violation


def export_rejected_hard_negatives(db: Session) -> Dict[str, Any]:
    """Export all reviewer-rejected violation crops into datasets/hard_negatives/{category}/."""
    out_root = Path(ROOT_DIR) / "datasets" / "hard_negatives"
    out_root.mkdir(parents=True, exist_ok=True)

    rejected = (
        db.query(Violation)
        .filter(Violation.review_status == "rejected")
        .all()
    )

    storage = get_storage()
    exported_items: List[Dict[str, Any]] = []

    for vio in rejected:
        cat = vio.violation_type.lower()
        cat_dir = out_root / cat
        images_dir = cat_dir / "images"
        labels_dir = cat_dir / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        # Prefer violation_crop -> vehicle_crop -> full_frame
        ev_rows = db.query(Evidence).filter(Evidence.violation_id == vio.id).all()
        target_ev = None
        for pref in ("violation_crop", "plate_crop", "vehicle_crop", "full_frame"):
            target_ev = next((e for e in ev_rows if e.evidence_type == pref), None)
            if target_ev:
                break
        if not target_ev or "/" not in target_ev.storage_path:
            continue

        bucket, obj = target_ev.storage_path.split("/", 1)
        try:
            resp = storage.client.get_object(bucket, obj)
            img_bytes = resp.read()
        except Exception:
            continue

        stem = f"{vio.violation_code}_{vio.id}_{target_ev.evidence_type}"
        img_path = images_dir / f"{stem}.jpg"
        lbl_path = labels_dir / f"{stem}.txt"
        img_path.write_bytes(img_bytes)
        lbl_path.write_text("", encoding="utf-8")  # Empty YOLO negative label stub

        exported_items.append(
            {
                "violation_id": vio.id,
                "violation_code": vio.violation_code,
                "category": cat,
                "evidence_type": target_ev.evidence_type,
                "image_path": str(img_path.relative_to(ROOT_DIR)),
                "label_path": str(lbl_path.relative_to(ROOT_DIR)),
            }
        )

    manifest_path = out_root / "hard_negatives_manifest.json"
    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_exported": len(exported_items),
        "items": exported_items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "total_exported": len(exported_items),
        "output_dir": str(out_root),
        "manifest_path": str(manifest_path),
    }
