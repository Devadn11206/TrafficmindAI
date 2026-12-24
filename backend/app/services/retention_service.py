"""Data retention policy enforcement for raw videos and unverified evidence artifacts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import yaml
from sqlalchemy.orm import Session

from backend.app.core.config import ROOT_DIR, get_settings
from backend.app.core.storage import get_storage
from backend.app.models.intelligence import Evidence, Violation
from backend.app.models.video import Video
from backend.app.schemas.auth import RetentionCleanupResponse, RetentionPolicyRead

DEFAULTS_PATH = Path(ROOT_DIR) / "configs" / "system_defaults.yaml"


def load_retention_policy() -> RetentionPolicyRead:
    """Read retention_policy settings from configs/system_defaults.yaml."""
    raw_days = 30
    ev_days = 90
    if DEFAULTS_PATH.exists():
        data = yaml.safe_load(DEFAULTS_PATH.read_text(encoding="utf-8")) or {}
        policy = data.get("retention_policy") or {}
        raw_days = int(policy.get("raw_video_days", 30))
        ev_days = int(policy.get("evidence_days", 90))
    return RetentionPolicyRead(raw_video_days=raw_days, evidence_days=ev_days)


def _delete_minio_object(storage_path: Optional[str]) -> None:
    if not storage_path or "/" not in storage_path:
        return
    bucket, obj = storage_path.split("/", 1)
    try:
        get_storage().client.remove_object(bucket, obj)
    except Exception:
        pass


def run_retention_cleanup(
    db: Session,
    raw_video_days: Optional[int] = None,
    evidence_days: Optional[int] = None,
    dry_run: bool = False,
) -> RetentionCleanupResponse:
    """Purge expired raw videos & unverified evidence while preserving verified audit records."""
    defaults = load_retention_policy()
    raw_days = raw_video_days if raw_video_days is not None else defaults.raw_video_days
    ev_days = evidence_days if evidence_days is not None else defaults.evidence_days

    now = datetime.now(timezone.utc)
    cutoff_raw = now - timedelta(days=raw_days)
    cutoff_ev = now - timedelta(days=ev_days)

    expired_videos = db.query(Video).filter(Video.uploaded_at < cutoff_raw).all()
    purged_videos = len(expired_videos)

    # Only purge evidence artifacts older than cutoff whose parent violation is NOT verified/approved
    old_evidence = (
        db.query(Evidence)
        .join(Violation, Evidence.violation_id == Violation.id)
        .filter(Evidence.created_at < cutoff_ev)
        .all()
    )
    purged_evidence = 0
    preserved_verified = 0
    for ev in old_evidence:
        if ev.violation and ev.violation.review_status in {"verified", "approved"}:
            preserved_verified += 1
            continue
        purged_evidence += 1
        if not dry_run:
            _delete_minio_object(ev.storage_path)
            db.delete(ev)

    if not dry_run:
        settings = get_settings()
        for vid in expired_videos:
            _delete_minio_object(vid.storage_path)
            _delete_minio_object(vid.thumbnail_path)
            _delete_minio_object(f"{settings.minio_bucket_videos}/annotated/video_{vid.id}_annotated.mp4")
            db.delete(vid)
        db.commit()

    return RetentionCleanupResponse(
        purged_videos=purged_videos,
        purged_evidence=purged_evidence,
        preserved_verified=preserved_verified,
        cutoff_raw_video=cutoff_raw,
        cutoff_evidence=cutoff_ev,
        dry_run=dry_run,
    )
