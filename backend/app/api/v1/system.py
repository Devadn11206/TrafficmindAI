"""System retention and administrative endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import get_current_user, require_roles
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.schemas.auth import (
    RetentionCleanupRequest,
    RetentionCleanupResponse,
    RetentionPolicyRead,
)
from backend.app.services.retention_service import (
    load_retention_policy,
    run_retention_cleanup,
)

router = APIRouter(prefix="/system", tags=["System"])


@router.get("/retention", response_model=RetentionPolicyRead)
def read_retention_policy(
    _user: User = Depends(get_current_user),
) -> RetentionPolicyRead:
    return load_retention_policy()


@router.post("/retention/cleanup", response_model=RetentionCleanupResponse)
def trigger_retention_cleanup(
    payload: RetentionCleanupRequest,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> RetentionCleanupResponse:
    return run_retention_cleanup(
        db=db,
        raw_video_days=payload.raw_video_days,
        evidence_days=payload.evidence_days,
        dry_run=payload.dry_run,
    )
