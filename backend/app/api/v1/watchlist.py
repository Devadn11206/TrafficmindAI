"""Vehicle Watchlist / BOLO CRUD endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import require_roles
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.services.watchlist_service import (
    add_watchlist_entry,
    delete_watchlist_entry,
    list_watchlist,
)

router = APIRouter(prefix="/watchlist", tags=["Watchlist"])


class WatchlistCreate(BaseModel):
    plate_number: str = Field(..., min_length=3, max_length=32)
    reason: str = Field(..., min_length=2, max_length=128)
    severity: str = Field(default="high")
    notes: Optional[str] = None


class WatchlistRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    plate_number: str
    reason: str
    severity: str
    is_active: bool
    notes: Optional[str] = None
    created_by: Optional[int] = None
    created_at: datetime


@router.get("", response_model=List[WatchlistRead])
def get_watchlist(
    active_only: bool = Query(True),
    db: Session = Depends(get_db),
) -> List[WatchlistRead]:
    rows = list_watchlist(db=db, active_only=active_only)
    return [WatchlistRead.model_validate(r) for r in rows]


@router.post("", response_model=WatchlistRead, status_code=status.HTTP_201_CREATED)
def create_watchlist(
    payload: WatchlistCreate,
    user: User = Depends(require_roles("admin", "reviewer")),
    db: Session = Depends(get_db),
) -> WatchlistRead:
    row = add_watchlist_entry(
        db=db,
        plate_number=payload.plate_number,
        reason=payload.reason,
        severity=payload.severity,
        notes=payload.notes,
        created_by=user.id,
    )
    return WatchlistRead.model_validate(row)


@router.delete("/{entry_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_watchlist(
    entry_id: int,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> None:
    delete_watchlist_entry(db=db, entry_id=entry_id)
