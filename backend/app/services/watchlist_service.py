"""Vehicle Watchlist / BOLO matching and CRUD service."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from ai_engine.recognition.plate_validator import normalize_plate_text
from backend.app.models.intelligence import VehicleWatchlist, Violation
from backend.app.websocket.manager import ws_manager


def list_watchlist(db: Session, active_only: bool = True) -> List[VehicleWatchlist]:
    q = db.query(VehicleWatchlist)
    if active_only:
        q = q.filter(VehicleWatchlist.is_active.is_(True))
    return q.order_by(VehicleWatchlist.created_at.desc()).all()


def add_watchlist_entry(
    db: Session,
    plate_number: str,
    reason: str,
    severity: str = "high",
    notes: Optional[str] = None,
    created_by: Optional[int] = None,
) -> VehicleWatchlist:
    norm = normalize_plate_text(plate_number) or plate_number.strip().upper().replace(" ", "")
    if not norm:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid plate number.")
    sev = severity.strip().lower()
    if sev not in {"high", "critical"}:
        sev = "high"

    entry = VehicleWatchlist(
        plate_number=norm,
        reason=reason.strip(),
        severity=sev,
        is_active=True,
        notes=notes,
        created_by=created_by,
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return entry


def delete_watchlist_entry(db: Session, entry_id: int) -> None:
    entry = db.query(VehicleWatchlist).filter(VehicleWatchlist.id == entry_id).first()
    if not entry:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Watchlist entry not found.")
    db.delete(entry)
    db.commit()


def check_plate_watchlist_or_repeat(
    db: Session,
    plate_number: str,
    ocr_confidence: float,
    camera_code: str = "CAM_001",
    track_code: str = "VEH_000",
) -> Optional[Dict[str, Any]]:
    """Check recognized plate (>= 0.75 OCR conf) against vehicle_watchlist and >= 3 verified prior violations."""
    if not plate_number or ocr_confidence < 0.75:
        return None
    norm = normalize_plate_text(plate_number) or plate_number.strip().upper().replace(" ", "")
    if not norm:
        return None

    wl = (
        db.query(VehicleWatchlist)
        .filter(VehicleWatchlist.plate_number == norm, VehicleWatchlist.is_active.is_(True))
        .first()
    )
    verified_prior = (
        db.query(Violation)
        .filter(
            Violation.registration_number == norm,
            Violation.review_status.in_(["verified", "approved"]),
        )
        .count()
    )

    if not wl and verified_prior < 3:
        return None

    reason = wl.reason if wl else f"Repeat Offender ({verified_prior} verified violations)"
    severity = wl.severity if wl else "high"
    alert = {
        "plate_number": norm,
        "reason": reason,
        "severity": severity,
        "verified_prior_violations": verified_prior,
        "camera_code": camera_code,
        "track_code": track_code,
        "alert_priority": "critical",
    }
    ws_manager.publish_sync("violations:all", "watchlist_alert", alert)
    return alert
