"""Intelligence ORM models: detections, number_plates, violations, evidence, vehicle_counts, review_history (tables 11-16)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.database import Base
from backend.app.schemas.enums import ReviewStatus


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("vehicle_tracks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    module_name: Mapped[str] = mapped_column(String(64), nullable=False)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    bbox: Mapped[List[float]] = mapped_column(JSONB, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    raw_metadata: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)


class NumberPlate(Base):
    __tablename__ = "number_plates"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    track_id: Mapped[int] = mapped_column(
        ForeignKey("vehicle_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    raw_text: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    normalized_text: Mapped[Optional[str]] = mapped_column(String(64), index=True, nullable=True)
    ocr_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    plate_status: Mapped[str] = mapped_column(String(32), nullable=False)
    plate_crop_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    corrected_text: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class Violation(Base):
    __tablename__ = "violations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    violation_code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    track_id: Mapped[int] = mapped_column(
        ForeignKey("vehicle_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    occupant_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("occupants.id", ondelete="SET NULL"), nullable=True
    )
    camera_id: Mapped[int] = mapped_column(
        ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True
    )
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    violation_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    registration_number: Mapped[Optional[str]] = mapped_column(
        String(64), index=True, nullable=True
    )
    event_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    estimated_speed_kmph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    evidence_status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    review_status: Mapped[str] = mapped_column(
        String(32), default=ReviewStatus.PENDING.value, index=True, nullable=False
    )
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    evidence_items: Mapped[List["Evidence"]] = relationship(
        back_populates="violation", cascade="all, delete-orphan"
    )
    reviews: Mapped[List["ReviewHistory"]] = relationship(
        back_populates="violation", cascade="all, delete-orphan"
    )


class Evidence(Base):
    __tablename__ = "evidence"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    violation_id: Mapped[int] = mapped_column(
        ForeignKey("violations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    evidence_type: Mapped[str] = mapped_column(String(32), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    frame_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    clip_start_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    clip_end_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    violation: Mapped["Violation"] = relationship(back_populates="evidence_items")


class VehicleCount(Base):
    __tablename__ = "vehicle_counts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    camera_id: Mapped[int] = mapped_column(
        ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True
    )
    track_id: Mapped[int] = mapped_column(
        ForeignKey("vehicle_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    lane_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("lane_configurations.id", ondelete="SET NULL"), nullable=True
    )
    vehicle_class: Mapped[str] = mapped_column(String(64), nullable=False)
    crossing_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    crossing_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ReviewHistory(Base):
    __tablename__ = "review_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    violation_id: Mapped[int] = mapped_column(
        ForeignKey("violations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    reviewer_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    previous_status: Mapped[str] = mapped_column(String(32), nullable=False)
    new_status: Mapped[str] = mapped_column(String(32), nullable=False)
    corrected_plate: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    comments: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    violation: Mapped["Violation"] = relationship(back_populates="reviews")


class VehicleWatchlist(Base):
    __tablename__ = "vehicle_watchlist"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    plate_number: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    reason: Mapped[str] = mapped_column(String(128), nullable=False)
    severity: Mapped[str] = mapped_column(String(32), default="high", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_by: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
