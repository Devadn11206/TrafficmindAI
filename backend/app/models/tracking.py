"""Tracking ORM models: vehicle_tracks, vehicle_observations, occupants (tables 8, 9, 10)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.database import Base
from backend.app.schemas.enums import HelmetStatus, SeatbeltStatus


class VehicleTrack(Base):
    __tablename__ = "vehicle_tracks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    track_code: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    video_id: Mapped[int] = mapped_column(
        ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    camera_id: Mapped[int] = mapped_column(
        ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True
    )
    vehicle_class: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    class_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    first_seen_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    last_seen_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    first_seen_ts: Mapped[float] = mapped_column(Float, nullable=False)
    last_seen_ts: Mapped[float] = mapped_column(Float, nullable=False)
    trajectory_summary: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    estimated_speed_kmph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    observations: Mapped[List["VehicleObservation"]] = relationship(
        back_populates="track", cascade="all, delete-orphan"
    )
    occupants: Mapped[List["Occupant"]] = relationship(
        back_populates="track", cascade="all, delete-orphan"
    )


class VehicleObservation(Base):
    __tablename__ = "vehicle_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    track_id: Mapped[int] = mapped_column(
        ForeignKey("vehicle_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    frame_number: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    timestamp_sec: Mapped[float] = mapped_column(Float, nullable=False)
    bbox: Mapped[List[float]] = mapped_column(JSONB, nullable=False)
    center_x: Mapped[float] = mapped_column(Float, nullable=False)
    center_y: Mapped[float] = mapped_column(Float, nullable=False)
    ground_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ground_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    instantaneous_speed_kmph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)

    track: Mapped["VehicleTrack"] = relationship(back_populates="observations")


class Occupant(Base):
    __tablename__ = "occupants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    track_id: Mapped[int] = mapped_column(
        ForeignKey("vehicle_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    occupant_code: Mapped[str] = mapped_column(String(64), nullable=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False)
    helmet_status: Mapped[str] = mapped_column(
        String(32), default=HelmetStatus.NOT_APPLICABLE.value, nullable=False
    )
    helmet_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    seatbelt_status: Mapped[str] = mapped_column(
        String(32), default=SeatbeltStatus.NOT_APPLICABLE.value, nullable=False
    )
    seatbelt_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    track: Mapped["VehicleTrack"] = relationship(back_populates="occupants")
