"""Infrastructure ORM models: intersections, cameras, camera_calibrations, lane_configurations."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.core.database import Base
from backend.app.schemas.enums import CameraAngle


class Intersection(Base):
    __tablename__ = "intersections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    city: Mapped[str] = mapped_column(String(128), nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    cameras: Mapped[List["Camera"]] = relationship(
        back_populates="intersection", cascade="all, delete-orphan"
    )


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    intersection_id: Mapped[int] = mapped_column(
        ForeignKey("intersections.id", ondelete="CASCADE"), nullable=False, index=True
    )
    camera_code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    stream_url: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    camera_angle: Mapped[str] = mapped_column(
        String(32), default=CameraAngle.HYBRID.value, nullable=False
    )
    resolution_width: Mapped[int] = mapped_column(Integer, default=1920, nullable=False)
    resolution_height: Mapped[int] = mapped_column(Integer, default=1080, nullable=False)
    fps: Mapped[float] = mapped_column(Float, default=30.0, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    operational_status: Mapped[str] = mapped_column(String(32), default="online", nullable=False)
    signal_roi_coords: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    red_light_grace_sec: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    intersection: Mapped["Intersection"] = relationship(back_populates="cameras")
    calibration: Mapped[Optional["CameraCalibration"]] = relationship(
        back_populates="camera", uselist=False, cascade="all, delete-orphan"
    )
    lanes: Mapped[List["LaneConfiguration"]] = relationship(
        back_populates="camera", cascade="all, delete-orphan"
    )


class CameraCalibration(Base):
    __tablename__ = "camera_calibrations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[int] = mapped_column(
        ForeignKey("cameras.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    homography_matrix: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    reference_points: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    pixels_per_meter: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    speed_tolerance_kmph: Mapped[float] = mapped_column(Float, default=5.0, nullable=False)
    is_calibrated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    calibrated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    camera: Mapped["Camera"] = relationship(back_populates="calibration")


class LaneConfiguration(Base):
    __tablename__ = "lane_configurations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[int] = mapped_column(
        ForeignKey("cameras.id", ondelete="CASCADE"), nullable=False, index=True
    )
    lane_number: Mapped[int] = mapped_column(Integer, nullable=False)
    lane_name: Mapped[str] = mapped_column(String(128), nullable=False)
    polygon_coords: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    allowed_direction_deg: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    stop_line_coords: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    counting_line_coords: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    speed_limit_kmph: Mapped[float] = mapped_column(Float, default=40.0, nullable=False)

    camera: Mapped["Camera"] = relationship(back_populates="lanes")
