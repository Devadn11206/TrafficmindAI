"""SQLAlchemy 2.0 ORM models for TRAFFICMIND AI (all 16 tables)."""

from backend.app.models.infrastructure import (
    Camera,
    CameraCalibration,
    Intersection,
    LaneConfiguration,
)
from backend.app.models.intelligence import (
    Detection,
    Evidence,
    NumberPlate,
    ReviewHistory,
    VehicleCount,
    VehicleWatchlist,
    Violation,
)
from backend.app.models.tracking import Occupant, VehicleObservation, VehicleTrack
from backend.app.models.user import User
from backend.app.models.video import ProcessingJob, Video

__all__ = [
    "User",
    "Intersection",
    "Camera",
    "CameraCalibration",
    "LaneConfiguration",
    "Video",
    "ProcessingJob",
    "VehicleTrack",
    "VehicleObservation",
    "Occupant",
    "Detection",
    "NumberPlate",
    "Violation",
    "Evidence",
    "VehicleCount",
    "ReviewHistory",
    "VehicleWatchlist",
]
