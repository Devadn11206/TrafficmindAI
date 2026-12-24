"""Domain enums for TRAFFICMIND AI."""

from __future__ import annotations

from enum import Enum


class UserRole(str, Enum):
    ADMIN = "admin"
    OPERATOR = "operator"
    REVIEWER = "reviewer"


class CameraAngle(str, Enum):
    OVERVIEW = "overview"
    CLOSEUP = "closeup"
    HYBRID = "hybrid"


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class VehicleClass(str, Enum):
    MOTORCYCLE = "motorcycle"
    SCOOTER = "scooter"
    CAR = "car"
    AUTO_RICKSHAW = "auto_rickshaw"
    BUS = "bus"
    TRUCK = "truck"
    VAN = "van"
    OTHER = "other"


class OccupantRole(str, Enum):
    RIDER = "rider"
    PASSENGER = "passenger"
    DRIVER = "driver"
    FRONT_PASSENGER = "front_passenger"


class HelmetStatus(str, Enum):
    WORN = "worn"
    NOT_WORN = "not_worn"
    UNCERTAIN = "uncertain"
    NOT_APPLICABLE = "not_applicable"


class SeatbeltStatus(str, Enum):
    WORN = "worn"
    NOT_WORN = "not_worn"
    UNCERTAIN = "uncertain"
    NOT_APPLICABLE = "not_applicable"


class SignalState(str, Enum):
    RED = "red"
    YELLOW = "yellow"
    GREEN = "green"
    UNKNOWN = "unknown"


class ViolationType(str, Enum):
    NO_HELMET = "no_helmet"
    NO_SEATBELT = "no_seatbelt"
    OVERSPEEDING = "overspeeding"
    RED_LIGHT_JUMP = "red_light_jump"
    RASH_DRIVING = "rash_driving"
    WRONG_WAY = "wrong_way"
    SUDDEN_LANE_CHANGE = "sudden_lane_change"
    DANGEROUS_WEAVING = "dangerous_weaving"
    UNSAFE_PROXIMITY = "unsafe_proximity"
    ABRUPT_ACCELERATION = "abrupt_acceleration"
    ABRUPT_DECELERATION = "abrupt_deceleration"
    DANGEROUS_TURNING = "dangerous_turning"
    TRIPLE_RIDING = "triple_riding"
    WATCHLIST_ALERT = "watchlist_alert"


class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    NEEDS_REVIEW = "needs_review"


class EvidenceType(str, Enum):
    FULL_FRAME = "full_frame"
    VEHICLE_CROP = "vehicle_crop"
    VIOLATION_CROP = "violation_crop"
    PLATE_CROP = "plate_crop"
    VIDEO_CLIP = "video_clip"
