"""TRAFFICMIND AI — Vehicle Detection Package."""

from ai_engine.detection.vehicle_detector import (
    VehicleDetection,
    VehicleDetector,
    draw_vehicle_detections,
    normalize_vehicle_class,
)

__all__ = [
    "VehicleDetection",
    "VehicleDetector",
    "draw_vehicle_detections",
    "normalize_vehicle_class",
]
