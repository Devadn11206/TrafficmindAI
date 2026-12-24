"""TRAFFICMIND AI — Occupant & Central Vehicle Intelligence Correlation Package."""

from ai_engine.correlation.event_correlator import (
    EventCorrelator,
    UnifiedViolationEvent,
    VehicleIntelligenceRecord,
)
from ai_engine.correlation.occupant_associator import (
    HelmetViolationCandidate,
    OccupantAggregate,
    OccupantAssociator,
)
from ai_engine.correlation.vehicle_associator import AssociatedVehicle, associate_vehicles

__all__ = [
    "OccupantAggregate",
    "HelmetViolationCandidate",
    "OccupantAssociator",
    "AssociatedVehicle",
    "associate_vehicles",
    "UnifiedViolationEvent",
    "VehicleIntelligenceRecord",
    "EventCorrelator",
]
