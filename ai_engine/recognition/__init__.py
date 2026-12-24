"""TRAFFICMIND AI — License Plate OCR & Validation Package."""

from ai_engine.recognition.plate_ocr import OCRResult, PlateOCRRunner, preprocess_plate_image
from ai_engine.recognition.plate_validator import (
    AggregatedPlateResult,
    PlateAggregator,
    is_valid_indian_plate,
    normalize_plate_text,
)

__all__ = [
    "OCRResult",
    "PlateOCRRunner",
    "preprocess_plate_image",
    "AggregatedPlateResult",
    "PlateAggregator",
    "normalize_plate_text",
    "is_valid_indian_plate",
]
