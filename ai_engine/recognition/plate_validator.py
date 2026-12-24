"""Indian registration normalization, regex validation, consensus voting, and no-fabrication guardrails."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

IN_STATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
IN_BH_REGEX = re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")


def normalize_plate_text(raw_text: str) -> str:
    """Strip spaces, hyphens, dots, and non-alphanumeric noise; uppercase."""
    return re.sub(r"[^A-Z0-9]", "", raw_text.upper())


def is_valid_indian_plate(text: str) -> bool:
    norm = normalize_plate_text(text)
    return bool(IN_STATE_REGEX.match(norm) or IN_BH_REGEX.match(norm))


@dataclass
class AggregatedPlateResult:
    track_code: str
    raw_text: Optional[str]
    normalized_text: Optional[str]
    ocr_confidence: float
    plate_status: str  # recognized | partial | unreadable
    best_plate_crop: Optional[object] = None


class PlateAggregator:
    """Confidence-weighted consensus voting across frames with strict no-fabrication."""

    def __init__(self, conf_threshold_ocr: float = 0.70) -> None:
        self.conf_threshold_ocr = conf_threshold_ocr
        self._votes: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._raw_map: Dict[str, str] = {}
        self._best_crop: Dict[str, object] = {}
        self._best_sharpness: Dict[str, float] = {}

    def record(
        self,
        track_code: str,
        raw_text: str,
        ocr_confidence: float,
        plate_crop: object,
        sharpness: float,
    ) -> None:
        if sharpness >= self._best_sharpness.get(track_code, -1.0):
            self._best_sharpness[track_code] = sharpness
            self._best_crop[track_code] = plate_crop

        norm = normalize_plate_text(raw_text)
        if not norm:
            return
        self._votes[track_code][norm] += ocr_confidence
        self._raw_map[norm] = raw_text

    def finalize_track(self, track_code: str) -> AggregatedPlateResult:
        crop = self._best_crop.get(track_code)
        votes = self._votes.get(track_code)
        if not votes:
            return AggregatedPlateResult(
                track_code=track_code,
                raw_text=None,
                normalized_text=None,
                ocr_confidence=0.0,
                plate_status="unreadable",
                best_plate_crop=crop,
            )

        best_norm, score = max(votes.items(), key=lambda kv: kv[1])
        total_score = sum(votes.values())
        conf = round(min(1.0, score / max(1e-6, total_score)), 4)

        if len(best_norm) >= 6 and (is_valid_indian_plate(best_norm) or conf >= self.conf_threshold_ocr):
            return AggregatedPlateResult(
                track_code=track_code,
                raw_text=self._raw_map.get(best_norm, best_norm),
                normalized_text=best_norm,
                ocr_confidence=conf,
                plate_status="recognized",
                best_plate_crop=crop,
            )

        if len(best_norm) >= 3:
            return AggregatedPlateResult(
                track_code=track_code,
                raw_text=self._raw_map.get(best_norm, best_norm),
                normalized_text=None,
                ocr_confidence=conf,
                plate_status="partial",
                best_plate_crop=crop,
            )

        return AggregatedPlateResult(
            track_code=track_code,
            raw_text=None,
            normalized_text=None,
            ocr_confidence=0.0,
            plate_status="unreadable",
            best_plate_crop=crop,
        )
