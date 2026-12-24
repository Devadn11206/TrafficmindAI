"""Hybrid ROI + HSV traffic signal state recognizer with temporal debouncing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from backend.app.schemas.enums import SignalState


@dataclass
class SignalReading:
    state: str  # red | yellow | green | unknown
    confidence: float
    roi_bbox: Optional[List[int]] = None


def classify_signal_roi(
    frame: np.ndarray,
    roi_bbox: List[int],
    orientation: str = "vertical",
    conf_threshold: float = 0.60,
) -> SignalReading:
    """Classify active lamp (red/yellow/green/unknown) inside a traffic signal housing ROI."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in roi_bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return SignalReading(state=SignalState.UNKNOWN.value, confidence=0.0, roi_bbox=roi_bbox)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch, cw = crop.shape[:2]

    # Split into 3 lamp zones (top/mid/bot for vertical, left/mid/right for horizontal)
    if orientation == "horizontal":
        t = cw // 3
        zones = [hsv[:, :t], hsv[:, t : 2 * t], hsv[:, 2 * t :]]
    else:
        t = ch // 3
        zones = [hsv[:t, :], hsv[t : 2 * t, :], hsv[2 * t :, :]]

    # Score each zone by brightness (V) * saturation (S) and color-specific HSV masks
    def _zone_energy(z: np.ndarray, color: str) -> float:
        if z.size == 0:
            return 0.0
        h_ch, s_ch, v_ch = z[:, :, 0], z[:, :, 1], z[:, :, 2]
        bright = (v_ch > 130) & (s_ch > 80)
        if color == "red":
            mask = bright & ((h_ch <= 12) | (h_ch >= 165))
        elif color == "yellow":
            mask = bright & (h_ch >= 15) & (h_ch <= 38)
        else:  # green
            mask = bright & (h_ch >= 40) & (h_ch <= 95)
        ratio = float(np.mean(mask))
        mean_v = float(np.mean(v_ch[mask])) / 255.0 if np.any(mask) else 0.0
        return ratio * 0.7 + mean_v * 0.3

    scores = {
        SignalState.RED.value: _zone_energy(zones[0], "red"),
        SignalState.YELLOW.value: _zone_energy(zones[1], "yellow"),
        SignalState.GREEN.value: _zone_energy(zones[2], "green"),
    }

    best_state, best_score = max(scores.items(), key=lambda kv: kv[1])
    total_score = sum(scores.values())
    if best_score < 0.12 or total_score <= 0:
        return SignalReading(state=SignalState.UNKNOWN.value, confidence=0.0, roi_bbox=roi_bbox)

    conf = round(min(0.99, best_score / max(1e-6, total_score)), 4)
    if conf < conf_threshold:
        return SignalReading(state=SignalState.UNKNOWN.value, confidence=conf, roi_bbox=roi_bbox)

    return SignalReading(state=best_state, confidence=conf, roi_bbox=roi_bbox)


class SignalStateTracker:
    """Temporal debouncer tracking exact signal state transition timestamps."""

    def __init__(self, window_size: int = 3) -> None:
        self.window: Deque[str] = deque(maxlen=max(1, window_size))
        self.current_state: str = SignalState.UNKNOWN.value
        self.state_since_sec: float = 0.0
        self.history: List[Tuple[int, float, str]] = []

    def update(self, raw_state: str, frame_number: int, timestamp_sec: float) -> str:
        self.window.append(raw_state)
        # Majority vote over debouncing window
        counts = {}
        for s in self.window:
            counts[s] = counts.get(s, 0) + 1
        debounced = max(counts.items(), key=lambda kv: kv[1])[0]

        if debounced != self.current_state:
            self.current_state = debounced
            self.state_since_sec = timestamp_sec

        self.history.append((frame_number, timestamp_sec, self.current_state))
        return self.current_state

    def red_duration_at(self, timestamp_sec: float) -> float:
        if self.current_state != SignalState.RED.value:
            return 0.0
        return max(0.0, round(timestamp_sec - self.state_since_sec, 3))
