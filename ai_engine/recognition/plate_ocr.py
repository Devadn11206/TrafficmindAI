"""OpenCV preprocessing (CLAHE, upscaling, 2-line stacking) + PaddleOCR runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np


@dataclass
class OCRResult:
    raw_text: str
    confidence: float


def preprocess_plate_image(plate_img: np.ndarray) -> np.ndarray:
    """Upscale small plates, apply CLAHE contrast, and stack 2-line plates horizontally."""
    if plate_img.size == 0:
        return plate_img

    h, w = plate_img.shape[:2]
    # Handle 2-line Indian motorcycle/auto-rickshaw plates (aspect ratio < 2.2)
    if h > 0 and (w / float(h)) < 2.2 and h >= 20:
        mid = h // 2
        top_row = plate_img[:mid, :]
        bot_row = plate_img[mid:, :]
        th = max(top_row.shape[0], bot_row.shape[0])
        top_r = cv2.resize(top_row, (top_row.shape[1], th), interpolation=cv2.INTER_CUBIC)
        bot_r = cv2.resize(bot_row, (bot_row.shape[1], th), interpolation=cv2.INTER_CUBIC)
        plate_img = np.hstack([top_r, bot_r])
        h, w = plate_img.shape[:2]

    if h < 48:
        scale = 48.0 / max(1, h)
        plate_img = cv2.resize(
            plate_img,
            (int(round(w * scale)), 48),
            interpolation=cv2.INTER_CUBIC,
        )

    lab = cv2.cvtColor(plate_img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l_ch)
    enhanced = cv2.merge((cl, a_ch, b_ch))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


class PlateOCRRunner:
    """CPU-safe PaddleOCR wrapper for license plate text extraction."""

    def __init__(self) -> None:
        self._ocr = None

    def _get_ocr(self):
        if self._ocr is None:
            from paddleocr import PaddleOCR

            self._ocr = PaddleOCR(use_textline_orientation=True, lang="en")
        return self._ocr

    def read_plate(self, plate_img: np.ndarray) -> OCRResult:
        if plate_img.size == 0:
            return OCRResult(raw_text="", confidence=0.0)

        ocr = self._get_ocr()
        candidates: List[OCRResult] = []
        for img in (preprocess_plate_image(plate_img), plate_img):
            try:
                res = ocr.predict(img)
            except Exception:
                continue
            if not res:
                continue
            texts: List[str] = []
            confs: List[float] = []
            for item in res:
                if isinstance(item, dict) and "rec_texts" in item:
                    texts.extend(str(t) for t in item.get("rec_texts", []))
                    confs.extend(float(s) for s in item.get("rec_scores", []))
                elif isinstance(item, list):
                    for line in item:
                        if len(line) >= 2 and isinstance(line[1], (list, tuple)) and len(line[1]) >= 2:
                            texts.append(str(line[1][0]))
                            confs.append(float(line[1][1]))
            if texts:
                avg_conf = sum(confs) / len(confs) if confs else 0.0
                candidates.append(OCRResult(raw_text="".join(texts), confidence=round(avg_conf, 4)))

        if not candidates:
            return OCRResult(raw_text="", confidence=0.0)
        return max(candidates, key=lambda c: c.confidence)
