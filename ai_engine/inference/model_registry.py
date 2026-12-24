"""4 GB VRAM-safe model loader/unloader (FP16, single active heavy model guard, runtime selector)."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Optional

import numpy as np

from ai_engine.config import ROOT_DIR, get_ai_config


class ModelRegistry:
    """Manages loading and unloading YOLO models safely on 4 GB VRAM GPUs."""

    def __init__(self) -> None:
        self._active_model = None
        self._active_model_name: Optional[str] = None

    @staticmethod
    def resolve_runtime_path(pt_path: str) -> str:
        """Select .engine -> .onnx -> .pt based on MODEL_RUNTIME=auto|pt|onnx|engine."""
        runtime = os.getenv("MODEL_RUNTIME", "auto").strip().lower()
        p = Path(pt_path)
        if runtime == "pt":
            return str(p)
        if runtime == "engine":
            eng = p.with_suffix(".engine")
            return str(eng) if eng.is_file() else str(p)
        if runtime == "onnx":
            onnx_p = p.with_suffix(".onnx")
            return str(onnx_p) if onnx_p.is_file() else str(p)

        # auto: prefer TensorRT .engine, then FP16 .onnx, then .pt
        for suffix in (".engine", ".onnx"):
            cand = p.with_suffix(suffix)
            if cand.is_file():
                return str(cand)
        return str(p)

    def _resolve_env_or_fallback(self, env_key: str, default_rel: str, fallbacks: tuple[str, ...] = ()) -> str:
        env_path = os.getenv(env_key, default_rel)
        candidate = ROOT_DIR / env_path
        if candidate.is_file():
            return str(candidate)
        for fb in fallbacks:
            fb_path = ROOT_DIR / fb
            if fb_path.is_file():
                return str(fb_path)
        return str(candidate)

    def resolve_vehicle_model_path(self) -> str:
        return self._resolve_env_or_fallback(
            "VEHICLE_MODEL_PATH",
            "yolo26s.pt",
            ("model_weights/vehicle_best.pt", "model_weights/yolo26s.pt", "yolo11s.pt"),
        )

    def resolve_helmet_model_path(self) -> str:
        return self._resolve_env_or_fallback("HELMET_MODEL_PATH", "model_weights/helmet_best.pt")

    def resolve_seatbelt_model_path(self) -> str:
        return self._resolve_env_or_fallback("SEATBELT_MODEL_PATH", "model_weights/seatbelt_best.pt")

    def resolve_plate_model_path(self) -> str:
        return self._resolve_env_or_fallback("PLATE_MODEL_PATH", "model_weights/plate_best.pt")

    def unload_all(self) -> None:
        """Unload active model and free GPU VRAM."""
        if self._active_model is not None:
            del self._active_model
            self._active_model = None
            self._active_model_name = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _load_and_warmup(self, pt_path: str, warmup_imgsz: int):
        """Load preferred runtime (engine/onnx/pt) and warm up, falling back to .pt on error."""
        from ultralytics import YOLO

        preferred = self.resolve_runtime_path(pt_path)
        if self._active_model is not None and self._active_model_name == preferred:
            return self._active_model

        self.unload_all()
        ai_cfg = get_ai_config()
        device = ai_cfg.get_torch_device()
        dummy = np.zeros((warmup_imgsz, warmup_imgsz, 3), dtype=np.uint8)

        for candidate in (preferred, pt_path) if preferred != pt_path else (pt_path,):
            try:
                model = YOLO(candidate)
                model.predict(
                    dummy,
                    imgsz=warmup_imgsz,
                    device=device,
                    half=(ai_cfg.use_fp16 and device != "cpu" and not candidate.endswith(".onnx")),
                    verbose=False,
                )
                self._active_model = model
                self._active_model_name = candidate
                return model
            except Exception:
                self.unload_all()
                if candidate == pt_path:
                    raise
        raise RuntimeError(f"Failed to load model {pt_path}")

    def load_vehicle_detector(self):
        ai_cfg = get_ai_config()
        return self._load_and_warmup(self.resolve_vehicle_model_path(), ai_cfg.default_imgsz)

    def load_helmet_detector(self):
        return self._load_and_warmup(self.resolve_helmet_model_path(), 320)

    def load_seatbelt_detector(self):
        return self._load_and_warmup(self.resolve_seatbelt_model_path(), 320)

    def load_plate_detector(self):
        return self._load_and_warmup(self.resolve_plate_model_path(), 320)


_registry_singleton: Optional[ModelRegistry] = None


def get_model_registry() -> ModelRegistry:
    global _registry_singleton
    if _registry_singleton is None:
        _registry_singleton = ModelRegistry()
    return _registry_singleton
