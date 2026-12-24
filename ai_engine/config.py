"""Pydantic-backed AI Engine configuration loader reading .env and configs/system_defaults.yaml."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_YAML_PATH = ROOT_DIR / "configs" / "system_defaults.yaml"


def _load_yaml_defaults(path: Path = DEFAULT_YAML_PATH) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


class AIEngineConfig(BaseSettings):
    """Hardware-aware AI engine configuration for 4 GB VRAM discipline."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Hardware & VRAM profile
    device: str = Field(default="cuda", alias="DEVICE")
    max_vram_gb: float = Field(default=4.0, alias="MAX_VRAM_GB")
    use_fp16: bool = Field(default=True, alias="USE_FP16")
    default_imgsz: int = Field(default=640, alias="DEFAULT_IMAGE_SIZE")
    detection_frame_stride: int = Field(default=2, alias="DETECTION_FRAME_STRIDE")
    sequential_model_execution: bool = True
    unload_after_stage: bool = True

    # Confidence thresholds
    conf_threshold_vehicle: float = Field(default=0.45, alias="CONF_THRESHOLD_VEHICLE")
    conf_threshold_plate: float = Field(default=0.50, alias="CONF_THRESHOLD_PLATE")

    # Domain enums & defaults loaded from system_defaults.yaml
    vehicle_classes: List[str] = Field(default_factory=list)
    helmet_statuses: List[str] = Field(default_factory=list)
    seatbelt_statuses: List[str] = Field(default_factory=list)
    signal_states: List[str] = Field(default_factory=list)
    tracking: Dict[str, Any] = Field(default_factory=dict)
    retention_policy: Dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        defaults = _load_yaml_defaults()
        if not self.vehicle_classes:
            self.vehicle_classes = defaults.get("vehicle_classes", [])
        if not self.helmet_statuses:
            self.helmet_statuses = defaults.get("helmet_statuses", [])
        if not self.seatbelt_statuses:
            self.seatbelt_statuses = defaults.get("seatbelt_statuses", [])
        if not self.signal_states:
            self.signal_states = defaults.get("signal_states", [])
        if not self.tracking:
            self.tracking = defaults.get("tracking", {})
        if not self.retention_policy:
            self.retention_policy = defaults.get("retention_policy", {})

    def get_torch_device(self) -> str:
        """Validate CUDA availability and enforce memory-conscious defaults for 4 GB VRAM."""
        try:
            import torch

            if self.device.startswith("cuda") and torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_gb = props.total_memory / (1024**3)
                if vram_gb <= self.max_vram_gb + 0.5:
                    torch.backends.cudnn.benchmark = True
                return "cuda:0"
        except ImportError:
            pass
        return "cpu"


@lru_cache(maxsize=1)
def get_ai_config() -> AIEngineConfig:
    """Return cached AIEngineConfig singleton."""
    return AIEngineConfig()
