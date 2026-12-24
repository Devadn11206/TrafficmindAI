"""Health check and system configuration endpoints."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ai_engine.config import get_ai_config
from backend.app.core.config import get_settings
from backend.app.core.database import check_db_health, get_db
from backend.app.core.redis_client import get_redis
from backend.app.core.storage import get_storage
from backend.app.models.infrastructure import Camera, Intersection
from backend.app.schemas.common import (
    CameraRead,
    GPUStatus,
    HealthStatusResponse,
    IntersectionRead,
    SystemConfigResponse,
)

router = APIRouter(tags=["System & Health"])


def _get_gpu_status() -> GPUStatus:
    ai_cfg = get_ai_config()
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return GPUStatus(
                cuda_available=True,
                device_name=torch.cuda.get_device_name(0),
                vram_total_gb=round(props.total_memory / (1024**3), 2),
                use_fp16=ai_cfg.use_fp16,
            )
    except ImportError:
        pass
    return GPUStatus(cuda_available=False, use_fp16=ai_cfg.use_fp16)


@router.get("/health", response_model=HealthStatusResponse)
def health_check() -> HealthStatusResponse:
    """Check PostgreSQL, Redis, MinIO, and GPU/CUDA availability."""
    settings = get_settings()
    pg_ok = check_db_health()
    redis_ok = get_redis().health_check()
    minio_ok = get_storage().health_check()
    gpu_status = _get_gpu_status()

    overall = "healthy" if (pg_ok and redis_ok and minio_ok) else "degraded"
    return HealthStatusResponse(
        status=overall,
        app_name=settings.app_name,
        environment=settings.app_env,
        timestamp_utc=datetime.now(timezone.utc),
        postgres=pg_ok,
        redis=redis_ok,
        minio=minio_ok,
        gpu=gpu_status,
    )


@router.get("/system/config", response_model=SystemConfigResponse)
def system_config() -> SystemConfigResponse:
    """Return active AI engine and system defaults."""
    settings = get_settings()
    ai_cfg = get_ai_config()
    return SystemConfigResponse(
        app_name=settings.app_name,
        timezone=settings.timezone,
        device=ai_cfg.get_torch_device(),
        max_vram_gb=ai_cfg.max_vram_gb,
        use_fp16=ai_cfg.use_fp16,
        default_imgsz=ai_cfg.default_imgsz,
        vehicle_classes=ai_cfg.vehicle_classes,
        helmet_statuses=ai_cfg.helmet_statuses,
        seatbelt_statuses=ai_cfg.seatbelt_statuses,
        signal_states=ai_cfg.signal_states,
        tracking=ai_cfg.tracking,
        retention_policy=ai_cfg.retention_policy,
    )


@router.get("/intersections", response_model=list[IntersectionRead])
def list_intersections(db: Session = Depends(get_db)) -> list[Intersection]:
    """List all configured intersections."""
    return db.query(Intersection).order_by(Intersection.id).all()


@router.get("/cameras", response_model=list[CameraRead])
def list_cameras(db: Session = Depends(get_db)) -> list[Camera]:
    """List all configured cameras."""
    return db.query(Camera).order_by(Camera.id).all()
