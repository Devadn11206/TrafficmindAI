"""Backend application settings loaded from .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent


class Settings(BaseSettings):
    """Pydantic BaseSettings for TRAFFICMIND AI backend."""

    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = Field(default="TRAFFICMIND AI", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    api_v1_prefix: str = Field(default="/api/v1", alias="API_V1_PREFIX")
    timezone: str = Field(default="Asia/Kolkata", alias="TIMEZONE")

    # PostgreSQL
    postgres_user: str = Field(default="trafficmind", alias="POSTGRES_USER")
    postgres_password: str = Field(default="trafficmind_dev", alias="POSTGRES_PASSWORD")
    postgres_db: str = Field(default="trafficmind_db", alias="POSTGRES_DB")
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5433, alias="POSTGRES_PORT")
    database_url: str = Field(
        default="postgresql+psycopg2://trafficmind:trafficmind_dev@localhost:5433/trafficmind_db",
        alias="DATABASE_URL",
    )

    # Redis
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")

    # MinIO
    minio_endpoint: str = Field(default="localhost:9000", alias="MINIO_ENDPOINT")
    minio_root_user: str = Field(default="trafficmind_admin", alias="MINIO_ROOT_USER")
    minio_root_password: str = Field(default="trafficmind_minio_secret", alias="MINIO_ROOT_PASSWORD")
    minio_secure: bool = Field(default=False, alias="MINIO_SECURE")
    minio_bucket_videos: str = Field(default="traffic-videos", alias="MINIO_BUCKET_VIDEOS")
    minio_bucket_evidence: str = Field(default="traffic-evidence", alias="MINIO_BUCKET_EVIDENCE")

    # Security / Auth
    auth_mode: str = Field(default="strict", alias="AUTH_MODE")
    jwt_secret_key: str = Field(
        default="change_me_in_production_super_secret_key", alias="JWT_SECRET_KEY"
    )
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    access_token_expire_minutes: int = Field(default=1440, alias="ACCESS_TOKEN_EXPIRE_MINUTES")

    # Local LLM (Ollama) for Traffic Intelligence Assistant
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen2.5:3b", alias="OLLAMA_MODEL")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings singleton."""
    return Settings()
