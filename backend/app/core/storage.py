"""MinIO S3-compatible object storage client wrapper."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Optional

from minio import Minio

from backend.app.core.config import get_settings


class MinIOStorage:
    """Wrapper around MinIO client for video and evidence storage."""

    def __init__(self) -> None:
        settings = get_settings()
        self.client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_root_user,
            secret_key=settings.minio_root_password,
            secure=settings.minio_secure,
        )
        self.bucket_videos = settings.minio_bucket_videos
        self.bucket_evidence = settings.minio_bucket_evidence

    def ensure_bucket(self, bucket_name: str) -> None:
        """Create bucket if it does not exist."""
        if not self.client.bucket_exists(bucket_name):
            self.client.make_bucket(bucket_name)

    def upload_file(
        self,
        bucket_name: str,
        object_name: str,
        file_path: str | Path,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Upload a local file to MinIO and return the object path."""
        self.ensure_bucket(bucket_name)
        self.client.fput_object(
            bucket_name,
            object_name,
            str(file_path),
            content_type=content_type,
        )
        return f"{bucket_name}/{object_name}"

    def upload_bytes(
        self,
        bucket_name: str,
        object_name: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Upload raw bytes to MinIO and return the object path."""
        import io

        self.ensure_bucket(bucket_name)
        self.client.put_object(
            bucket_name,
            object_name,
            io.BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
        return f"{bucket_name}/{object_name}"

    def list_objects(self, bucket_name: str, prefix: str) -> list[str]:
        """List object names under a prefix."""
        if not self.client.bucket_exists(bucket_name):
            return []
        return [obj.object_name for obj in self.client.list_objects(bucket_name, prefix=prefix, recursive=True)]

    def get_presigned_url(
        self, bucket_name: str, object_name: str, expires_seconds: int = 3600
    ) -> str:
        """Generate a presigned GET URL for an object."""
        return self.client.presigned_get_object(
            bucket_name,
            object_name,
            expires=timedelta(seconds=expires_seconds),
        )

    def health_check(self) -> bool:
        """Verify MinIO connectivity and required buckets."""
        try:
            return self.client.bucket_exists(self.bucket_videos) and self.client.bucket_exists(
                self.bucket_evidence
            )
        except Exception:
            return False


_storage_instance: Optional[MinIOStorage] = None


def get_storage() -> MinIOStorage:
    """Return cached MinIOStorage instance."""
    global _storage_instance
    if _storage_instance is None:
        _storage_instance = MinIOStorage()
    return _storage_instance
