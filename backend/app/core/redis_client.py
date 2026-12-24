"""Redis client wrapper for health checks, job queues, and pub/sub."""

from __future__ import annotations

from typing import Optional

import redis

from backend.app.core.config import get_settings


class RedisClient:
    """Wrapper around redis-py client."""

    def __init__(self) -> None:
        settings = get_settings()
        self.client = redis.Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=3,
        )

    def health_check(self) -> bool:
        """Verify Redis connectivity via PING."""
        try:
            return bool(self.client.ping())
        except Exception:
            return False

    def enqueue(self, queue_name: str, payload: str) -> int:
        """Push a serialized job payload onto a Redis list."""
        return int(self.client.rpush(queue_name, payload))

    def publish(self, channel: str, message: str) -> int:
        """Publish a message to a Redis pub/sub channel."""
        return int(self.client.publish(channel, message))


_redis_instance: Optional[RedisClient] = None


def get_redis() -> RedisClient:
    """Return cached RedisClient instance."""
    global _redis_instance
    if _redis_instance is None:
        _redis_instance = RedisClient()
    return _redis_instance
