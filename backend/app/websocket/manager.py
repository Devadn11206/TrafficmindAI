"""Channel-scoped WebSocket ConnectionManager with Redis Pub/Sub fan-out."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set

from fastapi import WebSocket

from backend.app.core.redis_client import get_redis

REDIS_EVENTS_CHANNEL = "trafficmind:events"


class ChannelConnectionManager:
    """Manages WebSocket clients subscribed to logical channels (job:{id}, camera:{id}, violations:all, system:status)."""

    def __init__(self) -> None:
        self._channels: Dict[str, Set[WebSocket]] = defaultdict(set)
        self._client_channels: Dict[WebSocket, Set[str]] = defaultdict(set)
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._client_channels.setdefault(websocket, set())
        if self._loop is None:
            self._loop = asyncio.get_running_loop()

    def disconnect(self, websocket: WebSocket) -> None:
        channels = self._client_channels.pop(websocket, set())
        for ch in channels:
            subs = self._channels.get(ch)
            if subs:
                subs.discard(websocket)
                if not subs:
                    self._channels.pop(ch, None)

    def subscribe(self, websocket: WebSocket, channel: str) -> None:
        ch = channel.strip()
        if not ch:
            return
        self._channels[ch].add(websocket)
        self._client_channels[websocket].add(ch)

    def unsubscribe(self, websocket: WebSocket, channel: str) -> None:
        ch = channel.strip()
        if ch in self._channels:
            self._channels[ch].discard(websocket)
            if not self._channels[ch]:
                self._channels.pop(ch, None)
        if websocket in self._client_channels:
            self._client_channels[websocket].discard(ch)

    async def broadcast_channel(self, channel: str, message: Dict[str, Any]) -> None:
        subscribers = list(self._channels.get(channel, ()))
        if not subscribers:
            return
        payload = json.dumps(message, default=str)
        dead: list[WebSocket] = []
        for ws in subscribers:
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)

    def publish_sync(self, channel: str, event_type: str, data: Dict[str, Any]) -> None:
        """Publish an event from synchronous worker/service code to Redis and local WS subscribers."""
        envelope: Dict[str, Any] = {
            "channel": channel,
            "type": event_type,
            "data": data,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        # 1. Try Redis Pub/Sub for multi-worker fan-out
        try:
            get_redis().publish(REDIS_EVENTS_CHANNEL, json.dumps(envelope, default=str))
        except Exception:
            pass

        # 2. Also dispatch locally on the running asyncio loop if available
        if self._loop is not None and not self._loop.is_closed():
            try:
                running = asyncio.get_running_loop()
                if running is self._loop:
                    asyncio.create_task(self.broadcast_channel(channel, envelope))
                    return
            except RuntimeError:
                pass
            try:
                asyncio.run_coroutine_threadsafe(
                    self.broadcast_channel(channel, envelope), self._loop
                )
            except Exception:
                pass


ws_manager = ChannelConnectionManager()
