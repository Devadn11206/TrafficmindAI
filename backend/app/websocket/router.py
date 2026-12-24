"""WebSocket endpoint supporting channel subscriptions, heartbeats, and Redis fan-out."""

from __future__ import annotations

import json
from typing import Any, Dict

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.app.websocket.manager import ws_manager

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Channel-scoped WebSocket endpoint mounted under /api/v1/ws."""
    await ws_manager.connect(websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg: Dict[str, Any] = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "detail": "Invalid JSON payload."})
                continue

            action = str(msg.get("action", "")).lower()
            channel = str(msg.get("channel", "")).strip()

            if action == "subscribe" and channel:
                ws_manager.subscribe(websocket, channel)
                await websocket.send_json({"type": "subscribed", "channel": channel})
            elif action == "unsubscribe" and channel:
                ws_manager.unsubscribe(websocket, channel)
                await websocket.send_json({"type": "unsubscribed", "channel": channel})
            elif action == "ping" or msg.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
            else:
                await websocket.send_json({"type": "ack", "received": msg})
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
