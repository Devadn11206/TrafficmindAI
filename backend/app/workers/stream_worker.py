"""Stream worker managing live RTSP camera sessions and micro-batch updates."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from ai_engine.ingestion.rtsp_stream import RTSPStreamReader
from backend.app.core.database import SessionLocal
from backend.app.models.infrastructure import Camera
from backend.app.websocket.manager import ws_manager


@dataclass
class StreamSession:
    camera_id: int
    camera_code: str
    source_url: str
    reader: RTSPStreamReader
    started_at: datetime
    worker_thread: Optional[threading.Thread] = None
    stop_event: Optional[threading.Event] = None


class StreamWorkerManager:
    """Singleton manager for active RTSP camera stream sessions."""

    def __init__(self) -> None:
        self._sessions: Dict[int, StreamSession] = {}
        self._lock = threading.Lock()

    def _on_camera_status(self, camera_id: int, camera_code: str, new_status: str) -> None:
        db = SessionLocal()
        try:
            cam = db.query(Camera).filter(Camera.id == camera_id).first()
            if cam:
                cam.operational_status = (
                    "online" if new_status == "online" else ("degraded" if new_status in {"starting", "degraded"} else "offline")
                )
                db.commit()
        except Exception:
            db.rollback()
        finally:
            db.close()

        ws_manager.publish_sync(
            f"camera:{camera_id}",
            "camera_status",
            {
                "camera_id": camera_id,
                "camera_code": camera_code,
                "operational_status": new_status,
            },
        )

    def start_stream(
        self,
        db: Session,
        camera_id: int,
        stream_url_override: Optional[str] = None,
    ) -> Dict[str, object]:
        cam = db.query(Camera).filter(Camera.id == camera_id).first()
        if not cam:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")

        source = (stream_url_override or cam.stream_url or "").strip()
        if not source:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Camera has no stream_url configured and no override was provided.",
            )

        with self._lock:
            existing = self._sessions.get(camera_id)
            if existing and existing.reader.status in {"starting", "online", "degraded"}:
                return self.get_status(db=db, camera_id=camera_id)

            reader = RTSPStreamReader(
                source=source,
                max_buffer_frames=150,
                target_fps=min(15.0, float(cam.fps or 15.0)),
                on_status_change=lambda st: self._on_camera_status(camera_id, cam.camera_code, st),
            )
            stop_ev = threading.Event()
            session = StreamSession(
                camera_id=camera_id,
                camera_code=cam.camera_code,
                source_url=source,
                reader=reader,
                started_at=datetime.now(timezone.utc),
                stop_event=stop_ev,
            )
            reader.start()

            def _micro_batch_loop() -> None:
                while not stop_ev.wait(5.0):
                    latest = reader.get_latest_frame()
                    if latest is not None:
                        ws_manager.publish_sync(
                            f"camera:{camera_id}",
                            "traffic_stats_updated",
                            {
                                "camera_id": camera_id,
                                "camera_code": cam.camera_code,
                                "frames_read": reader.frames_read,
                                "measured_fps": reader.measured_fps,
                                "stream_status": reader.status,
                            },
                        )

            t = threading.Thread(target=_micro_batch_loop, daemon=True)
            session.worker_thread = t
            t.start()
            self._sessions[camera_id] = session

        return self.get_status(db=db, camera_id=camera_id)

    def stop_stream(self, db: Session, camera_id: int) -> Dict[str, object]:
        with self._lock:
            session = self._sessions.pop(camera_id, None)
        if session:
            if session.stop_event:
                session.stop_event.set()
            session.reader.stop()
            if session.worker_thread and session.worker_thread.is_alive():
                session.worker_thread.join(timeout=2.0)

        cam = db.query(Camera).filter(Camera.id == camera_id).first()
        if not cam:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")
        cam.operational_status = "offline"
        db.commit()
        ws_manager.publish_sync(
            f"camera:{camera_id}",
            "camera_status",
            {
                "camera_id": camera_id,
                "camera_code": cam.camera_code,
                "operational_status": "stopped",
            },
        )
        return self.get_status(db=db, camera_id=camera_id)

    def get_status(self, db: Session, camera_id: int) -> Dict[str, object]:
        cam = db.query(Camera).filter(Camera.id == camera_id).first()
        if not cam:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Camera not found.")

        with self._lock:
            session = self._sessions.get(camera_id)

        if not session:
            return {
                "camera_id": cam.id,
                "camera_code": cam.camera_code,
                "stream_status": "stopped",
                "source_url": cam.stream_url,
                "frames_read": 0,
                "measured_fps": 0.0,
                "reconnect_attempts": 0,
                "last_error": None,
                "buffer_size": 0,
            }

        return {
            "camera_id": cam.id,
            "camera_code": cam.camera_code,
            "stream_status": session.reader.status,
            "source_url": session.source_url,
            "frames_read": session.reader.frames_read,
            "measured_fps": session.reader.measured_fps,
            "reconnect_attempts": session.reader.reconnect_attempts,
            "last_error": session.reader.last_error,
            "buffer_size": len(session.reader.get_ring_buffer_snapshot()),
        }

    def get_snapshot_jpeg(self, db: Session, camera_id: int) -> bytes:
        with self._lock:
            session = self._sessions.get(camera_id)
        if not session:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No active stream session for this camera.",
            )
        jpg = session.reader.get_latest_jpeg()
        if not jpg:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Stream is starting; no frame buffered yet.",
            )
        return jpg


stream_manager = StreamWorkerManager()
