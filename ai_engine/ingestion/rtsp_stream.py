"""Thread-safe RTSP / IP camera stream reader with bounded ring buffer and auto-reconnect."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class BufferedFrame:
    frame_number: int
    timestamp_sec: float
    frame: np.ndarray


class RTSPStreamReader:
    """Background OpenCV/FFmpeg stream grabber with latest-frame ring buffer and backoff reconnect."""

    def __init__(
        self,
        source: str,
        max_buffer_frames: int = 150,
        target_fps: float = 15.0,
        loop_file: bool = True,
        on_status_change: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.source = source
        self.max_buffer_frames = max_buffer_frames
        self.target_fps = max(1.0, target_fps)
        self.loop_file = loop_file
        self.on_status_change = on_status_change

        self._ring: Deque[BufferedFrame] = deque(maxlen=max_buffer_frames)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.status: str = "stopped"
        self.frames_read: int = 0
        self.reconnect_attempts: int = 0
        self.measured_fps: float = 0.0
        self.last_error: Optional[str] = None
        self._start_ts: float = 0.0

    def _set_status(self, new_status: str) -> None:
        if self.status != new_status:
            self.status = new_status
            if self.on_status_change:
                try:
                    self.on_status_change(new_status)
                except Exception:
                    pass

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._start_ts = time.monotonic()
        self._set_status("starting")
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._set_status("stopped")

    def _open_capture(self) -> cv2.VideoCapture:
        if self.source.lower().startswith("rtsp://"):
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(self.source)
        return cap

    def _run_loop(self) -> None:
        backoff = 1.0
        frame_interval = 1.0 / self.target_fps
        fps_window_start = time.monotonic()
        fps_window_count = 0

        while not self._stop_event.is_set():
            cap = self._open_capture()
            if not cap.isOpened():
                self.reconnect_attempts += 1
                self.last_error = f"Unable to open stream source: {self.source}"
                self._set_status("degraded" if self.reconnect_attempts < 3 else "offline")
                cap.release()
                if self._stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2.0, 30.0)
                continue

            backoff = 1.0
            self.last_error = None
            self._set_status("online")

            try:
                while not self._stop_event.is_set():
                    t0 = time.monotonic()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if self.loop_file and not self.source.lower().startswith("rtsp://"):
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok2, frame2 = cap.read()
                            if ok2 and frame2 is not None:
                                frame = frame2
                            else:
                                break
                        else:
                            self.reconnect_attempts += 1
                            self.last_error = "Stream frame read failed; reconnecting."
                            self._set_status("degraded")
                            break

                    self.frames_read += 1
                    ts = time.monotonic() - self._start_ts
                    with self._lock:
                        self._ring.append(
                            BufferedFrame(
                                frame_number=self.frames_read,
                                timestamp_sec=ts,
                                frame=frame,
                            )
                        )

                    fps_window_count += 1
                    elapsed_win = time.monotonic() - fps_window_start
                    if elapsed_win >= 1.0:
                        self.measured_fps = round(fps_window_count / elapsed_win, 2)
                        fps_window_count = 0
                        fps_window_start = time.monotonic()

                    sleep_for = frame_interval - (time.monotonic() - t0)
                    if sleep_for > 0:
                        if self._stop_event.wait(sleep_for):
                            break
            finally:
                cap.release()

            if not self._stop_event.is_set():
                if self._stop_event.wait(backoff):
                    break
                backoff = min(backoff * 2.0, 30.0)

    def get_latest_frame(self) -> Optional[BufferedFrame]:
        with self._lock:
            return self._ring[-1] if self._ring else None

    def get_latest_jpeg(self, quality: int = 85) -> Optional[bytes]:
        item = self.get_latest_frame()
        if item is None:
            return None
        ok, buf = cv2.imencode(".jpg", item.frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None

    def get_ring_buffer_snapshot(self) -> List[BufferedFrame]:
        with self._lock:
            return list(self._ring)
