"""Redis queue consumer for video processing jobs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.redis_client import get_redis
from backend.app.services.detection_service import run_phase3_detection_job
from backend.app.services.video_service import VIDEO_PROCESSING_QUEUE


def run_worker_loop() -> None:
    """Blocking Redis BLPOP loop for standalone worker execution."""
    redis_client = get_redis().client
    print(f"TRAFFICMIND Video Worker listening on {VIDEO_PROCESSING_QUEUE}...")
    while True:
        item = redis_client.blpop(VIDEO_PROCESSING_QUEUE, timeout=5)
        if not item:
            continue
        _queue, raw_payload = item
        try:
            payload = json.loads(raw_payload)
            job_id = int(payload["job_id"])
            mode = payload.get("mode", "ai_pipeline")
            if mode == "ai_pipeline":
                run_phase3_detection_job(job_id)
        except Exception as exc:
            print(f"Worker error processing payload {raw_payload}: {exc}")


if __name__ == "__main__":
    run_worker_loop()
