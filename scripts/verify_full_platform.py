"""Complete end-to-end platform audit script for TRAFFICMIND AI (Phases 1-16)."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _check_infra() -> tuple[bool, str]:
    from sqlalchemy import text
    from backend.app.core.database import engine
    from backend.app.core.redis_client import get_redis
    from backend.app.core.storage import get_storage

    pg_ok = False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            pg_ok = True
    except Exception:
        pg_ok = False

    redis_ok = get_redis().health_check()
    minio_ok = get_storage().health_check()
    detail = f"Postgres={'UP' if pg_ok else 'OFFLINE'}, Redis={'UP' if redis_ok else 'OFFLINE'}, MinIO={'UP' if minio_ok else 'OFFLINE'}"
    return (pg_ok and redis_ok and minio_ok), detail


def _run_ai_dry_run() -> tuple[bool, str]:
    import cv2
    import numpy as np
    from ai_engine.inference.inference_engine import VideoInferenceEngine

    sample_dir = ROOT_DIR / "sample_videos"
    mp4s = sorted(sample_dir.glob("*.mp4")) if sample_dir.is_dir() else []

    with tempfile.TemporaryDirectory() as tmp:
        source_name = mp4s[0].name if mp4s else "audit_dummy.mp4"
        video_path = Path(tmp) / "audit_short.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
        if mp4s:
            cap = cv2.VideoCapture(str(mp4s[0]))
            for _ in range(15):
                ok, frame = cap.read()
                if not ok:
                    break
                writer.write(cv2.resize(frame, (640, 360)))
            cap.release()
        else:
            for _ in range(10):
                writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
        writer.release()

        out_mp4 = Path(tmp) / "audit_annotated.mp4"
        engine = VideoInferenceEngine(frame_stride=3)
        result = engine.run_vehicle_detection(
            video_path=video_path,
            output_mp4_path=out_mp4,
        )
        detail = (
            f"video={source_name}, tracks={len(result.tracks)}, "
            f"occupants={len(result.occupants)}, plates={len(result.plates)}, "
            f"violations={len(result.violations)}"
        )
        return True, detail


def _check_api_and_ws() -> tuple[bool, str]:
    from fastapi.testclient import TestClient
    from backend.app.main import app

    paths = set(app.openapi().get("paths", {}).keys())
    try:
        with TestClient(app).websocket_connect("/api/v1/ws") as ws:
            ws.send_json({"action": "ping"})
            if ws.receive_json().get("type") == "pong":
                paths.add("/api/v1/ws")
    except Exception:
        pass

    required = {
        "/api/v1/health",
        "/api/v1/auth/login",
        "/api/v1/auth/me",
        "/api/v1/cameras/{camera_id}/stream/start",
        "/api/v1/videos",
        "/api/v1/tracks",
        "/api/v1/violations",
        "/api/v1/evidence",
        "/api/v1/analytics/overview",
        "/api/v1/analytics/vehicles",
        "/api/v1/analytics/violations",
        "/api/v1/analytics/compliance",
        "/api/v1/analytics/traffic",
        "/api/v1/assistant/query",
        "/api/v1/system/retention/cleanup",
        "/api/v1/ws",
    }
    missing = sorted(required - paths)
    return len(missing) == 0, f"routes={len(paths)}, missing={missing}"


def _check_frontend_build() -> tuple[bool, str]:
    proc = subprocess.run(
        ["cmd", "/c", "npm", "run", "build"],
        cwd=str(ROOT_DIR / "frontend"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc.returncode == 0, ("vite build OK" if proc.returncode == 0 else proc.stderr[-300:])


def main() -> int:
    parser = argparse.ArgumentParser(description="TRAFFICMIND AI Full Platform Audit")
    parser.add_argument("--skip-frontend", action="store_true", help="Skip npm run build")
    parser.add_argument("--skip-ai", action="store_true", help="Skip live InferenceEngine dry-run")
    args = parser.parse_args()

    from backend.app.core.database import Base
    import backend.app.models  # noqa: F401
    import torch

    checks = []
    table_cnt = len(Base.metadata.tables)
    checks.append(("1. 16-Table ORM Metadata", table_cnt == 16, f"{table_cnt}/16 tables", True))

    infra_ok, infra_detail = _check_infra()
    checks.append(("2. Live Infra (PG/Redis/MinIO)", infra_ok, infra_detail, False))

    api_ok, api_detail = _check_api_and_ws()
    checks.append(("3. FastAPI & WebSocket Routes", api_ok, api_detail, True))

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    checks.append(("4. PyTorch CUDA Device", True, gpu_name, True))

    if not args.skip_ai:
        ai_ok, ai_detail = _run_ai_dry_run()
        checks.append(("5. AI Pipeline E2E Dry-Run", ai_ok, ai_detail, True))

    if not args.skip_frontend:
        fe_ok, fe_detail = _check_frontend_build()
        checks.append(("6. Frontend Production Build", fe_ok, fe_detail, True))

    print("\n=== TRAFFICMIND AI Platform Audit ===")
    failed_required = 0
    for name, ok, detail, required in checks:
        tag = "PASS" if ok else ("FAIL" if required else "WARN")
        if not ok and required:
            failed_required += 1
        print(f"[{tag}] {name}: {detail}")

    return 1 if failed_required else 0


if __name__ == "__main__":
    raise SystemExit(main())
