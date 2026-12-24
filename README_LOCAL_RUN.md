# TRAFFICMIND AI — Local Windows Operations Guide

## 1. One-Click Start & Stop
- **Start full stack**: Double-click or run `start_trafficmind.bat` from the project root.
  - Starts PostgreSQL, Redis, and MinIO via Docker Compose (if Docker Desktop is running).
  - Applies Alembic migrations (`alembic upgrade head`) and seeds dev accounts (`backend/scripts/seed_dev.py`).
  - Launches `TrafficMind-API` (`http://localhost:8000`), `TrafficMind-Worker`, and `TrafficMind-Frontend` (`http://localhost:5173`), then opens the dashboard.
- **Stop all processes**: Run `stop_trafficmind.bat` to cleanly terminate the API, worker, and Vite dev server windows.

## 2. Default Development RBAC Accounts
| Role | Email | Password | Permissions |
| :--- | :--- | :--- | :--- |
| **Admin** | `admin@trafficmind.local` | `Admin@2026` | Full access: cameras, calibration, users, retention, review |
| **Operator** | `operator@trafficmind.local` | `Operator@2026` | Upload/process videos, RTSP streams, analytics, assistant |
| **Reviewer** | `reviewer@trafficmind.local` | `Reviewer@2026` | Verify/reject violations, correct plates, export ZIP/reports |

## 3. RTX 3050 (4 GB VRAM) Optimization & Custom Weights
- Run `.\.venv\Scripts\python.exe scripts\optimize_rtx3050.py` to export `.pt` checkpoints in `model_weights/` to FP16 `.onnx` and benchmark sequential VRAM usage (`< 2,500 MB`).
- Set `MODEL_RUNTIME=auto` (default) in `.env` so `ModelRegistry` automatically prefers `.engine` -> `.onnx` -> `.pt` with automatic `.pt` fallback.
- To swap custom fine-tuned weights, drop your trained file into `model_weights/` (`vehicle_best.pt`, `helmet_best.pt`, `seatbelt_best.pt`, `plate_best.pt`) and re-run `scripts\optimize_rtx3050.py`.
- For local RTX 3050 fine-tuning, pass `--preset rtx3050` to `train_helmet.py`, `train_seatbelt.py`, or `train_plate.py`.

## 4. Testing Live RTSP Streams Locally
1. Start a local RTSP server (e.g., MediaMTX) or loop a sample `.mp4` directly in **Live Monitoring (`/monitoring`)** by entering its local path (e.g., `sample_videos/motorcycle_helmet_sample.mp4`) or `rtsp://localhost:8554/cam1` into the **RTSP / IP Camera Live Stream** panel and clicking **Start Stream**.
2. To stream a local `.mp4` over RTSP with FFmpeg + MediaMTX:
   ```powershell
   ffmpeg -re -stream_loop -1 -i sample_videos\motorcycle_helmet_sample.mp4 -c copy -f rtsp rtsp://localhost:8554/cam1
   ```
