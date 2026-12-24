# TRAFFICMIND AI

> **Enterprise-grade, GPU-accelerated Indian traffic violation detection, ANPR, kinematic behavior analysis, and enforcement command center — engineered to run within a 4 GB VRAM NVIDIA RTX 3050 budget.**

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18-61DAFB.svg)](https://react.dev/)
[![YOLOv26s](https://img.shields.io/badge/Ultralytics-YOLO26s-FF6F00.svg)](https://docs.ultralytics.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791.svg)](https://www.postgresql.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

---

## System Architecture

```mermaid
flowchart LR
    A[RTSP Stream / Video / Image Upload] --> B[YOLO26s + ByteTrack Tracker]
    B --> C[Helmet & Triple-Riding]
    B --> D[Seatbelt + QualityGate]
    B --> E[ANPR: plate_best + PaddleOCR]
    B --> F[4-Point Homography Speed & Rash Driving]
    C & D & E & F --> G[Central Event Correlator & Evidence Builder]
    G --> H[(PostgreSQL + MinIO + Redis)]
    H --> I[FastAPI REST / WebSockets / Ollama SSE Copilot]
    I --> J[7-Page React Command Center]
```

### Sequential 4 GB VRAM Execution
To prevent CUDA Out-Of-Memory errors on 4 GB GPUs during 1080p multi-minute videos, `InferenceEngine` and `ImageInferenceEngine` run sub-models sequentially with `torch.cuda.empty_cache()` between stages, micro-batched crop inference (`max_batch_size=8`), and configurable `DETECTION_FRAME_STRIDE`.

---

## Key Features
- **ATCC & Angle-Adaptive Counting**: Multi-class detection (`car`, `motorcycle`, `scooter`, `auto_rickshaw`, `bus`, `truck`, `van`), ByteTrack `VEH_XXX` IDs (`track_buffer=45`), road-plane bottom-center ground-anchor smoothing, and a 3-tier counting engine (configured line + polygon ROI gate + auto-oriented flow line).
- **Two-Wheeler Helmet & Triple-Riding**: Extracts `OCC_001` (rider), `OCC_002` (passenger), and `OCC_003+` inside motorcycle/scooter crops, resolving multi-frame predictions via confidence-weighted temporal voting and flagging `NO_HELMET`, `PASSENGER_NO_HELMET`, and `TRIPLE_RIDING`.
- **Seatbelt & Cabin Quality Gate**: Isolates driver and front-passenger windshield ROIs (`car`, `van`), validates crop sharpness (Laplacian variance) and brightness (HSV `V`) via `QualityGate`, skips crops occluded by foreground vehicles, and marks glare/dark cabins as `uncertain` rather than generating false positives.
- **Indian ANPR & OCR**: Custom-trained plate detector (`plate_best.pt`) + `QualityGate` + cached `PaddleOCR` (`PP-OCRv6`) + Indian RTO & BH-series regex normalization (`TN01AB1234`, `HR26BR9044`), preserving `unreadable` when illegible.
- **Homography Speed & Rash Driving**: 4-point road-plane calibration (`cv2.findHomography`), windowed `km/h` speed estimation, overspeeding alerts, wrong-way driving (`>135°` deviation), sudden lane changes, weaving, unsafe proximity/TTC, abrupt acceleration/deceleration, and red-light stop-line synchronization.
- **Forensic Evidence Center**: Captures full frame (with UTC timestamp burn-in), vehicle crop, violation crop, plate crop, 5-frame filmstrip, 5-second H.264 context clips, tamper-evident SHA-256 hashes, ZIP bundles, and **Incident Report PDFs** with embedded evidence images.
- **7-Page Role-Based Command Center**:
  - `/` — **Command Overview**: Live KPIs, dynamic compliance colors, hourly volume, category breakdown, and camera health.
  - `/monitoring` — **Live Camera & Media Ingestion**: Video/image upload, RTSP stream control, live WebSocket alert feed, and annotated viewer.
  - `/violations` — **Violation Management**: One-click status pills (`All`, `Pending`, `Verified`, `Rejected`), color-coded type badges, CSV export, and inline evidence inspection.
  - `/vehicles` — **Vehicle Intelligence**: Search by `VEH_XXX` or plate, color-coded occupant chips, trajectory path, and Watchlist/BOLO manager.
  - `/analytics` — **Traffic & Compliance Analytics**: Hourly density, occupant-role compliance, speed histogram, and **Shift Summary Report** PDF with embedded charts.
  - `/evidence` — **Forensic Evidence Center**: Full audit queue, plate OCR correction, hard-negative export, and Incident Report PDFs.
  - `/cameras` — **Cameras, Calibration & Admin**: Lane polygons, counting lines, signal ROIs, 4-point homography calibration, user RBAC, and retention controls.
- **Streaming AI Copilot**: Gemini-style SSE drawer (`POST /api/v1/assistant/chat`) powered by local **Ollama** (`qwen3.5:2b`) with instant greeting handling, multi-turn history, collapsible **View SQL & Data**, and follow-up pills.

---

## Models & Fine-Tuning Pipeline

| Module | Weights | Dataset & Scale | Fine-Tuning Techniques & Metrics |
| :--- | :--- | :--- | :--- |
| **Vehicles** | `yolo26s.pt` / `vehicle_best.pt` | **IDD-Detections** (`41,962` images: `33,569` train / `4,196` val / `4,197` test) | 7-class canonical mapping, multi-angle augmentations (`degrees=10.0`, `perspective=0.0005`, `scale=0.6`), RTX 3050 FP16 (`batch=4`, `imgsz=640`, `amp=True`) |
| **Helmet** | `helmet_best.pt` | **DeBoniz/helmet-detection-dataset** (`18,157` images: `16,384` train / `1,130` val / `643` test) | `helmet_worn` vs `no_helmet`, `hsv_v=0.4`, `erasing=0.2`, `batch=4`, `imgsz=512` |
| **Number Plate** | `plate_best.pt` | **Combined Indian Plates** (`2,291` images: `1,853` train / `195` val / `243` test from Kaggle & State-wise OLX VOC XML) | **`fliplr=0.0`** (never mirror characters), `degrees=10.0`, `perspective=0.0005`, **98.0% mAP50** (`0.968` P, `0.990` R, `0.735` mAP50-95, `7.8 ms`) |
| **Seatbelt** | `seatbelt_best.pt` | **Seatbelt Classification** (`2,500` images: `2,000` train / `250` val / `250` test) | `seatbelt_worn` vs `no_seatbelt`, windshield glare/occlusion augmentations (`hsv_v=0.45`, `erasing=0.25`, `imgsz=320`) |
| **OCR & Copilot** | `PaddleOCR` + `Ollama` | `PP-OCRv6` + `qwen3.5:2b` | Cached OCR runner, `CONF_THRESHOLD_OCR=0.50`, read-only PostgreSQL SSE streaming |

---

## Tech Stack
- **AI / Vision**: Python 3.10, PyTorch (CUDA), Ultralytics YOLO26s, OpenCV, ByteTrack, PaddleOCR, FFmpeg
- **Backend & Storage**: FastAPI, SQLAlchemy, Alembic (16 tables), PostgreSQL, Redis, MinIO, JWT RBAC, Ollama
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons

---

## Installation & Setup

```powershell
# 1. Clone & enter repository
git clone https://github.com/Devadn11206/TrafficmindAI.git
cd TrafficmindAI

# 2. Start PostgreSQL & MinIO
docker compose -f docker/docker-compose.yml --env-file .env up -d postgres minio

# 3. Run database migrations & seed dev accounts
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\python.exe backend/scripts/seed_dev.py

# 4. Start FastAPI backend (port 8000)
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 0.0.0.0 --port 8000

# 5. Start React frontend (port 5173)
cd frontend; npm install; npm run dev
```

Open **`http://localhost:5173`** and sign in with `admin@trafficmind.local`, `operator@trafficmind.local`, or `reviewer@trafficmind.local`.

---

## Usage Examples

### Fine-Tune Models (RTX 3050 4 GB VRAM Preset)
```powershell
.\.venv\Scripts\python.exe model_training/vehicle/train_vehicle.py --preset rtx3050 --epochs 5
.\.venv\Scripts\python.exe model_training/helmet/train_helmet.py --preset rtx3050 --epochs 20
.\.venv\Scripts\python.exe model_training/number_plate/train_plate.py --preset rtx3050 --epochs 30
.\.venv\Scripts\python.exe model_training/seatbelt/train_seatbelt.py --preset rtx3050 --epochs 30
```

### Query the Streaming AI Copilot
```bash
curl -N -X POST http://localhost:8000/api/v1/assistant/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Summarize today'\''s violations and compliance rates", "history": [], "filters": {}}'
```

### Run Backend Test Suite
```powershell
.\.venv\Scripts\pytest.exe backend/tests/ -v
```

---

## Project Structure

```text
trafficmindai/
├── ai_engine/           # YOLO detectors, ByteTrack, QualityGate, PaddleOCR, homography, behavior, evidence
├── backend/             # FastAPI REST/WebSocket API, RBAC auth, SQLAlchemy models, Alembic migrations, tests
├── frontend/            # 7-page React + TypeScript Command Center + SSE AI Copilot drawer
├── model_training/      # Dataset preparers & RTX 3050 fine-tuning scripts (vehicle, helmet, plate, seatbelt)
├── model_weights/       # Pretrained & fine-tuned .pt checkpoints
├── configs/             # system_defaults.yaml & threshold configurations
└── docker/              # docker-compose.yml (PostgreSQL, MinIO, Redis)
```

---

## License & Contributing
Licensed under the **MIT License**. Contributions, bug reports, and pull requests are welcome — please open an issue or submit a PR against `main`.
