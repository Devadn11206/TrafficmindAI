@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ===================================================
echo   TRAFFICMIND AI - Local Windows Startup Launcher
echo ===================================================

if exist "docker\docker-compose.yml" (
    echo [1/5] Checking Docker infrastructure ^(Postgres, Redis, MinIO^)...
    docker compose -f docker\docker-compose.yml --env-file .env up -d postgres redis minio
    if errorlevel 1 (
        echo [WARN] Docker Compose returned an error. Ensure PostgreSQL ^(5433^), Redis ^(6379^), and MinIO ^(9000^) are running.
    )
)

echo [2/5] Running Alembic migrations...
pushd backend
..\.venv\Scripts\alembic.exe upgrade head
popd

echo [3/5] Seeding development RBAC accounts and camera defaults...
.\.venv\Scripts\python.exe backend\scripts\seed_dev.py

echo [4/5] Launching TrafficMind-API, TrafficMind-Worker, and TrafficMind-Frontend...
start "TrafficMind-API" cmd /k ".\.venv\Scripts\uvicorn.exe backend.app.main:app --host 0.0.0.0 --port 8000"
start "TrafficMind-Worker" cmd /k ".\.venv\Scripts\python.exe -m backend.app.workers.video_worker"
start "TrafficMind-Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

echo [5/5] Waiting for http://localhost:8000/api/v1/health ...
powershell -Command "for ($i=0; $i -lt 20; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing http://localhost:8000/api/v1/health -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Seconds 1 }; exit 1"
if errorlevel 1 (
    echo [WARN] Backend health check did not respond within 20s; check TrafficMind-API window.
) else (
    echo [OK] Backend healthy! Opening http://localhost:5173 ...
    start "" "http://localhost:5173"
)

endlocal
