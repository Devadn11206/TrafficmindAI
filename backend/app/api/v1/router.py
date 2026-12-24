"""Main v1 API router."""

from fastapi import APIRouter

from backend.app.api.v1.analytics import router as analytics_router
from backend.app.api.v1.assistant import router as assistant_router
from backend.app.api.v1.auth import router as auth_router
from backend.app.api.v1.cameras import router as cameras_router
from backend.app.api.v1.detections import router as detections_router
from backend.app.api.v1.evidence import router as evidence_router
from backend.app.api.v1.health import router as health_router
from backend.app.api.v1.images import router as images_router
from backend.app.api.v1.jobs import router as jobs_router
from backend.app.api.v1.plates import router as plates_router
from backend.app.api.v1.streams import router as streams_router
from backend.app.api.v1.system import router as system_router
from backend.app.api.v1.tracks import router as tracks_router
from backend.app.api.v1.videos import router as videos_router
from backend.app.api.v1.violations import router as violations_router
from backend.app.api.v1.watchlist import router as watchlist_router
from backend.app.websocket.router import router as ws_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(auth_router)
api_router.include_router(system_router)
api_router.include_router(cameras_router)
api_router.include_router(streams_router)
api_router.include_router(assistant_router)
api_router.include_router(videos_router)
api_router.include_router(images_router)
api_router.include_router(jobs_router)
api_router.include_router(detections_router)
api_router.include_router(tracks_router)
api_router.include_router(analytics_router)
api_router.include_router(violations_router)
api_router.include_router(plates_router)
api_router.include_router(watchlist_router)
api_router.include_router(evidence_router)
api_router.include_router(ws_router)
