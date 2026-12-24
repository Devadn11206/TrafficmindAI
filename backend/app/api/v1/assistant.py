"""Natural Language Traffic Intelligence Assistant endpoints (sync + SSE streaming)."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Generator, List, Optional

import httpx
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.assistant.assistant_service import answer_assistant_query
from backend.app.core.database import get_db
from backend.app.schemas.assistant import AssistantQueryRequest, AssistantQueryResponse

router = APIRouter(prefix="/assistant", tags=["Traffic Assistant"])

DEFAULT_SUGGESTIONS: List[str] = [
    "Summarize today's violations and compliance rates",
    "Compare helmet compliance vs seatbelt compliance across cameras",
    "Which intersection had the highest traffic volume today?",
    "Show overspeeding vehicles above 50 km/h",
    "Which cameras are offline or uncalibrated?",
]

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:2b")

FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|GRANT|REVOKE|COPY|CREATE)\b",
    re.IGNORECASE,
)

CASUAL_GREETINGS = {
    "hi",
    "hello",
    "hey",
    "hii",
    "are u there",
    "are you there",
    "what can you do",
    "help",
    "thanks",
    "thank you",
    "ok",
    "okay",
    "bye",
}


class ChatHistoryItem(BaseModel):
    role: str
    content: str


class AssistantChatRequest(BaseModel):
    message: str
    history: List[ChatHistoryItem] = Field(default_factory=list)
    filters: Dict[str, Any] = Field(default_factory=dict)


def _sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _stream_ollama_chat(
    messages: List[Dict[str, str]],
) -> Generator[str, None, bool]:
    """Yields streamed tokens from local Ollama /api/chat. Returns True if succeeded."""
    try:
        with httpx.Client(timeout=httpx.Timeout(connect=3.0, read=45.0, write=10.0, pool=5.0)) as client:
            with client.stream(
                "POST",
                f"{OLLAMA_BASE_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": messages,
                    "stream": True,
                    "options": {"temperature": 0.3},
                },
            ) as resp:
                if resp.status_code != 200:
                    return False
                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except Exception:
                        continue
                    token = (chunk.get("message") or {}).get("content") or ""
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
        return True
    except Exception:
        return False


def _validate_readonly_sql(sql: str) -> Optional[str]:
    cleaned = sql.strip().rstrip(";")
    if not cleaned:
        return None
    if FORBIDDEN_SQL_RE.search(cleaned):
        return None
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return None
    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned} LIMIT 100"
    return cleaned


@router.get("/suggestions", response_model=List[str])
def get_assistant_suggestions() -> List[str]:
    return DEFAULT_SUGGESTIONS


@router.post("/query", response_model=AssistantQueryResponse)
def query_assistant(
    payload: AssistantQueryRequest,
    db: Session = Depends(get_db),
) -> AssistantQueryResponse:
    return answer_assistant_query(
        db=db,
        query=payload.query,
        camera_id=payload.camera_id,
        intersection_id=payload.intersection_id,
    )


@router.post("/chat")
def chat_assistant_stream(
    payload: AssistantChatRequest,
    db: Session = Depends(get_db),
) -> StreamingResponse:
    def event_generator() -> Generator[str, None, None]:
        msg = payload.message.strip()
        cleaned = msg.lower().rstrip("!?.,")
        history_tail = [
            {"role": h.role, "content": h.content}
            for h in payload.history[-8:]
            if h.role in {"user", "assistant"} and h.content.strip()
        ]

        # 1. Casual / Greeting / General chat (no SQL)
        if cleaned in CASUAL_GREETINGS:
            sys_prompt = (
                "You are TrafficMind AI Assistant, a sharp, friendly traffic-monitoring coworker. "
                "Reply briefly and naturally in 1-2 sentences. Mention you can check live violations, "
                "helmet/seatbelt compliance, camera health, overspeeding, or look up license plates."
            )
            messages = [{"role": "system", "content": sys_prompt}, *history_tail, {"role": "user", "content": msg}]
            streamed_any = False
            for tok in _stream_ollama_chat(messages):
                streamed_any = True
                yield _sse({"type": "token", "text": tok})
            if not streamed_any:
                fallback = (
                    "Hey! I'm here and connected to live traffic telemetry. "
                    "Ask me about today's violations, helmet/seatbelt compliance, camera status, or a license plate."
                )
                yield _sse({"type": "token", "text": fallback})
            yield _sse({
                "type": "followups",
                "items": [
                    "Summarize today's violations and compliance rates",
                    "Which cameras are offline or uncalibrated?",
                ],
            })
            yield _sse({"type": "done"})
            return

        # 2. Analytics / Telemetry questions
        yield _sse({"type": "status", "text": "Checking live telemetry..."})

        cam_id = payload.filters.get("camera_id")
        int_id = payload.filters.get("intersection_id")
        cam_id_int = int(cam_id) if cam_id not in (None, "") else None
        int_id_int = int(int_id) if int_id not in (None, "") else None

        res = answer_assistant_query(
            db=db,
            query=msg,
            camera_id=cam_id_int,
            intersection_id=int_id_int,
        )

        rows: List[Dict[str, Any]] = []
        if res.chart_data:
            rows = res.chart_data[:100]
        elif res.metrics:
            rows = [res.metrics]

        sql_preview = f"-- Grounded intent: {res.intent} (read-only PostgreSQL)"
        yield _sse({
            "type": "meta",
            "sql": sql_preview,
            "rows": rows,
            "row_count": len(rows),
        })

        sys_prompt = (
            "You are TrafficMind AI Assistant, a sharp traffic-ops teammate. "
            "Answer the user's question concisely using ONLY the PostgreSQL telemetry JSON below. "
            "Never invent counts, plates, or percentages. If a metric is 0 or empty, state that clearly.\n\n"
            f"Telemetry summary: {res.answer}\n"
            f"Rows JSON: {json.dumps(rows[:20], default=str)}"
        )
        messages = [{"role": "system", "content": sys_prompt}, *history_tail, {"role": "user", "content": msg}]

        streamed_any = False
        for tok in _stream_ollama_chat(messages):
            streamed_any = True
            yield _sse({"type": "token", "text": tok})

        if not streamed_any:
            # Graceful fallback if Ollama is offline
            yield _sse({"type": "token", "text": res.answer})

        followups = [
            "Compare helmet compliance vs seatbelt compliance across cameras",
            "Which cameras are offline or uncalibrated?",
        ]
        if res.intent == "violation_summary":
            followups = [
                "Break down violations by category",
                "Which cameras are offline or uncalibrated?",
            ]
        elif res.intent == "camera_health":
            followups = [
                "Summarize today's violations and compliance rates",
                "Show overspeeding vehicles above 50 km/h",
            ]

        yield _sse({"type": "followups", "items": followups})
        yield _sse({"type": "done"})

    return StreamingResponse(event_generator(), media_type="text/event-stream")
