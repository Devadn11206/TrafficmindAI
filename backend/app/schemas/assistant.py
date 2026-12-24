"""Pydantic v2 schemas for the grounded Traffic Intelligence Assistant."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AssistantCitation(BaseModel):
    label: str
    route: str


class AssistantQueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    camera_id: Optional[int] = None
    intersection_id: Optional[int] = None


class AssistantQueryResponse(BaseModel):
    answer: str
    intent: str
    metrics: Dict[str, Any] = {}
    chart_data: List[Dict[str, Any]] = []
    citations: List[AssistantCitation] = []
    data_source_mode: str  # "ollama_grounded" | "deterministic_sql"
