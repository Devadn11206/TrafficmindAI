"""Pydantic v2 schemas for authentication, RBAC users, and retention policies."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=4, max_length=128)


class UserRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime


class UserCreate(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    full_name: str = Field(..., min_length=2, max_length=255)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="operator")


class UserUpdate(BaseModel):
    role: Optional[str] = None
    is_active: Optional[bool] = None
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=255)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserRead


class RetentionPolicyRead(BaseModel):
    raw_video_days: int
    evidence_days: int


class RetentionCleanupRequest(BaseModel):
    raw_video_days: Optional[int] = Field(default=None, ge=1, le=3650)
    evidence_days: Optional[int] = Field(default=None, ge=1, le=3650)
    dry_run: bool = False


class RetentionCleanupResponse(BaseModel):
    purged_videos: int
    purged_evidence: int
    preserved_verified: int
    cutoff_raw_video: datetime
    cutoff_evidence: datetime
    dry_run: bool
