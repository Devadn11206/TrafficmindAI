"""Authentication and RBAC user management endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.auth.dependencies import get_current_user, require_roles
from backend.app.auth.service import (
    authenticate_user,
    create_user,
    issue_token_for_user,
    list_users,
    update_user,
)
from backend.app.core.database import get_db
from backend.app.models.user import User
from backend.app.schemas.auth import LoginRequest, TokenResponse, UserCreate, UserRead, UserUpdate

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    user = authenticate_user(db=db, email=payload.email, password=payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return issue_token_for_user(user)


@router.get("/me", response_model=UserRead)
def read_me(current_user: User = Depends(get_current_user)) -> UserRead:
    return UserRead.model_validate(current_user)


@router.get("/users", response_model=List[UserRead])
def read_users(
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> List[UserRead]:
    return list_users(db=db)


@router.post("/users", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def register_user(
    payload: UserCreate,
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> UserRead:
    return create_user(db=db, payload=payload)


@router.patch("/users/{user_id}", response_model=UserRead)
def patch_user(
    user_id: int,
    payload: UserUpdate,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
) -> UserRead:
    return update_user(db=db, user_id=user_id, payload=payload, acting_admin_id=admin.id)
