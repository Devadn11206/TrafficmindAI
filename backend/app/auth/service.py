"""Authentication and user management services."""

from __future__ import annotations

from typing import List, Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.app.core.security import create_access_token, hash_password, verify_password
from backend.app.models.user import User
from backend.app.schemas.auth import TokenResponse, UserCreate, UserRead, UserUpdate
from backend.app.schemas.enums import UserRole

ALLOWED_ROLES = {r.value for r in UserRole}


def authenticate_user(db: Session, email: str, password: str) -> Optional[User]:
    """Validate user credentials and return the active User or None."""
    user = db.query(User).filter(User.email == email.strip().lower()).first()
    if not user or not user.is_active:
        return None
    if not verify_password(password, user.hashed_password):
        return None
    return user


def issue_token_for_user(user: User) -> TokenResponse:
    """Issue a signed JWT bearer token for a validated user."""
    token = create_access_token(
        subject=user.id,
        extra_claims={"email": user.email, "role": user.role},
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        user=UserRead.model_validate(user),
    )


def create_user(db: Session, payload: UserCreate) -> UserRead:
    """Create a new user account with role validation (Admin action)."""
    role = payload.role.strip().lower()
    if role not in ALLOWED_ROLES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid role '{payload.role}'. Must be one of {sorted(ALLOWED_ROLES)}.",
        )
    email = payload.email.strip().lower()
    existing = db.query(User).filter(User.email == email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"User with email '{email}' already exists.",
        )
    user = User(
        email=email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role=role,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return UserRead.model_validate(user)


def list_users(db: Session) -> List[UserRead]:
    """Return all registered users ordered by ID."""
    rows = db.query(User).order_by(User.id.asc()).all()
    return [UserRead.model_validate(r) for r in rows]


def update_user(
    db: Session,
    user_id: int,
    payload: UserUpdate,
    acting_admin_id: int,
) -> UserRead:
    """Update a user's role, active status, or full name (Admin only; prevents self-demotion/deactivation)."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    if payload.role is not None:
        new_role = payload.role.strip().lower()
        if new_role not in ALLOWED_ROLES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid role '{payload.role}'.",
            )
        if user.id == acting_admin_id and new_role != "admin":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote your own active admin account.",
            )
        user.role = new_role

    if payload.is_active is not None:
        if user.id == acting_admin_id and not payload.is_active:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot deactivate your own active admin account.",
            )
        user.is_active = payload.is_active

    if payload.full_name is not None:
        user.full_name = payload.full_name.strip()

    db.commit()
    db.refresh(user)
    return UserRead.model_validate(user)
