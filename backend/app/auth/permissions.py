"""Centralized Role-Based Access Control (RBAC) policy for TRAFFICMIND AI."""

from __future__ import annotations

from typing import Dict, FrozenSet, Tuple

ROLE_ADMIN = "admin"
ROLE_OPERATOR = "operator"
ROLE_REVIEWER = "reviewer"

MEDIA_INGEST_ROLES: Tuple[str, ...] = (ROLE_ADMIN, ROLE_OPERATOR)
REVIEW_AUDIT_ROLES: Tuple[str, ...] = (ROLE_ADMIN, ROLE_REVIEWER)
ADMIN_ONLY_ROLES: Tuple[str, ...] = (ROLE_ADMIN,)

ROLE_PERMISSIONS: Dict[str, FrozenSet[str]] = {
    ROLE_ADMIN: frozenset(
        {
            "media:upload",
            "media:process",
            "stream:control",
            "violation:review",
            "plate:correct",
            "evidence:export",
            "hard_negatives:export",
            "watchlist:write",
            "watchlist:delete",
            "camera:configure",
            "retention:manage",
            "users:manage",
        }
    ),
    ROLE_OPERATOR: frozenset(
        {
            "media:upload",
            "media:process",
            "stream:control",
            "analytics:view",
            "assistant:query",
        }
    ),
    ROLE_REVIEWER: frozenset(
        {
            "violation:review",
            "plate:correct",
            "evidence:export",
            "hard_negatives:export",
            "watchlist:write",
        }
    ),
}


def role_has_permission(role: str, permission: str) -> bool:
    return permission in ROLE_PERMISSIONS.get(role.lower(), frozenset())
