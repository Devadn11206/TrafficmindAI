"""add_signal_roi_to_cameras

Revision ID: a1b2c3d4e5f6
Revises: 37ade8c94a16
Create Date: 2026-12-14 22:05:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, None] = "37ade8c94a16"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "cameras",
        sa.Column("signal_roi_coords", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    op.add_column(
        "cameras",
        sa.Column("red_light_grace_sec", sa.Float(), server_default="0.5", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("cameras", "red_light_grace_sec")
    op.drop_column("cameras", "signal_roi_coords")
