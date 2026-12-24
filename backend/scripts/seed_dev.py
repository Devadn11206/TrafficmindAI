"""Idempotent development seed script for TRAFFICMIND AI."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.database import SessionLocal
from backend.app.core.security import hash_password
from backend.app.models.infrastructure import Camera, Intersection, LaneConfiguration
from backend.app.models.user import User
from backend.app.schemas.enums import CameraAngle, UserRole


def seed_database() -> None:
    """Create default Admin user, Intersection (INT_001), Camera (CAM_001), and Lanes."""
    db = SessionLocal()
    try:
        # 1. Default RBAC Users (Admin, Operator, Reviewer)
        dev_users = [
            ("admin@trafficmind.local", "TrafficMind Admin", "Admin@2026", UserRole.ADMIN.value),
            ("operator@trafficmind.local", "TrafficMind Operator", "Operator@2026", UserRole.OPERATOR.value),
            ("reviewer@trafficmind.local", "TrafficMind Reviewer", "Reviewer@2026", UserRole.REVIEWER.value),
            ("admin@trafficmind.ai", "TrafficMind Admin (Legacy)", "TrafficMind@2026", UserRole.ADMIN.value),
        ]
        for email, full_name, pwd, role in dev_users:
            existing_user = db.query(User).filter(User.email == email).first()
            if not existing_user:
                db.add(
                    User(
                        email=email,
                        full_name=full_name,
                        hashed_password=hash_password(pwd),
                        role=role,
                        is_active=True,
                    )
                )
        db.flush()
        print("Seeded dev RBAC accounts:")
        print("  admin@trafficmind.local    / Admin@2026    (role=admin)")
        print("  operator@trafficmind.local / Operator@2026 (role=operator)")
        print("  reviewer@trafficmind.local / Reviewer@2026 (role=reviewer)")

        # 2. Default Intersection INT_001
        intersection = db.query(Intersection).filter(Intersection.code == "INT_001").first()
        if not intersection:
            intersection = Intersection(
                code="INT_001",
                name="MG Road & Brigade Junction",
                latitude=12.9756,
                longitude=77.6066,
                city="Bengaluru",
                timezone="Asia/Kolkata",
            )
            db.add(intersection)
            db.flush()

        # 3. Default Camera CAM_001
        camera = db.query(Camera).filter(Camera.camera_code == "CAM_001").first()
        if not camera:
            camera = Camera(
                intersection_id=intersection.id,
                camera_code="CAM_001",
                name="Northbound Approach — Hybrid Cam",
                stream_url=None,
                camera_angle=CameraAngle.HYBRID.value,
                resolution_width=1920,
                resolution_height=1080,
                fps=30.0,
                is_active=True,
                operational_status="online",
            )
            db.add(camera)
            db.flush()

        # 4. Default Lane Configurations
        existing_lanes = (
            db.query(LaneConfiguration).filter(LaneConfiguration.camera_id == camera.id).count()
        )
        if existing_lanes == 0:
            lanes = [
                LaneConfiguration(
                    camera_id=camera.id,
                    lane_number=1,
                    lane_name="Lane 1 (Two-Wheeler / Left)",
                    polygon_coords={"points": [[120, 400], [520, 400], [420, 1050], [40, 1050]]},
                    allowed_direction_deg=180.0,
                    stop_line_coords={"line": [[100, 780], [480, 780]]},
                    counting_line_coords={"line": [[80, 860], [460, 860]]},
                    speed_limit_kmph=40.0,
                ),
                LaneConfiguration(
                    camera_id=camera.id,
                    lane_number=2,
                    lane_name="Lane 2 (Mixed / Center)",
                    polygon_coords={"points": [[520, 400], [980, 400], [1020, 1050], [420, 1050]]},
                    allowed_direction_deg=180.0,
                    stop_line_coords={"line": [[480, 780], [1000, 780]]},
                    counting_line_coords={"line": [[460, 860], [1010, 860]]},
                    speed_limit_kmph=50.0,
                ),
            ]
            db.add_all(lanes)

        db.commit()
        print("Seed completed successfully (INT_001, CAM_001, Admin, 2 Lanes).")
    finally:
        db.close()


if __name__ == "__main__":
    seed_database()
