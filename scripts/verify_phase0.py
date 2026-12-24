"""Phase 0 Environment & Infrastructure Verification Script for TRAFFICMIND AI."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = [
    "ai_engine",
    "backend",
    "frontend",
    "datasets/raw",
    "datasets/annotated",
    "datasets/processed",
    "datasets/splits",
    "model_training",
    "model_weights",
    "experiments",
    "scripts",
    "configs",
    "docs",
    "docker",
]


def _load_env(env_path: Path) -> Dict[str, str]:
    env_vars: Dict[str, str] = {}
    if not env_path.exists():
        return env_vars
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        env_vars[key.strip()] = val.strip()
    return env_vars


def check_python_and_venv() -> Tuple[bool, str]:
    ver = sys.version_info
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    ok = ver >= (3, 10)
    venv_status = "active" if in_venv else "NOT active (global Python)"
    msg = f"Python {ver.major}.{ver.minor}.{ver.micro} | venv: {venv_status}"
    if not ok:
        return False, f"{msg} (requires >= 3.10)"
    if not in_venv:
        return False, f"{msg} (activate .venv before proceeding)"
    return True, msg


def check_pytorch_cuda() -> Tuple[bool, str]:
    try:
        import torch  # type: ignore
    except ImportError:
        return False, "PyTorch is not installed"

    if not torch.cuda.is_available():
        return False, f"PyTorch {torch.__version__} installed, but CUDA is NOT available"

    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    vram_note = (
        "4GB optimization profile confirmed"
        if vram_gb <= 4.5
        else f"{vram_gb:.2f} GB VRAM detected"
    )
    is_3050 = "3050" in device_name
    gpu_note = f"{device_name} ({vram_gb:.2f} GB) - {vram_note}"
    if not is_3050:
        gpu_note += " [Note: expected RTX 3050]"
    return True, f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | {gpu_note}"


def check_cli_tool(cmd: str, args: List[str]) -> Tuple[bool, str]:
    exe = shutil.which(cmd)
    if not exe:
        return False, f"{cmd} not found in PATH"
    try:
        res = subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        first_line = (res.stdout or res.stderr).strip().splitlines()[0]
        return res.returncode == 0, first_line
    except Exception as exc:
        return False, f"Error running {cmd}: {exc}"


def check_postgres(env: Dict[str, str]) -> Tuple[bool, str]:
    try:
        import psycopg2  # type: ignore
    except ImportError:
        return False, "psycopg2 not installed"

    host = env.get("POSTGRES_HOST", "localhost")
    port = int(env.get("POSTGRES_PORT", "5432"))
    user = env.get("POSTGRES_USER", "trafficmind")
    password = env.get("POSTGRES_PASSWORD", "trafficmind_dev")
    dbname = env.get("POSTGRES_DB", "trafficmind_db")
    try:
        conn = psycopg2.connect(
            host=host, port=port, user=user, password=password, dbname=dbname, connect_timeout=3
        )
        conn.close()
        return True, f"Connected to PostgreSQL at {host}:{port}/{dbname}"
    except Exception as exc:
        return False, f"PostgreSQL connection failed ({host}:{port}): {exc}"


def check_redis(env: Dict[str, str]) -> Tuple[bool, str]:
    try:
        import redis  # type: ignore
    except ImportError:
        return False, "redis package not installed"

    host = env.get("REDIS_HOST", "localhost")
    port = int(env.get("REDIS_PORT", "6379"))
    try:
        client = redis.Redis(host=host, port=port, socket_connect_timeout=3)
        pong = client.ping()
        return bool(pong), f"Redis PING -> {pong} at {host}:{port}"
    except Exception as exc:
        return False, f"Redis connection failed ({host}:{port}): {exc}"


def check_minio(env: Dict[str, str]) -> Tuple[bool, str]:
    try:
        from minio import Minio  # type: ignore
    except ImportError:
        return False, "minio package not installed"

    endpoint = env.get("MINIO_ENDPOINT", "localhost:9000")
    access_key = env.get("MINIO_ROOT_USER", "trafficmind_admin")
    secret_key = env.get("MINIO_ROOT_PASSWORD", "trafficmind_minio_secret")
    secure = env.get("MINIO_SECURE", "false").lower() == "true"
    expected_buckets = [
        env.get("MINIO_BUCKET_VIDEOS", "traffic-videos"),
        env.get("MINIO_BUCKET_EVIDENCE", "traffic-evidence"),
    ]
    try:
        client = Minio(endpoint, access_key=access_key, secret_key=secret_key, secure=secure)
        missing = [b for b in expected_buckets if not client.bucket_exists(b)]
        if missing:
            return False, f"MinIO reachable at {endpoint}, missing buckets: {missing}"
        return True, f"MinIO reachable at {endpoint} | buckets verified: {expected_buckets}"
    except Exception as exc:
        return False, f"MinIO connection failed ({endpoint}): {exc}"


def check_structure_and_configs() -> Tuple[bool, str]:
    missing_dirs = [d for d in REQUIRED_DIRS if not (ROOT_DIR / d).is_dir()]
    if missing_dirs:
        return False, f"Missing directories: {missing_dirs}"

    env_file = ROOT_DIR / ".env"
    if not env_file.is_file():
        return False, "Missing .env file"

    yaml_file = ROOT_DIR / "configs" / "system_defaults.yaml"
    if not yaml_file.is_file():
        return False, "Missing configs/system_defaults.yaml"

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
        required_keys = {"vehicle_classes", "helmet_statuses", "seatbelt_statuses", "signal_states", "tracking", "retention_policy"}
        missing_keys = required_keys - set(data.keys())
        if missing_keys:
            return False, f"system_defaults.yaml missing keys: {sorted(missing_keys)}"
    except ImportError:
        return False, "PyYAML not installed (cannot validate system_defaults.yaml)"
    except Exception as exc:
        return False, f"Invalid system_defaults.yaml: {exc}"

    return True, "All 14 directories, .env, and configs/system_defaults.yaml validated"


def main() -> int:
    env = _load_env(ROOT_DIR / ".env")
    checks: List[Tuple[str, Tuple[bool, str]]] = [
        ("1. Python & Virtualenv", check_python_and_venv()),
        ("2. PyTorch & CUDA (RTX 3050)", check_pytorch_cuda()),
        ("3. FFmpeg CLI", check_cli_tool("ffmpeg", ["-version"])),
        ("4a. Node.js CLI", check_cli_tool("node", ["-v"])),
        ("4b. npm CLI", check_cli_tool("npm", ["-v"])),
        ("5a. PostgreSQL (5432)", check_postgres(env)),
        ("5b. Redis (6379)", check_redis(env)),
        ("5c. MinIO (9000) & Buckets", check_minio(env)),
        ("6. Directory & Configs", check_structure_and_configs()),
    ]

    print("=" * 72)
    print("TRAFFICMIND AI — Phase 0 Verification Report")
    print("=" * 72)

    all_passed = True
    for name, (passed, detail) in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"[{status}] {name:<30} -> {detail}")

    print("=" * 72)
    if all_passed:
        print("RESULT: ALL CHECKS PASSED. Phase 0 is complete.")
        return 0
    print("RESULT: SOME CHECKS FAILED. Review the [FAIL] items above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
