"""Extracts short H.264 context video clips around behavior/violation events via FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple


def extract_context_clip(
    source_video_path: str | Path,
    event_sec: float,
    pre_sec: float = 3.0,
    post_sec: float = 3.0,
) -> Optional[Tuple[bytes, float, float]]:
    """Extract an H.264 MP4 clip [event_sec - pre_sec, event_sec + post_sec]."""
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        return None

    start_sec = max(0.0, round(event_sec - pre_sec, 2))
    end_sec = round(event_sec + post_sec, 2)
    duration = max(1.0, round(end_sec - start_sec, 2))

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "context_clip.mp4"
        cmd = [
            ffmpeg_exe,
            "-y",
            "-ss",
            str(start_sec),
            "-i",
            str(source_video_path),
            "-t",
            str(duration),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(out_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            return out_path.read_bytes(), start_sec, end_sec
    return None
