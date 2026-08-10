"""Video loading and metadata extraction via ffprobe (subprocess + JSON).

Keeps dependencies minimal: metadata comes from ffprobe, no OpenCV needed
at this stage. The raw probe dict is exposed publicly so other modules
(audio_extract, later stages) can reuse a single probe instead of each
spawning their own ffprobe call.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)


class VideoError(ValueError):
    """Raised when a video file cannot be validated or probed."""


@dataclass(frozen=True)
class VideoMetadata:
    """Serializable metadata extracted for a single video."""

    video_id: str
    file_path: Path
    duration: float  # seconds
    fps: float
    width: int
    height: int
    codec: str  # video codec name, e.g. h264
    file_size: int  # bytes


def validate_video(video_path: str | Path) -> Path:
    """Fail fast with a clear error if the file can't be read as a video."""
    path = Path(video_path)
    if not path.exists():
        raise VideoError(f"Video file not found: {path}")
    if not path.is_file():
        raise VideoError(f"Not a regular file: {path}")
    if not os.access(path, os.R_OK):
        raise VideoError(f"Video file is not readable: {path}")
    return path


def probe_video_file(video_path: str | Path) -> dict:
    """Run ffprobe and return the raw JSON probe as a dict.

    Raises VideoError with a clear message on missing ffprobe, non-zero
    exit, or unparseable output.
    """
    path = validate_video(video_path)
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise VideoError("ffprobe not found on PATH — is FFmpeg installed?")

    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise VideoError(f"Failed to run ffprobe: {exc}") from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip() or "unknown error"
        raise VideoError(f"ffprobe failed on {path.name}: {detail}")

    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise VideoError(
            f"ffprobe returned unparseable output for {path.name}"
        ) from exc


def _avg_frame_rate(rational: str) -> float | None:
    """Parse an ffprobe frame-rate string like '30000/1001' or '30'."""
    if not rational or rational in ("0/0", "0"):
        return None
    if "/" in rational:
        num, _, den = rational.partition("/")
        try:
            num, den = float(num), float(den)
        except ValueError:
            return None
        if den == 0:
            return None
        return num / den
    try:
        return float(rational)
    except ValueError:
        return None


def extract_metadata(video_path: str | Path) -> VideoMetadata:
    """Extract metadata for a video via ffprobe.

    Validates the file first and raises VideoError (never silently
    continues) if it is missing, unreadable, or has no video stream.
    """
    path = validate_video(video_path)
    probe = probe_video_file(path)

    streams = probe.get("streams", [])
    video_stream = next(
        (s for s in streams if s.get("codec_type") == "video"), None
    )
    if video_stream is None:
        raise VideoError(f"No video stream found in {path.name}")

    duration: float | None = None
    for candidate in (probe.get("format", {}).get("duration"),
                      video_stream.get("duration")):
        if candidate is None:
            continue
        try:
            duration = float(candidate)
            break
        except (TypeError, ValueError):
            continue
    if duration is None:
        raise VideoError(f"Could not determine duration for {path.name}")

    fps = _avg_frame_rate(video_stream.get("avg_frame_rate", ""))
    if fps is None:
        logger.warning("avg_frame_rate unavailable for %s; fps set to 0", path.name)
        fps = 0.0

    try:
        file_size = int(probe.get("format", {}).get("size"))
    except (TypeError, ValueError):
        logger.warning("format.size unavailable for %s; using on-disk size", path.name)
        file_size = path.stat().st_size

    return VideoMetadata(
        video_id=path.stem,
        file_path=path,
        duration=duration,
        fps=fps,
        width=int(video_stream.get("width", 0)),
        height=int(video_stream.get("height", 0)),
        codec=video_stream.get("codec_name", "unknown"),
        file_size=file_size,
    )


def ingest(video_path: str | Path) -> VideoMetadata:
    """Validate a video and extract its metadata (stage entry point)."""
    metadata = extract_metadata(video_path)
    logger.info(
        "Ingested %s: %.2fs | %.2f fps | %dx%d | codec=%s | %.1f MB",
        metadata.video_id,
        metadata.duration,
        metadata.fps,
        metadata.width,
        metadata.height,
        metadata.codec,
        metadata.file_size / (1024 * 1024),
    )
    return metadata
