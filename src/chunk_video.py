"""Chunking for weak-labeling long videos (Stage 3 extension).

Only invoked when a video exceeds the Gemini File API free-tier size cap.
Scope is strictly the weak-labeling use case — this is NOT a general-purpose
video-splitting library (see PROJECT_CONTEXT.md non-goal).

How chunking works with variable-length segments:
- ``ffmpeg -c copy`` (stream copy) — no re-encoding, no quality loss, fast.
- Chunk duration is computed from the video's actual bitrate (file_size /
  duration) so each chunk lands comfortably under the size cap with safety
  margin.
- Chunk boundaries are chosen to fall exactly at segment boundaries — we find
  the latest segment end that keeps the chunk under the size cap, then cut there.
- The last chunk absorbs the remainder (same discipline as segmentation remainder
  handling — nothing is dropped).
- A manifest JSON records, per chunk, the covered ``segment_id`` range and the
  nominal ``[start, end]`` time range.

Keyframe caveat (accepted, documented): stream-copy splits happen at keyframe
granularity, so the real cut may differ from the nominal boundary by up to a
GOP. This is fine for weak-labeling (the model sees the chunk video + its
transcript slice); per-frame precision is not a labeling requirement.
"""  # noqa: E501
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .utils import ensure_dir, get_logger

logger = get_logger(__name__)

# Default cap is deliberately BELOW the 2GB free-tier hard limit — leaves
# margin for container/encoding overhead and estimation error.
DEFAULT_CHUNK_SIZE_CAP_BYTES = int(1.5 * 1024**3)  # 1.5 GiB = 1_610_612_736
# Fraction of the cap a chunk is allowed to reach; the headroom absorbs
# container overhead and any per-chunk encode-size drift.
DEFAULT_SAFETY_FACTOR = 0.95


class ChunkError(RuntimeError):
    """Raised when a video cannot be chunked to meet labeling constraints."""


@dataclass
class ChunkPlan:
    index: int
    start: float
    end: float
    segments: list[dict] = field(default_factory=list)
    segment_ids: list[str] = field(default_factory=list)
    file: str | None = None


def needs_chunking(
    video_path: str | Path,
    size_cap_bytes: int = DEFAULT_CHUNK_SIZE_CAP_BYTES,
) -> bool:
    """True if the video exceeds the per-file size cap and must be chunked."""
    path = Path(video_path)
    if not path.is_file():
        raise ChunkError(f"video file not found: {path}")
    return path.stat().st_size > size_cap_bytes


def _estimate_chunk_duration(
    file_size_bytes: int,
    duration_seconds: float,
    size_cap_bytes: int = DEFAULT_CHUNK_SIZE_CAP_BYTES,
    safety_factor: float = DEFAULT_SAFETY_FACTOR,
) -> float:
    """Estimate chunk duration from bitrate, without segment-length alignment."""
    if file_size_bytes <= 0:
        raise ChunkError(f"file size must be positive, got {file_size_bytes}")
    if duration_seconds <= 0:
        raise ChunkError(f"duration must be positive, got {duration_seconds}")
    if size_cap_bytes <= 0:
        raise ChunkError(f"size cap must be positive, got {size_cap_bytes}")
    if not 0 < safety_factor <= 1:
        raise ChunkError(f"safety_factor must be in (0,1], got {safety_factor}")

    bytes_per_second = file_size_bytes / duration_seconds
    if bytes_per_second <= 0:
        raise ChunkError("computed bitrate is <= 0")
    max_duration = (size_cap_bytes * safety_factor) / bytes_per_second
    return max_duration


def plan_chunks(
    segments: list[dict],
    max_chunk_duration: float,
) -> list[dict]:
    """Group segments into chunks under max_chunk_duration, boundaries on segment edges.

    Each chunk gets as many consecutive segments as fit within max_chunk_duration.
    The last chunk gets the remainder.
    """
    if not segments:
        raise ChunkError("no segments to plan chunks from")
    if max_chunk_duration <= 0:
        raise ChunkError("max_chunk_duration must be positive")

    total_duration = max(float(s["end"]) for s in segments)

    chunks = []
    current_chunk = []
    current_start = 0.0
    current_duration = 0.0

    for seg in segments:
        seg_start = float(seg["start"])
        seg_end = float(seg["end"])
        seg_duration = seg_end - seg_start

        # If adding this segment would exceed max_chunk_duration and we already
        # have segments in the current chunk, finalize the current chunk
        if current_duration + seg_duration > max_chunk_duration and current_chunk:
            chunk = {
                "start": round(current_chunk[0]["start"], 6),
                "end": round(current_chunk[-1]["end"], 6),
                "segments": current_chunk[:],
            }
            chunks.append(chunk)
            current_chunk = []
            current_start = seg_start

        current_chunk.append(seg)
        current_duration += seg_duration

    # Add the last chunk
    if current_chunk:
        chunks.append({
            "start": round(current_chunk[0]["start"], 6),
            "end": round(current_chunk[-1]["end"], 6),
            "segments": current_chunk[:],
        })

    return chunks


def _ffmpeg_split(
    video_path: Path,
    out_path: Path,
    start_s: float,
    end_s: float,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Stream-copy one chunk: ``ffmpeg -ss START -i input -t DUR -c copy out``.

    ``-ss`` before ``-i`` seeks to the nearest keyframe (fast, no decode).
    ``-avoid_negative_ts make_zero`` keeps the output timestamps sane.
    """
    cmd = [
        ffmpeg_bin,
        "-y",
        "-ss", f"{start_s:.3f}",
        "-i", str(video_path),
        "-t", f"{end_s - start_s:.3f}",
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        "-map", "0",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(
            f"ffmpeg failed: {proc.stderr[-600:]}"
        )
    return out_path


def _build_manifest(
    video_id: str,
    size_cap_bytes: int,
    chunk_plans: list[dict],
) -> dict:
    return {
        "video_id": video_id,
        "size_cap_bytes": int(size_cap_bytes),
        "num_chunks": len(chunk_plans),
        "chunks": [
            {
                "index": p["index"],
                "file": p["file"],
                "start": p["start"],
                "end": p["end"],
                "segment_ids": p["segment_ids"],
                "num_segments": len(p["segment_ids"]),
            }
            for p in chunk_plans
        ],
    }


def run_chunking(
    video_path: str | Path,
    segments: list[dict],
    chunk_dir: str | Path,
    size_cap_bytes: int = 1610612736,  # 1.5 GiB default from config
    ffmpeg_bin: str = "ffmpeg",
) -> list[dict] | None:
    """Chunk a video if it exceeds the size cap; None if not needed.

    Writes ``data/chunks/{video_id}/chunk_{NNNN}{ext}`` plus ``manifest.json``
    under the same directory. Returns the list of chunk plans (each with its
    ``file`` set), or None when the video is small enough to skip chunking.
    """
    video = Path(video_path)
    if not video.is_file():
        raise RuntimeError(f"video file not found: {video}")

    if not needs_chunking(video_path, size_cap_bytes):
        return None

    # Estimate max chunk duration from bitrate (no segment_length alignment)
    total_duration = max(float(s["end"]) for s in segments)
    max_chunk_duration = _estimate_chunk_duration(
        video.stat().st_size,
        total_duration,
    )

    # Plan chunks: group segments until max duration reached
    chunks = []
    current_chunk = []
    current_start = 0.0
    current_duration = 0.0

    for seg in segments:
        seg_start = float(seg["start"])
        seg_end = float(seg["end"])
        seg_duration = seg_end - seg_start

        # Check if adding this segment would exceed max_chunk_duration
        if current_duration + seg_duration > max_chunk_duration and current_chunk:
            # Finalize current chunk
            chunk = {
                "index": len(chunks),
                "start": round(current_chunk[0]["start"], 6),
                "end": round(current_chunk[-1]["end"], 6),
                "segments": current_chunk[:],
                "segment_ids": [s["segment_id"] for s in current_chunk],
            }
            chunks.append(chunk)
            current_chunk = []
            current_duration = 0.0

        current_chunk.append(seg)
        current_duration += seg_duration

    if current_chunk:
        chunks.append({
            "index": len(chunks),
            "start": round(current_chunk[0]["start"], 6),
            "end": round(current_chunk[-1]["end"], 6),
            "segments": current_chunk[:],
            "segment_ids": [s["segment_id"] for s in current_chunk],
        })

    if not chunks:
        return None

    # Execute chunking
    video = Path(video_path)
    out_dir = Path(chunk_dir) / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = video.suffix if video.suffix else ".mp4"

    final_plans = []
    for chunk in chunks:
        out_file = out_dir / f"chunk_{chunk['index']:04d}{video.suffix}"
        _ffmpeg_split(
            Path(video_path),
            out_file,
            chunk["start"],
            chunk["end"],
        )
        plan = {
            "index": chunk["index"],
            "file": str(out_file),
            "start": chunk["start"],
            "end": chunk["end"],
            "segments": chunk["segments"],
            "segment_ids": chunk["segment_ids"],
        }
        final_plans.append(plan)
        logger.info(
            "Chunk %s: [%.1fs, %.1fs] -> %s (%d segments)",
            video.stem, chunk["start"], chunk["end"],
            out_file.name, len(chunk["segment_ids"]),
        )

    manifest = {
        "video_id": video.stem,
        "size_cap_bytes": int(1610612736),
        "num_chunks": len(final_plans),
        "chunks": [
            {
                "index": p["index"],
                "file": p["file"],
                "start": p["start"],
                "end": p["end"],
                "segment_ids": p["segment_ids"],
                "num_segments": len(p["segment_ids"]),
            }
            for p in final_plans
        ],
    }
    manifest_path = Path(chunk_dir) / video.stem / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info(
        "Chunked %s into %d chunks (variable duration) -> %s",
        video.stem, len(final_plans), out_dir,
    )
    return final_plans