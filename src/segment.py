"""Naive fixed-interval temporal segmentation.

Deliberately NOT scene-detection based — that's a later-stage upgrade.
This module produces the load-bearing segment schema that every later
stage attaches features and labels to:

    {"video_id": ..., "segment_id": ..., "start": ..., "end": ...}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)


def _boundaries(duration: float, segment_length: float) -> list[float]:
    """Compute segment boundary times covering [0, duration].

    Internal boundaries are computed as ``index * segment_length`` once and
    rounded to 6 decimal places, so adjacent segments share the exact same
    float value — guaranteeing gap-free, non-overlapping boundaries. The
    final boundary is the video duration, so a remainder is kept (never
    dropped, never overshoots the video end).
    """
    boundaries = []
    index = 0
    while index * segment_length < duration:
        boundaries.append(round(index * segment_length, 6))
        index += 1
    boundaries.append(round(duration, 6))
    return boundaries


def segment_timeline(duration: float, segment_length: float):
    """Yield (start, end) tuples covering [0, duration) at fixed intervals.

    - Evenly divisible durations produce exact-length segments.
    - A trailing remainder becomes a shorter final segment (not dropped).
    - A duration shorter than segment_length yields one segment.
    """
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    if segment_length <= 0:
        raise ValueError(f"segment_length must be positive, got {segment_length}")

    boundaries = _boundaries(duration, segment_length)
    for start, end in zip(boundaries, boundaries[1:]):
        yield start, end


def build_segments(video_id: str, duration: float, segment_length: float) -> list[dict]:
    """Build the full segment list for a video (pure math, no I/O)."""
    return [
        {
            "video_id": video_id,
            "segment_id": f"{video_id}_{index:04d}",
            "start": start,
            "end": end,
        }
        for index, (start, end) in enumerate(
            segment_timeline(duration, segment_length)
        )
    ]


def validate_segments(segments: list[dict], duration: float) -> bool:
    """Verify segments are gap-free, non-overlapping, and cover [0, duration).

    Returns True or raises ValueError with a descriptive message. Used by
    tests and by the pipeline to sanity-check real output.
    """
    if not segments:
        raise ValueError("segment list is empty")
    if segments[0]["start"] != 0:
        raise ValueError(
            f"first segment must start at 0, got {segments[0]['start']}"
        )
    for prev, curr in zip(segments, segments[1:]):
        if curr["start"] != prev["end"]:
            raise ValueError(
                f"gap or overlap between {prev['segment_id']} and "
                f"{curr['segment_id']}: {prev['end']} -> {curr['start']}"
            )
    if not math.isclose(segments[-1]["end"], duration, abs_tol=1e-4):
        raise ValueError(
            f"last segment ends at {segments[-1]['end']}, expected {duration}"
        )
    return True


def write_segments(segments: list[dict], output_path: str | Path) -> Path:
    """Write the segment list to a JSON file."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(segments, f, indent=2)
    logger.info("Wrote %d segments -> %s", len(segments), output)
    return output
