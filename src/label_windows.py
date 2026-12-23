"""Contiguous sampling windows for the web hand-labeling tool.

The old terminal tool (``hand_label.py``) sampled scattered single segments,
which destroyed surrounding context — a silent 8s segment is unjudgeable in
isolation (dead air vs. a meaningful beat before a punchline). Instead we
select a few contiguous windows spread across a video and label EVERY segment
inside each window densely, so the reviewer sees real before/after footage.

Design decisions:
- ``count`` contiguous windows, each ~``window_seconds`` long, centers spread
  evenly across the video duration (not clustered at the start).
- A segment belongs to a window if its [start, end) overlaps the window's
  [start, end); segments are gap-free full-coverage, so this is a contiguous
  block per window.
- Videos whose total duration is <= one window length fall back to a single
  window covering the whole video — windowing adds nothing on a 168s clip.
- Windows may overlap for videos only slightly longer than one window; that is
  fine (labeling is idempotent — saving the same segment twice is a no-op).
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_WINDOW_COUNT = 3
DEFAULT_WINDOW_SECONDS = 180.0  # ~3 minutes


@dataclass(frozen=True)
class LabelWindow:
    """One contiguous sampling window over a video's timeline."""

    index: int
    start: float
    end: float
    segment_ids: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "segment_ids": list(self.segment_ids),
        }


def video_duration(segments: list[dict]) -> float:
    """Total video duration = max segment end (segments cover the full range)."""
    return max(s["end"] for s in segments)


def _segments_in_range(segments: list[dict], start: float, end: float) -> list[str]:
    """segment_ids whose [seg.start, seg.end) overlaps [start, end), in order."""
    return [
        s["segment_id"]
        for s in segments
        if s["start"] < end and s["end"] > start
    ]


def compute_windows(
    segments: list[dict],
    count: int = DEFAULT_WINDOW_COUNT,
    window_seconds: float = DEFAULT_WINDOW_SECONDS,
) -> list[LabelWindow]:
    """Select ``count`` contiguous windows spread across the video.

    ``segments`` is the video's full segment list (``{segment_id, start, end,
    ...}``). Videos no longer than one window become a single full-coverage
    window. Returns windows sorted by start time.
    """
    if not segments:
        return []

    total = video_duration(segments)
    count = max(1, int(count))
    window_seconds = max(1.0, float(window_seconds))

    if total <= window_seconds:
        return [
            LabelWindow(
                index=0,
                start=0.0,
                end=total,
                segment_ids=_segments_in_range(segments, 0.0, total),
            )
        ]

    windows: list[LabelWindow] = []
    for i in range(count):
        center = total * (i + 0.5) / count
        start = max(0.0, center - window_seconds / 2)
        end = min(total, center + window_seconds / 2)
        windows.append(
            LabelWindow(
                index=i,
                start=start,
                end=end,
                segment_ids=_segments_in_range(segments, start, end),
            )
        )
    return windows
