"""Transcript-aware, pause-based video segmentation.

Replaces fixed-interval segmentation. Uses Whisper word-level timestamps
to split on natural speech pauses, with configurable thresholds.

Design:
- Split when gap between consecutive words exceeds pause_threshold_seconds.
- Max segment length: hard cap (force split at nearest word boundary).
- Min segment length: merge shorter segments into neighbor.
- Pure silence regions become their own segment(s); long silence split into
  consecutive max-length chunks.
- Deterministic segment_id: video_id_NNNN (zero-padded sequential).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .utils import get_logger, load_config

logger = get_logger(__name__)


@dataclass
class Word:
    word: str
    start: float
    end: float

    @classmethod
    def from_dict(cls, d: dict) -> "Word":
        return cls(word=d["word"], start=d["start"], end=d["end"])


@dataclass
class Segment:
    video_id: str
    segment_id: str
    start: float
    end: float
    transcript: str
    words: List[Word]

    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {
            "video_id": self.video_id,
            "segment_id": self.segment_id,
            "start": self.start,
            "end": self.end,
            "duration": self.duration(),
            "transcript": self.transcript,
            "words": [{"word": w.word, "start": w.start, "end": w.end} for w in self.words],
        }


def load_word_timestamps(transcript_path: str | Path) -> Tuple[List[Word], float]:
    """Load word-level timestamps from a Whisper raw transcript file.

    Returns (words, audio_duration). Words are sorted by start time.
    """
    with open(transcript_path) as f:
        data = json.load(f)

    words = []
    for seg in data.get("segments", []):
        if seg.get("words"):
            for w in seg["words"]:
                words.append(Word.from_dict(w))

    words.sort(key=lambda w: w.start)
    duration = data.get("audio_duration", 0.0)
    return words, duration


def find_silence_intervals(words: List[Word], duration: float) -> List[Tuple[float, float]]:
    """Find pure-silence intervals (no words) within [0, duration]."""
    if not words:
        return [(0.0, duration)] if duration > 0 else []

    silence = []
    # Before first word
    if words[0].start > 0:
        silence.append((0.0, words[0].start))

    # Between words
    for i in range(len(words) - 1):
        gap = words[i + 1].start - words[i].end
        if gap > 0:
            silence.append((words[i].end, words[i + 1].start))

    # After last word
    if words[-1].end < duration:
        silence.append((words[-1].end, duration))

    return silence


def create_segments(
    video_id: str,
    words: List[Word],
    duration: float,
    pause_threshold: float = 0.5,
    max_segment_seconds: float = 25.0,
    min_segment_seconds: float = 1.5,
) -> List[Segment]:
    """Create variable-length segments from word timestamps.

    Args:
        video_id: Video identifier.
        words: List of Word objects, sorted by start time.
        duration: Total video/audio duration in seconds.
        pause_threshold: Gap between words (seconds) that triggers a new segment.
        max_segment_seconds: Hard cap on segment length.
        min_segment_seconds: Minimum segment length (shorter merged into neighbor).

    Returns:
        List of Segment objects, gap-free, covering [0, duration].
    """
    if duration <= 0:
        raise ValueError(f"duration must be positive, got {duration}")
    if not words:
        # Entire video is silence — create max-length silence segments
        return _create_silence_segments(video_id, 0.0, duration, max_segment_seconds)

    segments = []
    current_words = []
    current_start = words[0].start

    # Handle leading silence
    if words[0].start > 0:
        leading_silence = _create_silence_segments(
            video_id, 0.0, words[0].start, max_segment_seconds
        )
        segments.extend(leading_silence)
        current_start = words[0].start

    for i, word in enumerate(words):
        # Check if we should split before this word
        if i > 0:
            prev = words[i - 1]
            gap = word.start - prev.end

            if gap >= pause_threshold:
                # Significant pause — finalize current segment if it has words
                if current_words:
                    seg = _make_segment(
                        video_id,
                        len(segments),
                        current_start,
                        prev.end,
                        current_words,
                    )
                    segments.append(seg)
                    current_words = []

                # Handle the silence gap
                gap_segments = _create_silence_segments(
                    video_id, prev.end, word.start, max_segment_seconds
                )
                segments.extend(gap_segments)

                current_start = word.start

        current_words.append(word)

        # Check max length
        if current_words and (word.end - current_start) >= max_segment_seconds:
            # Force split at the last word that fits
            split_idx = -1
            for j in range(len(current_words) - 1, -1, -1):
                if current_words[j].end - current_start < max_segment_seconds:
                    split_idx = j
                    break

            if split_idx >= 0:
                keep_words = current_words[: split_idx + 1]
                carry_words = current_words[split_idx + 1 :]

                seg = _make_segment(
                    video_id, len(segments), current_start, keep_words[-1].end, keep_words
                )
                segments.append(seg)

                # Next segment starts where this one ended — no gap!
                current_start = keep_words[-1].end
                current_words = carry_words

    # Finalize last segment if it has words
    if current_words:
        seg = _make_segment(
            video_id,
            len(segments),
            current_start,
            current_words[-1].end,
            current_words,
        )
        segments.append(seg)

    # Handle trailing silence
    if words[-1].end < duration:
        trailing = _create_silence_segments(
            video_id, words[-1].end, duration, max_segment_seconds
        )
        segments.extend(trailing)

    # Merge short segments
    segments = _merge_short_segments(segments, min_segment_seconds)

    # Reassign sequential segment_ids
    for idx, seg in enumerate(segments):
        seg.segment_id = f"{video_id}_{idx:04d}"

    # Validate
    validate_segments([s.to_dict() for s in segments], duration)

    return segments


def _make_segment(
    video_id: str, index: int, start: float, end: float, words: List[Word]
) -> Segment:
    transcript = " ".join(w.word for w in words).strip()
    return Segment(
        video_id=video_id,
        segment_id=f"{video_id}_{index:04d}",
        start=round(start, 6),
        end=round(end, 6),
        transcript=transcript,
        words=words,
    )


def _create_silence_segments(
    video_id: str, start: float, end: float, max_segment_seconds: float
) -> List[Segment]:
    """Split a pure-silence interval into max-length chunks."""
    if end <= start:
        return []

    segments = []
    pos = start
    while pos < end:
        chunk_end = min(pos + max_segment_seconds, end)
        seg = Segment(
            video_id=video_id,
            segment_id=f"{video_id}_sil_{len(segments):04d}",
            start=round(pos, 6),
            end=round(chunk_end, 6),
            transcript="",
            words=[],
        )
        segments.append(seg)
        pos = chunk_end
    return segments


def _merge_short_segments(
    segments: List[Segment], min_segment_seconds: float
) -> List[Segment]:
    """Merge short SILENCE segments into adjacent ones.
    
    Word segments (with transcript) are never merged by this logic — they
    represent natural speech units bounded by pauses. Only silence segments
    (empty transcript) shorter than min_segment_seconds are merged into
    neighboring segments by extending the adjacent segment's boundary.
    """
    if not segments:
        return []

    merged = []
    for seg in segments:
        is_silence = not seg.transcript.strip()
        is_short = seg.duration() < min_segment_seconds

        if not is_silence or not is_short:
            # Word segments always kept; long silence segments kept
            merged.append(seg)
        else:
            # Short silence segment — merge into previous by extending its end
            if merged:
                prev = merged[-1]
                prev.end = round(seg.end, 6)
                # prev.transcript and prev.words unchanged (silence has neither)
            # If no previous segment (leading silence), we keep it as-is
            # since there's no previous segment to merge into
            else:
                # Leading short silence — keep it as a segment
                merged.append(seg)
    return merged


# Tolerance for segment boundary validation (100ms is reasonable for A/V sync and encoding differences)
VALIDATION_TOLERANCE = 1e-1


def validate_segments(segments: List[dict], duration: float) -> bool:
    """Verify segments are gap-free, non-overlapping, and cover [0, duration)."""
    if not segments:
        raise ValueError("segment list is empty")

    if not math.isclose(segments[0]["start"], 0.0, abs_tol=VALIDATION_TOLERANCE):
        raise ValueError(f"first segment must start at 0, got {segments[0]['start']}")

    for prev, curr in zip(segments, segments[1:]):
        if not math.isclose(prev["end"], curr["start"], abs_tol=VALIDATION_TOLERANCE):
            raise ValueError(
                f"gap or overlap: {prev['segment_id']} ends at {prev['end']}, "
                f"{curr['segment_id']} starts at {curr['start']}"
            )

    if not math.isclose(segments[-1]["end"], duration, abs_tol=VALIDATION_TOLERANCE):
        raise ValueError(
            f"last segment ends at {segments[-1]['end']}, expected {duration}"
        )

    return True


def write_segments(segments: List[Segment] | List[dict], output_path: str | Path) -> Path:
    """Write segments to JSON file. Accepts both Segment objects and dicts."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = [seg.to_dict() if hasattr(seg, 'to_dict') else seg for seg in segments]
    with open(output, "w") as f:
        json.dump(data, f, indent=2)
    logger.info("Wrote %d segments -> %s", len(segments), output)
    return output


def load_segments(segments_path: str | Path) -> List[Segment]:
    """Load segments from JSON file."""
    with open(segments_path) as f:
        data = json.load(f)
    segments = []
    for d in data:
        words = [Word.from_dict(w) for w in d.get("words", [])]
        seg = Segment(
            video_id=d["video_id"],
            segment_id=d["segment_id"],
            start=d["start"],
            end=d["end"],
            transcript=d.get("transcript", ""),
            words=words,
        )
        segments.append(seg)
    return segments


def get_segment_config() -> dict:
    """Load segmentation configuration from config.yaml."""
    cfg = load_config()
    seg = cfg.get("segmentation", {})
    return {
        "pause_threshold": seg.get("pause_threshold_seconds", 0.5),
        "max_segment_seconds": seg.get("max_segment_seconds", 25.0),
        "min_segment_seconds": seg.get("min_segment_seconds", 1.5),
    }


def create_segments_from_transcript(
    video_id: str,
    transcript_path: str | Path,
) -> List[Segment]:
    """High-level helper: load transcript and create segments."""
    words, duration = load_word_timestamps(transcript_path)
    cfg = get_segment_config()
    return create_segments(video_id, words, duration, **cfg)


# ---------------------------------------------------------------------------
# Legacy fixed-interval segmentation (deprecated, kept for backward compatibility)
# ---------------------------------------------------------------------------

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


def validate_segments_legacy(segments: list[dict], duration: float) -> bool:
    """Legacy validation function (kept for backward compatibility)."""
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


def write_segments_legacy(segments: list[dict], output_path: str | Path) -> Path:
    """Legacy write function (kept for backward compatibility)."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(segments, f, indent=2)
    logger.info("Wrote %d segments -> %s", len(segments), output)
    return output