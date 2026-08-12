"""Align Whisper transcript output onto the fixed-interval segments.

Whisper produces its own natural chunks (bounded by speech pauses) that do
NOT line up with the fixed-interval segments from Stage 1. So this module
explicitly re-buckets speech onto segment boundaries by word midpoint.

Enrichment/accumulation pattern (used by every later stage): the segment
file ``data/segments/{video_id}.json`` is a place that fields get *added
to*, never restructured. Stage 3 will add ``label``, Stage 4+ will add
``features``, etc. The original ``{video_id, segment_id, start, end}``
fields are always preserved — each enriched segment is a strict superset
of the Stage 1 output.
"""
from __future__ import annotations

import json
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)


def load_segments(path: str | Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def load_transcript(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


def collect_words(transcript: dict) -> list[dict]:
    """Flatten a raw transcript into word-level tokens ordered by time.

    Each Whisper segment is split by its word-level timestamps when
    available. Segments without word timestamps fall back to a single
    pseudo-token placed at the segment's midpoint, so a boundary-spanning
    chunk is still split cleanly rather than dropped or double-counted.
    Returns [{text, start, end, mid}, ...] with ``mid = (start + end) / 2``.
    """
    tokens: list[dict] = []
    for seg in transcript.get("segments", []):
        words = seg.get("words")
        if words:
            for w in words:
                try:
                    start, end = float(w["start"]), float(w["end"])
                except (KeyError, TypeError, ValueError):
                    continue
                tokens.append(
                    {"text": w["word"], "start": start, "end": end,
                     "mid": (start + end) / 2.0}
                )
        else:
            try:
                start, end = float(seg["start"]), float(seg["end"])
            except (KeyError, TypeError, ValueError):
                continue
            tokens.append(
                {"text": seg.get("text", ""), "start": start, "end": end,
                 "mid": (start + end) / 2.0}
            )
    tokens.sort(key=lambda t: t["start"])
    return tokens


def align_segments(segments: list[dict], transcript: dict) -> list[dict]:
    """Return the segment list enriched with a ``transcript`` field.

    A token is assigned to the unique segment containing its midpoint
    (``seg.start <= mid < seg.end``), so boundaries shared between adjacent
    segments never double-count. Segments with no speech get an empty
    string, not an error — silence is a valid, expected case (dead air in
    Stage 6).
    """
    tokens = collect_words(transcript)
    enriched = []
    for seg in segments:
        text = " ".join(
            t["text"].strip()
            for t in tokens
            if seg["start"] <= t["mid"] < seg["end"]
        ).strip()
        out = dict(seg)
        out["transcript"] = text
        enriched.append(out)
    return enriched


def write_segments(segments: list[dict], output_path: str | Path) -> Path:
    """Write enriched segments, overwriting the file in place."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(segments, f, indent=2)
    logger.info("Wrote %d enriched segments -> %s", len(segments), output)
    return output


def enrich_video(video_id: str, segments_path: str | Path, transcript_path: str | Path) -> Path:
    """Load a video's segments + raw transcript, write back the enriched file."""
    segments = load_segments(segments_path)
    transcript = load_transcript(transcript_path)
    enriched = align_segments(segments, transcript)
    written = write_segments(enriched, segments_path)
    n_empty = sum(1 for s in enriched if not s["transcript"])
    logger.info(
        "Aligned transcript for %s: %d/%d segments have speech "
        "(%d silent/empty)", video_id, len(enriched) - n_empty, len(enriched), n_empty,
    )
    return written
