"""Unit tests for src/align.py — pure logic, no GPU or Whisper needed.

Uses synthetic Whisper-style transcript JSON (mocked as fixtures) and a
synthetic fixed-interval segment list, mirroring the real Stage 1 output.
"""
import json

import pytest

from src import align, segment

# 3 fixed segments over a 24s video @ 8s each
SEGMENTS = [
    {"video_id": "vid001", "segment_id": "vid001_0000", "start": 0.0, "end": 8.0},
    {"video_id": "vid001", "segment_id": "vid001_0001", "start": 8.0, "end": 16.0},
    {"video_id": "vid001", "segment_id": "vid001_0002", "start": 16.0, "end": 24.0},
]


def word(text, start, end):
    return {"word": text, "start": start, "end": end}


def whisper_segment(text, start, end, words):
    return {"id": 0, "start": start, "end": end, "text": text, "words": words}


class TestCollectWords:
    def test_splits_word_timestamps(self):
        transcript = {
            "segments": [
                whisper_segment(
                    " hello world",
                    1.0, 4.0,
                    [word(" hello", 1.0, 2.0), word(" world", 3.0, 4.0)],
                ),
            ]
        }
        tokens = align.collect_words(transcript)
        assert tokens == [
            {"text": " hello", "start": 1.0, "end": 2.0, "mid": 1.5},
            {"text": " world", "start": 3.0, "end": 4.0, "mid": 3.5},
        ]

    def test_fallback_to_chunk_midpoint_when_no_words(self):
        transcript = {
            "segments": [
                {"id": 0, "start": 2.0, "end": 6.0, "text": "no word timestamps"},
            ]
        }
        tokens = align.collect_words(transcript)
        assert len(tokens) == 1
        assert tokens[0]["text"] == "no word timestamps"
        assert tokens[0]["mid"] == 4.0

    def test_sorts_by_start(self):
        transcript = {
            "segments": [
                whisper_segment("B", 4.0, 5.0, [word(" B", 4.0, 5.0)]),
                whisper_segment("A", 0.0, 1.0, [word(" A", 0.0, 1.0)]),
            ]
        }
        tokens = align.collect_words(transcript)
        assert [t["text"] for t in tokens] == [" A", " B"]


class TestAlignSegments:
    def test_chunk_fully_inside_one_segment(self):
        transcript = {
            "segments": [
                whisper_segment(
                    " intro words",
                    1.0, 4.0,
                    [word(" intro", 1.0, 2.0), word(" words", 3.0, 4.0)],
                ),
            ]
        }
        enriched = align.align_segments(SEGMENTS, transcript)
        assert enriched[0]["transcript"] == "intro words"
        assert enriched[1]["transcript"] == ""
        assert enriched[2]["transcript"] == ""

    def test_chunk_spanning_two_segments_splits_by_word_midpoint(self):
        # A single whisper chunk straddling the 8.0s boundary.
        transcript = {
            "segments": [
                whisper_segment(
                    " left right",
                    7.0, 9.0,
                    [word(" left", 7.0, 7.9), word(" right", 8.1, 9.0)],
                ),
            ]
        }
        enriched = align.align_segments(SEGMENTS, transcript)
        assert enriched[0]["transcript"] == "left"    # mid 7.45 -> seg0
        assert enriched[1]["transcript"] == "right"   # mid 8.55 -> seg1
        assert enriched[2]["transcript"] == ""

    def test_word_exactly_on_boundary_goes_to_next_segment(self):
        # mid == 8.0 exactly: assigned to seg1 (seg0 is [0, 8) exclusive).
        transcript = {
            "segments": [
                whisper_segment(" straddle", 7.0, 9.0, [word(" straddle", 7.0, 9.0)]),
            ]
        }
        enriched = align.align_segments(SEGMENTS, transcript)
        assert enriched[0]["transcript"] == ""
        assert enriched[1]["transcript"] == "straddle"

    def test_segment_with_no_speech_gets_empty_string_not_error(self):
        transcript = {"segments": []}
        enriched = align.align_segments(SEGMENTS, transcript)
        assert [s["transcript"] for s in enriched] == ["", "", ""]

    def test_is_strict_superset_of_stage1_schema(self):
        transcript = {
            "segments": [
                whisper_segment(" alpha beta", 0.5, 4.0,
                                [word(" alpha", 0.5, 2.0), word(" beta", 2.5, 4.0)]),
            ]
        }
        enriched = align.align_segments(SEGMENTS, transcript)
        assert enriched == [
            {**SEGMENTS[0], "transcript": "alpha beta"},
            {**SEGMENTS[1], "transcript": ""},
            {**SEGMENTS[2], "transcript": ""},
        ]

    def test_full_realistic_transcript(self):
        # Multiple whisper chunks, some spanning, one silent stretch.
        transcript = {
            "segments": [
                whisper_segment(
                    " today we cover",
                    0.2, 3.0,
                    [word(" today", 0.2, 0.9), word(" we", 1.2, 1.6),
                     word(" cover", 1.9, 3.0)],
                ),
                whisper_segment(
                    " transformers next",
                    7.5, 10.5,
                    [word(" transformers", 7.5, 9.0), word(" next", 9.6, 10.5)],
                ),
                whisper_segment(
                    " wrap up",
                    17.0, 19.0,
                    [word(" wrap", 17.0, 18.0), word(" up", 18.2, 19.0)],
                ),
            ]
        }
        enriched = align.align_segments(SEGMENTS, transcript)
        assert enriched[0]["transcript"] == "today we cover"
        assert enriched[1]["transcript"] == "transformers next"
        assert enriched[2]["transcript"] == "wrap up"

    def test_boundaries_still_valid_after_enrichment(self):
        transcript = {
            "segments": [
                whisper_segment(" x", 0.0, 24.0, [word(" x", 0.0, 24.0)]),
            ]
        }
        enriched = align.align_segments(SEGMENTS, transcript)
        boundaries = [(s["start"], s["end"]) for s in enriched]
        assert boundaries == [(0.0, 8.0), (8.0, 16.0), (16.0, 24.0)]


def test_enrich_video_roundtrip(tmp_path):
    segs_path = tmp_path / "vid001.json"
    json.dump(SEGMENTS, open(segs_path, "w"))
    trans_path = tmp_path / "vid001_raw.json"
    json.dump(
        {"segments": [
            whisper_segment(" hello", 1.0, 2.0, [word(" hello", 1.0, 2.0)]),
        ]},
        open(trans_path, "w"),
    )

    align.enrich_video("vid001", segs_path, trans_path)
    out = json.loads(segs_path.read_text())
    assert out[0]["transcript"] == "hello"
    assert out[0]["video_id"] == "vid001"
    assert segment.validate_segments(out, 24.0)
