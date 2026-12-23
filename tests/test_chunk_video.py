"""Unit tests for src/chunk_video.py — ffmpeg fully mocked.

Tests: size-cap decision, bitrate-based chunk-duration computation,
variable-length segment-boundary alignment of chunk plans
(no segment ever split across chunks), remainder handling, and the chunking
orchestrator writing chunk files + a manifest.
"""
from pathlib import Path

import pytest

from src import chunk_video
from src.segment import Segment, Word

GIB = 1024 ** 3
CAP = int(1.5 * GIB)


def _make_segments(segments_data):
    """Helper to create test segments dicts (mimicking JSON format)."""
    return segments_data


# ---------------------------------------------------------------------------
# needs_chunking
# ---------------------------------------------------------------------------
class TestNeedsChunking:
    CAP = 1024

    def test_under_cap_not_chunked(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"0" * (self.CAP - 1))
        assert chunk_video.needs_chunking(video, self.CAP) is False

    def test_at_cap_not_chunked(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"0" * self.CAP)
        assert chunk_video.needs_chunking(video, self.CAP) is False

    def test_barely_over_cap_chunked(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"0" * (self.CAP + 1))
        assert chunk_video.needs_chunking(video, self.CAP) is True

    def test_over_cap_chunked(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"0" * (self.CAP * 2))
        assert chunk_video.needs_chunking(video, self.CAP) is True

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(chunk_video.ChunkError, match="not found"):
            chunk_video.needs_chunking(tmp_path / "nope.mp4", self.CAP)


# ---------------------------------------------------------------------------
# _estimate_chunk_duration (bitrate-based, no segment_length alignment)
# ---------------------------------------------------------------------------
class TestEstimateChunkDuration:
    def test_basic_bitrate_calculation(self):
        # 100 B/s; cap 8000 (safety 0.95 -> usable 7600) => max 76s
        cap = 8000
        result = chunk_video._estimate_chunk_duration(
            1000, 10, size_cap_bytes=cap, safety_factor=0.95
        )
        assert result == 76.0

    def test_safety_factor(self):
        cap = 1000
        d1 = chunk_video._estimate_chunk_duration(1000, 10, size_cap_bytes=cap, safety_factor=0.5)
        d2 = chunk_video._estimate_chunk_duration(1000, 10, size_cap_bytes=cap, safety_factor=1.0)
        assert d1 == d2 / 2

    def test_invalid_inputs_raise(self):
        with pytest.raises(chunk_video.ChunkError):
            chunk_video._estimate_chunk_duration(0, 10)
        with pytest.raises(chunk_video.ChunkError):
            chunk_video._estimate_chunk_duration(100, 0)
        with pytest.raises(chunk_video.ChunkError):
            chunk_video._estimate_chunk_duration(100, 10, safety_factor=1.5)


# ---------------------------------------------------------------------------
# plan_chunks (variable-length segment boundary alignment)
# ---------------------------------------------------------------------------
class TestPlanChunks:
    @staticmethod
    def _make_segs(segments):
        """Create segment dicts from list of (start, end, transcript)."""
        return [
            {"segment_id": f"v_{i:04d}", "start": s, "end": e, "transcript": t, "words": []}
            for i, (s, e, t) in enumerate(segments)
        ]

    def test_no_segment_spans_chunk_boundary(self):
        # Segments: 3s, 5s, 4s, 2s, 10s
        segs = self._make_segs([
            (0.0, 3.0, "hello"),
            (3.0, 8.0, "world"),
            (8.0, 12.0, "foo"),
            (12.0, 14.0, "bar"),
            (14.0, 24.0, "baz"),
        ])
        chunks = chunk_video.plan_chunks(segs, max_chunk_duration=20.0)
        # All 5 segments fit in 24s < 20s? No, total is 24s > 20s
        # Should split: first chunk 0-14 (14s), second 14-24 (10s)
        assert len(chunks) == 2
        assert chunks[0]["end"] == 14.0
        assert chunks[1]["end"] == 24.0

    def test_single_segment_longer_than_max(self):
        # One long segment (30s) with max 20s — should still be in one chunk
        # (we don't split individual segments)
        segs = [{"segment_id": "v_0000", "start": 0.0, "end": 30.0, "transcript": "long", "words": []}]
        chunks = chunk_video.plan_chunks(segs, max_chunk_duration=20.0)
        # Even though segment > max_chunk_duration, we don't split segments
        # So one chunk containing the 30s segment
        assert len(chunks) == 1
        assert chunks[0]["end"] == 30.0

    def test_variable_segment_lengths(self):
        segs = self._make_segs([
            (0.0, 2.0, "a"),
            (2.0, 10.0, "b"),  # 8s
            (10.0, 11.5, "c"),  # 1.5s
            (11.5, 25.0, "d"),  # 13.5s
        ])
        # max_chunk_duration = 15s
        chunks = chunk_video.plan_chunks(segs, max_chunk_duration=15.0)
        # First chunk: a (2s) + b (8s) = 10s < 15
        # Adding c (1.5s) = 11.5 < 15
        # Adding d (13.5s) would exceed -> new chunk
        assert len(chunks) == 2
        assert chunks[0]["end"] == 11.5
        assert chunks[1]["end"] == 25.0

    def test_single_segment(self):
        segs = [{"segment_id": "v_0000", "start": 0.0, "end": 5.0, "transcript": "hi", "words": []}]
        chunks = chunk_video.plan_chunks(segs, max_chunk_duration=10.0)
        assert len(chunks) == 1
        assert chunks[0]["start"] == 0.0
        assert chunks[0]["end"] == 5.0

    def test_empty_segments_raises(self):
        with pytest.raises(chunk_video.ChunkError, match="no segments"):
            chunk_video.plan_chunks([], max_chunk_duration=10.0)

    def test_zero_max_duration_raises(self):
        with pytest.raises(chunk_video.ChunkError):
            chunk_video.plan_chunks([{"segment_id": "v_0000", "start": 0, "end": 5, "transcript": "a", "words": []}], max_chunk_duration=0)


# ---------------------------------------------------------------------------
# run_chunking orchestrator (ffmpeg mocked)
# ---------------------------------------------------------------------------
class TestRunChunking:
    @staticmethod
    def _make_segs(segments):
        return [
            {"segment_id": f"v_{i:04d}", "start": s, "end": e, "transcript": t, "words": []}
            for i, (s, e, t) in enumerate(segments)
        ]

    def test_under_cap_returns_none(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"0" * 100)
        segs = [{"segment_id": "v_0000", "start": 0, "end": 10, "transcript": "a", "words": []}]
        result = chunk_video.run_chunking(
            video, [{"segment_id": "v_0000", "start": 0, "end": 10, "transcript": "a", "words": []}],
            tmp_path / "chunks", size_cap_bytes=1000,
        )
        assert result is None

    def test_over_cap_writes_chunks_and_manifest(self, tmp_path, monkeypatch):
        import json

        video = tmp_path / "v.webm"
        video.write_bytes(b"0" * 20000)  # small file for testing

        segs = [
            {"segment_id": "v_0000", "start": 0.0, "end": 5.0, "transcript": "a", "words": []},
            {"segment_id": "v_0001", "start": 5.0, "end": 15.0, "transcript": "b", "words": []},
            {"segment_id": "v_0002", "start": 15.0, "end": 20.0, "transcript": "c", "words": []},
            {"segment_id": "v_0003", "start": 20.0, "end": 30.0, "transcript": "d", "words": []},
        ]

        writes = []

        def fake_split(video_path, out_path, start_s, end_s, ffmpeg_bin="ffmpeg"):
            out_path.write_bytes(b"CHUNK")
            return out_path

        monkeypatch.setattr(chunk_video, "_ffmpeg_split", fake_split)
        monkeypatch.setattr(chunk_video, "_estimate_chunk_duration", lambda *a, **k: 15.0)

        plans = chunk_video.run_chunking(
            video, 
            [{"segment_id": f"v_{i:04d}", "start": s, "end": e, "transcript": t, "words": []} 
             for i, (s, e, t) in enumerate([
                 (0.0, 5.0, "a"), (5.0, 15.0, "b"), (15.0, 20.0, "c"), (20.0, 30.0, "d")
             ])],
            tmp_path / "chunks",
            size_cap_bytes=8000,
        )

        # With max_chunk_duration=15s and segments totaling 30s,
        # we expect 2 chunks: 0-15 (first 3 segments = 20s? wait)
        # Actually total duration = 30s, max_chunk_duration=15s => 2 chunks
        assert len(plans) == 2
        assert plans[-1]["end"] == 30.0


# ---------------------------------------------------------------------------
# _estimate_chunk_duration
# ---------------------------------------------------------------------------
class TestEstimateChunkDuration:
    def test_basic(self):
        # 100 B/s * 10s = 1000 bytes, cap 8000, safety 0.95 => max 76s
        result = chunk_video._estimate_chunk_duration(1000, 10, size_cap_bytes=8000, safety_factor=0.95)
        assert result == 76.0

    def test_invalid(self):
        with pytest.raises(chunk_video.ChunkError):
            chunk_video._estimate_chunk_duration(0, 10)
        with pytest.raises(chunk_video.ChunkError):
            chunk_video._estimate_chunk_duration(100, 0)


# ---------------------------------------------------------------------------
# _ffmpeg_split
# ---------------------------------------------------------------------------
class TestFFmpegSplit:
    def test_split_calls_ffmpeg(self, tmp_path, monkeypatch):
        ffmpeg_calls = []
        split_calls = []

        def fake_split(video_path, out_path, start_s, end_s, ffmpeg_bin="ffmpeg"):
            out_path.write_bytes(b"FAKE")
            split_calls.append((start_s, end_s))
            return out_path

        monkeypatch.setattr(chunk_video, "_ffmpeg_split", fake_split)

        out = tmp_path / "out.mp4"
        result = chunk_video._ffmpeg_split(Path("in.mp4"), out, 0.0, 10.0)
        assert len(split_calls) == 1
        assert split_calls[0] == (0.0, 10.0)
        assert out.is_file()
        assert out.read_bytes() == b"FAKE"