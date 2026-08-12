"""Tests for src/hand_label.py — sampling, save/resume, format helpers.

The tool is interactive, so input() is mocked; everything else is exercised
through real temp files.
"""
import json
from unittest import mock

from src import hand_label


def _segments(n, empty_ids=(), base="v"):
    segs = []
    for i in range(n):
        sid = f"{base}_{i:04d}"
        text = "" if sid in empty_ids else "word " * (i + 1)
        segs.append({"video_id": base, "segment_id": sid,
                     "start": float(i), "end": float(i + 1), "transcript": text})
    return segs


class TestSampleSegments:
    def test_includes_all_empty_transcripts(self):
        segs = _segments(20, empty_ids={"v_0005", "v_0012"})
        sample = hand_label.sample_segments(segs, target_size=10)
        sample_ids = {s["segment_id"] for s in sample}
        assert {"v_0005", "v_0012"} <= sample_ids
        assert len(sample) <= 10

    def test_spans_transcript_length_range(self):
        segs = _segments(20, empty_ids={"v_0000"})
        sample = hand_label.sample_segments(segs, target_size=10)
        lengths = sorted(len(s["transcript"]) for s in sample if s["transcript"].strip())
        # shortest non-empty ("word " * 2, since v_0000 is empty) and
        # longest ("word " * 20) are always included
        assert lengths[0] == len("word " * 2) == 10
        assert lengths[-1] == len("word " * 20) == 100
        # covers the middle too
        assert len(set(lengths)) >= 4

    def test_target_larger_than_video_returns_everything(self):
        segs = _segments(5)
        sample = hand_label.sample_segments(segs, target_size=40)
        assert len(sample) == 5

    def test_all_empty_video(self):
        segs = _segments(3, empty_ids={"v_0000", "v_0001", "v_0002"})
        assert hand_label.sample_segments(segs, target_size=4) == sorted(segs, key=lambda s: s["segment_id"])


class TestFormatSeconds:
    def test_minutes_seconds(self):
        assert hand_label.format_seconds(90) == "01:30"

    def test_hours(self):
        assert hand_label.format_seconds(3725) == "1:02:05"

    def test_rounds(self):
        assert hand_label.format_seconds(8.4) == "00:08"


class TestEvalSaveResume:
    def test_save_and_load_roundtrip(self, tmp_path):
        path = tmp_path / "v_eval.json"
        labels = {"v_0001": {"segment_id": "v_0001", "label": "KEEP"}}
        hand_label.save_eval(path, labels)
        assert hand_label.load_eval(path) == labels
        assert isinstance(json.loads(path.read_text()), list)  # stored as a list

    @mock.patch("src.hand_label.input")
    def test_incremental_save_and_resume(self, mock_input, tmp_path):
        segs = _segments(4)
        out = tmp_path / "v_eval.json"

        # Session 1: label the first segment KEEP, then quit.
        mock_input.side_effect = ["k", "q"]
        hand_label.run_session("v", segs, out, target_size=4)
        saved1 = json.loads(out.read_text())
        assert len(saved1) == 1
        assert saved1[0]["label"] == "KEEP"

        # Session 2: the labeled segment must NOT be re-prompted.
        mock_input.side_effect = ["c", "q"]
        hand_label.run_session("v", segs, out, target_size=4)
        saved2 = json.loads(out.read_text())
        assert len(saved2) == 2
        assert saved2[0]["label"] == "KEEP"  # previous label preserved
        assert {e["segment_id"] for e in saved2} != {e["segment_id"] for e in saved1}

    @mock.patch("src.hand_label.input")
    def test_skip_records_skip_label(self, mock_input, tmp_path):
        segs = _segments(3)
        out = tmp_path / "v_eval.json"
        mock_input.side_effect = ["s", "q"]
        hand_label.run_session("v", segs, out, target_size=3)
        saved = json.loads(out.read_text())
        assert saved[0]["label"] == "SKIP"

    @mock.patch("src.hand_label.input")
    def test_quit_without_labeling_is_clean(self, mock_input, tmp_path):
        segs = _segments(3)
        out = tmp_path / "v_eval.json"
        mock_input.side_effect = ["q"]
        labels = hand_label.run_session("v", segs, out, target_size=3)
        assert labels == {}
        assert not out.exists()
