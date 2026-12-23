"""Tests for src/label_tool_server.py — the local web hand-labeling tool.

Uses a synthetic fixture directory tree (raw/segments/labels) so no real
project data is touched. Covers:
- video listing (only ids with both video + segments)
- segment endpoint (weak pre-population + hand-confirmed state)
- label save/update, including flipping an existing label, autosave to disk
- windows endpoint
- video serving returns 206 Partial Content for a Range request (critical:
  the <video> tag must be able to seek without downloading the whole file)
"""
import json
import os

import pytest

from src import label_tool_server as server


def _make_fixture(tmp_path):
    """Create raw/segments/labels dirs with two synthetic videos."""
    raw = tmp_path / "raw"
    seg = tmp_path / "segments"
    lbl = tmp_path / "labels"
    for d in (raw, seg, lbl):
        d.mkdir(parents=True, exist_ok=True)

    # Video A: 3 segments, has weak labels.
    (raw / "vidA.mp4").write_bytes(b"\x00" * 1000)
    (seg / "vidA.json").write_text(json.dumps([
        {"video_id": "vidA", "segment_id": "vidA_0000", "start": 0.0, "end": 8.0,
         "transcript": "hello world"},
        {"video_id": "vidA", "segment_id": "vidA_0001", "start": 8.0, "end": 16.0,
         "transcript": ""},
        {"video_id": "vidA", "segment_id": "vidA_0002", "start": 16.0, "end": 24.0,
         "transcript": "another segment"},
    ]))
    (lbl / "vidA_weak.json").write_text(json.dumps([
        {"segment_id": "vidA_0000", "label": "KEEP"},
        {"segment_id": "vidA_0001", "label": "CUT"},
        {"segment_id": "vidA_0002", "label": "KEEP"},
    ]))

    # Video B: short (16s) — exercises the single-window fallback; no weak labels.
    (raw / "vidB.webm").write_bytes(b"\x01" * 500)
    (seg / "vidB.json").write_text(json.dumps([
        {"video_id": "vidB", "segment_id": "vidB_0000", "start": 0.0, "end": 8.0,
         "transcript": "only one"},
    ]))

    # Video C: long (480s) — exercises multi-window spread.
    (raw / "vidC.mp4").write_bytes(b"\x02" * 800)
    (seg / "vidC.json").write_text(json.dumps([
        {"video_id": "vidC", "segment_id": f"vidC_{i:04d}",
         "start": float(i * 8), "end": float((i + 1) * 8),
         "transcript": f"segment {i}"}
        for i in range(60)
    ]))

    # A segment file with no matching raw file must NOT appear in the list.
    (seg / "orphan.json").write_text(json.dumps([]))

    config = {
        "paths": {"raw_dir": str(raw), "segments_dir": str(seg)},
        "labels": {"output_dir": str(lbl)},
        "label_windows": {"count": 3, "duration_seconds": 180.0},
    }
    return server.create_app(config), {"raw": raw, "seg": seg, "lbl": lbl}


class TestListVideos:
    def test_lists_only_videos_with_video_and_segments(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            res = c.get("/api/videos")
            assert res.status_code == 200
            vids = [v["video_id"] for v in res.get_json()]
            assert set(vids) == {"vidA", "vidB", "vidC"}
            meta = {v["video_id"]: v for v in res.get_json()}
            assert meta["vidA"]["n_segments"] == 3
            assert meta["vidA"]["has_weak"] is True
            assert meta["vidA"]["n_hand_labeled"] == 0
            assert meta["vidB"]["has_weak"] is False


class TestSegments:
    def test_segments_include_weak_and_confirmed_state(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            res = c.get("/api/segments/vidA")
            assert res.status_code == 200
            rows = {s["segment_id"]: s for s in res.get_json()["segments"]}
            # Weak pre-populated; nothing confirmed yet.
            assert rows["vidA_0000"]["weak_label"] == "KEEP"
            assert rows["vidA_0000"]["confirmed"] is False
            assert rows["vidA_0001"]["weak_label"] == "CUT"

    def test_missing_video_404(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            assert c.get("/api/segments/nope").status_code == 404


class TestLabelSave:
    def test_save_new_label_autosaves_to_disk(self, tmp_path):
        app, dirs = _make_fixture(tmp_path)
        with app.test_client() as c:
            res = c.post("/api/label/vidA/vidA_0000",
                         json={"label": "KEEP"})
            assert res.status_code == 200
            assert res.get_json()["label"] == "KEEP"
            # Written immediately (per-toggle autosave).
            data = json.loads((dirs["lbl"] / "vidA_eval.json").read_text())
            assert len(data) == 1
            assert data[0]["segment_id"] == "vidA_0000"
            assert data[0]["label"] == "KEEP"
            assert data[0]["confirmed_by_action"] is True
            assert data[0]["weak_label"] == "KEEP"
            assert data[0]["start"] == 0.0 and data[0]["end"] == 8.0
            assert "timestamp_labeled" in data[0]

    def test_flip_existing_label_both_directions(self, tmp_path):
        app, dirs = _make_fixture(tmp_path)
        with app.test_client() as c:
            c.post("/api/label/vidA/vidA_0001", json={"label": "KEEP"})  # weak=CUT, flip up
            c.post("/api/label/vidA/vidA_0001", json={"label": "CUT"})   # flip back down
            data = json.loads((dirs["lbl"] / "vidA_eval.json").read_text())
            assert len(data) == 1  # same segment, updated in place
            assert data[0]["segment_id"] == "vidA_0001"
            assert data[0]["label"] == "CUT"

    def test_save_skips_carries_skip_label(self, tmp_path):
        app, dirs = _make_fixture(tmp_path)
        with app.test_client() as c:
            res = c.post("/api/label/vidA/vidA_0002", json={"label": "SKIP"})
            assert res.status_code == 200
            data = json.loads((dirs["lbl"] / "vidA_eval.json").read_text())
            assert data[0]["label"] == "SKIP"

    def test_invalid_label_rejected(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            assert c.post("/api/label/vidA/vidA_0000",
                          json={"label": "MAYBE"}).status_code == 400

    def test_unknown_segment_404(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            assert c.post("/api/label/vidA/nope",
                          json={"label": "KEEP"}).status_code == 404


class TestWindows:
    def test_short_video_single_window(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            res = c.get("/api/windows/vidB")
            assert res.status_code == 200
            d = res.get_json()
            assert len(d["windows"]) == 1
            assert d["windows"][0]["segment_ids"] == ["vidB_0000"]

    def test_three_windows_spread(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            res = c.get("/api/windows/vidC")
            windows = res.get_json()["windows"]
            assert len(windows) == 3
            for w in windows:
                assert w["end"] > w["start"]
            # Spread across the 480s video, not clustered at the start.
            centers = [(w["start"] + w["end"]) / 2 for w in windows]
            assert centers[0] < centers[1] < centers[2]
            assert centers[0] > 40 and centers[2] < 440


class TestVideoServing:
    def test_serves_video_file(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            res = c.get("/video/vidA")
            assert res.status_code == 200
            assert res.data == b"\x00" * 1000

    def test_range_request_returns_206(self, tmp_path):
        """The <video> tag needs range support to seek without a full download.

        Werkzeug's send_file handles the Range header; we must see 206 Partial
        Content (not a 200 full-body response) plus a correct Content-Range.
        """
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            res = c.get("/video/vidA", headers={"Range": "bytes=0-99"})
            assert res.status_code == 206
            assert len(res.data) == 100
            assert res.headers.get("Content-Range") == "bytes 0-99/1000"

    def test_missing_video_404(self, tmp_path):
        app, _ = _make_fixture(tmp_path)
        with app.test_client() as c:
            assert c.get("/video/nope").status_code == 404
