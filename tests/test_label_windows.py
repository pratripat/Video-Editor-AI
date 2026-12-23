"""Tests for src/label_windows.py — contiguous sampling window logic.

Key behaviors under test:
- Videos shorter than one window fall back to a single full-coverage window.
- Longer videos get ``count`` windows spread across the timeline.
- Every segment inside a window is included (dense coverage).
- Windows are non-overlapping and within [0, duration] for long videos.
"""
from src import label_windows as lw


def _segments(n, seg_len=8.0):
    return [
        {"segment_id": f"v_{i:04d}", "start": i * seg_len, "end": (i + 1) * seg_len,
         "transcript": f"text {i}"}
        for i in range(n)
    ]


def _ids(windows):
    return {w.index: list(w.segment_ids) for w in windows}


class TestComputeWindows:
    def test_short_video_single_window_covers_everything(self):
        # eKmgUG1JFGE-like: 22 segments x 8s = 176s < 180s window.
        segs = _segments(22)
        windows = lw.compute_windows(segs, count=3, window_seconds=180.0)
        assert len(windows) == 1
        w = windows[0]
        assert w.start == 0.0
        assert w.end == 176.0
        assert len(w.segment_ids) == 22  # dense: every segment in the window

    def test_exactly_9_minutes_three_windows(self):
        # 9 min = 540s; three 180s windows tile the whole video. (Segment
        # boundaries are 8s so a window boundary can bisect one segment — that
        # shared segment legitimately belongs to both adjacent windows.)
        segs = _segments(68)  # 544s
        windows = lw.compute_windows(segs, count=3, window_seconds=180.0)
        assert len(windows) == 3
        # Window [start, end) ranges are non-overlapping and in [0, total].
        for a, b in zip(windows, windows[1:]):
            assert a.end <= b.start + 1e-6
        for w in windows:
            assert w.start >= 0.0 and w.end <= 544.0
        # All ids come from the video's segments.
        all_ids = [sid for w in windows for sid in w.segment_ids]
        assert set(all_ids) <= {s["segment_id"] for s in segs}

    def test_long_video_windows_spread_across(self):
        # Dream-like: 1000 segments x 8s = 8000s. 3 windows of 180s must be
        # spread out (centers at ~25%, ~50%, ~75%), not clustered at the start.
        segs = _segments(1000)
        windows = lw.compute_windows(segs, count=3, window_seconds=180.0)
        assert len(windows) == 3
        centers = [(w.start + w.end) / 2 for w in windows]
        assert centers[0] < centers[1] < centers[2]
        assert centers[0] > 800.0          # not at the very start
        assert centers[2] < 7200.0         # not at the very end
        # Windows don't overlap and stay within the video.
        for w in windows:
            assert w.start >= 0.0 and w.end <= 8000.0
        for a, b in zip(windows, windows[1:]):
            assert a.end <= b.start + 1e-6

    def test_windows_are_dense_inside(self):
        # Each window includes all segments overlapping its time range.
        segs = _segments(500, seg_len=8.0)  # 4000s
        windows = lw.compute_windows(segs, count=3, window_seconds=180.0)
        for w in windows:
            expected = [s["segment_id"] for s in segs
                        if s["start"] < w.end and s["end"] > w.start]
            assert list(w.segment_ids) == expected

    def test_empty_segments_returns_empty(self):
        assert lw.compute_windows([], count=3, window_seconds=180.0) == []

    def test_to_dict_shape(self):
        segs = _segments(4)
        windows = lw.compute_windows(segs, count=3, window_seconds=180.0)
        d = windows[0].to_dict()
        assert set(d) == {"index", "start", "end", "segment_ids"}
        assert isinstance(d["segment_ids"], list)
