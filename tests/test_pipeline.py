"""Tests for the Stage 1 pipeline.

- Segmentation is pure math: tested directly, no I/O, no ffmpeg needed.
- Ingest/audio-extraction call ffprobe/ffmpeg via subprocess: those are
  mocked so the tests run on any machine.
- One integration test runs the whole pipeline against a video generated
  on the fly by ffmpeg; it auto-skips if ffmpeg/ffprobe aren't installed.
"""
import json
import shutil
import subprocess
import wave
from pathlib import Path
from unittest import mock

import pytest

from src import audio_extract, ingest, segment
from src.pipeline import run_pipeline

FFPROBE_JSON = {
    "format": {"duration": "24.0", "size": "1048576", "format_name": "mov,mp4"},
    "streams": [
        {
            "codec_type": "video",
            "codec_name": "h264",
            "width": 1920,
            "height": 1080,
            "avg_frame_rate": "30000/1001",
        }
    ],
}


# ---------------------------------------------------------------------------
# Segmentation — pure math, no I/O
# ---------------------------------------------------------------------------
class TestSegmentTimeline:
    def test_evenly_divisible(self):
        assert list(segment.segment_timeline(24, 8)) == [
            (0, 8), (8, 16), (16, 24),
        ]

    def test_with_remainder(self):
        assert list(segment.segment_timeline(25, 8)) == [
            (0, 8), (8, 16), (16, 24), (24, 25),
        ]

    def test_very_short_video(self):
        assert list(segment.segment_timeline(3, 8)) == [(0, 3)]

    def test_exact_single_segment(self):
        assert list(segment.segment_timeline(8, 8)) == [(0, 8)]

    def test_fractional_duration_no_drift(self):
        segs = list(segment.segment_timeline(0.5, 0.2))
        assert segs == [(0, 0.2), (0.2, 0.4), (0.4, 0.5)]

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            list(segment.segment_timeline(0, 8))
        with pytest.raises(ValueError):
            list(segment.segment_timeline(10, 0))


class TestBuildSegments:
    def test_schema_and_zero_padding(self):
        segs = segment.build_segments("vid001", 25, 8)
        assert len(segs) == 4
        assert segs[0] == {
            "video_id": "vid001",
            "segment_id": "vid001_0000",
            "start": 0.0,
            "end": 8.0,
        }
        assert segs[1]["segment_id"] == "vid001_0001"
        assert segs[-1]["segment_id"] == "vid001_0003"
        assert segs[-1] == {
            "video_id": "vid001",
            "segment_id": "vid001_0003",
            "start": 24.0,
            "end": 25.0,
        }

    def test_gap_free_coverage(self):
        duration, seg_len = 37.5, 8
        segs = segment.build_segments("x", duration, seg_len)
        assert segment.validate_segments(segs, duration)


class TestValidateSegments:
    def test_detects_gap(self):
        segs = segment.build_segments("x", 24, 8)
        segs[1]["start"] = 8.5
        with pytest.raises(ValueError, match="gap or overlap"):
            segment.validate_segments(segs, 24)

    def test_detects_overrun(self):
        segs = segment.build_segments("x", 24, 8)
        segs[-1]["end"] = 25
        with pytest.raises(ValueError, match="last segment ends at"):
            segment.validate_segments(segs, 24)

    def test_detects_shortfall(self):
        segs = segment.build_segments("x", 24, 8)
        segs[-1]["end"] = 23
        with pytest.raises(ValueError, match="last segment ends at"):
            segment.validate_segments(segs, 24)

    def test_empty_list(self):
        with pytest.raises(ValueError, match="empty"):
            segment.validate_segments([], 24)


def test_write_segments_roundtrip(tmp_path):
    segs = segment.build_segments("v", 16, 8)
    out = segment.write_segments(segs, tmp_path / "v.json")
    assert json.loads(out.read_text()) == segs


# ---------------------------------------------------------------------------
# Ingest — ffprobe mocked
# ---------------------------------------------------------------------------
class TestIngest:
    @staticmethod
    def _probe(payload=None, returncode=0, stderr=""):
        payload = payload or FFPROBE_JSON
        return mock.Mock(
            returncode=returncode, stdout=json.dumps(payload), stderr=stderr
        )

    def test_extract_metadata(self, tmp_path):
        video = tmp_path / "vid001.mp4"
        video.write_bytes(b"fake")
        with mock.patch("src.ingest.subprocess.run") as run, \
                mock.patch("src.ingest.shutil.which", return_value="/usr/bin/ffprobe"):
            run.return_value = self._probe()
            md = ingest.extract_metadata(video)

        assert md.video_id == "vid001"
        assert md.duration == 24.0
        assert md.fps == pytest.approx(30000 / 1001)
        assert (md.width, md.height) == (1920, 1080)
        assert md.codec == "h264"
        assert md.file_size == 1048576

        cmd = run.call_args.args[0]
        assert "ffprobe" in cmd[0]
        assert "-print_format" in cmd and "json" in cmd

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(ingest.VideoError, match="not found"):
            ingest.extract_metadata(tmp_path / "nope.mp4")

    def test_ffprobe_failure_raises(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"x")
        with mock.patch("src.ingest.subprocess.run") as run, \
                mock.patch("src.ingest.shutil.which", return_value="/usr/bin/ffprobe"):
            run.return_value = self._probe(returncode=1, stderr="boom")
            with pytest.raises(ingest.VideoError, match="boom"):
                ingest.extract_metadata(video)

    def test_no_video_stream_raises(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"x")
        probe = {"format": {"duration": "5"}, "streams": [{"codec_type": "audio"}]}
        with mock.patch("src.ingest.subprocess.run") as run, \
                mock.patch("src.ingest.shutil.which", return_value="/usr/bin/ffprobe"):
            run.return_value = self._probe(probe)
            with pytest.raises(ingest.VideoError, match="No video stream"):
                ingest.extract_metadata(video)


# ---------------------------------------------------------------------------
# Audio extraction — ffmpeg mocked, WAV produced via stdlib
# ---------------------------------------------------------------------------
class TestAudioExtract:
    @staticmethod
    def _probe(has_audio=True):
        streams = [{"codec_type": "video", "codec_name": "h264"}]
        if has_audio:
            streams.append({"codec_type": "audio", "codec_name": "aac"})
        return mock.Mock(
            returncode=0,
            stdout=json.dumps({"format": {}, "streams": streams}),
            stderr="",
        )

    def _write_fake_wav(self, path, sample_rate=16000, channels=1, frames=1600):
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00\x00" * frames)

    def test_no_audio_track_raises(self, tmp_path):
        video = tmp_path / "mute.mp4"
        video.write_bytes(b"x")
        with mock.patch("src.ingest.subprocess.run") as run, \
                mock.patch("src.audio_extract.shutil.which", return_value="/usr/bin/ffmpeg"):
            run.return_value = self._probe(has_audio=False)
            with pytest.raises(audio_extract.NoAudioTrackError, match="no audio track"):
                audio_extract.extract_audio(video, tmp_path / "out.wav")

    @staticmethod
    def _sequenced(first, second):
        """A side_effect that returns `first` for call 1 and `second` for call 2."""
        calls = 0

        def side_effect(cmd, **kwargs):
            nonlocal calls
            calls += 1
            print("SEQ CALL", calls, cmd[0])
            if calls == 1:
                return first
            return second(cmd, **kwargs)

        return side_effect

    def test_extracts_valid_16khz_mono_wav(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"x")
        out = tmp_path / "out.wav"
        captured = {}

        def fake_ffmpeg(cmd, **kwargs):
            captured["cmd"] = cmd
            self._write_fake_wav(out)
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch("src.ingest.subprocess.run") as run, \
                mock.patch("src.audio_extract.shutil.which", return_value="/usr/bin/ffmpeg"):
            run.side_effect = self._sequenced(
                self._probe(has_audio=True), fake_ffmpeg
            )
            result = audio_extract.extract_audio(video, out)
        assert result == out

        cmd = captured["cmd"]
        assert "-ac" in cmd and "1" in cmd
        assert "-ar" in cmd and "16000" in cmd
        assert "-acodec" in cmd and "pcm_s16le" in cmd

        with wave.open(str(out), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1

    def test_wrong_format_wav_is_rejected(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"x")
        out = tmp_path / "out.wav"

        def fake_ffmpeg(cmd, **kwargs):
            self._write_fake_wav(out, sample_rate=22050, channels=2)
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch("src.ingest.subprocess.run") as run, \
                mock.patch("src.audio_extract.shutil.which", return_value="/usr/bin/ffmpeg"):
            run.side_effect = self._sequenced(
                self._probe(has_audio=True), fake_ffmpeg
            )
            with pytest.raises(audio_extract.AudioExtractionError, match="22050"):
                audio_extract.extract_audio(video, out)

    def test_ffmpeg_failure_raises(self, tmp_path):
        video = tmp_path / "v.mp4"
        video.write_bytes(b"x")
        with mock.patch("src.ingest.subprocess.run") as run, \
                mock.patch("src.audio_extract.shutil.which", return_value="/usr/bin/ffmpeg"):
            run.side_effect = [
                self._probe(has_audio=True),
                mock.Mock(returncode=1, stdout="", stderr="ffmpeg exploded"),
            ]
            with pytest.raises(audio_extract.AudioExtractionError, match="ffmpeg exploded"):
                audio_extract.extract_audio(video, tmp_path / "out.wav")


# ---------------------------------------------------------------------------
# Full pipeline against a real generated video (skips without ffmpeg)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg/ffprobe not available on PATH",
)
class TestIntegration:
    def test_end_to_end(self, tmp_path):
        video = tmp_path / "sample.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=10:size=320x240:rate=24",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(video),
        ]
        subprocess.run(cmd, capture_output=True, check=True)

        config = {
            "segmentation": {
                "pause_threshold_seconds": 0.5,
                "max_segment_seconds": 25.0,
                "min_segment_seconds": 1.5,
            },
            "audio": {"sample_rate": 16000, "channels": 1},
            "whisper_model_size": "small",
            "whisper_language": "en",
            "paths": {
                "raw_dir": str(tmp_path / "raw"),
                "audio_dir": str(tmp_path / "audio"),
                "segments_dir": str(tmp_path / "segments"),
                "transcript_output_dir": str(tmp_path / "transcripts"),
                "chunks_dir": str(tmp_path / "chunks"),
            },
        }
        summary = run_pipeline(video, config)

        assert summary["metadata"]["width"] == 320
        assert summary["metadata"]["height"] == 240
        # With pause-based segmentation, continuous sine wave produces 1 segment
        assert summary["num_segments"] >= 1

        with wave.open(summary["audio_path"], "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1

        segs = json.loads(Path(summary["segments_path"]).read_text())
        assert segs[0]["segment_id"] == "sample_0000"
        assert segs[0]["start"] == 0
        assert segs[-1]["end"] == pytest.approx(10, abs=1e-2)
        segment.validate_segments(segs, summary["metadata"]["duration_seconds"])
