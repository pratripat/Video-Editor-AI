"""Unit tests for src/transcribe.py — Whisper model fully mocked.

Verifies the caching contract (skip re-transcription when the raw file
exists unless force=True) and that the raw transcript JSON is written in
the expected shape, without downloading any model.
"""
import json
from pathlib import Path
from unittest import mock

import pytest

from src import transcribe


class _FakeWord:
    def __init__(self, w, start, end):
        self.word, self.start, self.end = w, start, end


class _FakeSeg:
    def __init__(self, start, end, text, words=None):
        self.start, self.end, self.text = start, end, text
        self.words = words or []


class _FakeInfo:
    language = "en"
    duration = 10.0
    language_probability = 0.98


class _FakeModel:
    def __init__(self, segs):
        self._segs = segs

    def transcribe(self, path, language=None, word_timestamps=False, **kwargs):
        assert word_timestamps is True
        return iter(self._segs), _FakeInfo()


def _make_model(segs):
    return _FakeModel(segs)


def test_transcribe_writes_raw_json(tmp_path):
    wav = tmp_path / "vid001.wav"
    wav.write_bytes(b"fake")
    segs = [
        _FakeSeg(0.0, 3.0, " hello world", [
            _FakeWord(" hello", 0.0, 1.5), _FakeWord(" world", 1.6, 3.0),
        ]),
        _FakeSeg(4.0, 5.0, " again", [_FakeWord(" again", 4.0, 5.0)]),
    ]
    model = _make_model(segs)
    with mock.patch("src.transcribe.WhisperModel", return_value=model):
        out = transcribe.transcribe(tmp_path / "vid001.wav", output_dir=tmp_path / "out")

    raw = json.loads(out.read_text())
    assert raw["video_id"] == "vid001"
    assert raw["language"] == "en"
    assert len(raw["segments"]) == 2
    assert raw["segments"][0]["text"] == " hello world"
    assert raw["segments"][0]["words"] == [
        {"word": " hello", "start": 0.0, "end": 1.5},
        {"word": " world", "start": 1.6, "end": 3.0},
    ]


def test_skips_when_raw_transcript_exists(tmp_path):
    wav = tmp_path / "vid001.wav"
    wav.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    existing = out_dir / "vid001_raw.json"
    out_dir.mkdir()
    existing.write_text('{"cached": true}')

    with mock.patch("src.transcribe.WhisperModel") as model_cls:
        result = transcribe.transcribe(wav, output_dir=out_dir)

    assert result == existing
    assert json.loads(result.read_text()) == {"cached": True}
    model_cls.assert_not_called()  # expensive step must not re-run


def test_force_reruns_even_if_exists(tmp_path):
    wav = tmp_path / "vid001.wav"
    wav.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vid001_raw.json").write_text('{"cached": true}')

    model = _make_model([_FakeSeg(0.0, 1.0, " fresh", [_FakeWord(" fresh", 0.0, 1.0)])])
    with mock.patch("src.transcribe.WhisperModel", return_value=model) as model_cls:
        result = transcribe.transcribe(wav, output_dir=out_dir, force=True)

    assert json.loads(result.read_text())["segments"][0]["text"] == " fresh"
    model_cls.assert_called_once()


def test_missing_audio_raises(tmp_path):
    with pytest.raises(transcribe.TranscriptionError, match="not found"):
        transcribe.transcribe(tmp_path / "nope.wav")


def test_video_id_derived_from_audio_stem(tmp_path):
    wav = tmp_path / "my_video.mp4.wav"
    wav.write_bytes(b"fake")
    model = _make_model([_FakeSeg(0.0, 1.0, " hi", [_FakeWord(" hi", 0.0, 1.0)])])
    with mock.patch("src.transcribe.WhisperModel", return_value=model):
        out = transcribe.transcribe(wav, output_dir=tmp_path / "out")
    assert out.name == "my_video.mp4_raw.json"
    assert json.loads(out.read_text())["video_id"] == "my_video.mp4"
