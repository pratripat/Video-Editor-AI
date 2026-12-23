"""Tests for src/features.py — synthetic audio/transcripts, no real media.

numpy is required; librosa/sentence-transformers are optional (a real librosa
or sentence-transformers feature test is skipped via importorskip when the
package isn't installed, consistent with the repo's code-only / Colab policy).
"""
import json

import numpy as np
import pytest

from src import features


class TestTranscriptFeatures:
    def test_empty_transcript(self):
        f = features.transcript_features("")
        assert f["word_count"] == 0.0
        assert f["char_count"] == 0.0
        assert f["has_question_mark"] == 0.0
        assert f["is_empty"] == 1.0

    def test_short_text(self):
        f = features.transcript_features("hello world")
        assert f["word_count"] == 2.0
        assert f["char_count"] == 11.0
        assert f["is_empty"] == 0.0

    def test_question_mark_detected(self):
        assert features.transcript_features("is this interesting?")["has_question_mark"] == 1.0
        assert features.transcript_features("no question here")["has_question_mark"] == 0.0

    def test_long_text(self):
        text = "word " * 500
        f = features.transcript_features(text)
        assert f["word_count"] == 500.0
        assert f["char_count"] == len(text.strip())  # trailing whitespace stripped

    def test_whitespace_only_is_empty(self):
        f = features.transcript_features("   \n\t ")
        assert f["is_empty"] == 1.0
        assert f["word_count"] == 0.0


class TestAudioFeatures:
    def test_silence_has_zero_energy_and_full_silence_ratio(self):
        sr = 16000
        samples = np.zeros(sr, dtype=np.float32)  # 1 second of silence
        f = features.audio_features(samples, sr, word_count=0.0, duration=1.0)
        assert f["rms_mean"] == 0.0
        assert f["silence_ratio"] == 1.0
        assert f["speech_rate"] == 0.0

    def test_empty_input_returns_defaults(self):
        f = features.audio_features(np.array([], dtype=np.float32),
                                    16000, word_count=5.0, duration=4.0)
        assert f["rms_mean"] == 0.0
        assert f["silence_ratio"] == 1.0
        assert f["speech_rate"] == 5.0 / 4.0

    def test_tone_has_positive_energy_low_silence(self):
        sr = 16000
        t = np.arange(sr, dtype=np.float64) / sr
        tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)  # stable 440Hz tone
        f = features.audio_features(tone, sr, word_count=10.0, duration=1.0)
        assert f["rms_mean"] > 0.01
        assert f["silence_ratio"] < 0.1
        assert f["speech_rate"] == 10.0

    def test_noise_has_energy_and_low_silence(self):
        rng = np.random.default_rng(0)
        noise = rng.standard_normal(16000).astype(np.float32) * 0.05
        f = features.audio_features(noise, 16000, word_count=3.0, duration=1.0)
        assert f["rms_mean"] > 0.0
        assert f["silence_ratio"] < 0.5

    def test_none_input_returns_defaults(self):
        f = features.audio_features(None, 16000, word_count=2.0, duration=2.0)
        assert f["rms_mean"] == 0.0
        assert f["silence_ratio"] == 1.0

    def test_null_pitch_is_tolerated(self):
        # pitch_mean may be None (unvoiced); the feature_vector layer maps it
        # to 0.0 for sklearn — verify that mapping happens in the row.
        row = {"features": {
            "word_count": 0.0, "char_count": 0.0, "has_question_mark": 0.0,
            "is_empty": 1.0, "speech_rate": 0.0, "rms_mean": 0.0,
            "pitch_mean": None, "silence_ratio": 1.0,
            "embedding": [0.1, 0.2],
        }}
        vec = features.feature_vector(row)
        assert vec[6] == 0.0  # pitch slot is 0.0, not None


class TestFeatureVector:
    def test_shape(self):
        row = {"features": {
            "word_count": 1.0, "char_count": 5.0, "has_question_mark": 0.0,
            "is_empty": 0.0, "speech_rate": 0.5, "rms_mean": 0.3,
            "pitch_mean": 120.0, "silence_ratio": 0.1,
            "embedding": [0.1, 0.2, 0.3],
        }}
        vec = features.feature_vector(row)
        assert len(vec) == len(features.NUMERIC_FEATURE_NAMES) + 3
        assert vec[0] == 1.0
        assert vec[-3:] == [0.1, 0.2, 0.3]


class TestEmbeddingViaInjectedCallable:
    def test_compute_video_features_with_injected_embedder(self, tmp_path, monkeypatch):
        """Full assembly with a fake embedder (no sentence-transformers dep).

        Audio waveform loading is monkeypatched so no librosa/WAV IO is
        needed — the slice-and-compute logic is what we're testing.
        """
        segments = [
            {"segment_id": "v_0000", "start": 0.0, "end": 1.0, "transcript": "hello"},
            {"segment_id": "v_0001", "start": 1.0, "end": 2.0, "transcript": ""},
        ]
        sr = 16000
        t = np.arange(2 * sr, dtype=np.float64) / sr
        wave = np.concatenate([
            0.5 * np.sin(2 * np.pi * 440.0 * t[:sr]),
            np.zeros(sr, dtype=np.float64),
        ]).astype(np.float32)

        # Avoid real librosa audio loading: feed the waveform directly.
        monkeypatch.setattr(
            features, "load_audio_waveform",
            lambda wav_path, sample_rate=16000: (wave, sample_rate),
        )
        out = tmp_path / "features.json"

        def fake_embed(texts):
            # one-hot-ish: index 0 -> [1,0], else [0,1]
            return np.array([[1.0, 0.0] if ("hello" in t) else [0.0, 1.0]
                             for t in texts], dtype=np.float32)

        result = features.compute_video_features(
            "v", segments, tmp_path / "unused.wav", out,
            sample_rate=sr, embedder=fake_embed,
        )
        assert set(result) == {"v_0000", "v_0001"}
        r0 = result["v_0000"]
        assert r0["features"]["word_count"] == 1.0
        assert r0["features"]["rms_mean"] > 0.01
        assert r0["features"]["embedding"] == [1.0, 0.0]
        r1 = result["v_0001"]
        assert r1["features"]["is_empty"] == 1.0
        assert r1["features"]["silence_ratio"] == 1.0
        assert r1["features"]["embedding"] == [0.0, 1.0]

        # Caching: second call reads the file, embedder not run again.
        calls = {"n": 0}

        def fake_embed2(texts):
            calls["n"] += 1
            return fake_embed(texts)

        features.compute_video_features(
            "v", segments, tmp_path / "unused.wav", out,
            sample_rate=sr, embedder=fake_embed2,
        )
        assert calls["n"] == 0

        # Cached file is loadable via load_features.
        assert features.load_features(out) == json.loads(out.read_text())

    def test_force_recomputes(self, tmp_path, monkeypatch):
        segments = [
            {"segment_id": "v_0000", "start": 0.0, "end": 1.0, "transcript": "hi"},
        ]
        sr = 8000
        wave = np.zeros(sr, dtype=np.float32)
        monkeypatch.setattr(
            features, "load_audio_waveform",
            lambda wav_path, sample_rate=16000: (wave, sample_rate),
        )
        out = tmp_path / "features.json"
        calls = {"n": 0}

        def fake_embed(texts):
            calls["n"] += 1
            return np.array([[0.5, 0.5] for _ in texts], dtype=np.float32)

        features.compute_video_features(
            "v", segments, tmp_path / "unused.wav", out,
            sample_rate=sr, embedder=fake_embed,
        )
        assert calls["n"] == 1
        features.compute_video_features(
            "v", segments, tmp_path / "unused.wav", out,
            sample_rate=sr, embedder=fake_embed, force=True,
        )
        assert calls["n"] == 2  # forced recompute ran the embedder again


class TestLoadErrors:
    def test_load_missing_features_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            features.load_features(tmp_path / "nope.json")