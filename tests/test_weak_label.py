"""Unit tests for src/weak_label.py — Gemini API fully faked, no key or calls.

Tests: response parsing, rigorous validation, one-retry-then-fail-loudly,
limit-based skipping, caching, and the API-key requirement.
"""
import json
from types import SimpleNamespace

import pytest

from src import weak_label


class FakeFile:
    def __init__(self, uri="files/fake", name="files/fake", state="ACTIVE"):
        self.uri = uri
        self.name = name
        self.mime_type = "video/mp4"
        self.state = state


class FakeModels:
    def __init__(self, client):
        self._c = client

    def generate_content(self, model=None, contents=None, config=None):
        self._c.calls.append((model, list(contents), config))
        if not self._c.texts:
            raise AssertionError("FakeClient exhausted its canned responses")
        return SimpleNamespace(text=self._c.texts.pop(0))


class FakeFiles:
    def __init__(self, client):
        self._c = client

    def upload(self, file=None, **kwargs):
        self._c.uploads.append(file)
        return FakeFile()

    def get(self, name=None):
        return FakeFile(name=name)


class FakeClient:
    def __init__(self, texts=None):
        self.texts = list(texts or [])
        self.uploads = []
        self.calls = []  # (model, contents, config)
        self._files = FakeFiles(self)
        self._models = FakeModels(self)

    @property
    def files(self):
        return self._files

    @property
    def models(self):
        return self._models


SEGMENTS = [
    {"video_id": "v1", "segment_id": "v1_0000", "start": 0.0, "end": 8.0, "transcript": "alpha"},
    {"video_id": "v1", "segment_id": "v1_0001", "start": 8.0, "end": 16.0, "transcript": "beta"},
]
IDS = [s["segment_id"] for s in SEGMENTS]


def _entry(sid, label="KEEP", confidence=0.9):
    return {"segment_id": sid, "label": label, "confidence": confidence, "rationale": "test"}


def _valid_text(labels=None, label="KEEP", confidence=0.9):
    entries = labels or [_entry(sid, label, confidence) for sid in IDS]
    return json.dumps({"segments": entries})


def _write_video(tmp_path, mb=0.1):
    video = tmp_path / "v1.mp4"
    video.write_bytes(b"0" * int(mb * 1024 * 1024))
    return video


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
class TestParseLabelResponse:
    def test_bare_list(self):
        assert weak_label.parse_label_response('[{"segment_id": "x"}]') == [{"segment_id": "x"}]

    def test_object_with_segments(self):
        assert weak_label.parse_label_response('{"segments": [{"segment_id": "x"}]}') == [
            {"segment_id": "x"}
        ]

    def test_code_fences_stripped(self):
        text = '```json\n{"segments": []}\n```'
        assert weak_label.parse_label_response(text) == []

    def test_invalid_json_raises(self):
        with pytest.raises(weak_label.WeakLabelError, match="not valid JSON"):
            weak_label.parse_label_response("this is not json")

    def test_empty_text_raises(self):
        with pytest.raises(weak_label.WeakLabelError, match="empty"):
            weak_label.parse_label_response("   ")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
class TestValidateLabelResponse:
    def test_well_formed(self):
        ok, errors = weak_label.validate_label_response(IDS, [_entry(s) for s in IDS])
        assert ok is True
        assert errors == []

    def test_missing_segment(self):
        ok, errors = weak_label.validate_label_response(IDS, [_entry("v1_0000")])
        assert ok is False
        assert any("missing segment: v1_0001" in e for e in errors)

    def test_invalid_label(self):
        ok, errors = weak_label.validate_label_response(
            IDS, [_entry(s, label="maybe") for s in IDS]
        )
        assert ok is False
        assert any("label must be 'KEEP' or 'CUT'" in e for e in errors)

    def test_confidence_out_of_range(self):
        for bad in (1.5, -0.1, "0.9", True):
            ok, errors = weak_label.validate_label_response(
                IDS, [_entry(s, confidence=bad) for s in IDS]
            )
            assert ok is False, bad
            assert any("confidence must be a number in [0,1]" in e for e in errors)

    def test_duplicate_segment(self):
        entries = [_entry("v1_0000"), _entry("v1_0000")]
        ok, errors = weak_label.validate_label_response(IDS, entries)
        assert ok is False
        assert any("duplicate segment_id: v1_0000" in e for e in errors)

    def test_extra_segment(self):
        ok, errors = weak_label.validate_label_response(
            IDS, [_entry(s) for s in IDS] + [_entry("bogus")]
        )
        assert ok is False
        assert any("unexpected segment: bogus" in e for e in errors)

    def test_missing_rationale(self):
        entries = [{"segment_id": s, "label": "KEEP", "confidence": 0.9, "rationale": ""}
                   for s in IDS]
        ok, errors = weak_label.validate_label_response(IDS, entries)
        assert ok is False
        assert any("rationale must be a non-empty string" in e for e in errors)


# ---------------------------------------------------------------------------
# Orchestration with a fake client
# ---------------------------------------------------------------------------
class TestWeakLabelVideo:
    def test_single_valid_call_writes_canonical_output(self, tmp_path):
        video = _write_video(tmp_path)
        # return entries out of order to verify canonical ordering
        text = json.dumps({"segments": [_entry("v1_0001", "CUT"), _entry("v1_0000")]})
        client = FakeClient([text])
        out = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client
        )
        data = json.loads(out.read_text())
        assert [e["segment_id"] for e in data] == IDS  # canonical order
        assert data[0]["label"] == "KEEP" and data[1]["label"] == "CUT"
        assert len(client.uploads) == 1
        assert len(client.calls) == 1
        # raw response cached separately, prompt + attempts preserved
        raw = json.loads((tmp_path / "labels" / "v1_raw_response.json").read_text())
        assert raw["video_id"] == "v1"
        assert len(raw["attempts"]) == 1

    def test_retries_once_with_corrective_feedback(self, tmp_path):
        video = _write_video(tmp_path)
        bad = json.dumps({"segments": [_entry("v1_0000"), {"segment_id": "v1_0001", "label": "NOPE"}]})
        client = FakeClient([bad, _valid_text()])
        out = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client
        )
        assert out.is_file()
        assert len(client.calls) == 2
        assert "CORRECTIVE FEEDBACK" in "".join(str(p) for p in client.calls[1][1])

    def test_fails_loudly_after_two_bad_attempts(self, tmp_path):
        video = _write_video(tmp_path)
        bad = json.dumps({"segments": [{"segment_id": "v1_0000", "label": "KEEP"}]})
        client = FakeClient([bad, bad])
        with pytest.raises(weak_label.WeakLabelError, match="missing segment: v1_0001"):
            weak_label.weak_label_video(
                "v1", video, SEGMENTS, tmp_path / "labels", client=client
            )
        # raw responses kept for debugging; no validated output written
        assert (tmp_path / "labels" / "v1_raw_response.json").is_file()
        assert not (tmp_path / "labels" / "v1_weak.json").exists()

    def test_skips_video_over_limits_without_api_call(self, tmp_path):
        video = _write_video(tmp_path, mb=3)  # 3MB file
        limits = {"max_video_mb": 1, "max_video_seconds": 3600}
        client = FakeClient([_valid_text()])
        out = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels",
            limits=limits, client=client,
        )
        assert out is None
        assert client.uploads == [] and client.calls == []

    def test_caches_result_and_skips_api_call(self, tmp_path):
        video = _write_video(tmp_path)
        client = FakeClient([_valid_text()])
        out1 = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client
        )
        out2 = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client
        )
        assert out1 == out2
        assert len(client.calls) == 1  # second run did not re-call

    def test_missing_api_key_raises_clear_error(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(weak_label.WeakLabelError, match="GEMINI_API_KEY"):
            weak_label.weak_label_video("v1", video, SEGMENTS, tmp_path / "labels")

    def test_missing_video_skips(self, tmp_path):
        client = FakeClient([_valid_text()])
        out = weak_label.weak_label_video(
            "v1", tmp_path / "does_not_exist.mp4", SEGMENTS,
            tmp_path / "labels", client=client,
        )
        assert out is None
        assert client.calls == []


