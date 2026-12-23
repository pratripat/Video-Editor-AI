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

    def test_fails_loudly_after_all_gapfill_attempts(self, tmp_path):
        video = _write_video(tmp_path)
        bad = json.dumps({"segments": [{"segment_id": "v1_0000", "label": "KEEP"}]})
        # The model repeatedly omits v1_0001; the gap-fill retry asks for it
        # every attempt but never gets it back -> hard failure with raw kept.
        client = FakeClient([bad] * weak_label.MAX_VALIDATION_ATTEMPTS)
        with pytest.raises(weak_label.WeakLabelError, match="missing 1 segment\\(s\\)"):
            weak_label.weak_label_video(
                "v1", video, SEGMENTS, tmp_path / "labels", client=client
            )
        # raw responses kept for debugging; no validated output written
        assert (tmp_path / "labels" / "v1_raw_response.json").is_file()
        assert not (tmp_path / "labels" / "v1_weak.json").exists()

    def test_gapfill_merges_truncated_responses(self, tmp_path):
        # Model truncates: first response only covers v1_0000, the corrective
        # gap-fill returns just the missing v1_0001, and both merge together.
        video = _write_video(tmp_path)
        part1 = json.dumps({"segments": [_entry("v1_0000")]})
        part2 = json.dumps({"segments": [_entry("v1_0001")]})
        client = FakeClient([part1, part2])
        out = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client
        )
        assert out.is_file()
        data = json.loads(out.read_text())
        assert [e["segment_id"] for e in data] == IDS
        assert len(client.calls) == 2
        # the gap-fill call explicitly named the missing segment
        assert "v1_0001" in str(client.calls[1][1])

    def test_over_cap_routes_to_chunked_and_merges(self, tmp_path, monkeypatch):
        # A >cap file must take the chunked path; mocked chunk plans replace
        # real ffmpeg execution.
        from src.chunk_video import ChunkPlan

        video = _write_video(tmp_path, mb=10)  # 10MB
        caps = {"chunk_size_cap_bytes": 1}     # cap barely above 0 -> forces chunking

        call_log = []

        def fake_chunking(video_path, segments, chunk_dir, **kw):
            call_log.append(chunk_dir)
            plan_frag = SEGMENTS[:1]   # chunk 0: v1_0000
            plan_rest = SEGMENTS[1:]   # chunk 1: v1_0001
            return [
                ChunkPlan(0, 0.0, 8.0, segments=plan_frag,
                          segment_ids=[s["segment_id"] for s in plan_frag],
                          file=str(tmp_path / "c0.mp4")),
                ChunkPlan(1, 8.0, 16.0, segments=plan_rest,
                          segment_ids=[s["segment_id"] for s in plan_rest],
                          file=str(tmp_path / "c1.mp4")),
            ]

        monkeypatch.setattr(weak_label.chunk_video, "run_chunking", fake_chunking)

        text0 = json.dumps({
            "segments": [_entry("v1_0000", "KEEP")],
            "chunk_summary": "first chunk establishes the topic",
        })
        # second chunk: engineer a tentative KEEP w/ different confidence to
        # prove per-chunk independence; also returns ITS OWN summary that the
        # next chunk would receive (there is none, so unused).
        text1 = json.dumps({
            "segments": [_entry("v1_0001", "CUT", 0.7)],
            "chunk_summary": "second chunk wraps up with a demo",
        })
        client = FakeClient([text0, text1])
        out = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels",
            caps=caps, client=client, chunk_dir=tmp_path / "chunks",
        )
        assert out is not None
        data = json.loads(out.read_text())
        assert [e["segment_id"] for e in data] == IDS   # merged, canonical
        assert data[0]["label"] == "KEEP" and data[1]["label"] == "CUT"
        assert call_log == [tmp_path / "chunks"]
        # rolling summary handed to the second chunk's prompt
        assert len(client.calls) == 2
        assert "first chunk establishes the topic" in " ".join(
            str(p) for p in client.calls[1][1]
        )
        # per-chunk raw responses cached separately
        assert (tmp_path / "labels" / "v1_raw_response_chunk0.json").is_file()
        assert (tmp_path / "labels" / "v1_raw_response_chunk1.json").is_file()

    def test_chunked_merged_missing_segment_fails_loudly(self, tmp_path, monkeypatch):
        from src.chunk_video import ChunkPlan

        video = _write_video(tmp_path, mb=10)
        caps = {"chunk_size_cap_bytes": 1}

        def fake_chunking(video_path, segments, chunk_dir, **kw):
            plan = SEGMENTS[:1]
            return [ChunkPlan(0, 0.0, 8.0, segments=plan,
                              segment_ids=[s["segment_id"] for s in plan],
                              file=str(tmp_path / "c0.mp4"))]

        # chunk 0 valid but chunk 1 never requested -> merged is missing v1_0001
        monkeypatch.setattr(weak_label.chunk_video, "run_chunking", fake_chunking)
        client = FakeClient([json.dumps({"segments": [_entry("v1_0000")]})])
        with pytest.raises(weak_label.WeakLabelError, match="missing 1 segment"):
            weak_label.weak_label_video(
                "v1", video, SEGMENTS, tmp_path / "labels",
                caps=caps, client=client, chunk_dir=tmp_path / "chunks",
            )
        assert not (tmp_path / "labels" / "v1_weak.json").exists()

    def test_under_cap_single_call_no_chunking(self, tmp_path, monkeypatch):
        video = _write_video(tmp_path)  # tiny file
        calls = []
        monkeypatch.setattr(weak_label.chunk_video, "run_chunking",
                            lambda *a, **k: calls.append(True) or None)
        client = FakeClient([_valid_text()])
        out = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client
        )
        assert out.is_file()
        assert len(client.calls) == 1
        assert calls == []  # no chunking invoked for a small video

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


# ---------------------------------------------------------------------------
# Upload cache (reuse already-uploaded files across runs)
# ---------------------------------------------------------------------------
class TestUploadCache:
    def test_second_run_reuses_upload(self, tmp_path):
        video = _write_video(tmp_path)
        # first run uploads and persists the cache; second run must reuse it
        client1 = FakeClient([_valid_text()])
        out1 = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client1
        )
        assert len(client1.uploads) == 1
        cache_path = tmp_path / "labels" / "v1_uploads.json"
        assert cache_path.is_file()
        assert str(video) in json.loads(cache_path.read_text())

        # fresh client, cache present -> no new upload, no new API call needed
        # for the file itself (still one generate call for labels)
        client2 = FakeClient([_valid_text()])
        out2 = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client2,
            force=True,
        )
        assert len(client2.uploads) == 0  # reused the cached upload
        data = json.loads(out2.read_text())
        assert [e["segment_id"] for e in data] == IDS

    def test_stale_cache_entry_reuploads(self, tmp_path):
        video = _write_video(tmp_path)
        client1 = FakeClient([_valid_text()])
        weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client1
        )
        cache_path = tmp_path / "labels" / "v1_uploads.json"

        # break the cache: point the video at a bogus file id so get() fails
        cache = json.loads(cache_path.read_text())
        cache[str(video)] = "files/does_not_exist"
        cache_path.write_text(json.dumps(cache))

        class NoGet(FakeClient):
            def __init__(self, texts):
                super().__init__(texts)
                self._files = _NoGetFiles(self)

        class _NoGetFiles:
            def __init__(self, client):
                self._c = client

            def upload(self, file=None, **kw):
                self._c.uploads.append(file)
                return FakeFile()

            def get(self, name=None):
                # First get() is the cache-reuse probe for the stale entry ->
                # raise. Subsequent gets (the ACTIVE poll after a fresh upload)
                # succeed.
                if not getattr(self._c, "_stale_probed", False):
                    self._c._stale_probed = True
                    raise FileNotFoundError(name)
                return FakeFile(name=name)

        client2 = NoGet([_valid_text()])
        out2 = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client2, force=True
        )
        assert len(client2.uploads) == 1  # re-uploaded because cache was stale
        assert out2.is_file()
class TestRateLimitBackoff:
    def test_retries_on_429_then_succeeds(self, monkeypatch):
        attempts = {"n": 0}
        sleeps = []
        monkeypatch.setattr(weak_label.time, "sleep", sleeps.append)

        def flaky():
            attempts["n"] += 1
            if attempts["n"] < 3:
                err = RuntimeError("oops")
                err.code = 429
                raise err
            return "ok"

        assert weak_label._call_with_backoff(flaky, label="x") == "ok"
        assert attempts["n"] == 3
        assert sleeps == [2, 4]  # both backoff delays actually applied

    def test_non_429_raises_immediately(self, monkeypatch):
        sleeps = []
        monkeypatch.setattr(weak_label.time, "sleep", sleeps.append)

        def boom():
            raise RuntimeError("hard fail")

        with pytest.raises(RuntimeError, match="hard fail"):
            weak_label._call_with_backoff(boom, label="x")
        assert sleeps == []

    def test_fails_loudly_after_all_retries(self, monkeypatch):
        attempts = {"n": 0}
        sleeps = []
        monkeypatch.setattr(weak_label.time, "sleep", sleeps.append)

        def always_429():
            attempts["n"] += 1
            err = RuntimeError("still limited")
            err.code = 429
            raise err

        with pytest.raises(weak_label.WeakLabelError, match="failed after 3 retries"):
            weak_label._call_with_backoff(always_429, label="x")
        assert attempts["n"] == 3  # 2s, 4s, 8s then give up
        assert sleeps == [2, 4, 8]

    def test_503_is_retried_like_429(self, monkeypatch):
        attempts = {"n": 0}
        sleeps = []
        monkeypatch.setattr(weak_label.time, "sleep", sleeps.append)

        def flaky():
            attempts["n"] += 1
            if attempts["n"] < 2:
                err = RuntimeError("model overloaded")
                err.code = 503
                raise err
            return "ok"

        assert weak_label._call_with_backoff(flaky, label="x") == "ok"
        assert attempts["n"] == 2
        assert sleeps == [2]

    def test_timeout_is_retried_like_429(self, monkeypatch):
        attempts = {"n": 0}
        sleeps = []
        monkeypatch.setattr(weak_label.time, "sleep", sleeps.append)

        class FakeTimeout(Exception):
            pass

        if weak_label.httpx is not None:
            monkeypatch.setattr(weak_label.httpx, "TimeoutException", FakeTimeout)

        def timed_out():
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise FakeTimeout("read timed out")
            return "ok"

        assert weak_label._call_with_backoff(timed_out, label="x") == "ok"
        assert attempts["n"] == 2

    def test_backoff_delay_is_capped(self, monkeypatch):
        attempts = {"n": 0}
        sleeps = []
        monkeypatch.setattr(weak_label.time, "sleep", sleeps.append)

        def always_503():
            attempts["n"] += 1
            err = RuntimeError("overloaded")
            err.code = 503
            raise err

        with pytest.raises(weak_label.WeakLabelError):
            weak_label._call_with_backoff(always_503, label="x", max_retries=10,
                                          base_delay=10.0, max_delay=30.0)
        assert attempts["n"] == 10
        assert all(s <= 30.0 for s in sleeps)   # delays never exceed the cap
        assert sleeps == [10.0, 20.0] + [30.0] * 8

    def test_429_through_weak_label_video_recovers(self, tmp_path, monkeypatch):
        sleep_counter = []
        monkeypatch.setattr(weak_label.time, "sleep", sleep_counter.append)
        video = _write_video(tmp_path)

        # A client whose models.generate_content raises HTTP 429 (as an
        # exception with .code == 429) on the first attempt, then succeeds.
        # _generate wraps this call in _call_with_backoff, so weak_labeling
        # should recover transparently.
        class FlakyClient(FakeClient):
            def __init__(self, texts):
                super().__init__(texts)
                self._flaky_remaining = 1
                self._models = _FlakyModels(self)

        class _FlakyModels:
            def __init__(self, client):
                self._c = client

            def generate_content(self, model=None, contents=None, config=None):
                self._c.calls.append((model, list(contents), config))
                if self._c._flaky_remaining > 0:
                    self._c._flaky_remaining -= 1
                    err = RuntimeError("rate limited")
                    err.code = 429
                    raise err
                return SimpleNamespace(text=self._c.texts.pop(0))

        client = FlakyClient([_valid_text()])
        out = weak_label.weak_label_video(
            "v1", video, SEGMENTS, tmp_path / "labels", client=client
        )
        assert out.is_file()
        assert sleep_counter  # at least one backoff happened


class TestHttpTimeout:
    def test_timeout_constant_is_set(self):
        # A hung generate call must fail loudly (and be retried) rather than
        # blocking the whole pipeline for hours.
        assert weak_label.GENERATE_HTTP_TIMEOUT_MS > 0
        assert weak_label.GENERATE_HTTP_TIMEOUT_MS <= 60 * 60 * 1000


