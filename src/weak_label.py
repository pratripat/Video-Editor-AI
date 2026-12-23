"""Gemini weak-labeling: KEEP/CUT for every segment of a video.

Weak labels are a data-generation tool, NOT the deployed system: they
bootstrap Stage 4/5 model training. They are stored in a separate file from
hand labels (see label_agreement.py) so "cheap approximate label" and
"ground truth" can never silently blend.

Design constraints (from PROJECT_CONTEXT.md, Stage 3 approach):
- One ``generate_content`` call per video WHEN THE VIDEO FITS THE SIZE CAP.
  Short videos go through a single call: the video file is uploaded via the
  Files API and passed alongside the full transcript + segment boundaries, so
  the model can judge a segment relative to the whole video's context.
- Videos OVER the free-tier File API size cap (2GiB hard limit; chunking cap
  configured at 1.5GiB for margin) are chunked transparently by
  ``chunk_video.py``: stream-copy chunks aligned to segment boundaries, one
  Gemting call per chunk. Each chunk's prompt includes its transcript slice
  and the *rolling summary* emitted by the previous chunk (approximates
  whole-video context — an accepted, documented tradeoff). Merged output is
  schema-identical to the unchunked case.
- LLM structured output is NOT guaranteed correct, so responses are validated
  rigorously (every segment_id exactly once per call, labels exactly
  KEEP/CUT, confidence a float in [0,1]) and retried once with a corrective
  message. Double failure fails loudly with a report of what's wrong — never
  silently drop or guess segments. The merged chunked output is re-validated
  against the full segment list (catches chunk-boundary artifacts).
- Raw per-call responses are cached separately (per-chunk for chunked runs)
  for debugging prompt issues later.
- Basic retry-with-backoff on HTTP 429 (rate limit): chunking means several
  calls per video and free-tier limits are easy to hit in a row.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from . import chunk_video
from .chunk_video import DEFAULT_CHUNK_SIZE_CAP_BYTES, ChunkPlan
from .utils import get_logger

logger = get_logger(__name__)

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - module importable w/o SDK for tests/editing
    genai = None
    types = None

try:
    import httpx
except ImportError:  # pragma: no cover - httpx ships with the SDK
    httpx = None

DEFAULT_MODEL = "gemini-3.5-flash"

# Safety caps checked before deciding single-call vs chunked. The size cap is
# deliberately below the 2GB free-tier File API hard limit (margin for
# encoding overhead / estimation error). There is NO meaningful duration cap
# on the File API, so no duration limit is configured.
DEFAULT_CAPS = {
    "chunk_size_cap_bytes": DEFAULT_CHUNK_SIZE_CAP_BYTES,
}

# Simple exponential backoff for HTTP 429 (rate limit): 2s, 4s, 8s, then fail.
RATE_LIMIT_BACKOFF_SECONDS = (2, 4, 8)

# Max time to wait for an uploaded file to reach ACTIVE after the upload POST
# completes. Large chunk files (up to ~1.5GB) are slow to upload and Google
# takes minutes to finish processing them server-side; 30 minutes is generous
# for upload + processing on a slow link.
UPLOAD_ACTIVE_TIMEOUT_SECONDS = 1800

# How many times to retry a single generate_content call on transient
# HTTP 429/503 errors, with the delay doubling each time (2s, 4s, 8s, ...).
# 12 retries reaches ~2h of total backoff for short spikes, but more
# importantly lets a single run ride out a prolonged model-overload 503
# outage instead of dying after ~14s of transient errors.
MAX_GENERATE_RETRY_COUNT = 12

# How many attempts to label a chunk (initial full call + gap-fill follow-ups
# that label only the segments the model truncated/omitted). Follow-ups are
# tiny and reliable, so a handful always completes even for 500+ segment
# chunks.
MAX_VALIDATION_ATTEMPTS = 6

# Per-request HTTP timeout (ms) for the client. The default is unbounded and
# a slow model response can hang a generate_content call for hours; setting a
# cap means a hung request raises httpx.TimeoutException, which the SDK
# retries itself (and then our backoff retries too). 30 minutes is generous
# for a single 72-minute video chunk.
GENERATE_HTTP_TIMEOUT_MS = 30 * 60 * 1000

# Cap on the exponential backoff delay between generate_content retries.
# During a prolonged 503 model-overload outage the backoff doubles 2s->4s->8s
# indefinitely; capping at a few minutes keeps retrying steadily instead of
# stretching to absurd gaps, so a single run can wait out an outage that
# lasts hours rather than exhausting its retries.
GENERATE_BACKOFF_MAX_DELAY = 120.0

SYSTEM_PROMPT = (
    "You are an expert video editor helping produce a polished YouTube video "
    "from a raw recording. You will be given the raw video, its transcript, "
    "and a list of fixed-interval segments. Judge each segment the way an "
    "experienced human editor would when deciding what to keep in the final "
    "edit."
)

LABEL_INSTRUCTIONS = (
    "KEEP means a human editor would keep it: clear explanations, "
    "information-dense statements, punchlines, emotionally engaged moments, "
    "strong delivery, key examples or demos, moments that advance the narrative.\n"
    "CUT means a human editor would cut it: dead air, long silences, filler "
    "words, repeated points already made, off-topic tangents, fumbling/setup "
    "noise, low-energy stretches.\n"
    "Judge every segment in the context of the video as a whole — a segment is "
    "interesting or not relative to what surrounds it, not in isolation. For "
    "long videos judged in chunks, use the earlier-video summary (when "
    "provided) as context for what came before this chunk.\n"
    "An empty transcript means no speech was detected in that stretch; it is "
    "still a real segment and must be labeled (a meaningful pause before a "
    "punchline can be KEEP; dead air is CUT)."
)

OUTPUT_SCHEMA = (
    'Return ONLY a JSON object, no prose, no markdown fences:\n'
    '{"segments": [{"segment_id": "<id>", "label": "KEEP" or "CUT", '
    '"confidence": 0.0-1.0, "rationale": "one short sentence"}], '
    '"chunk_summary": "2-4 sentence running summary of the video content and '
    'theme so far"}\n'
    "Include EXACTLY one entry per segment_id, using the exact segment_ids "
    "listed below. Even when this is not the first chunk, include the "
    "chunk_summary so the next portion of the video can use it as context."
)


class WeakLabelError(RuntimeError):
    """Raised when weak-labeling cannot proceed or the response stays invalid."""

    def __init__(self, message: str, attempts: list[dict] | None = None):
        super().__init__(message)
        self.attempts = attempts or []


def get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise WeakLabelError(
            "GEMINI_API_KEY is not set. Export it first, e.g.\n"
            "    export GEMINI_API_KEY=your_key_here\n"
            "(get one at https://aistudio.google.com/apikey)"
        )
    return key


def build_prompt(segments: list[dict], prior_summary: str | None = None) -> str:
    """The user prompt: segment boundaries + full transcript (+ rolling context).

    ``prior_summary`` is the previous chunk's ``chunk_summary`` in a chunked
    run — brief context approximating earlier-video context. The video itself
    is passed separately to the API (not embedded in the prompt).
    """
    context_block = ""
    if prior_summary:
        context_block = (
            "Context: earlier in this video, ...\n"
            + prior_summary.strip()
            + "\n\n"
        )
    seg_json = [
        {
            "segment_id": s["segment_id"],
            "start": s["start"],
            "end": s["end"],
            "transcript": s.get("transcript", ""),
        }
        for s in segments
    ]
    return "\n\n".join(
        [
            LABEL_INSTRUCTIONS,
            context_block,
            "Here are the segments to label:",
            json.dumps(seg_json, indent=2),
            OUTPUT_SCHEMA,
        ]
    )


def _strip_code_fence(s: str) -> str:
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    return s


def parse_labeled_response(text: str) -> tuple[list[dict], str]:
    """Parse model text -> (label entries, chunk_summary).

    Tolerates markdown code fences and accepts either a bare list or a dict
    with ``segments`` (and optional ``chunk_summary``). Raises WeakLabelError
    on unparseable JSON.
    """
    if not text or not text.strip():
        raise WeakLabelError("empty response text")
    s = _strip_code_fence(text.strip())
    try:
        data = json.loads(s)
    except json.JSONDecodeError as exc:
        raise WeakLabelError(f"response is not valid JSON: {exc}")
    summary = ""
    if isinstance(data, dict):
        entries = data.get("segments")
        if entries is None:
            raise WeakLabelError("response JSON object must contain a 'segments' list")
        chunk_summary = data.get("chunk_summary")
        if isinstance(chunk_summary, str):
            summary = chunk_summary
    elif isinstance(data, list):
        entries = data
    else:
        raise WeakLabelError("response JSON must be a list or an object with 'segments'")
    if not isinstance(entries, list):
        raise WeakLabelError("'segments' must be a list")
    return entries, summary


def parse_label_response(text: str) -> list[dict]:
    """Parse model text into label entries only (backward-compatible)."""
    entries, _ = parse_labeled_response(text)
    return entries


def validate_label_response(expected_ids: list[str], entries: list) -> tuple[bool, list[str]]:
    """Strictly validate model output against the requested segments.

    Returns (is_valid, error_messages). Errors are specific so a corrective
    retry message can tell the model exactly what to fix.
    """
    if not isinstance(entries, list):
        return False, ["response entries are not a list"]
    valid = True
    errors: list[str] = []
    seen: set[str] = set()
    for e in entries:
        if not isinstance(e, dict):
            errors.append(f"entry is not an object: {e!r}")
            valid = False
            continue
        sid = e.get("segment_id")
        if not isinstance(sid, str) or not sid:
            errors.append("entry is missing a valid 'segment_id'")
            valid = False
            continue
        if sid in seen:
            errors.append(f"duplicate segment_id: {sid}")
            valid = False
        seen.add(sid)
        label = e.get("label")
        if label not in ("KEEP", "CUT"):
            errors.append(f"segment {sid}: label must be 'KEEP' or 'CUT', got {label!r}")
            valid = False
        conf = e.get("confidence")
        if not (isinstance(conf, (int, float)) and not isinstance(conf, bool)
                and 0.0 <= conf <= 1.0):
            errors.append(
                f"segment {sid}: confidence must be a number in [0,1], got {conf!r}"
            )
            valid = False
        rationale = e.get("rationale")
        if not (isinstance(rationale, str) and rationale.strip()):
            errors.append(f"segment {sid}: rationale must be a non-empty string")
            valid = False
    expected = set(expected_ids)
    for sid in sorted(expected - seen):
        errors.append(f"missing segment: {sid}")
        valid = False
    for sid in sorted(seen - expected):
        errors.append(f"unexpected segment: {sid}")
        valid = False
    return valid, errors


def _is_transient_error(exc: Exception) -> bool:
    """True for errors worth a retry-with-backoff.

    - HTTP 429: rate limit (free-tier limits hit easily with several chunked
      calls in a row).
    - HTTP 503: model temporarily overloaded — the SDK already retries these
      itself a few times, but when it finally surfaces one we want one more
      shot with our own backoff rather than failing the whole labeling run
      over a transient spike.
    - Read/connect timeouts: the 30-minute HTTP cap we set means a model that
      is slow or silently dropped a connection surfaces as a timeout; a retry
      with a fresh request is the right move instead of crashing the run.
    """
    if getattr(exc, "code", None) in (429, 503):
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
        return True
    return False


def _call_with_backoff(fn, label: str, max_retries: int = len(RATE_LIMIT_BACKOFF_SECONDS),
                       base_delay: float = RATE_LIMIT_BACKOFF_SECONDS[0],
                       max_delay: float | None = None):
    """Call ``fn`` retrying on transient HTTP errors with backoff, else fail.

    ``max_retries`` sets how many times to retry; the delay doubles per
    retry starting at ``base_delay`` (optionally capped at ``max_delay``).
    Defaults keep the original short schedule (2s, 4s, 8s); the long-video
    path passes a much bigger count so a single run survives extended 503
    model-overload outages instead of dying after ~14 seconds of transient
    errors.
    """
    last_exc = None
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - surfaced via WeakLabelError
            if not _is_transient_error(exc):
                raise
            last_exc = exc
            delay = base_delay * (2 ** attempt)
            if max_delay:
                delay = min(delay, max_delay)
            logger.warning("%s got transient HTTP %s; retrying in %ss",
                           label, getattr(exc, "code", "?"), delay)
            time.sleep(delay)
    raise WeakLabelError(
        f"{label} failed after {max_retries} retries (last: {last_exc})"
    )


def _load_upload_cache(cache_path: Path) -> dict:
    if cache_path and cache_path.is_file():
        try:
            return json.loads(cache_path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _upload_video(
    client,
    video_path: Path,
    wait_for_active: bool = True,
    cache_path: Path | None = None,
):
    """Upload via the Files API and wait until the file is ready to use.

    Large chunk files (hundreds of MB to ~1.5GB) are slow to upload AND slow
    for Google to process server-side, so wait up to
    ``UPLOAD_ACTIVE_TIMEOUT_SECONDS`` (polling every 2s).

    When ``cache_path`` is given, the ``files/<id>`` URI of successfully
    uploaded+ACTIVE files is persisted there keyed by absolute file path. A
    later run reuses the uploaded file instead of re-uploading gigabytes (the
    Files API keeps files for 48h). This is a real cost-saver for the multi-
    chunk path where a mid-run failure would otherwise re-upload every chunk.
    """
    if cache_path is not None:
        cache = _load_upload_cache(cache_path)
        uri = cache.get(str(video_path))
        if uri:
            try:
                existing = client.files.get(name=uri)
                if getattr(existing, "state", None) == "ACTIVE":
                    logger.info("Reusing already-uploaded file %s for %s",
                                uri, video_path.name)
                    return existing
            except Exception:  # noqa: BLE001 - stale entry, re-upload
                logger.info("Cached upload %s stale; re-uploading", uri)

    video_file = client.files.upload(file=str(video_path))
    if wait_for_active and hasattr(client.files, "get") and getattr(video_file, "name", None):
        deadline = time.monotonic() + UPLOAD_ACTIVE_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            state = client.files.get(name=video_file.name).state
            if state == "ACTIVE":
                break
            time.sleep(2)
        else:
            raise WeakLabelError(
                f"uploaded file {video_file.name} never reached ACTIVE state "
                f"within {UPLOAD_ACTIVE_TIMEOUT_SECONDS}s"
            )

    if cache_path is not None and getattr(video_file, "name", None):
        try:
            cache = _load_upload_cache(cache_path)
            cache[str(video_path)] = video_file.name
            cache_path.write_text(json.dumps(cache, indent=2))
        except OSError as exc:  # noqa: BLE001 - cache is best-effort
            logger.warning("could not write upload cache %s: %s", cache_path, exc)
    return video_file


def _generate(client, model: str, video_file, prompt: str,
              feedback: str | None = None,
              gap_ids: list[str] | None = None) -> str:
    """One generate_content call: video + prompt (+ corrective feedback on retry).

    When ``gap_ids`` is given (a follow-up call), the model is asked to label
    ONLY those segment ids — a small, reliable request — instead of re-labeling
    the whole chunk. Retries with exponential backoff on HTTP 429/503.
    """
    contents = [video_file, prompt]
    if gap_ids:
        contents.append(
            "CORRECTIVE GAP-FILL REQUEST — your previous response omitted these "
            "segment ids (your output was truncated):\n"
            + "\n".join(f"- {sid}" for sid in gap_ids)
            + "\nReturn a JSON list of ONLY these segments, each as "
              '{"segment_id": ..., "label": "KEEP" or "CUT"}. Do not include '
              "any other segments."
        )
    elif feedback:
        contents.append(
            "CORRECTIVE FEEDBACK — your previous response failed validation:\n"
            + feedback
            + "\nReturn the complete corrected JSON for ALL segments, following "
              "the exact schema."
        )
    if types is None:  # pragma: no cover
        raise WeakLabelError("google-genai SDK not installed (pip install google-genai)")

    def _do_generate():
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""

    return _call_with_backoff(_do_generate, label=f"generate_content ({model})",
                              max_retries=MAX_GENERATE_RETRY_COUNT,
                              max_delay=GENERATE_BACKOFF_MAX_DELAY)


def _one_call_with_validation(
    client,
    model: str,
    video_file,
    prompt: str,
    expected_ids: list[str],
    label: str,
) -> tuple[list[dict], str, list[dict]]:
    """Label all expected segments, gap-filling any the model truncates.

    The model routinely truncates JSON output for large chunks (500+ segments
    hit its output-token ceiling), so a single response rarely covers the whole
    chunk. Strategy: do the full call, then send small follow-up calls asking
    only for the *missing* segment ids, merging each result. The follow-ups are
    tiny, so they reliably complete.

    Returns (validated_entries, chunk_summary, attempt_records). Raises
    WeakLabelError if a gap-fill fails.
    """
    merged: dict[str, dict] = {}
    attempts: list[dict] = []
    summary = ""
    errors: list[str] = []
    gap_ids: list[str] | None = None
    feedback: str | None = None

    for attempt in range(1, MAX_VALIDATION_ATTEMPTS + 1):
        resp_text = _generate(client, model, video_file, prompt,
                              feedback=feedback, gap_ids=gap_ids)
        record = {"attempt": attempt, "response_text": resp_text, "errors": None,
                  "gap_ids": gap_ids}
        entries: list[dict] = []
        call_summary = ""
        try:
            entries, call_summary = parse_labeled_response(resp_text)
            entries = [e for e in entries if e.get("segment_id") in expected_ids]
            for e in entries:
                merged[e["segment_id"]] = e
            if call_summary:
                summary = call_summary
            ok_response, errs = validate_label_response(
                expected_ids, [merged.get(s) for s in expected_ids]
            )
        except WeakLabelError as exc:
            errs = [str(exc)]
            ok_response = False
        record["errors"] = errs if not ok_response else None
        attempts.append(record)
        if ok_response:
            return [merged[sid] for sid in expected_ids], summary, attempts

        missing = [sid for sid in expected_ids if sid not in merged]
        gap_ids = missing or None
        if gap_ids:
            feedback = None
            logger.warning(
                "%s still missing %d segment(s) after attempt %d: %s...",
                label, len(missing), attempt, ", ".join(missing[:5]),
            )
        else:
            feedback = "\n".join(f"- {e}" for e in errs)
            gap_ids = None
            logger.warning(
                "%s still invalid after attempt %d: %s",
                label, attempt, "; ".join(errs[:5]),
            )

    raise WeakLabelError(
        f"{label} failed after {MAX_VALIDATION_ATTEMPTS} attempts — still missing "
        f"{len(gap_ids or [])} segment(s): " + ", ".join((gap_ids or [])[:10])
        + " (raw responses were cached; rerun with --force to retry)",
        attempts=attempts,
    )


def _weak_label_single(
    video_id: str,
    video_path: Path,
    segments: list[dict],
    out_dir: Path,
    client,
    model: str,
    out_path: Path,
    raw_path: Path,
) -> tuple[Path, bool]:
    """Unchunked path: exactly one Gemini call for the whole video."""
    video_file = _upload_video(
        client, video_path, cache_path=out_dir / f"{video_id}_uploads.json"
    )
    prompt = build_prompt(segments)
    expected_ids = [s["segment_id"] for s in segments]

    try:
        entries, _, attempts = _one_call_with_validation(
            client, model, video_file, prompt, expected_ids,
            label=f"weak-labeling {video_id}",
        )
    except WeakLabelError as exc:
        with open(raw_path, "w") as f:
            json.dump(
                {"video_id": video_id, "model": model,
                 "prompt": prompt, "attempts": exc.attempts},
                f, indent=2,
            )
        raise

    by_id = {e["segment_id"]: e for e in entries}
    validated = [by_id[sid] for sid in expected_ids]
    with open(raw_path, "w") as f:
        json.dump(
            {"video_id": video_id, "model": model, "prompt": prompt,
             "uploaded_file_uri": getattr(video_file, "uri", None),
             "attempts": attempts},
            f, indent=2,
        )
    with open(out_path, "w") as f:
        json.dump(validated, f, indent=2)
    n_keep = sum(1 for e in validated if e["label"] == "KEEP")
    logger.info("Weak-labeled %s: %d segments (%d KEEP, %d CUT) -> %s",
                video_id, len(validated), n_keep, len(validated) - n_keep, out_path)
    return out_path, True


def _weak_label_chunked(
    video_id: str,
    video_path: Path,
    segments: list[dict],
    out_dir: Path,
    client,
    model: str,
    out_path: Path,
    size_cap_bytes: int,
    chunk_dir: Path,
) -> tuple[Path, bool]:
    """Chunked path: one Gemini call per chunk with rolling-summary context."""
    plans = chunk_video.run_chunking(
        video_path,
        segments,
        chunk_dir,
        size_cap_bytes=size_cap_bytes,
    )
    if plans is None:
        # Race: file no longer over the cap; fall back to the single-call path.
        return _weak_label_single(
            video_id, video_path, segments, out_dir, client, model,
            out_path, out_dir / f"{video_id}_raw_response.json",
        )

    full_ids = [s["segment_id"] for s in segments]
    by_id = {s["segment_id"]: s for s in segments}
    merged: dict[str, dict] = {}
    rolling_summary = ""

    for plan in plans:
        chunk_segments = [by_id[sid] for sid in plan.segment_ids]
        expected_ids = [s["segment_id"] for s in chunk_segments]
        chunk_raw = out_dir / f"{video_id}_raw_response_chunk{plan.index}.json"

        prompt = build_prompt(chunk_segments, prior_summary=rolling_summary or None)
        video_file = _upload_video(
            client, Path(plan.file),
            cache_path=out_dir / f"{video_id}_uploads.json",
        )

        try:
            entries, chunk_summary, attempts = _one_call_with_validation(
                client, model, video_file, prompt, expected_ids,
                label=f"weak-labeling {video_id} chunk {plan.index}",
            )
        except WeakLabelError as exc:
            with open(chunk_raw, "w") as f:
                json.dump(
                    {"video_id": video_id, "model": model,
                     "chunk_index": plan.index, "prompt": prompt,
                     "attempts": exc.attempts},
                    f, indent=2,
                )
            raise

        for e in entries:
            merged[e["segment_id"]] = e
        if chunk_summary:
            rolling_summary = chunk_summary

        with open(chunk_raw, "w") as f:
            json.dump(
                {"video_id": video_id, "model": model, "chunk_index": plan.index,
                 "prompt": prompt,
                 "chunk_summary": chunk_summary,
                 "uploaded_file_uri": getattr(video_file, "uri", None),
                 "attempts": attempts},
                f, indent=2,
            )
        logger.info("Chunk %d/%d labeled: %d segments, summary=%s",
                    plan.index + 1, len(plans), len(entries),
                    f"{chunk_summary[:60]}..." if chunk_summary else "(none)")

    # Merge across chunks: canonical order + full coverage re-validation.
    validated = [merged.get(sid) for sid in full_ids]
    if any(v is None for v in validated):
        missing = [sid for sid, v in zip(full_ids, validated) if v is None]
        raise WeakLabelError(
            f"Merged weak labels for {video_id} are missing "
            f"{len(missing)} segment(s) at chunk edges: "
            + ", ".join(missing)
        )
    ok, errs = validate_label_response(full_ids, validated)
    if not ok:
        raise WeakLabelError(
            f"Merged weak labels for {video_id} failed full validation — "
            "chunk-boundary artifacts present: " + "; ".join(errs)
        )
    with open(out_path, "w") as f:
        json.dump(validated, f, indent=2)
    n_keep = sum(1 for e in validated if e["label"] == "KEEP")
    logger.info("Weak-labeled %s (chunked): %d segments (%d KEEP, %d CUT) -> %s",
                video_id, len(validated), n_keep, len(validated) - n_keep, out_path)
    return out_path, True


def weak_label_video(
    video_id: str,
    video_path: str | Path,
    segments: list[dict],
    output_dir: str | Path,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    caps: dict | None = None,
    force: bool = False,
    client=None,
    chunk_dir: str | Path | None = None,
) -> Path | None:
    """Weak-label every segment of a video (single call or chunked).

    Returns the path to the validated ``{video_id}_weak.json``. Cached:
    re-running without ``force`` returns the existing output without calling
    the API again. ``chunk_dir`` defaults to ``<output_dir>/../chunks`` when
    None (chunking only happens for videos over the size cap).
    """
    if genai is None:  # pragma: no cover
        raise WeakLabelError("google-genai SDK not installed (pip install google-genai)")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video_id}_weak.json"

    if out_path.is_file() and not force:
        logger.info("Weak labels already exist, skipping API call: %s", out_path)
        return out_path

    video_path = Path(video_path)
    if not video_path.is_file():
        logger.warning("video file not found: %s", video_path)
        return None

    caps = caps or dict(DEFAULT_CAPS)
    size_cap = int(caps.get("chunk_size_cap_bytes", DEFAULT_CHUNK_SIZE_CAP_BYTES))

    if client is None:
        client = genai.Client(
            api_key=api_key or get_api_key(),
            http_options=types.HttpOptions(timeout=GENERATE_HTTP_TIMEOUT_MS),
        )

    needs_chunking = video_path.stat().st_size > size_cap
    if needs_chunking:
        chunk_dir = Path(chunk_dir) if chunk_dir else (
            out_dir.parent / "chunks"
        )
        return _weak_label_chunked(
            video_id, video_path, segments, out_dir, client, model, out_path,
            size_cap, chunk_dir,
        )[0]

    return _weak_label_single(
        video_id, video_path, segments, out_dir, client, model,
        out_path, out_dir / f"{video_id}_raw_response.json",
    )[0]


def main(argv: list[str] | None = None) -> None:
    import argparse
    import logging

    from .segment import load_segments as load_segments_objs
    from .utils import load_config, resolve_from_project_root, setup_logging

    parser = argparse.ArgumentParser(
        description="Weak-label every segment of a video with Gemini "
                    "(one call, or chunked for videos over the size cap)"
    )
    parser.add_argument("video", help="Path to the raw video file (video_id = filename stem)")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml"
    )
    parser.add_argument(
        "--model", default=None, help="Gemini model override (default: config)"
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-run even if weak labels exist"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    args = parser.parse_args(argv)

    setup_logging(logging.INFO if not args.verbose else logging.DEBUG)
    config = load_config(args.config)
    segment_objs = load_segments_objs(resolve_from_project_root(config["paths"]["segments_dir"])
                             / f"{Path(args.video).stem}.json")
    segments = [s.to_dict() for s in segment_objs]
    out_dir = resolve_from_project_root(config["labels"]["output_dir"])
    chunk_dir = resolve_from_project_root(config["paths"]["chunks_dir"])
    gemini = config["gemini"]
    caps = {"chunk_size_cap_bytes": gemini.get("chunk_size_cap_bytes")}
    out = weak_label_video(
        Path(args.video).stem, args.video, segments, out_dir,
        model=args.model or gemini["model"],
        caps=caps,
        force=args.force,
        chunk_dir=chunk_dir,
    )
    if out is None:
        print("Skipped (no output produced).")
    else:
        print(f"Weak labels: {out}")


if __name__ == "__main__":
    main()