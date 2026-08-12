"""Gemini weak-labeling: one API call per full video -> KEEP/CUT for every segment.

Weak labels are a data-generation tool, NOT the deployed system: they
bootstrap Stage 4/5 model training. They are stored in a separate file from
hand labels (see label_agreement.py) so "cheap approximate label" and
"ground truth" can never silently blend.

Design constraints (from PROJECT_CONTEXT.md, Stage 3 approach):
- One ``generate_content`` call per video, not per segment. The video file is
  uploaded via the Files API and passed alongside the full transcript +
  segment boundaries, so the model can judge a segment relative to the whole
  video's context (a segment is interesting or not relative to its neighbors,
  which is lost if segments are sent in isolation).
- LLM structured output is NOT guaranteed correct, so the response is
  validated rigorously (every segment_id exactly once, labels exactly
  KEEP/CUT, confidence a float in [0,1]) and retried once with a corrective
  message. Double failure fails loudly with a report of what's wrong — never
  silently drop or guess segments.
- Raw response and validated output are cached separately; the raw response
  is kept for debugging prompt issues later.
- Videos over Gemini's current limits are skipped with a clear warning
  (chunked weak-labeling for long videos is explicitly out of scope).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - module importable w/o SDK for tests/editing
    genai = None
    types = None

DEFAULT_MODEL = "gemini-2.5-flash"

# Safety caps checked before upload. Verified against Google's current docs
# (2026): File API allows up to 2GB per file; 1M-context models accept ~1h of
# video at default media resolution (~45min with audio on 2.5 Flash). These
# values are conservative on purpose — bump them when the docs move.
DEFAULT_LIMITS = {
    "max_video_mb": 2048,
    "max_video_seconds": 3600,
}

SYSTEM_PROMPT = (
    "You are an expert video editor helping produce a polished YouTube video "
    "from a raw recording. You will be given the full raw video, its complete "
    "transcript, and a list of fixed-interval segments. Judge each segment the "
    "way an experienced human editor would when deciding what to keep in the "
    "final edit."
)

LABEL_INSTRUCTIONS = (
    "KEEP means a human editor would keep it: clear explanations, "
    "information-dense statements, punchlines, emotionally engaged moments, "
    "strong delivery, key examples or demos, moments that advance the narrative.\n"
    "CUT means a human editor would cut it: dead air, long silences, filler "
    "words, repeated points already made, off-topic tangents, fumbling/setup "
    "noise, low-energy stretches.\n"
    "Judge every segment in the context of the WHOLE video — a segment is "
    "interesting or not relative to what surrounds it, not in isolation.\n"
    "An empty transcript means no speech was detected in that stretch; it is "
    "still a real segment and must be labeled (a meaningful pause before a "
    "punchline can be KEEP; dead air is CUT)."
)

OUTPUT_SCHEMA = (
    'Return ONLY a JSON object, no prose, no markdown fences:\n'
    '{"segments": [{"segment_id": "<id>", "label": "KEEP" or "CUT", '
    '"confidence": 0.0-1.0, "rationale": "one short sentence"}]}\n'
    "Include EXACTLY one entry per segment_id, using the exact segment_ids "
    "listed below."
)


class WeakLabelError(RuntimeError):
    """Raised when weak-labeling cannot proceed or the response stays invalid."""


def get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise WeakLabelError(
            "GEMINI_API_KEY is not set. Export it first, e.g.\n"
            "    export GEMINI_API_KEY=your_key_here\n"
            "(get one at https://aistudio.google.com/apikey)"
        )
    return key


def check_video_within_limits(video_path, duration_seconds, limits=None) -> tuple[bool, str]:
    """Return (ok, reason). Skips videos that would fail or exceed Gemini limits."""
    limits = limits or DEFAULT_LIMITS
    path = Path(video_path)
    if not path.is_file():
        return False, f"video file not found: {path}"
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > limits["max_video_mb"]:
        return False, (
            f"{path.name}: {size_mb:.1f} MB exceeds the {limits['max_video_mb']} MB "
            "per-file limit — skipping weak-labeling (chunking is out of scope)"
        )
    if duration_seconds > limits["max_video_seconds"]:
        return False, (
            f"{path.name}: {duration_seconds:.0f}s exceeds the "
            f"{limits['max_video_seconds']}s video-duration limit — skipping "
            "weak-labeling (chunking is out of scope)"
        )
    return True, ""


def build_prompt(segments: list[dict]) -> str:
    """The user prompt: segment boundaries + full transcript, no video (video is separate)."""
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
            "Here are the segments to label:",
            json.dumps(seg_json, indent=2),
            OUTPUT_SCHEMA,
        ]
    )


def parse_label_response(text: str) -> list[dict]:
    """Parse the model's text into a list of label entries (normalized).

    Tolerates markdown code fences and accepts either a bare list or a
    ``{"segments": [...]}`` object. Raises WeakLabelError on unparseable JSON.
    """
    if not text or not text.strip():
        raise WeakLabelError("empty response text")
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        data = json.loads(s)
    except json.JSONDecodeError as exc:
        raise WeakLabelError(f"response is not valid JSON: {exc}")
    if isinstance(data, dict):
        entries = data.get("segments")
        if entries is None:
            raise WeakLabelError("response JSON object must contain a 'segments' list")
    elif isinstance(data, list):
        entries = data
    else:
        raise WeakLabelError("response JSON must be a list or an object with 'segments'")
    if not isinstance(entries, list):
        raise WeakLabelError("'segments' must be a list")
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


def _upload_video(client, video_path: Path, wait_for_active: bool = True):
    """Upload via the Files API and wait until the file is ready to use."""
    video_file = client.files.upload(file=str(video_path))
    if wait_for_active and hasattr(client.files, "get") and getattr(video_file, "name", None):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            state = client.files.get(name=video_file.name).state
            if state == "ACTIVE":
                break
            time.sleep(2)
        else:
            raise WeakLabelError(
                f"uploaded file {video_file.name} never reached ACTIVE state"
            )
    return video_file


def _generate(client, model: str, video_file, prompt: str, feedback: str | None = None) -> str:
    """One generate_content call: video + prompt (+ corrective feedback on retry)."""
    contents = [video_file, prompt]
    if feedback:
        contents.append(
            "CORRECTIVE FEEDBACK — your previous response failed validation:\n"
            + feedback
            + "\nReturn the complete corrected JSON for ALL segments, following "
              "the exact schema."
        )
    if types is None:  # pragma: no cover
        raise WeakLabelError("google-genai SDK not installed (pip install google-genai)")
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
        ),
    )
    return response.text or ""


def weak_label_video(
    video_id: str,
    video_path: str | Path,
    segments: list[dict],
    output_dir: str | Path,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    limits: dict | None = None,
    force: bool = False,
    client=None,
) -> Path | None:
    """Weak-label every segment of a video with one Gemini call.

    Returns the path to the validated ``{video_id}_weak.json``, or None if the
    video was skipped (over Gemini's limits). Cached: re-running without
    ``force`` returns the existing output without calling the API again.
    """
    if genai is None:  # pragma: no cover
        raise WeakLabelError("google-genai SDK not installed (pip install google-genai)")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{video_id}_raw_response.json"
    out_path = out_dir / f"{video_id}_weak.json"

    if out_path.is_file() and not force:
        logger.info("Weak labels already exist, skipping API call: %s", out_path)
        return out_path

    video_path = Path(video_path)
    duration = max(s["end"] for s in segments) if segments else 0.0
    ok, reason = check_video_within_limits(video_path, duration, limits)
    if not ok:
        logger.warning("%s", reason)
        return None

    if client is None:
        client = genai.Client(api_key=api_key or get_api_key())

    video_file = _upload_video(client, video_path)
    prompt = build_prompt(segments)
    expected_ids = [s["segment_id"] for s in segments]

    attempts = []
    errors: list[str] = []
    entries: list[dict] = []
    for attempt in range(2):  # initial call + one corrective retry
        feedback = "\n".join(f"- {e}" for e in errors) if errors else None
        resp_text = _generate(client, model, video_file, prompt, feedback=feedback)
        record = {"attempt": attempt + 1, "response_text": resp_text, "errors": None}
        try:
            parsed = parse_label_response(resp_text)
            ok_response, errs = validate_label_response(expected_ids, parsed)
        except WeakLabelError as exc:
            errs = [str(exc)]
            ok_response = False
        record["errors"] = errs if not ok_response else None
        attempts.append(record)
        if ok_response:
            entries = parsed
            break
        errors = errs
        logger.warning("Weak-label response invalid (attempt %d): %s",
                       attempt + 1, "; ".join(errors))

    if not entries:
        with open(raw_path, "w") as f:
            json.dump(
                {"video_id": video_id, "model": model, "attempts": attempts},
                f, indent=2,
            )
        raise WeakLabelError(
            f"Weak labeling failed for {video_id} after retry — "
            + "; ".join(errors)
            + f" (raw responses saved to {raw_path})"
        )

    # Emit one entry per segment, in canonical order.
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
    logger.info(
        "Weak-labeled %s: %d segments (%d KEEP, %d CUT) -> %s",
        video_id, len(validated), n_keep, len(validated) - n_keep, out_path,
    )
    return out_path


def main(argv: list[str] | None = None) -> None:
    import argparse
    import logging

    from .align import load_segments
    from .utils import load_config, resolve_from_project_root, setup_logging

    parser = argparse.ArgumentParser(
        description="Weak-label every segment of a video with Gemini (one API call)"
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

    from .align import load_segments

    setup_logging(logging.INFO if not args.verbose else logging.DEBUG)
    config = load_config(args.config)
    segments = load_segments(resolve_from_project_root(config["paths"]["segments_dir"])
                             / f"{Path(args.video).stem}.json")
    out_dir = resolve_from_project_root(config["labels"]["output_dir"])
    gemini = config["gemini"]
    out = weak_label_video(
        Path(args.video).stem, args.video, segments, out_dir,
        model=args.model or gemini["model"],
        limits=gemini,
        force=args.force,
    )
    if out is None:
        print("Skipped (video exceeds Gemini limits).")
    else:
        print(f"Weak labels: {out}")


if __name__ == "__main__":
    main()
