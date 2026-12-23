"""Local web hand-labeling tool (throwaway dev tool, NOT a product).

Single-user, localhost-only Flask server + one HTML page with vanilla JS.
The reviewer loads a video, sees its contiguous sampling windows on a
timeline (color-coded by label), and toggles KEEP/CUT per segment with
immediate autosave to ``data/labels/{video_id}_eval.json``.

The old terminal tool (``src/hand_label.py``) stays in the repo for quick
spot-checks but is no longer the primary labeling workflow — use this server.

Endpoints:
    GET  /                          -> the single HTML page
    GET  /api/videos                -> video_ids that have both video + segments
    GET  /api/segments/<video_id>   -> full segment list w/ weak + hand label state
    POST /api/label/<video_id>/<segment_id>  -> save/update one hand label
    GET  /api/windows/<video_id>    -> contiguous sampling windows
    GET  /video/<video_id>          -> the video file (HTTP range-request capable)

Confirmation model (explicit action, NOT default):
    Every entry in ``_eval.json`` is written only by an explicit human action
    (a KEEP/CUT/SKIP toggle on that segment). An untouched-but-viewed segment
    is never written, so ``_eval.json`` only ever contains segments the
    reviewer actually judged. Each saved entry carries ``confirmed_by_action:
    true`` to make this unambiguous downstream (Stage 4's ``labels_loader``
    reads the same schema as before — no downstream change needed).

Run:  python -m src.label_tool_server   then open http://localhost:5000
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from . import hand_label, label_windows
from .utils import PROJECT_ROOT, get_logger, load_config, resolve_from_project_root

logger = get_logger(__name__)

STATIC_DIR = PROJECT_ROOT / "src" / "static"

VALID_LABELS = ("KEEP", "CUT", "SKIP")


def _load_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def _find_video_file(raw_dir: Path, video_id: str) -> Path | None:
    """Locate the raw video file for a video_id (any extension)."""
    if not raw_dir.is_dir():
        return None
    matches = [p for p in raw_dir.iterdir()
               if p.is_file() and p.stem == video_id]
    return matches[0] if matches else None


def _load_weak(labels_dir: Path, video_id: str) -> dict:
    """{segment_id: {"label": KEEP|CUT, ...}}; {} if no weak labels yet."""
    data = _load_json(labels_dir / f"{video_id}_weak.json", default=[])
    if isinstance(data, dict):
        return data
    return {e["segment_id"]: e for e in data if isinstance(e, dict)}


def _load_eval(labels_dir: Path, video_id: str) -> dict:
    """{segment_id: entry}; {} if no eval file yet (hand labeling not started)."""
    data = _load_json(labels_dir / f"{video_id}_eval.json", default=[])
    if isinstance(data, dict):
        return data
    return {e["segment_id"]: e for e in data if isinstance(e, dict)}


def _load_segments(segments_dir: Path, video_id: str) -> list[dict] | None:
    path = segments_dir / f"{video_id}.json"
    if not path.is_file():
        return None
    data = _load_json(path, default=[])
    if isinstance(data, dict):
        return list(data.values())
    return data


def create_app(config: dict | None = None) -> Flask:
    """Build the Flask app. ``config`` optional (defaults to config.yaml).

    Paths are resolved against the project root so the server works regardless
    of the current working directory.
    """
    config = config or load_config()
    raw_dir = resolve_from_project_root(config["paths"]["raw_dir"])
    segments_dir = resolve_from_project_root(config["paths"]["segments_dir"])
    labels_dir = resolve_from_project_root(config["labels"]["output_dir"])
    window_cfg = config.get("label_windows", {})
    window_count = int(window_cfg.get("count", label_windows.DEFAULT_WINDOW_COUNT))
    window_seconds = float(
        window_cfg.get("duration_seconds", label_windows.DEFAULT_WINDOW_SECONDS)
    )

    app = Flask(__name__)

    @app.route("/")
    def index():
        return send_from_directory(STATIC_DIR, "label_tool.html")

    @app.route("/video/<video_id>")
    def video(video_id: str):
        """Serve the raw video file.

        Werkzeug's ``send_file`` (via ``send_from_directory``) implements HTTP
        Range natively: a Range header gets a 206 Partial Content response, so
        the <video> tag can seek without downloading the whole file. Verified
        by test_range_request_returns_206.
        """
        video_file = _find_video_file(raw_dir, video_id)
        if video_file is None:
            return jsonify({"error": f"no video file for {video_id}"}), 404
        return send_from_directory(video_file.parent, video_file.name, conditional=True)

    @app.route("/api/videos")
    def list_videos():
        """video_ids that have both a video file and a segment file."""
        out = []
        if not raw_dir.is_dir() or not segments_dir.is_dir():
            return jsonify([])
        for vid_path in sorted(segments_dir.glob("*.json")):
            video_id = vid_path.stem
            video_file = _find_video_file(raw_dir, video_id)
            if video_file is None:
                continue
            segments = _load_segments(segments_dir, video_id) or []
            weak = _load_weak(labels_dir, video_id)
            eval_labels = _load_eval(labels_dir, video_id)
            out.append({
                "video_id": video_id,
                "video_file": video_file.name,
                "video_ext": video_file.suffix,
                "duration": max((s.get("end", 0.0) for s in segments), default=0.0),
                "n_segments": len(segments),
                "has_weak": bool(weak),
                "n_hand_labeled": len(eval_labels),
            })
        return jsonify(out)

    @app.route("/api/segments/<video_id>")
    def get_segments(video_id: str):
        segments = _load_segments(segments_dir, video_id)
        if segments is None:
            return jsonify({"error": f"no segments for {video_id}"}), 404
        weak = _load_weak(labels_dir, video_id)
        eval_labels = _load_eval(labels_dir, video_id)
        rows = []
        for s in segments:
            rows.append({
                "segment_id": s["segment_id"],
                "start": s.get("start", 0.0),
                "end": s.get("end", 0.0),
                "transcript": s.get("transcript", ""),
                "weak_label": weak.get(s["segment_id"], {}).get("label"),
                "hand_label": eval_labels.get(s["segment_id"], {}).get("label"),
                "confirmed": s["segment_id"] in eval_labels,
            })
        return jsonify({"video_id": video_id, "segments": rows})

    @app.route("/api/windows/<video_id>")
    def get_windows(video_id: str):
        segments = _load_segments(segments_dir, video_id)
        if segments is None:
            return jsonify({"error": f"no segments for {video_id}"}), 404
        windows = label_windows.compute_windows(
            segments, count=window_count, window_seconds=window_seconds
        )
        return jsonify({
            "video_id": video_id,
            "duration": label_windows.video_duration(segments),
            "windows": [w.to_dict() for w in windows],
        })

    @app.route("/api/label/<video_id>/<segment_id>", methods=["POST"])
    def save_label(video_id: str, segment_id: str):
        """Save/update one hand label, autosaving immediately.

        Body: {"label": "KEEP"|"CUT"|"SKIP"}. Flips either direction — the
        reviewer overrides weak labels in both directions, not just confirms.
        """
        body = request.get_json(silent=True) or {}
        label = (body.get("label") or "").strip().upper()
        if label not in VALID_LABELS:
            return jsonify({"error": f"label must be one of {VALID_LABELS}"}), 400

        segments = _load_segments(segments_dir, video_id)
        if segments is None:
            return jsonify({"error": f"no segments for {video_id}"}), 404
        seg = next((s for s in segments if s["segment_id"] == segment_id), None)
        if seg is None:
            return jsonify({"error": f"no segment {segment_id} in {video_id}"}), 404

        eval_labels = _load_eval(labels_dir, video_id)
        weak = _load_weak(labels_dir, video_id)
        eval_labels[segment_id] = {
            "segment_id": segment_id,
            "start": seg.get("start", 0.0),
            "end": seg.get("end", 0.0),
            "transcript": seg.get("transcript", ""),
            "label": label,
            "timestamp_labeled": datetime.now(timezone.utc).isoformat(),
            # Explicit-action confirmation: this entry exists ONLY because the
            # reviewer toggled this segment. Untouched segments are never here,
            # so Stage 4's eval set never silently includes unseen segments.
            "confirmed_by_action": True,
            "weak_label": weak.get(segment_id, {}).get("label"),
        }
        out_path = labels_dir / f"{video_id}_eval.json"
        hand_label.save_eval(out_path, eval_labels)  # autosave per toggle
        return jsonify({"segment_id": segment_id, "label": label, "saved": True})

    return app


def main() -> None:
    import argparse

    from .utils import setup_logging

    parser = argparse.ArgumentParser(
        description="Local web hand-labeling tool (localhost only, no auth)"
    )
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    setup_logging()
    app = create_app(load_config(args.config))
    logger.info("Label tool on http://localhost:%d", args.port)
    # localhost only — this tool never leaves the laptop.
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()