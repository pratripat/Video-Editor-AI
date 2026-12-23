"""Manual eval-labeling tool (terminal-based).

The project owner labels a small sampled subset of segments by hand, building
the held-out eval set that measures how much to trust Gemini's weak labels
(see label_agreement.py). This is a personal labeling session, not a product —
no UI beyond a terminal prompt.

Workflow:
    python -m src.hand_label <video_id>

For each sampled segment: print segment_id, start-end, and transcript text,
then read a keypress:
    k = KEEP      c = CUT      s = skip (ambiguous)    q = quit (saves progress)

- Labels are saved incrementally after EVERY segment, so an interrupted
  session never loses progress.
- Re-running resumes: already-labeled segments are skipped, not re-prompted.
- Sampling (~``labels.eval_sample_size`` per video) always includes every
  empty-transcript/dead-air segment and spreads the rest across the range of
  transcript lengths, so short and long segments are both represented.
- "skip" is recorded as label "SKIP" (explicitly not KEEP/CUT) so it is kept
  on file but excluded from agreement stats. Ambiguity is itself information.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)

DEFAULT_SEED = 42  # deterministic sampling for reproducibility


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def sample_segments(segments: list[dict], target_size: int = 40) -> list[dict]:
    """Deterministic stratified sample covering transcript-length range + all empties.

    Every empty-transcript (dead-air) segment is included — labeling those
    KEEP/CUT is itself informative. The non-empty segments are sorted by
    transcript length; the shortest and longest are always included and the
    rest are sampled evenly across that ordering, so the sample spans short,
    medium, and long segments.
    """
    empty = [s for s in segments if not s.get("transcript", "").strip()]
    nonempty = sorted(
        (s for s in segments if s.get("transcript", "").strip()),
        key=lambda s: (len(s["transcript"]), s["segment_id"]),
    )
    budget = max(0, target_size - len(empty))

    chosen: list[dict] = []
    chosen_ids: set[str] = set()

    def add(s: dict) -> None:
        if s["segment_id"] not in chosen_ids:
            chosen_ids.add(s["segment_id"])
            chosen.append(s)

    if nonempty:
        add(nonempty[0])   # shortest transcript
        add(nonempty[-1])  # longest transcript
        inner = [s for s in nonempty if s["segment_id"] not in chosen_ids]
        remaining = max(0, budget - len(chosen))
        if remaining >= len(inner):
            for s in inner:
                add(s)
        elif remaining:
            step = len(inner) / remaining
            for i in range(remaining):
                add(inner[int(i * step)])

    return sorted(chosen + empty, key=lambda s: s["segment_id"])


def load_eval(path: str | Path) -> dict:
    """Load saved eval labels as {segment_id: entry}. Missing file -> {}."""
    p = Path(path)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text())
    if isinstance(data, dict):
        return data
    return {e["segment_id"]: e for e in data}


def save_eval(path: str | Path, labels: dict) -> None:
    """Persist all labels (list of entries, sorted by segment_id)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    entries = [labels[k] for k in sorted(labels)]
    p.write_text(json.dumps(entries, indent=2))
    logger.info("Saved %d eval labels -> %s", len(entries), p)


def run_session(
    video_id: str,
    segments: list[dict],
    output_path: str | Path,
    target_size: int = 40,
    input_fn=None,
) -> dict:
    """Interactive labeling loop; returns the resulting {segment_id: entry} map.

    ``input_fn`` is injectable for tests (resolved at call time so it can be
    mocked). Saves after every label.
    """
    input_fn = input_fn or input
    sample = sample_segments(segments, target_size)
    labels = load_eval(output_path)
    remaining = [s for s in sample if s["segment_id"] not in labels]

    print(f"Video: {video_id} | sampled {len(sample)}, {len(remaining)} left to label")
    print("k = KEEP   c = CUT   s = skip (ambiguous)   q = quit (saves progress)")
    print("-" * 72)

    for seg in remaining:
        transcript = seg.get("transcript", "").strip()
        print(f"\n{seg['segment_id']}  [{format_seconds(seg['start'])} - "
              f"{format_seconds(seg['end'])}]")
        print(f"  transcript: {transcript if transcript else '[no speech / silence]'}")

        label = None
        while label is None:
            key = input_fn("  k/c/s/q > ").strip().lower()
            if key == "k":
                label = "KEEP"
            elif key == "c":
                label = "CUT"
            elif key == "s":
                label = "SKIP"
            elif key == "q":
                if labels:
                    save_eval(output_path, labels)
                print(f"Quit early. {len(labels)} labels saved to {output_path}")
                return labels
            else:
                print("  enter k, c, s, or q")

        labels[seg["segment_id"]] = {
            "segment_id": seg["segment_id"],
            "start": seg["start"],
            "end": seg["end"],
            "transcript": seg.get("transcript", ""),
            "label": label,
            "timestamp_labeled": datetime.now(timezone.utc).isoformat(),
        }
        save_eval(output_path, labels)  # incremental — never lose progress

    print(f"\nDone. {len(labels)} labels saved to {output_path}")
    return labels


def main(argv: list[str] | None = None) -> None:
    import argparse

    from .segment import load_segments
    from .utils import load_config, resolve_from_project_root

    parser = argparse.ArgumentParser(
        description="Hand-label sampled segments for the eval set (terminal tool)"
    )
    parser.add_argument("video_id", help="Video id (matches data/segments/{video_id}.json)")
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml"
    )
    parser.add_argument(
        "--target", type=int, default=None,
        help="Segments to sample per video (default: config labels.eval_sample_size)",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="Just print the sampled segments (dry run, no prompts)",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    segments = load_segments(resolve_from_project_root(config["paths"]["segments_dir"])
                             / f"{args.video_id}.json")
    out_path = resolve_from_project_root(config["labels"]["output_dir"]) / f"{args.video_id}_eval.json"
    target = args.target or int(config["labels"]["eval_sample_size"])

    if args.list:
        for s in sample_segments(segments, target):
            print(f"{s['segment_id']}  [{format_seconds(s['start'])} - "
                  f"{format_seconds(s['end'])}]  "
                  f"{s.get('transcript', '').strip()[:60] or '[no speech]'}")
        return
    run_session(args.video_id, segments, out_path, target_size=target)
    print(f"\nEval file: {out_path}")


if __name__ == "__main__":
    main()
