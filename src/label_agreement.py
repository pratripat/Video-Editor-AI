"""Agreement report: how much to trust Gemini weak labels against hand labels.

Weak labels (data/labels/{video_id}_weak.json) train Stage 4's baseline.
Hand labels (data/labels/{video_id}_eval.json) are the ground-truth eval set
the project owner labels. This module measures the overlap on the eval set:

- raw agreement rate (% where weak label == hand label) and a confusion
  breakdown (hand-KEEP mislabeled CUT-weak and vice versa);
- whether Gemini's confidence correlates with correctness (mean confidence
  where it agreed vs. disagreed) — if weak confidence separates right from
  wrong answers, it's a usable filtering signal for Stage 4.

Only segments with a definitive hand label (KEEP/CUT) are compared; hand SKIP
entries are excluded. Segments absent from either file are excluded too.
"""
from __future__ import annotations

import json
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)

DEFINITIVE = ("KEEP", "CUT")


def _mean(values) -> float | None:
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(nums) / len(nums) if nums else None


def _index_by_id(data) -> dict:
    """Normalize a stored list-of-entries or dict-of-entries to {segment_id: entry}."""
    if isinstance(data, dict):
        return data
    return {e["segment_id"]: e for e in data}


def load_weak(path: str | Path) -> dict:
    """Load weak labels as {segment_id: entry}."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Weak labels file not found: {p}")
    return _index_by_id(json.loads(p.read_text()))


def load_hand(path: str | Path) -> dict:
    """Load hand eval labels as {segment_id: entry}."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Hand eval labels file not found: {p}")
    return _index_by_id(json.loads(p.read_text()))


def compute_agreement(weak: dict, hand: dict) -> dict:
    """Compute agreement stats on the intersection of compared segments.

    ``weak`` = {segment_id: {label, confidence, ...}}
    ``hand`` = {segment_id: {label, ...}}
    Returns a JSON-serializable dict; agreement_rate is None if nothing to compare.
    """
    compared = []
    for sid, h in hand.items():
        if h.get("label") not in DEFINITIVE:
            continue
        w = weak.get(sid)
        if w is None or w.get("label") not in DEFINITIVE:
            continue
        compared.append((sid, w["label"], h["label"], w.get("confidence")))

    n = len(compared)
    result = {
        "n_compared": n,
        "n_agree": None,
        "n_disagree": None,
        "agreement_rate": None,
        "confusion": {
            "hand_keep__weak_keep": None,
            "hand_cut__weak_cut": None,
            "hand_keep__weak_cut": None,
            "hand_cut__weak_keep": None,
        },
        "mean_weak_confidence_on_agree": None,
        "mean_weak_confidence_on_disagree": None,
    }
    if n == 0:
        return result

    agree = [(w, c) for _, w, h, c in compared if w == h]
    disagree = [(w, c) for _, w, h, c in compared if w != h]
    result.update(
        n_agree=len(agree),
        n_disagree=len(disagree),
        agreement_rate=len(agree) / n,
        confusion={
            "hand_keep__weak_keep": sum(1 for _, w, h, _ in compared if w == h == "KEEP"),
            "hand_cut__weak_cut": sum(1 for _, w, h, _ in compared if w == h == "CUT"),
            "hand_keep__weak_cut": sum(1 for _, w, h, _ in compared if h == "KEEP" and w == "CUT"),
            "hand_cut__weak_keep": sum(1 for _, w, h, _ in compared if h == "CUT" and w == "KEEP"),
        },
        mean_weak_confidence_on_agree=_mean(c for _, c in agree if c is not None),
        mean_weak_confidence_on_disagree=_mean(c for _, c in disagree if c is not None),
    )
    return result


def _fmt_rate(rate) -> str:
    return "n/a" if rate is None else f"{rate:.1%}"


def _fmt_conf(value) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def report(video_ids: list[str], labels_dir: str | Path) -> dict:
    """Compute per-video + combined agreement, print a summary, save the JSON.

    Returns the report dict. Raises if a hand-eval or weak file is missing so
    the user knows labeling isn't finished yet.
    """
    labels_dir = Path(labels_dir)
    per_video = {}
    merged_weak, merged_hand = {}, {}
    for vid in video_ids:
        weak = load_weak(labels_dir / f"{vid}_weak.json")
        hand = load_hand(labels_dir / f"{vid}_eval.json")
        merged_weak.update(weak)
        merged_hand.update(hand)
        per_video[vid] = compute_agreement(weak, hand)

    combined = compute_agreement(merged_weak, merged_hand)
    report_data = {"per_video": per_video, "combined": combined}

    print("\n=== Agreement: Gemini weak vs. hand eval labels ===")
    print(f"{'video':<14} {'n':>4} {'agree':>5} {'rate':>8}  {'K_hand→C_weak':>13} {'C_hand→K_weak':>13}")
    for vid, stats in per_video.items():
        conf = stats["confusion"]
        print(f"{vid:<14} {stats['n_compared']:>4} {stats['n_agree']:>5} "
              f"{_fmt_rate(stats['agreement_rate']):>8}  {conf['hand_keep__weak_cut']:>13} "
              f"{conf['hand_cut__weak_keep']:>13}")
    c = combined["confusion"]
    print(f"{'COMBINED':<14} {combined['n_compared']:>4} {combined['n_agree']:>5} "
          f"{_fmt_rate(combined['agreement_rate']):>8}  {c['hand_keep__weak_cut']:>13} "
          f"{c['hand_cut__weak_keep']:>13}")

    print("\nConfidence vs. correctness (is weak confidence a usable filter for Stage 4?):")
    print(f"  mean weak confidence where AGREED:     {_fmt_conf(combined['mean_weak_confidence_on_agree'])} "
          f"(n={combined['n_agree']})")
    print(f"  mean weak confidence where DISAGREED:  {_fmt_conf(combined['mean_weak_confidence_on_disagree'])} "
          f"(n={combined['n_disagree']})")

    out_path = labels_dir / "agreement_report.json"
    out_path.write_text(json.dumps(report_data, indent=2))
    print(f"\nSaved report -> {out_path}")
    return report_data


def main(argv: list[str] | None = None) -> None:
    import argparse

    from .utils import load_config, resolve_from_project_root

    parser = argparse.ArgumentParser(
        description="Measure agreement between Gemini weak labels and hand eval labels"
    )
    parser.add_argument(
        "video_ids", nargs="+", help="Video ids to include in the report"
    )
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to config.yaml"
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    labels_dir = resolve_from_project_root(config["labels"]["output_dir"])
    report(args.video_ids, labels_dir)


if __name__ == "__main__":
    main()
