"""Stage 4 label loading with STRICT train/eval separation.

Weak labels (``data/labels/{video_id}_weak.json``) train the baseline; hand
labels (``data/labels/{video_id}_eval.json``) are the held-out ground truth.

The single most important correctness property of Stage 4: **a segment present
in a video's ``_eval.json`` must NEVER appear in that video's training data.**
This module enforces it in code — ``load_training_labels`` takes the eval
segment_ids as an explicit exclusion set, so the caller cannot accidentally
forget and leak hand-labeled segments into training.

Loaders return clearly-separate (train, eval) outputs, never one merged
structure that could be misused. A video with no ``_eval.json`` yet simply
contributes 0 eval segments and its weak labels are all usable for training.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)

KEEP = "KEEP"
CUT = "CUT"
DEFINITIVE = (KEEP, CUT)


class LabelError(ValueError):
    """Raised when a label file is structurally unusable."""


def load_weak(path: str | Path) -> dict:
    """Load weak labels as ``{segment_id: {"label": "KEEP"|"CUT", ...}}``.

    Weak labels are validated to carry a definitive KEEP/CUT label (training
    needs every example labeled); anything else is a hard error rather than a
    silent drop.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Weak labels file not found: {p}")
    data = json.loads(p.read_text())
    entries = data.values() if isinstance(data, dict) else data
    result: dict[str, dict] = {}
    for e in entries:
        if not isinstance(e, dict) or "segment_id" not in e:
            raise LabelError(f"bad weak-label entry in {p.name}: {e!r}")
        label = e.get("label")
        if label not in DEFINITIVE:
            raise LabelError(
                f"weak label for {e['segment_id']} is '{label}', expected KEEP or CUT"
            )
        result[e["segment_id"]] = dict(e)
    return result


def load_eval(path: str | Path) -> dict:
    """Load hand eval labels as ``{segment_id: {"label": ...}}``.

    Missing file -> ``{}`` (hand labeling not started; that video contributes
    no eval segments). SKIP entries are kept in the dict but excluded from the
    definitive eval labels used for metrics.
    """
    p = Path(path)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text())
    entries = data.values() if isinstance(data, dict) else data
    return {e["segment_id"]: dict(e) for e in entries
            if isinstance(e, dict) and "segment_id" in e}


def eval_segment_ids(eval_labels: dict, definitive_only: bool = True) -> set[str]:
    """The segment_ids to hold out of training.

    ``definitive_only=True`` (default) returns only segments with a definite
    KEEP/CUT hand label — SKIPs are ambiguous by definition, but they're still
    hand-labeled segments that must not train, so they are ALWAYS excluded
    from training regardless.
    """
    if definitive_only:
        return {sid for sid, e in eval_labels.items() if e.get("label") in DEFINITIVE}
    return set(eval_labels)


def load_training_labels(weak_entries: dict, exclude_ids: set[str]) -> dict:
    """Training labels from weak labels, with ``exclude_ids`` unconditionally removed.

    ``exclude_ids`` MUST be the eval segment_ids for the same video (the
    caller passes ``eval_segment_ids(...)``); the loader enforces the
    train/eval separation here so it can't be forgotten.
    """
    return {
        sid: e for sid, e in weak_entries.items()
        if sid not in exclude_ids
    }


def load_eval_labels(eval_entries: dict) -> dict:
    """Definitive (KEEP/CUT) hand labels only — what metrics are computed on."""
    return {
        sid: e for sid, e in eval_entries.items()
        if e.get("label") in DEFINITIVE
    }


@dataclass(frozen=True)
class VideoSplit:
    """Separate train and eval label sets for one video. Never merged."""

    video_id: str
    train: dict  # {segment_id: {"label": KEEP/CUT, ...}}
    eval: dict   # {segment_id: {"label": KEEP/CUT, ...}}  (definitive only)
    held_out: set[str]  # every segment_id excluded from training (incl. SKIP)

    def verify_no_overlap(self) -> bool:
        """True iff no segment is in both train and eval."""
        return not (set(self.train) & self.eval.keys())


def load_video_split(video_id: str, labels_dir: str | Path,
                     weak_path: str | Path | None = None,
                     eval_path: str | Path | None = None) -> VideoSplit:
    """Load one video's train/eval split with strict separation.

    Weak labels must exist (training data). Eval file may be absent (then eval
    is empty and nothing is held out of training).
    """
    labels_dir = Path(labels_dir)
    weak_path = Path(weak_path) if weak_path else labels_dir / f"{video_id}_weak.json"
    eval_path = Path(eval_path) if eval_path else labels_dir / f"{video_id}_eval.json"

    weak = load_weak(weak_path)
    eval_all = load_eval(eval_path)
    held_out = eval_segment_ids(eval_all, definitive_only=False)  # incl. SKIP
    train = load_training_labels(weak, held_out)
    eval_definitive = load_eval_labels(eval_all)

    if set(train) & held_out:
        raise LabelError(
            f"train/eval overlap detected for {video_id}: "
            f"{sorted(set(train) & held_out)[:5]}..."
        )

    return VideoSplit(
        video_id=video_id,
        train=train,
        eval=eval_definitive,
        held_out=held_out,
    )


def merge_splits(splits: list[VideoSplit]) -> tuple[dict, dict]:
    """Merge per-video splits into (combined_train, combined_eval).

    segment_ids are globally unique (video-prefixed), so merging by dict
    update is safe. Returns two strictly separate dicts.
    """
    train: dict = {}
    eval_labels: dict = {}
    for split in splits:
        train.update(split.train)
        eval_labels.update(split.eval)
    return train, eval_labels


def ensure_no_overlap(train: dict, eval_labels: dict) -> bool:
    """Cross-check helper: True iff the two label dicts share no segment_id."""
    return not (set(train) & set(eval_labels))