"""Stage 4 baseline training: majority, Logistic Regression, XGBoost.

Establishes the benchmark every later Stage 5 model must beat, trained on
weak labels with the hand-labeled eval set held out (see labels_loader.py).

Constraint handling:
- **Train/eval separation is enforced by labels_loader** — segments in a
  video's ``_eval.json`` are unconditionally excluded from its training data,
  and ``build_dataset`` verifies zero overlap before training starts.
- **Model selection uses k-fold CV on TRAINING data only.** The hand eval set
  is touched exactly once, at the end, to report final metrics.
- Class imbalance is handled explicitly: ``class_weight='balanced'`` (LR) and
  ``scale_pos_weight`` (XGBoost, derived from the training set).
- Metrics are computed per class (KEEP/CUT) + macro/weighted averages; overall
  accuracy alone is not the headline number.
- If a video has no eval file yet, it contributes 0 eval segments; if there
  is NO eval data at all, the run reports CV metrics on training data and
  flags ``eval_pending=true`` rather than inventing a false eval score.

Compute discipline: capped parallelism everywhere (``n_jobs``/thread counts),
never all-cores — heavy runs are meant for Colab; a small dry-run sample is
the safe way to sanity-check locally first (``--dry-run N``).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from . import features as features_mod
from . import labels_loader as ll
from .utils import get_logger, load_config, resolve_from_project_root

logger = get_logger(__name__)

KEEP = ll.KEEP
CUT = ll.CUT

# Cap parallelism for local runs (never all cores on the Fedora laptop).
N_JOBS = 2

# Small, deliberately-unambitious CV grid — this is a baseline, not a tuning
# marathon.
CV_FOLDS = 5
XGB_PARAM_GRID = {
    "max_depth": [3, 6],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 300],
}


class BaselineError(RuntimeError):
    """Raised for dataset/model problems (distinct from label format errors)."""


def _encode(label: str) -> int:
    return 1 if label == KEEP else 0


def _check_overlap(train: dict, eval_labels: dict) -> None:
    if not ll.ensure_no_overlap(train, eval_labels):
        overlap = sorted(set(train) & set(eval_labels))
        raise BaselineError(
            f"train/eval overlap after merge: {overlap[:5]}... — refusing to train"
        )


def load_split_from_videos(video_ids: list[str], labels_dir: str | Path):
    """Load + merge per-video train/eval splits, enforcing separation.

    Returns (train, eval_labels) as two strictly separate dicts of
    ``{segment_id: {"label": ...}}``.
    """
    splits = [ll.load_video_split(vid, labels_dir) for vid in video_ids]
    train, eval_labels = ll.merge_splits(splits)
    _check_overlap(train, eval_labels)
    logger.info("Loaded %d train segments, %d eval segments",
                len(train), len(eval_labels))
    return train, eval_labels


def build_matrix(segment_ids: list[str], feature_rows: dict):
    """Return (X ndarray, y list, kept_ids) for the given ordered segment_ids.

    ``feature_rows`` is the merged per-video feature cache
    (``{segment_id: {video_id, features}}``). Segments missing from the cache
    are dropped (a warning is logged); this keeps the join by segment_id
    strict — no guessed features.
    """
    np = features_mod._import_numpy()
    kept_ids = [sid for sid in segment_ids if sid in feature_rows]
    dropped = set(segment_ids) - set(kept_ids)
    if dropped:
        logger.warning("dropping %d segment(s) with no cached features", len(dropped))
    X = np.array(
        [features_mod.feature_vector(feature_rows[sid]) for sid in kept_ids],
        dtype=np.float32,
    )
    return X, kept_ids


def build_dataset(
    video_ids: list[str],
    features_dir: str | Path,
    labels_dir: str | Path,
    sample_ids: set[str] | None = None,
) -> tuple:
    """Assemble X_train/y_train + X_eval/y_eval by joining features and labels.

    Returns (X_train, y_train, train_ids, X_eval, y_eval, eval_ids) where y is
    a list of {segment_id, label} entries aligned to X rows. Raises
    BaselineError on any train/eval overlap.

    ``sample_ids`` (optional) restricts both train and eval to that subset —
    used by ``--dry-run``; separation is still enforced on the sample.
    """
    features_dir = Path(features_dir)
    train, eval_labels = load_split_from_videos(video_ids, labels_dir)

    if sample_ids is not None:
        train = {sid: e for sid, e in train.items() if sid in sample_ids}
        eval_labels = {sid: e for sid, e in eval_labels.items() if sid in sample_ids}

    # Merge feature caches across videos.
    feature_rows: dict = {}
    for vid in video_ids:
        cache_path = features_dir / f"{vid}_features.json"
        feature_rows.update(features_mod.load_features(cache_path))

    X_train, train_ids = build_matrix(list(train), feature_rows)
    y_train = [{"segment_id": sid, "label": train[sid]["label"]} for sid in train_ids]

    X_eval, eval_ids = build_matrix(list(eval_labels), feature_rows)
    y_eval = [{"segment_id": sid, "label": eval_labels[sid]["label"]} for sid in eval_ids]

    # Absolute guarantee: the matrices that reach the models never overlap.
    if set(train_ids) & set(eval_ids):
        raise BaselineError("train/eval overlap leaked into the matrices")

    logger.info("Dataset: train=%s eval=%s features=%d",
                X_train.shape, X_eval.shape,
                X_train.shape[1] if len(X_train.shape) > 1 else 0)
    return X_train, y_train, train_ids, X_eval, y_eval, eval_ids


# ---------------------------------------------------------------------------
# Metrics (numpy-only so the math is testable without sklearn/xgboost)
# ---------------------------------------------------------------------------


def compute_metrics(y_true: list, y_pred: list,
                    y_score: list | None = None) -> dict:
    """Per-class + macro precision/recall/F1, confusion, ROC-AUC.

    ``y_true``/``y_pred`` are label strings ("KEEP"/"CUT"); ``y_score`` is the
    predicted probability of KEEP for ROC-AUC. Pure numpy — no sklearn needed.
    """
    np = features_mod._import_numpy()
    true = np.array([_encode(l) for l in y_true], dtype=np.int64)
    pred = np.array([_encode(l) for l in y_pred], dtype=np.int64)
    n = len(true)

    def _bin(cls):
        pos = 1 if cls == KEEP else 0
        tp = int(np.sum((pred == pos) & (true == pos)))
        fp = int(np.sum((pred == pos) & (true != pos)))
        fn = int(np.sum((pred != pos) & (true == pos)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return {"precision": prec, "recall": rec, "f1": f1, "support": int(np.sum(true == pos))}

    keep = _bin(KEEP)
    cut = _bin(CUT)

    confusion = {
        "true_cut_pred_cut": int(np.sum((true == 0) & (pred == 0))),
        "true_cut_pred_keep": int(np.sum((true == 0) & (pred == 1))),
        "true_keep_pred_cut": int(np.sum((true == 1) & (pred == 0))),
        "true_keep_pred_keep": int(np.sum((true == 1) & (pred == 1))),
    }

    # ROC-AUC = P(score_keep > score_cut) over all pairs (Mann-Whitney U).
    roc_auc = None
    if y_score is not None and set(true.tolist()) == {0, 1}:
        score = np.array(y_score, dtype=np.float64)
        keep_scores = score[true == 1]
        cut_scores = score[true == 0]
        if len(keep_scores) and len(cut_scores):
            greater = np.sum(keep_scores[:, None] > cut_scores[None, :])
            ties = np.sum(keep_scores[:, None] == cut_scores[None, :])
            roc_auc = float((greater + 0.5 * ties) / (len(keep_scores) * len(cut_scores)))

    macro_f1 = (keep["f1"] + cut["f1"]) / 2.0
    support_total = keep["support"] + cut["support"] or 1
    weighted_f1 = (
        keep["f1"] * keep["support"] + cut["f1"] * cut["support"]
    ) / support_total

    return {
        "n": n,
        "accuracy": float(np.mean(pred == true)) if n else 0.0,
        "roc_auc": roc_auc,
        "per_class": {"KEEP": keep, "CUT": cut},
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "confusion": confusion,
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def train_majority(y_train: list[dict]):
    """Majority-class baseline: always predicts the most common training label."""
    from collections import Counter
    counts = Counter(e["label"] for e in y_train)
    majority = counts.most_common(1)[0][0]
    logger.info("Majority baseline: %s (%d/%d)", majority,
                counts[majority], len(y_train))
    return majority


def predict_majority(model, n: int) -> list:
    return [model] * n


def train_logreg(X_train, y_train: list[dict], C: float = 1.0):
    """Logistic Regression with balanced class weights.

    Returns (model, coefficients_dict) where coefficients maps each feature
    column name to its weight — the interpretability output for debugging.
    """
    from sklearn.linear_model import LogisticRegression
    np = features_mod._import_numpy()

    y = np.array([_encode(e["label"]) for e in y_train])
    model = LogisticRegression(class_weight="balanced", max_iter=2000, C=C,
                               n_jobs=N_JOBS)
    model.fit(X_train, y)
    return model


def logreg_coefficients(model, feature_names: list[str]) -> dict:
    """Map LR coefficients to feature names (embedding dims grouped as emb_*)."""
    coef = model.coef_[0]
    result = {}
    for name, c in zip(feature_names, coef):
        result[name] = float(c)
    return result


def _scale_pos_weight(y_train: list[dict]) -> float:
    from collections import Counter
    counts = Counter(e["label"] for e in y_train)
    neg = counts.get(CUT, 0)
    pos = counts.get(KEEP, 0)
    return (neg / pos) if pos else 1.0


def train_xgb_cv(X_train, y_train: list[dict], params_grid: dict | None = None):
    """Train XGBoost with a small k-fold CV hyperparameter search.

    CV runs on TRAINING data only. Returns the best-fit model and the CV
    results table (dict keyed by param combo). n_jobs capped for local safety.
    """
    import xgboost as xgb
    from sklearn.model_selection import StratifiedKFold, GridSearchCV
    np = features_mod._import_numpy()

    y = np.array([_encode(e["label"]) for e in y_train])
    pos_weight = _scale_pos_weight(y_train)

    base = xgb.XGBClassifier(
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        n_jobs=N_JOBS,
        random_state=42,
        use_label_encoder=False,
    )
    grid = params_grid or XGB_PARAM_GRID
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    search = GridSearchCV(
        base, grid, scoring="f1", cv=cv, n_jobs=N_JOBS, verbose=0,
    )
    search.fit(X_train, y)

    results = {
        "best_params": search.best_params_,
        "best_cv_f1": float(search.best_score_),
        "cv_folds": CV_FOLDS,
        "scale_pos_weight": pos_weight,
    }
    logger.info("XGB CV best: %s (f1=%.4f)", search.best_params_, search.best_score_)
    return search.best_estimator_, results


def evaluate_model(model, X_eval, y_eval: list[dict],
                   score_fn=None) -> dict:
    """Predict on the eval set and compute metrics.

    ``score_fn`` optionally supplies the KEEP-probability for ROC-AUC (LR and
    XGBoost provide it; the majority baseline does not).
    """
    np = features_mod._import_numpy()
    preds = model.predict(X_eval)
    labels = [e["label"] for e in y_eval]
    pred_labels = [KEEP if p == 1 else CUT for p in preds]

    scores = None
    if score_fn is not None and len(X_eval):
        try:
            scores = score_fn(X_eval).tolist()
        except Exception:  # noqa: BLE001 - ROC-AUC is best-effort
            scores = None
    return compute_metrics(labels, pred_labels, y_score=scores)


# ---------------------------------------------------------------------------
# Persistence + run logging
# ---------------------------------------------------------------------------


def save_artifacts(model, path: str | Path, kind: str) -> None:
    """Save a model with joblib; sklearn/xgboost models are all picklable."""
    try:
        import joblib
    except ImportError as exc:  # pragma: no cover - only missing w/o deps
        raise ImportError("joblib is required to persist model artifacts") from exc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    logger.info("Saved %s model -> %s", kind, path)


def load_artifacts(path: str | Path):
    try:
        import joblib
    except ImportError as exc:  # pragma: no cover - only missing w/o deps
        raise ImportError("joblib is required to load model artifacts") from exc
    return joblib.load(Path(path))


def append_run_log(log_path: str | Path, run: dict) -> None:
    """Append one structured run record (JSON Lines) — simple experiment log."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(run) + "\n")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_baseline(
    video_ids: list[str],
    features_dir: str | Path,
    labels_dir: str | Path,
    models_dir: str | Path,
    dry_run: int | None = None,
    dry_run_seed: int = 42,
    feature_names: list[str] | None = None,
) -> dict:
    """Full baseline run: train 3 models, report per-class metrics.

    Returns the metrics summary dict. If the eval set is empty (hand labeling
    not started), reports CV metrics on training data and flags
    ``eval_pending`` — the honest state until hand labels exist.

    ``dry_run`` (if given) trains on at most that many RANDOM segment_ids,
    sampling across the union of all videos without disturbing the eval
    separation — a cheap local sanity check before the full job.
    """
    import random

    features_dir = Path(features_dir)

    sample_ids = None
    if dry_run:
        # Sample a deterministic subset of segment_ids before loading labels,
        # so train/eval separation is still enforced on the sample.
        random.seed(dry_run_seed)
        train_all, eval_all = load_split_from_videos(video_ids, labels_dir)
        pool = list(train_all)
        sample_ids = set(random.sample(
            pool, min(dry_run, len(pool))
        )) | set(eval_all)
        logger.info("DRY RUN: %d train + %d eval segment_ids sampled",
                    len(set(train_all) & sample_ids), len(set(eval_all) & sample_ids))

    X_train, y_train, train_ids, X_eval, y_eval, eval_ids = build_dataset(
        video_ids, features_dir, labels_dir, sample_ids=sample_ids
    )

    if len(y_train) == 0:
        raise BaselineError("no training data — need weak labels for at least one video")

    n_features = X_train.shape[1]
    if feature_names is None:
        embedding_dim = n_features - len(features_mod.NUMERIC_FEATURE_NAMES)
        feature_names = list(features_mod.NUMERIC_FEATURE_NAMES) + [
            f"emb_{i}" for i in range(embedding_dim)
        ]

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    results: dict = {}
    run_log = {
        "timestamp": timestamp,
        "video_ids": video_ids,
        "n_train": len(y_train),
        "n_eval": len(y_eval),
        "dry_run": dry_run,
    }

    # 1) Majority baseline (the floor).
    maj = train_majority(y_train)
    if len(y_eval):
        pred = predict_majority(maj, len(y_eval))
        results["majority"] = compute_metrics(
            [e["label"] for e in y_eval], pred
        )
    else:
        results["majority"] = {"n": 0}
    results["majority"]["majority_class"] = maj

    # 2) Logistic Regression.
    lr = train_logreg(X_train, y_train)
    if len(y_eval):
        results["logreg"] = evaluate_model(lr, X_eval, y_eval, score_fn=lr.predict_proba)
    else:
        results["logreg"] = {"n": 0}
    results["logreg"]["coefficients"] = logreg_coefficients(lr, feature_names)
    save_artifacts(lr, models_dir / "logreg.joblib", "logreg")

    # 3) XGBoost with small CV hyperparameter search on training data.
    xgb_model, cv_info = train_xgb_cv(X_train, y_train)
    results["xgboost"] = dict(cv_info)
    if len(y_eval):
        results["xgboost"]["metrics"] = evaluate_model(
            xgb_model, X_eval, y_eval, score_fn=xgb_model.predict_proba
        )
    else:
        results["xgboost"]["metrics"] = {"n": 0}
    save_artifacts(xgb_model, models_dir / "xgboost.joblib", "xgboost")

    # Evaluate each on the training data too (useful diagnostic, NOT headline).
    results["train_diagnostics"] = {
        "majority": compute_metrics(
            [e["label"] for e in y_train],
            predict_majority(maj, len(y_train)),
        ),
        "logreg": evaluate_model(lr, X_train, y_train, score_fn=lr.predict_proba),
        "xgboost": evaluate_model(xgb_model, X_train, y_train,
                                  score_fn=xgb_model.predict_proba),
    }

    results["n_train"] = len(y_train)
    results["n_eval"] = len(y_eval)
    results["eval_pending"] = len(y_eval) == 0
    results["feature_names"] = feature_names
    results["timestamp"] = timestamp

    metrics_path = models_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    logger.info("Wrote metrics -> %s", metrics_path)

    append_run_log(models_dir / "baseline_runs.jsonl", {
        **run_log,
        "model_metrics": {k: v for k, v in results.items()
                          if k not in ("train_diagnostics", "feature_names")},
    })
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .utils import setup_logging

    parser = argparse.ArgumentParser(
        description="Train the Stage 4 baseline models (weak labels in, metrics out)"
    )
    parser.add_argument("video_ids", nargs="+", help="Video ids to train on")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--dry-run", type=int, default=None,
                        help="Train on at most N random segments (sanity check)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    setup_logging()
    config = load_config(args.config)

    features_dir = resolve_from_project_root(
        config.get("features", {}).get("output_dir", "data/features")
    )
    labels_dir = resolve_from_project_root(config["labels"]["output_dir"])
    models_dir = resolve_from_project_root(
        config.get("models", {}).get("output_dir", "data/models")
    )

    run_baseline(args.video_ids, features_dir, labels_dir, models_dir,
                 dry_run=args.dry_run, dry_run_seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
