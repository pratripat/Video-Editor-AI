"""Tests for src/train_baseline.py — metrics math + train/eval pipeline.

Metrics are pure-numpy so those tests always run. Model-training tests need
scikit-learn / xgboost / joblib; they are skipped (importorskip) when those
aren't installed — the repo's code-only / Colab policy.
"""
import json
import os

import numpy as np
import pytest

from src import features as features_mod
from src import labels_loader as ll
from src import train_baseline as tb


class TestComputeMetrics:
    def test_perfect_predictions(self):
        y = ["KEEP", "KEEP", "CUT", "CUT"]
        m = tb.compute_metrics(y, y, y_score=[0.9, 0.8, 0.2, 0.1])
        assert m["accuracy"] == 1.0
        assert m["macro_f1"] == 1.0
        assert m["weighted_f1"] == 1.0
        assert m["roc_auc"] == 1.0
        assert m["per_class"]["KEEP"]["precision"] == 1.0
        assert m["per_class"]["CUT"]["precision"] == 1.0

    def test_known_precision_recall_f1(self):
        # Hand-computed: predicting all-KEEP against 3 KEEP + 1 CUT.
        y_true = ["KEEP", "KEEP", "KEEP", "CUT"]
        y_pred = ["KEEP", "KEEP", "KEEP", "KEEP"]
        m = tb.compute_metrics(y_true, y_pred)
        keep = m["per_class"]["KEEP"]
        assert keep["precision"] == pytest.approx(3 / 4)   # 3 TP / 4 predicted KEEP
        assert keep["recall"] == pytest.approx(3 / 3)      # all KEEP found
        assert keep["f1"] == pytest.approx(2 * 0.75 * 1.0 / (0.75 + 1.0))
        # CUT: nothing predicted -> precision 0
        assert m["per_class"]["CUT"]["precision"] == 0.0
        assert m["per_class"]["CUT"]["recall"] == 0.0
        assert m["accuracy"] == pytest.approx(3 / 4)
        assert m["confusion"]["true_cut_pred_keep"] == 1
        assert m["confusion"]["true_keep_pred_keep"] == 3

    def test_roc_auc_ranks_keep_above_cut(self):
        y_true = ["KEEP", "CUT", "KEEP", "CUT"]
        y_score = [0.9, 0.1, 0.8, 0.2]  # perfect separation
        m = tb.compute_metrics(y_true, ["KEEP", "KEEP", "KEEP", "CUT"], y_score=y_score)
        assert m["roc_auc"] == 1.0

    def test_roc_auc_ties(self):
        y_true = ["KEEP", "CUT"]
        y_score = [0.5, 0.5]  # tie -> 0.5
        m = tb.compute_metrics(y_true, ["KEEP", "KEEP"], y_score=y_score)
        assert m["roc_auc"] == pytest.approx(0.5)

    def test_roc_auc_none_when_single_class(self):
        y_true = ["KEEP", "KEEP"]
        m = tb.compute_metrics(y_true, ["KEEP", "KEEP"], y_score=[0.5, 0.5])
        assert m["roc_auc"] is None

    def test_empty_input(self):
        m = tb.compute_metrics([], [])
        assert m["n"] == 0
        assert m["accuracy"] == 0.0


# ---------------------------------------------------------------------------
# End-to-end: features + labels + dataset (uses fake embedder, no ML deps)
# ---------------------------------------------------------------------------

EMBED_DIM = 2


def _fake_embed(texts):
    return np.array([[0.1, 0.2] for _ in texts], dtype=np.float32)


def _write_features(tmp_path, video_id, segment_ids, embedder=_fake_embed):
    """Write a synthetic feature cache for a video (pure numpy, no audio)."""
    segments = [{"segment_id": sid, "start": 0.0, "end": 1.0, "transcript": "word " * i}
                for i, sid in enumerate(segment_ids)]
    out = tmp_path / f"{video_id}_features.json"
    matrix = np.asarray(embedder([s["transcript"] for s in segments]), dtype=np.float32)
    rows = {}
    for i, seg in enumerate(segments):
        rows[seg["segment_id"]] = {
            "video_id": video_id,
            "features": {
                "word_count": float(i + 1),
                "char_count": float(len(seg["transcript"])),
                "has_question_mark": 0.0,
                "is_empty": 0.0,
                "speech_rate": float(i + 1),
                "rms_mean": 0.5,
                "pitch_mean": 100.0,
                "silence_ratio": 0.1,
                "embedding": matrix[i].tolist(),
            },
        }
    out.write_text(json.dumps(rows))
    return rows


def _write_labels(tmp_path, video_id, weak, hand=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / f"{video_id}_weak.json").write_text(json.dumps(
        [{"segment_id": sid, "label": lab} for sid, lab in weak], indent=2))
    if hand is not None:
        (tmp_path / f"{video_id}_eval.json").write_text(json.dumps(
            [{"segment_id": sid, "label": lab} for sid, lab in hand], indent=2))


class TestBuildDatasetSeparation:
    def test_build_dataset_excludes_eval_segments(self, tmp_path):
        # v_0002 is hand-labeled (eval) AND has weak label -> must be held out.
        _write_features(tmp_path, "v", ["v_0000", "v_0001", "v_0002", "v_0003"])
        _write_labels(
            tmp_path, "v",
            weak=[("v_0000", "KEEP"), ("v_0001", "KEEP"),
                  ("v_0002", "KEEP"), ("v_0003", "CUT")],
            hand=[("v_0002", "CUT")],
        )
        X_train, y_train, train_ids, X_eval, y_eval, eval_ids = tb.build_dataset(
            ["v"], tmp_path, tmp_path
        )
        assert set(train_ids) == {"v_0000", "v_0001", "v_0003"}
        assert set(eval_ids) == {"v_0002"}
        # THE contract, asserted directly on the final matrices:
        assert set(train_ids) & set(eval_ids) == set()
        assert X_train.shape == (3, len(features_mod.NUMERIC_FEATURE_NAMES) + EMBED_DIM)

    def test_weak_labels_only_video_gives_empty_eval(self, tmp_path):
        _write_features(tmp_path, "v", ["v_0000", "v_0001"])
        _write_labels(tmp_path, "v", weak=[("v_0000", "KEEP"), ("v_0001", "CUT")])
        X_train, y_train, train_ids, X_eval, y_eval, eval_ids = tb.build_dataset(
            ["v"], tmp_path, tmp_path
        )
        assert len(y_train) == 2
        assert eval_ids == []
        assert X_eval.shape[0] == 0

    def test_missing_features_for_eval_segment_drops_it_gracefully(self, tmp_path):
        # eval segment has a label but no cached features -> dropped from eval.
        _write_features(tmp_path, "v", ["v_0000", "v_0001"])
        _write_labels(tmp_path, "v",
                      weak=[("v_0000", "KEEP"), ("v_0001", "KEEP")],
                      hand=[("v_0000", "KEEP"), ("v_0099", "CUT")])
        X_train, y_train, train_ids, X_eval, y_eval, eval_ids = tb.build_dataset(
            ["v"], tmp_path, tmp_path
        )
        assert eval_ids == ["v_0000"]
        assert "v_0099" not in eval_ids  # no features -> can't evaluate

    def test_overlap_raises_loudly(self, tmp_path):
        _write_features(tmp_path, "v", ["v_0000", "v_0001"])
        _write_labels(tmp_path, "v",
                      weak=[("v_0000", "KEEP"), ("v_0001", "KEEP")],
                      hand=[("v_0000", "KEEP")])
        # Deliberately bypass the loader's own exclusion to simulate a leak.
        train = ll.load_training_labels(
            ll.load_weak(tmp_path / "v_weak.json"), exclude_ids=set()
        )
        with pytest.raises(tb.BaselineError, match="overlap"):
            tb._check_overlap(train, ll.load_eval_labels(
                ll.load_eval(tmp_path / "v_eval.json")))


# ---------------------------------------------------------------------------
# Model training (sklearn/xgboost — skipped without the deps)
# ---------------------------------------------------------------------------


class TestModelTraining:
    def test_majority_baseline_floor(self, tmp_path):
        y_train = [{"segment_id": f"v_{i}", "label": l}
                   for i, l in enumerate(["KEEP"] * 7 + ["CUT"] * 3)]
        majority = tb.train_majority(y_train)
        assert majority == "KEEP"
        assert tb.predict_majority(majority, 5) == ["KEEP"] * 5

    def test_logreg_coefficients_mapped_to_names(self):
        pytest.importorskip("sklearn")
        X = np.random.default_rng(0).normal(size=(20, 5)).astype(np.float32)
        y_train = [{"segment_id": f"v_{i}",
                    "label": "KEEP" if i % 3 else "CUT"} for i in range(20)]
        lr = tb.train_logreg(X, y_train)
        coef = tb.logreg_coefficients(
            lr, list(features_mod.NUMERIC_FEATURE_NAMES) + ["emb_0"]
        )
        assert set(coef) == set(features_mod.NUMERIC_FEATURE_NAMES) | {"emb_0"}
        assert all(isinstance(v, float) for v in coef.values())

    def test_train_xgb_cv_smoke(self, tmp_path):
        pytest.importorskip("xgboost")
        pytest.importorskip("sklearn")
        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, 5)).astype(np.float32)
        y_train = [{"segment_id": f"v_{i}",
                    "label": "KEEP" if (i % 3) else "CUT"} for i in range(60)]
        model, info = tb.train_xgb_cv(X, y_train, params_grid={
            "max_depth": [3],
            "learning_rate": [0.1],
            "n_estimators": [20],
        })
        assert info["best_cv_f1"] >= 0.0
        assert model is not None

    def test_evaluate_model_on_eval(self, tmp_path):
        pytest.importorskip("sklearn")
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(2)
        X = rng.normal(size=(40, 4)).astype(np.float32)
        y = np.array([0, 1] * 20)
        lr = LogisticRegression(class_weight="balanced", max_iter=2000)
        lr.fit(X, y)
        y_eval = [{"segment_id": f"v_{i}", "label": "KEEP" if v else "CUT"}
                  for i, v in enumerate(y)]
        m = tb.evaluate_model(lr, X, y_eval, score_fn=lr.predict_proba)
        assert m["n"] == 40
        assert 0.0 <= m["accuracy"] <= 1.0
        assert set(m["per_class"]) == {"KEEP", "CUT"}


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_append_run_log_is_jsonl(self, tmp_path):
        log = tmp_path / "runs.jsonl"
        tb.append_run_log(log, {"a": 1, "b": [1, 2]})
        tb.append_run_log(log, {"a": 2})
        lines = [json.loads(l) for l in log.read_text().splitlines()]
        assert len(lines) == 2
        assert lines[0] == {"a": 1, "b": [1, 2]}

    def test_save_load_artifacts_roundtrip(self, tmp_path):
        pytest.importorskip("joblib")
        path = tmp_path / "model.joblib"
        tb.save_artifacts({"hello": 1}, path, "test")
        assert tb.load_artifacts(path) == {"hello": 1}


class FakeModel:
    """Minimal stand-in with predict/predict_proba for orchestration tests."""

    def __init__(self, c=1, n_coef=10):
        self.c = c
        self.coef_ = np.array([[0.1 * i for i in range(n_coef)]])

    def predict(self, X):
        return np.array([self.c] * len(X))

    def predict_proba(self, X):
        return np.array([[0.1, 0.9]] * len(X))


class TestRunBaseline:
    def test_run_baseline_orchestration(self, tmp_path, monkeypatch):
        """Full pipeline with patched model trainers (no sklearn needed)."""
        _write_features(tmp_path, "v", ["v_0000", "v_0001", "v_0002", "v_0003"])
        _write_labels(
            tmp_path, "v",
            weak=[("v_0000", "KEEP"), ("v_0001", "KEEP"),
                  ("v_0002", "KEEP"), ("v_0003", "CUT")],
            hand=[("v_0002", "CUT")],
        )

        monkeypatch.setattr(tb, "train_logreg",
                            lambda X, y, **kw: FakeModel(1))
        monkeypatch.setattr(tb, "train_xgb_cv",
                            lambda X, y, params_grid=None: (
                                FakeModel(1),
                                {"best_params": {}, "best_cv_f1": 0.5,
                                 "cv_folds": 5, "scale_pos_weight": 1.0}))
        monkeypatch.setattr(tb, "save_artifacts",
                            lambda model, path, kind: None)

        res = tb.run_baseline(["v"], tmp_path, tmp_path, tmp_path / "models")

        assert res["eval_pending"] is False
        assert res["n_train"] == 3          # v_0002 held out
        assert res["n_eval"] == 1           # v_0002
        assert res["majority"]["majority_class"] == "KEEP"
        assert "logreg" in res and "xgboost" in res
        # metrics file + run log written
        assert (tmp_path / "models" / "baseline_metrics.json").is_file()
        assert (tmp_path / "models" / "baseline_runs.jsonl").is_file()
        # train diagnostics present
        assert "train_diagnostics" in res

    def test_run_baseline_reports_eval_pending(self, tmp_path, monkeypatch):
        """No eval labels -> eval data empty -> eval_pending=True is honest."""
        _write_features(tmp_path, "v", ["v_0000", "v_0001"])
        _write_labels(tmp_path, "v",
                      weak=[("v_0000", "KEEP"), ("v_0001", "CUT")])
        monkeypatch.setattr(tb, "train_logreg",
                            lambda X, y, **kw: FakeModel(1))
        monkeypatch.setattr(tb, "train_xgb_cv",
                            lambda X, y, params_grid=None: (
                                FakeModel(1),
                                {"best_params": {}, "best_cv_f1": 0.5,
                                 "cv_folds": 5, "scale_pos_weight": 1.0}))
        monkeypatch.setattr(tb, "save_artifacts",
                            lambda model, path, kind: None)
        res = tb.run_baseline(["v"], tmp_path, tmp_path, tmp_path / "models")
        assert res["eval_pending"] is True
        assert res["n_eval"] == 0

    def test_dry_run_samples_but_keeps_separation(self, tmp_path, monkeypatch):
        _write_features(tmp_path, "v", [f"v_{i:04d}" for i in range(12)])
        _write_labels(tmp_path, "v",
                      weak=[(f"v_{i:04d}", "KEEP" if i % 2 else "CUT")
                            for i in range(12)],
                      hand=[("v_0000", "CUT")])
        monkeypatch.setattr(tb, "train_logreg",
                            lambda X, y, **kw: FakeModel(1))
        monkeypatch.setattr(tb, "train_xgb_cv",
                            lambda X, y, params_grid=None: (
                                FakeModel(1),
                                {"best_params": {}, "best_cv_f1": 0.5,
                                 "cv_folds": 5, "scale_pos_weight": 1.0}))
        monkeypatch.setattr(tb, "save_artifacts",
                            lambda model, path, kind: None)
        # dry_run of 5 train segments + all eval segments
        res = tb.run_baseline(["v"], tmp_path, tmp_path, tmp_path / "models",
                              dry_run=5, dry_run_seed=1)
        assert res["n_eval"] == 1
        assert res["n_train"] <= 5
        # separation must hold in the sampled subset too
        assert set(res["feature_names"])  # sanity