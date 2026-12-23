"""Tests for src/labels_loader.py — the train/eval separation contract.

The overlap test here is the single most important correctness test in
Stage 4: any segment that appears in a video's hand-labeled eval file must be
excluded from that video's training data, unconditionally.
"""
import json

import pytest

from src import labels_loader as ll


def _weak(*items):
    """Build a weak-labels list of {segment_id, label} entries."""
    return [{"segment_id": sid, "label": label} for sid, label in items]


def _hand(*items):
    """Build a hand-labels list of {segment_id, label} entries (may include SKIP)."""
    return [{"segment_id": sid, "label": label} for sid, label in items]


def _write(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2))


class TestLoaders:
    def test_load_weak_raises_on_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ll.load_weak(tmp_path / "missing_weak.json")

    def test_load_eval_missing_file_is_empty(self, tmp_path):
        assert ll.load_eval(tmp_path / "missing_eval.json") == {}

    def test_load_weak_accepts_dict_or_list(self, tmp_path):
        as_list = _weak(("v_0000", "KEEP"))
        as_dict = {e["segment_id"]: e for e in as_list}
        _write(tmp_path / "a.json", as_list)
        _write(tmp_path / "b.json", as_dict)
        assert ll.load_weak(tmp_path / "a.json") == ll.load_weak(tmp_path / "b.json")

    def test_load_weak_rejects_non_keeo_cut(self, tmp_path):
        _write(tmp_path / "bad.json", _weak(("v_0000", "KEEP"), ("v_0001", "maybe")))
        with pytest.raises(ll.LabelError, match="expected KEEP or CUT"):
            ll.load_weak(tmp_path / "bad.json")


class TestSeparation:
    """The non-negotiable contract."""

    def _write_files(self, tmp_path, weak, hand):
        _write(tmp_path / "v_weak.json", _weak(*weak))
        _write(tmp_path / "v_eval.json", _hand(*hand))

    def test_eval_segments_never_in_training(self, tmp_path):
        self._write_files(
            tmp_path,
            weak=[("v_0000", "KEEP"), ("v_0001", "KEEP"), ("v_0002", "CUT")],
            hand=[("v_0001", "KEEP"), ("v_0002", "CUT")],  # both also in weak
        )
        split = ll.load_video_split("v", tmp_path)
        assert "v_0001" in split.eval
        assert "v_0002" in split.eval
        # excluded from training unconditionally
        assert "v_0001" not in split.train
        assert "v_0002" not in split.train
        # the non-eval segment is still trainable
        assert "v_0000" in split.train
        # and the explicit separation guarantees hold
        assert split.verify_no_overlap()
        assert ll.ensure_no_overlap(split.train, split.eval)

    def test_skip_hand_labels_still_held_out(self, tmp_path):
        # A SKIP entry is ambiguous but IS hand-labeled -> still not trainable.
        self._write_files(
            tmp_path,
            weak=[("v_0000", "KEEP"), ("v_0001", "KEEP")],
            hand=[("v_0001", "SKIP")],
        )
        split = ll.load_video_split("v", tmp_path)
        assert "v_0001" not in split.train       # held out
        assert "v_0001" not in split.eval        # not in definitive eval metrics
        assert split.verify_no_overlap()

    def test_missing_eval_file_contributes_no_exclusion(self, tmp_path):
        _write(tmp_path / "v_weak.json", _weak(*[("v_0000", "KEEP"), ("v_0001", "CUT")]))
        split = ll.load_video_split("v", tmp_path)
        assert split.eval == {}
        assert split.held_out == set()
        # every weak segment is trainable (nothing held out yet)
        assert set(split.train) == {"v_0000", "v_0001"}

    def test_eval_only_segments_do_not_affect_training(self, tmp_path):
        self._write_files(
            tmp_path,
            weak=[("v_0000", "KEEP"), ("v_0001", "KEEP")],
            hand=[("v_0099", "CUT")],  # hand-labeled but absent from weak
        )
        split = ll.load_video_split("v", tmp_path)
        assert set(split.eval) == {"v_0099"}
        assert set(split.train) == {"v_0000", "v_0001"}
        assert split.verify_no_overlap()


class TestMerge:
    def test_merge_keeps_separate_dicts(self, tmp_path):
        _write(tmp_path / "a_weak.json", _weak(*[("a_0000", "KEEP")]))
        _write(tmp_path / "a_eval.json", _hand(*[("a_0001", "CUT")]))
        _write(tmp_path / "b_weak.json", _weak(*[("b_0000", "KEEP"), ("b_0001", "CUT")]))
        # b has no eval file
        sa = ll.load_video_split("a", tmp_path)
        sb = ll.load_video_split("b", tmp_path)
        train, eval_labels = ll.merge_splits([sa, sb])
        assert set(train) == {"a_0000", "b_0000", "b_0001"}
        assert set(eval_labels) == {"a_0001"}
        assert ll.ensure_no_overlap(train, eval_labels)

    def test_merge_holds_across_videos_even_with_same_suffix(self, tmp_path):
        # segment ids are video-prefixed and globally unique, so merging by
        # dict update can never collide across videos.
        _write(tmp_path / "a_weak.json", _weak(*[("a_0000", "KEEP")]))
        _write(tmp_path / "b_weak.json", _weak(*[("b_0000", "KEEP")]))
        sa = ll.load_video_split("a", tmp_path)
        sb = ll.load_video_split("b", tmp_path)
        train, _ = ll.merge_splits([sa, sb])
        assert set(train) == {"a_0000", "b_0000"}


class TestTrainingLabelHelpers:
    def test_load_training_labels_excludes_explicit_ids(self):
        weak = ll.load_weak.__globals__  # noqa
        entries = {"v_0000": {"label": "KEEP"}, "v_0001": {"label": "CUT"}}
        train = ll.load_training_labels(entries, exclude_ids={"v_0001"})
        assert set(train) == {"v_0000"}

    def test_load_eval_labels_drops_skips(self):
        eval_all = {
            "v_0000": {"label": "KEEP"},
            "v_0001": {"label": "SKIP"},
        }
        eval_def = ll.load_eval_labels(eval_all)
        assert set(eval_def) == {"v_0000"}