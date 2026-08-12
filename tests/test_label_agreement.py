"""Tests for src/label_agreement.py — metrics against known synthetic data."""
import pytest

from src import label_agreement


class TestComputeAgreement:
    def test_known_agreement_and_confusion(self):
        weak = {
            "a": {"label": "KEEP", "confidence": 0.9},
            "b": {"label": "CUT", "confidence": 0.6},
            "c": {"label": "KEEP", "confidence": 0.5},
            "d": {"label": "CUT", "confidence": 0.8},  # not in hand -> excluded
        }
        hand = {
            "a": {"label": "KEEP"},  # agree
            "b": {"label": "KEEP"},  # hand KEEP, weak CUT
            "c": {"label": "CUT"},   # hand CUT, weak KEEP
            "e": {"label": "SKIP"},  # ambiguous -> excluded
        }
        res = label_agreement.compute_agreement(weak, hand)
        assert res["n_compared"] == 3
        assert res["n_agree"] == 1
        assert res["n_disagree"] == 2
        assert res["agreement_rate"] == pytest.approx(1 / 3)
        assert res["confusion"] == {
            "hand_keep__weak_keep": 1,
            "hand_cut__weak_cut": 0,
            "hand_keep__weak_cut": 1,
            "hand_cut__weak_keep": 1,
        }
        assert res["mean_weak_confidence_on_agree"] == pytest.approx(0.9)
        assert res["mean_weak_confidence_on_disagree"] == pytest.approx(0.55)

    def test_weak_segment_absent_from_hand_excluded(self):
        weak = {"a": {"label": "KEEP", "confidence": 0.9}}
        hand = {"b": {"label": "CUT"}}
        res = label_agreement.compute_agreement(weak, hand)
        assert res["n_compared"] == 0
        assert res["agreement_rate"] is None

    def test_hand_skip_excluded(self):
        weak = {"a": {"label": "KEEP", "confidence": 0.9}}
        hand = {"a": {"label": "SKIP"}}
        res = label_agreement.compute_agreement(weak, hand)
        assert res["n_compared"] == 0
        assert res["agreement_rate"] is None

    def test_confidence_ignored_when_missing(self):
        weak = {"a": {"label": "KEEP", "confidence": 0.9},
                "b": {"label": "CUT"}}  # no confidence
        hand = {"a": {"label": "KEEP"}, "b": {"label": "CUT"}}
        res = label_agreement.compute_agreement(weak, hand)
        assert res["n_compared"] == 2
        assert res["mean_weak_confidence_on_agree"] == pytest.approx(0.9)
        # 'b' agreed but has no confidence; 'a' is the only confidence-bearing agree


class TestLoaders:
    def test_load_hand_list_format(self, tmp_path):
        path = tmp_path / "v_eval.json"
        path.write_text(json_str([{"segment_id": "a", "label": "KEEP"}]))
        assert label_agreement.load_hand(path) == {"a": {"segment_id": "a", "label": "KEEP"}}

    def test_load_hand_dict_format(self, tmp_path):
        path = tmp_path / "v_eval.json"
        path.write_text('{"a": {"segment_id": "a", "label": "KEEP"}}')
        assert label_agreement.load_hand(path)["a"]["label"] == "KEEP"

    def test_missing_weak_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            label_agreement.load_weak(tmp_path / "nope.json")


class TestReport:
    def test_report_writes_json_and_combines_videos(self, tmp_path):
        for vid, weak, hand in [
            ("v1", {"a": {"label": "KEEP", "confidence": 0.9}},
                    {"a": {"label": "KEEP"}}),
            ("v2", {"b": {"label": "CUT", "confidence": 0.7}},
                    {"b": {"label": "KEEP"}}),
        ]:
            (tmp_path / f"{vid}_weak.json").write_text(json_str(weak))
            (tmp_path / f"{vid}_eval.json").write_text(json_str(hand))

        report = label_agreement.report(["v1", "v2"], tmp_path)
        assert report["per_video"]["v1"]["agreement_rate"] == 1.0
        assert report["per_video"]["v2"]["agreement_rate"] == 0.0
        assert report["combined"]["n_compared"] == 2
        assert report["combined"]["agreement_rate"] == 0.5
        assert (tmp_path / "agreement_report.json").is_file()

    def test_report_raises_if_hand_labels_missing(self, tmp_path):
        (tmp_path / "v1_weak.json").write_text(json_str({}))
        with pytest.raises(FileNotFoundError):
            label_agreement.report(["v1"], tmp_path)


def json_str(obj):
    import json
    return json.dumps(obj)
