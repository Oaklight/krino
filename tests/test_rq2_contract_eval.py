"""CPU-only tests for the contract_checks wiring in the full-study evaluator."""

from __future__ import annotations

import json
import math

import pytest

from model.evaluation import output_semantics as osem
from model.scripts import contract_checks as checks
from model.scripts import rq2_contract_eval as ce


def _choice_rec(rid, texts, gold, scores, scores_rev=None, source="synthetic"):
    return {
        "id": rid,
        "q_type": "choice",
        "source": source,
        "gold": gold,
        "k": len(texts),
        "scores": list(scores),
        "scores_rev": list(scores if scores_rev is None else scores_rev),
    }


def _score_rec(rid, texts, gold, scores, scores_rev=None, source="synthetic"):
    levels = osem.parse_score_levels(texts)
    return {
        "id": rid,
        "q_type": "score",
        "source": source,
        "gold": gold,
        "k": len(texts),
        "scores": list(scores),
        "scores_rev": list(scores if scores_rev is None else scores_rev),
        "levels": levels,
    }


def _noul_rec(rid, gold, scores, scores_rev=None, source="synthetic"):
    return {
        "id": rid,
        "q_type": "noul",
        "source": source,
        "gold": gold,
        "k": 2,
        "scores": list(scores),
        "scores_rev": list(scores if scores_rev is None else scores_rev),
    }


def _plan_item(rid, q_type, texts, gold):
    return {"id": rid, "q_type": q_type, "texts": list(texts), "gold": gold}


def test_probabilities_for_record_uses_natural_order_and_reverse_order():
    item_n = _plan_item("n1", "noul", ["no", "yes"], 1)
    rec_n = _noul_rec("n1", 1, [0.0, 2.0], [2.0, 0.0])
    assert ce.probabilities_for_record(rec_n, item_n)["p_yes"] == pytest.approx(
        osem.softmax([0.0, 2.0])[1]
    )
    assert ce.probabilities_for_record(rec_n, item_n, order="reverse")["p_yes"] == pytest.approx(
        osem.softmax([2.0, 0.0])[1]
    )
    with pytest.raises(ValueError):
        ce.probabilities_for_record(rec_n, item_n, order="sideways")
    with pytest.raises(ValueError):
        ce.probabilities_for_record(rec_n, {"texts": ["yes", "no"]}, order="canonical")

    item_c = _plan_item("c1", "choice", ["a", "b", "c"], 1)
    rec_c = _choice_rec("c1", ["a", "b", "c"], 1, [0.0, 2.0, 1.0])
    assert ce.probabilities_for_record(rec_c, item_c)["probs"] == pytest.approx(
        osem.softmax([0.0, 2.0, 1.0])
    )

    texts = ["Level 2: hi", "Level 0: lo", "Level 1: mid"]
    item_s = _plan_item("s1", "score", texts, 0)  # gold option is Level 2
    rec_s = _score_rec("s1", texts, 0, [0.0, 2.0, 1.0])
    pr = ce.probabilities_for_record(rec_s, item_s)
    assert pr["levels"] == [0, 1, 2]
    assert pr["probs_by_level"] == pytest.approx(
        osem.level_distribution([0.0, 2.0, 1.0], [2, 0, 1])
    )
    assert ce.score_gold_level(rec_s, item_s) == 2


def test_risk_coverage_report_per_task_and_aurc():
    plan = {
        "n1": _plan_item("n1", "noul", ["no", "yes"], 1),
        "n2": _plan_item("n2", "noul", ["no", "yes"], 0),
        "c1": _plan_item("c1", "choice", ["a", "b", "c"], 0),
        "c2": _plan_item("c2", "choice", ["a", "b", "c"], 1),
        "c3": _plan_item("c3", "choice", ["a", "b", "c"], 2),
        "s1": _plan_item("s1", "score", ["Level 2: hi", "Level 0: lo", "Level 1: mid"], 0),
        "s2": _plan_item("s2", "score", ["Level 2: hi", "Level 0: lo", "Level 1: mid"], 1),
    }
    recs = [
        _noul_rec("n1", 1, [0.0, 5.0]),  # confident correct
        _noul_rec("n2", 0, [0.0, -1.0]),  # wrong (p_yes<0.5 predicts 0 -> correct? gold 0, pred 0)
        _choice_rec("c1", ["a", "b", "c"], 0, [3.0, 0.0, 0.0]),
        _choice_rec("c2", ["a", "b", "c"], 1, [1.2, 1.0, 0.0]),
        _choice_rec("c3", ["a", "b", "c"], 2, [0.0, 0.0, 2.0]),
        _score_rec("s1", ["Level 2: hi", "Level 0: lo", "Level 1: mid"], 0, [3.0, 0.0, 1.0]),
        _score_rec("s2", ["Level 2: hi", "Level 0: lo", "Level 1: mid"], 1, [0.0, 1.0, 2.0]),
    ]
    # fix n2 to be a wrong prediction (gold 1, p_yes<0.5)
    recs[1] = _noul_rec("n2", 1, [0.0, -1.0])
    out = ce.risk_coverage_report(recs, plan, coverages=[0.4, 0.7, 1.0])
    assert set(out) == {"noul", "choice", "score"}
    assert out["noul"]["n"] == 2
    assert len(out["noul"]["label_error"]["points"]) == 3
    assert 0.0 <= out["noul"]["label_error"]["aurc"] <= 1.0
    assert "expected_level_mae" in out["score"]
    assert "expected_level_mae" not in out["choice"]
    assert out["choice"]["label_error"]["points"][-1]["coverage"] == 1.0
    # confidence ordering: c1 (conf~0.99, correct), c3 (conf~0.88, correct),
    # c2 (conf~0.45, wrong); coverages 0.4/0.7/1.0 accept 1, 2, 3 items
    pts = out["choice"]["label_error"]["points"]
    assert [p["risk"] for p in pts] == pytest.approx([0.0, 0.0, 1.0 / 3.0])
    # reverse order uses scores_rev
    rev = ce.risk_coverage_report(recs, plan, order="reverse", coverages=[1.0])
    assert rev["noul"]["order"] == "reverse"
    assert rev["noul"]["label_error"]["points"][0]["coverage"] == 1.0


def test_rubric_id_and_per_rubric_ordinal_reliability():
    a = ["Level 2: hi", "Level 0: lo", "Level 1: mid"]
    a_perm = ["Level 0: lo", "Level 1: mid", "Level 2: hi"]
    b = ["Level 0: low", "Level 1: high"]
    assert ce.rubric_id(a) == ce.rubric_id(a_perm)
    assert ce.rubric_id(a) != ce.rubric_id(b)
    assert ce.rubric_id(a).startswith("L3-")
    assert ce.rubric_id(b).startswith("L2-")

    plan = {
        "s1": _plan_item("s1", "score", a, 0),
        "s2": _plan_item("s2", "score", a_perm, 2),
        "s3": _plan_item("s3", "score", b, 0),
    }
    recs = [
        _score_rec("s1", a, 0, [0.0, 0.0, 3.0]),  # correct level 2, overconfident
        _score_rec("s2", a_perm, 2, [1.0, 0.0, 2.0]),  # option 2 is Level 2, correct
        _score_rec("s3", b, 0, [0.0, 2.0]),  # wrong level, confident
    ]
    out = ce.per_rubric_ordinal_reliability(recs, plan, bins=5)
    assert out["n"] == 3
    assert out["n_rubric_groups"] == 2
    assert out["n_singleton_rubric_groups"] == 1
    rid_a = ce.rubric_id(a)
    grp = out["by_rubric"][rid_a]
    assert grp["n"] == 2
    assert grp["level_count"] == 3
    assert grp["descriptive_only"] is False
    assert 0.0 <= grp["threshold_avg_ece"] <= 1.0
    assert set(grp["per_threshold"]) == {0, 1}
    assert grp["expected_level_reliability"]["n"] == 2
    assert "mean_expected_level" in grp["expected_level_reliability"]
    assert out["by_rubric"][ce.rubric_id(b)]["descriptive_only"] is True
    assert set(out["by_level_count"]) == {"2", "3"}
    assert out["by_level_count"]["3"]["n"] == 2
    assert out["by_level_count"]["2"]["n"] == 1
    # no score rows is an explicit empty block
    empty = ce.per_rubric_ordinal_reliability([_choice_rec("c", ["a", "b"], 0, [1, 0])], {"c": _plan_item("c", "choice", ["a", "b"], 0)})
    assert empty["n"] == 0 and empty["by_rubric"] == {}


def test_subset_spec_deterministic_and_keeps_gold():
    item = {"id": "c1", "state": "s", "instr": "q", "q_type": "choice",
            "texts": ["o0", "o1", "o2", "o3", "o4"], "gold": 3}
    spec = ce.subset_spec(item, 3, seed=0)
    assert spec is not None
    assert spec["indices"] == sorted(spec["indices"])
    assert len(spec["indices"]) == 3
    assert 3 in spec["indices"]
    assert spec["item"]["texts"] == [item["texts"][i] for i in spec["indices"]]
    assert spec["item"]["gold"] == spec["indices"].index(3)
    assert spec["item"]["texts"][spec["item"]["gold"]] == "o3"
    assert spec["indices"] == ce.subset_spec(item, 3, seed=0)["indices"]
    # different seed or different k can change the sample
    assert ce.subset_spec(item, 3, seed=1)["indices"] != spec["indices"] or ce.subset_spec(item, 4, seed=0)["indices"] != spec["indices"]
    assert ce.subset_spec(item, 5, seed=0) is None
    assert ce.subset_spec(item, 6, seed=0) is None
    with pytest.raises(ValueError):
        ce.subset_spec(item, 1)


class _FakeScorer:
    """Returns logits depending on text length and current candidate count."""

    def __init__(self):
        self.calls = []

    def scores(self, item, order, grad=False):
        self.calls.append((item["id"], tuple(item["texts"]), tuple(order)))
        k = len(item["texts"])
        return [float(len(t) * k) for t in item["texts"]]


def test_evaluate_choice_cross_k_aggregates_and_skips():
    items = [
        {"id": "c2", "state": "s", "instr": "q", "q_type": "choice",
         "texts": ["aa", "bbb", "cccc", "ddddd", "eeeeee"], "gold": 2},
        {"id": "c1", "state": "s", "instr": "q", "q_type": "choice",
         "texts": ["a", "bb", "ccc"], "gold": 0},  # natural K=3 <= k_sub=3: skipped
        {"id": "n1", "state": "s", "instr": "q", "q_type": "noul",
         "texts": ["no", "yes"], "gold": 1},
    ]
    scorer = _FakeScorer()
    out = ce.evaluate_choice_cross_k(scorer, items, [3, 5], seed=0, n_boot=50)
    assert out["n_choice_items"] == 2
    assert out["natural_k_values"] == [3, 5]
    s3 = out["subsets"]["3"]
    assert s3["n_compared"] == 1
    assert s3["n_skipped_natural_k_le_subset"] == 1
    assert s3["mean_total_variation"] > 0.0
    assert len(s3["total_variation_ci95"]) == 2
    assert len(s3["delta_nll_ci95"]) == 2
    assert s3["mean_delta_nll"] == pytest.approx(
        s3["mean_nll_subset"] - s3["mean_nll_full_restricted"]
    )
    s5 = out["subsets"]["5"]
    assert s5["n_compared"] == 0
    assert s5["n_skipped_natural_k_le_subset"] == 2
    assert s5["mean_total_variation"] is None
    assert s5["total_variation_ci95"] is None
    # the scorer saw only choice items: full for c1 and c2 plus one subset for c2
    assert {c[0] for c in scorer.calls} == {"c1", "c2"}
    # empty inputs are explicit
    empty = ce.evaluate_choice_cross_k(scorer, [items[2]], [3])
    assert empty["subsets"] == {}
    assert "no choice items" in empty["note"]


def test_evaluate_choice_cross_k_additive_scorer_is_set_invariant():
    # Additive text-only scores: full distribution restricted to a subset
    # equals softmax of the subset scores, so TV and delta NLL are zero.
    def additive(item, order):
        return [float(len(t)) for t in item["texts"]]

    items = [
        {"id": "c1", "state": "s", "instr": "q", "q_type": "choice",
         "texts": ["a", "bbb", "ccccc", "ddddddd"], "gold": 1},
    ]
    out = ce.evaluate_choice_cross_k(additive, items, [2, 3], seed=2, n_boot=10)
    for k in ("2", "3"):
        s = out["subsets"][k]
        assert s["n_compared"] == 1
        assert s["mean_total_variation"] == pytest.approx(0.0, abs=1e-12)
        assert s["mean_delta_nll"] == pytest.approx(0.0, abs=1e-12)


def test_summarize_evaluation_wires_checks_and_explicit_counts():
    plan = {
        "n1": _plan_item("n1", "noul", ["no", "yes"], 1),
        "c1": _plan_item("c1", "choice", ["a", "b", "c"], 0),
        "c2": _plan_item("c2", "choice", ["a", "b", "c"], 2),
        "cdup": _plan_item("cdup", "choice", ["same", "same", "other"], 0),
        "s1": _plan_item("s1", "score", ["Level 2: hi", "Level 0: lo", "Level 1: mid"], 0),
        "s2": _plan_item("s2", "score", ["Level 0: lo", "Level 1: mid", "Level 2: hi"], 2),
        "s3": _plan_item("s3", "score", ["Level 0: low", "Level 1: high"], 1),
    }
    recs = [
        _noul_rec("n1", 1, [0.0, 2.0]),
        _choice_rec("c1", ["a", "b", "c"], 0, [3.0, 0.0, 0.0]),
        _choice_rec("c2", ["a", "b", "c"], 2, [0.0, 0.0, 2.0]),
        _choice_rec("cdup", ["same", "same", "other"], 0, [1.0, 2.0, 0.0]),
        _score_rec("s1", ["Level 2: hi", "Level 0: lo", "Level 1: mid"], 0, [3.0, 0.0, 1.0]),
        _score_rec("s2", ["Level 0: lo", "Level 1: mid", "Level 2: hi"], 2, [0.0, 1.0, 2.0]),
        _score_rec("s3", ["Level 0: low", "Level 1: high"], 1, [0.0, 2.0]),
    ]
    cross_k = {"subsets": {"2": {"k_subset": 2, "n_compared": 2}}}
    summary = ce.summarize_evaluation(
        recs,
        plan,
        scope="unit-test",
        plan_counts={"masked_answerable_false": 2, "split_field": "internal_split"},
        extra_excluded_ids=["c2"],
        cross_k_invariance=cross_k,
    )
    # legacy top-level keys preserved
    assert summary["scope"] == "unit-test"
    assert summary["contract_version"] == osem.CONTRACT_VERSION
    assert summary["n_items"] == len(recs)
    assert summary["n_primary_items"] == len(recs) - 2  # cdup duplicate + c2 explicit
    assert "mixed_diagnostic" in summary
    assert "all" not in summary
    # primary per-task metrics exclude cdup and c2
    assert summary["per_task"]["choice"]["n"] == 1
    assert summary["per_task"]["noul"]["n"] == 1
    assert summary["per_task"]["score"]["n"] == 3
    # explicit counts
    counts = summary["counts"]
    assert counts["masked_answerable_false"] == 2
    assert counts["excluded_ids"] == ["c2", "cdup"]
    assert counts["excluded_reasons"]["duplicate_option_text"] == ["cdup"]
    assert counts["excluded_reasons"]["explicit_ids"] == ["c2"]
    assert counts["per_task_primary"] == {"noul": 1, "choice": 1, "score": 3}
    assert counts["per_task_excluded"] == {"choice": 2}
    assert counts["plan"]["split_field"] == "internal_split"
    # contract_checks wiring
    ck = summary["contract_checks"]
    assert ck["contract_version"] == checks.CONTRACT_VERSION
    assert set(ck["risk_coverage"]) == {"noul", "choice", "score"}
    assert "expected_level_mae" in ck["risk_coverage"]["score"]
    assert ck["score_ordinal_reliability"]["n"] == 3
    assert set(ck["score_ordinal_reliability"]["by_level_count"]) == {"2", "3"}
    assert ck["choice_cross_k_invariance"] == cross_k
    # excluded sensitivity includes all rows when something is excluded
    sens = summary["excluded_sensitivity"]["per_task"]
    assert sens["choice"]["n"] == 3
    assert summary["excluded_sensitivity"]["n_items"] == len(recs)
    # JSON-serialisable
    json.dumps(summary)

    # no exclusions: counts explicit and no sensitivity block
    base = ce.summarize_evaluation(
        [_noul_rec("n1", 1, [0.0, 2.0])],
        {"n1": _plan_item("n1", "noul", ["no", "yes"], 1)},
        scope="unit-test",
    )
    assert base["counts"]["excluded_ids"] == []
    assert base["counts"]["masked_answerable_false"] == 0
    assert "excluded_sensitivity" not in base
    assert base["contract_checks"]["choice_cross_k_invariance"] is None


def test_bootstrap_ci_deterministic_and_bounds():
    ci1 = ce._bootstrap_ci([0.0, 1.0, 2.0], 100, 0)
    ci2 = ce._bootstrap_ci([0.0, 1.0, 2.0], 100, 0)
    assert ci1 == ci2
    assert ci1[0] <= 1.0 <= ci1[1]
    assert ce._bootstrap_ci([], 10, 0) is None
    assert ce._bootstrap_ci([0.25], 10, 0) == [0.25, 0.25]


def test_cross_k_vacuous_subset_sizes_are_flagged():
    items = [
        {
            "id": f"c{i}",
            "q_type": "choice",
            "instr": "q",
            "state": "s",
            "texts": [f"opt {i}-{j}" for j in range(4 if i < 2 else 5)],
            "gold": 0,
            "source": "unit",
            "split": "eval",
        }
        for i in range(4)
    ]

    def scorer(it, order):
        return [0.1 * j for j in range(len(it["texts"]))]

    res = ce.evaluate_choice_cross_k(scorer, items, [32, 64, 128, 256], n_boot=5)
    assert res["vacuous_subsets"] == [32, 64, 128, 256]
    assert "warning" in res and "n_compared=0" in res["warning"]
    for v in res["subsets"].values():
        assert v["n_compared"] == 0 and v["vacuous"] is True
        assert v["status"] == "vacuous_no_natural_k_gt_subset"
