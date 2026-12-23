"""R5 v3 inference-only raw prediction/eval artifacts and script contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import rq1_r5_eval_predictions as predict
from scripts import rq1_r5_raw_metrics as metrics

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/calibration/rq1_raw_eval"
PRED = OUT / "r5_v3_eval_predictions.jsonl"
PROV = OUT / "r5_v3_eval_provenance.json"
RAW = OUT / "r5_v3_raw_metrics.json"
RESULT = OUT / "r5_v3_raw_eval_result.json"
BOOT = OUT / "bootstrap.json"
PLAN_SHA = "25ea167ce6936ff4ea952475ad5475ab16fafb8e590cdf0013d7d6242dd10ed2"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_prediction_artifact_hash_and_provenance():
    prov = json.loads(PROV.read_text(encoding="utf-8"))
    assert _sha(PRED) == prov["predictions_sha256"]
    assert prov["plan_sha256"] == PLAN_SHA
    assert prov["n_items"] == 11229
    assert prov["n_prompts"] == 23043
    assert prov["calibration_stage"] == "raw predictions only; no fit/apply"
    assert prov["model"] == "Qwen/Qwen3-Reranker-0.6B"
    assert prov["revision"] == "e61197ed45024b0ed8a2d74b80b4d909f1255473"
    assert prov["device"] == "cuda:0"
    assert prov["dtype"] == "bfloat16"
    assert prov["code_commit"] == "196cd548"
    assert prov["elapsed_s"] > 0


def test_prediction_rows_match_plan_contract():
    preds = [json.loads(line) for line in PRED.read_text().splitlines() if line.strip()]
    assert len(preds) == 11229
    by_task = {task: 0 for task in ("noul", "choice", "score")}
    for pred in preds:
        by_task[pred["q_type"]] += 1
        assert pred["k"] == len(pred["scores"]) == len(pred["scores_rev"])
        assert pred["scores"] == pred["scores_rev"]
    assert by_task == {"noul": 7828, "choice": 2232, "score": 1169}


def test_raw_metrics_match_independent_recompute():
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    assert raw["schema"] == "krino.rq1_r5_raw_eval/1"
    assert raw["n_items"] == raw["n_predictions"] == 11229
    assert raw["counts"]["n_primary"] == 11229
    assert raw["counts"]["n_excluded_predictions"] == 0
    expected = {
        "noul": ("acc", 0.5072815533980582, "nll_bernoulli", 0.8386382160740642),
        "choice": ("acc", 0.31810035842293904, "nll_categorical", 1.5886885961121964),
        "score": ("rps", 0.21518233006354393, "level_mae", 1.0925727013333593),
    }
    for task, (metric, value, nll_key, nll) in expected.items():
        assert raw["per_task"][task][metric] == value
        assert raw["per_task"][task][nll_key] == nll
    assert raw["per_task"]["choice"]["flip_canon_vs_rev"] == 0.0
    assert raw["per_task"]["noul"]["flip_canon_vs_rev"] == 0.0


def test_result_artifact_binds_metrics_uncertainty_and_limits():
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    assert result["schema"] == "krino.rq1_r5_raw_eval_result/1"
    assert result["status"] == "RAW_PREDICTIONS_AND_METRICS_COMPLETE_NO_CALIBRATION"
    assert result["plan"]["eval_sha256"] == PLAN_SHA
    assert result["artifacts"]["predictions_sha256"] == _sha(PRED)
    assert result["artifacts"]["raw_metrics_sha256"] == _sha(RAW)
    assert result["artifacts"]["provenance_sha256"] == _sha(PROV)
    assert result["raw_metrics"]["noul"]["n"] == 7828
    assert result["raw_metrics"]["choice"]["n"] == 2232
    assert result["raw_metrics"]["score"]["n"] == 1169
    assert result["provenance"]["calibration_stage"].startswith("raw predictions only")
    assert "operator_key" in result["provenance"]
    assert any("no calibrated" in x.lower() for x in result["limitations"])
    assert result["uncertainty"]["item_bootstrap"]["resamples"] == 2000


def test_prompt_builder_uses_plan_bytes_and_gold(tmp_path):
    plan = tmp_path / "toy.jsonl"
    recs = [
        {
            "row_id": "r-choice",
            "split": "eval",
            "q_type": "choice",
            "prefix": "State: s\nQuestion: q\n",
            "suffix": "Option: a\nDoes this option correctly answer the question? Answer:",
            "option_index": 0,
            "label": 0,
            "answerable": True,
        },
        {
            "row_id": "r-choice",
            "split": "eval",
            "q_type": "choice",
            "prefix": "State: s\nQuestion: q\n",
            "suffix": "Option: b\nDoes this option correctly answer the question? Answer:",
            "option_index": 1,
            "label": 1,
            "answerable": True,
        },
        {
            "row_id": "r-noul",
            "split": "eval",
            "q_type": "noul",
            "suffix": "State: s\nQuestion: q\nAnswer:",
            "option_index": 0,
            "label": 1,
            "answerable": True,
        },
    ]
    plan.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    items = predict.build_prompts_from_plan(plan.read_bytes(), "eval")
    assert [item["id"] for item in items] == ["r-choice", "r-noul"]
    assert items[0]["prompts"] == [r["prefix"] + r["suffix"] for r in recs[:2]]
    assert items[0]["gold"] == 1
    assert items[1]["prompts"] == [recs[2]["suffix"]]
    assert items[1]["gold"] == 1


def test_raw_metrics_builder_matches_committed(tmp_path):
    # The full plan bytes are host-only; the committed metrics are checked
    # against the independent recompute values recorded in this test.
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    independent = {
        "choice": {"acc": 0.31810035842293904, "nll": 1.5886885961121961},
        "noul": {"acc": 0.5072815533980582, "nll": 0.8386382160740644},
        "score": {"rps": 0.21518233006354393, "level_mae": 1.0925727013333593},
    }
    assert abs(raw["per_task"]["choice"]["acc"] - independent["choice"]["acc"]) < 1e-15
    assert (
        abs(raw["per_task"]["choice"]["nll_categorical"] - independent["choice"]["nll"])
        < 1e-12
    )
    assert (
        abs(raw["per_task"]["noul"]["nll_bernoulli"] - independent["noul"]["nll"])
        < 1e-12
    )
    assert abs(raw["per_task"]["score"]["rps"] - independent["score"]["rps"]) < 1e-15
    assert (
        abs(raw["per_task"]["score"]["level_mae"] - independent["score"]["level_mae"])
        < 1e-15
    )
    assert callable(metrics.build_report)


def test_result_raw_metrics_match_raw_metrics_file():
    """Bounded result must not drift from the full raw metrics artifact."""
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    pairs = [
        ("noul", "accuracy", "acc"),
        ("noul", "nll_bernoulli", "nll_bernoulli"),
        ("noul", "brier_bernoulli", "brier_bernoulli"),
        ("noul", "ece_bernoulli", "ece_bernoulli"),
        ("choice", "accuracy", "acc"),
        ("choice", "nll_categorical", "nll_categorical"),
        ("choice", "brier_categorical", "brier_categorical"),
        ("choice", "ece_top1", "ece_top1"),
        ("score", "rps", "rps"),
        ("score", "level_mae", "level_mae"),
        ("score", "nll_level", "nll_level"),
        ("score", "brier_levels", "brier_levels"),
        ("score", "ece_level", "ece_level"),
    ]
    for task, result_key, raw_key in pairs:
        assert result["raw_metrics"][task][result_key] == raw["per_task"][task][raw_key]
    assert (
        result["uncertainty"]["item_bootstrap"]["metrics"]
        == json.loads(BOOT.read_text(encoding="utf-8"))["metrics"]
    )
    assert (
        result["uncertainty"]["risk_coverage"]["choice_aurc"]
        == raw["contract_checks"]["risk_coverage"]["choice"]["label_error"]["aurc"]
    )
    assert (
        result["uncertainty"]["score_ordinal_reliability"]["n_rubric_groups"]
        == raw["contract_checks"]["score_ordinal_reliability"]["n_rubric_groups"]
    )


def test_independent_verification_artifact_binds_hashes():
    audit = json.loads(
        (
            ROOT / "experiments/rq1_r5_raw_eval_independent_verify_2026-12-23.json"
        ).read_text(encoding="utf-8")
    )
    assert audit["schema"] == "krino.rq1_r5_raw_eval_independent_verify/1"
    assert audit["artifacts"]["predictions_sha256"] == _sha(PRED)
    assert audit["artifacts"]["raw_metrics_sha256"] == _sha(RAW)
    assert "0 errors" in audit["checks"]["prompt_reconstruction"]
    assert "8.88e-16" in audit["checks"]["raw_metric_recompute"]
    assert audit["verdict"].startswith("Raw predictions and metrics")


def test_verification_artifact_hashes_match_files():
    audit = json.loads(
        (
            ROOT / "experiments/rq1_r5_raw_eval_independent_verify_2026-12-23.json"
        ).read_text(encoding="utf-8")
    )
    assert audit["artifacts"]["bootstrap_sha256"] == _sha(BOOT)
    assert audit["artifacts"]["result_sha256"] == _sha(RESULT)
    assert audit["artifacts"]["provenance_sha256"] == _sha(PROV)
    assert audit["head"] == "5059da59a1809ce07a313a35e2d0a1dcf48a0c9c"


def test_verification_test_count_is_not_stale():
    """The verify artifact's recorded test count must not exceed this file's."""
    audit = json.loads(
        (
            ROOT / "experiments/rq1_r5_raw_eval_independent_verify_2026-12-23.json"
        ).read_text(encoding="utf-8")
    )
    import ast

    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    count = sum(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
        for node in tree.body
    )
    recorded = audit["checks"]["test_counts"]["minimum_passing_tests"]
    # The verify artifact records a point-in-time minimum; the file may grow.
    assert 1 <= recorded <= count
    assert "not repo-verifiable" in audit["checks"]["host_state_claims"]


def test_result_per_rubric_reliability_matches_raw_metrics():
    """Per-rubric ordinal reliability must not be collapsed to the pooled L5 row."""
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    by_rubric = result["uncertainty"]["score_ordinal_reliability"]["by_rubric"]
    raw_rubric = raw["contract_checks"]["score_ordinal_reliability"]["by_rubric"]
    assert set(by_rubric) == set(raw_rubric)
    assert len(by_rubric) == 4
    for rid, entry in by_rubric.items():
        assert entry["threshold_avg_ece"] == raw_rubric[rid]["threshold_avg_ece"]
        assert (
            entry["expected_level_max_abs_bias"]
            == raw_rubric[rid]["expected_level_reliability"]["max_abs_bias"]
        )
        assert entry["n"] == raw_rubric[rid]["n"]
    assert by_rubric["L5-39107120257f"]["n"] == 294
    assert by_rubric["L5-7fa5fdbe28ff"]["n"] == 300
    assert by_rubric["L5-876dd7c086d7"]["n"] == 281
    assert by_rubric["L5-e7e3f188b67b"]["n"] == 294


def test_per_rubric_sources_are_plan_source_not_placeholder():
    """Regression: plan source must reach the contract checker."""
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    by_rubric = raw["contract_checks"]["score_ordinal_reliability"]["by_rubric"]
    assert all(entry["sources"] == ["synthetic"] for entry in by_rubric.values())
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    assert (
        "plan source"
        in result["uncertainty"]["score_ordinal_reliability"]["sources_note"]
    )
    assert (
        "descriptive_only"
        in result["uncertainty"]["score_ordinal_reliability"]["by_rubric"][
            "L5-39107120257f"
        ]["descriptive_only_note"]
    )


def test_regenerated_metrics_change_only_source_metadata():
    """Source plumbing must not change any raw metric value."""
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    before = json.loads(
        (ROOT / "tests/fixtures/r5_v3_raw_metrics_prefixed_source.json").read_text(
            encoding="utf-8"
        )
    )
    # Per-task metrics and risk coverage must be byte-identical to the pre-fix
    # artifact.  Only the per-rubric source metadata changes from "?" to the
    # plan source "synthetic".
    assert raw["per_task"] == before["per_task"]
    assert raw["contract_checks"]["risk_coverage"] == before["risk_coverage"]
    current_rubrics = raw["contract_checks"]["score_ordinal_reliability"]["by_rubric"]
    assert set(current_rubrics) == set(before["score_ordinal_reliability"])
    for rid, current in current_rubrics.items():
        old = before["score_ordinal_reliability"][rid]
        assert current["sources"] == ["synthetic"]
        for key in (
            "n",
            "level_count",
            "threshold_avg_ece",
            "expected_level_reliability",
        ):
            assert current[key] == old[key]
