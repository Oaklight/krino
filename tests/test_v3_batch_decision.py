"""Promote / Investigate / Reject on synthetic results, including the refusals."""

from __future__ import annotations

import copy
import json

import pytest

from model.evaluation.v3_batch.common import V3BatchError
from model.evaluation.v3_batch.decision import (
    FAIL,
    INVALID,
    INVESTIGATE,
    PASS,
    PROMOTE,
    REJECT,
    UNRESOLVED,
    Check,
    band_status,
    combine,
    gain_status,
    regression_status,
)
from model.evaluation.v3_batch.decision import decide as _decide
from model.evaluation.v3_batch.ingest import parse_predictions, parse_run_records
from model.evaluation.v3_batch.spec import Thresholds
from model.evaluation.v3_batch.stats import Interval
from tests.v3_batch_fixtures import (
    leakage_report,
    leakage_rows,
    make_manifest,
    prediction_rows,
    run_rows,
)


def decide(manifest, table, runs, **kw):
    """Decide with a clean, bound leakage report unless a test passes its own (or None)."""
    if "leakage_report" not in kw and manifest.get("registry_bound"):
        kw["leakage_report"] = leakage_report(manifest)
    return _decide(manifest, table, runs, **kw)


BASE = {"choice": 0.50, "noul": 0.50, "score": 0.50, "tool_api": 0.50}
SEEDS = (0, 1, 2)


def scenario(manifest, arm_acc, *, seeds=SEEDS, gpu=None, **kw):
    """Results for B0 plus the named arms (and their comparators when absent)."""
    plans = {a["arm_id"]: a for a in manifest["arms"]}
    acc = {"B0": BASE, **arm_acc}
    for arm in list(acc):
        comp = plans[arm]["comparator"]
        if comp and comp not in acc:
            acc[comp] = BASE
    rows, runs = [], []
    for arm, a in acc.items():
        for s in seeds:
            rows += prediction_rows(arm, s, acc=a, **kw.get(arm, {}))
        runs += run_rows(manifest, arm, seeds, gpu=(gpu or {}).get(arm, 100.0))
    table = parse_predictions(json.dumps(r) for r in rows)
    return table, parse_run_records(json.dumps(r) for r in runs)


def verdict(report, arm_id):
    return next(a for a in report["arms"] if a["arm_id"] == arm_id)


def status(entry, name):
    return next(c["status"] for c in entry["checks"] if c["name"] == name)


@pytest.fixture(scope="module")
def manifest():
    return make_manifest()[2]


def improved(task, to):
    return {**BASE, task: to}


def test_combine_rules_are_ordered_and_explicit():
    mk = lambda *s: [Check(f"c{i}", "gate", st, "") for i, st in enumerate(s)]
    assert combine(mk(PASS, PASS)) == PROMOTE
    assert combine(mk(PASS, UNRESOLVED)) == INVESTIGATE
    assert combine(mk(PASS, FAIL)) == REJECT
    assert combine(mk(FAIL, INVALID)) == INVESTIGATE  # unsound comparison beats a fail
    assert combine([]) == INVESTIGATE


def iv(delta, low, high):
    return Interval(delta, low, high, 0.95, {0: delta}, 10, 1, 100)


def test_status_helpers_by_interval_position():
    assert gain_status(iv(2, 1, 3), 1.0) == PASS
    assert gain_status(iv(0.5, 0.1, 0.9), 1.0) == FAIL  # supported but below the bar
    assert gain_status(iv(2, -1, 5), 1.0) == UNRESOLVED
    assert regression_status(iv(-5, -6, -4), 1.5) == FAIL
    assert regression_status(iv(0, -1, 1), 1.5) == PASS
    assert regression_status(iv(-1, -3, 1), 1.5) == UNRESOLVED
    assert band_status(iv(0.05, 0.02, 0.08), 0.01) == FAIL
    assert band_status(iv(0, -0.01, 0.005), 0.01) == PASS
    assert band_status(iv(0, -0.02, 0.05), 0.01) == UNRESOLVED


def test_clear_target_gain_with_clean_guardrails_promotes(manifest):
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.80)})
    report = decide(manifest, table, runs)
    entry = verdict(report, "B1-replace")
    assert entry["decision"] == PROMOTE, [
        c for c in entry["checks"] if c["status"] != PASS
    ]
    assert entry["reasons"] == []
    assert report["selection_split"] == "eval" and report["sealed_data_read"] is False


def test_every_candidate_is_reported_even_without_results(manifest):
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.80)})
    report = decide(manifest, table, runs)
    assert [a["arm_id"] for a in report["arms"]] == manifest["candidates"]
    empty = verdict(report, "B3-replace")
    assert empty["decision"] == INVESTIGATE and "runs_complete" in empty["reasons"]
    assert sum(report["summary"].values()) == 10


def test_supported_regression_in_a_non_target_task_rejects(manifest):
    acc = {**improved("choice", 0.80), "noul": 0.20}
    table, runs = scenario(manifest, {"B1-replace": acc})
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert entry["decision"] == REJECT
    assert "guard_task:noul" in entry["reasons"]
    assert status(entry, "target_gain") == PASS  # a gain does not buy back a regression


def test_no_effect_is_a_futility_reject_not_a_silent_pass(manifest):
    table, runs = scenario(manifest, {"B2-replace": dict(BASE)})
    entry = verdict(decide(manifest, table, runs), "B2-replace")
    assert status(entry, "target_gain") == FAIL
    assert entry["decision"] == REJECT


def test_noisy_small_gain_is_investigate(manifest):
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.52)})
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert status(entry, "target_gain") == UNRESOLVED
    assert entry["decision"] == INVESTIGATE


def test_two_seeds_cannot_promote(manifest):
    table, runs = scenario(
        manifest, {"B1-replace": improved("choice", 0.80)}, seeds=(0, 1)
    )
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert entry["decision"] == INVESTIGATE and "runs_complete" in entry["reasons"]


def test_budget_mismatch_makes_the_comparison_invalid(manifest):
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.80)})
    key = ("B1-replace", 1)
    bad = copy.copy(runs[key])
    object.__setattr__(bad, "tokens_seen", int(bad.tokens_seen * 1.2))
    runs = {**runs, key: bad}
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert entry["decision"] == INVESTIGATE and "budget_matched" in entry["reasons"]


def test_run_under_a_different_manifest_is_invalid(manifest):
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.80)})
    bad = copy.copy(runs[("B0", 0)])
    object.__setattr__(bad, "manifest_sha256", "0" * 64)
    runs = {**runs, ("B0", 0): bad}
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert entry["decision"] == INVESTIGATE and "budget_matched" in entry["reasons"]


def test_unbound_manifest_cannot_promote():
    manifest = make_manifest(bound=False)[2]
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.80)})
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert entry["decision"] == INVESTIGATE
    assert (
        "registry_bound" in entry["reasons"] and "data_sufficiency" in entry["reasons"]
    )


def test_threshold_override_cannot_promote(manifest):
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.80)})
    report = decide(
        manifest, table, runs, thresholds=Thresholds(promote_min_delta_pp=0.1)
    )
    entry = verdict(report, "B1-replace")
    assert report["thresholds_overridden"] is True
    assert (
        entry["decision"] == INVESTIGATE
        and "thresholds_match_manifest" in entry["reasons"]
    )
    assert decide(manifest, table, runs)["thresholds_overridden"] is False


def test_edited_manifest_is_refused(manifest):
    table, runs = scenario(manifest, {})
    edited = copy.deepcopy(manifest)
    edited["spec"]["thresholds"]["promote_min_delta_pp"] = 0.0
    with pytest.raises(V3BatchError):
        decide(edited, table, runs)


def test_calibration_regression_blocks_promotion(manifest):
    table, runs = scenario(
        manifest,
        {"B1-replace": improved("choice", 0.80)},
        **{"B1-replace": {"conf": 0.99}, "B0": {"conf": 0.55}},
    )
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert status(entry, "calibration_ece") == FAIL and entry["decision"] == REJECT


def test_permutation_fragility_blocks_promotion(manifest):
    table, runs = scenario(
        manifest,
        {"B1-replace": improved("choice", 0.80)},
        **{"B1-replace": {"perm_acc": 0.30}},
    )
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert (
        status(entry, "permutation_robustness") == FAIL and entry["decision"] == REJECT
    )


def test_missing_permutation_rows_are_invalid(manifest):
    table, runs = scenario(
        manifest,
        {"B1-replace": improved("choice", 0.80)},
        **{"B1-replace": {"perms": ("reverse",)}},
    )
    entry = verdict(decide(manifest, table, runs), "B1-replace")
    assert (
        status(entry, "permutations_complete") == INVALID
        and entry["decision"] == INVESTIGATE
    )


def test_cost_overrun_is_blocking_by_default_and_configurable(manifest):
    table, runs = scenario(
        manifest, {"B1-replace": improved("choice", 0.80)}, gpu={"B1-replace": 150.0}
    )
    assert verdict(decide(manifest, table, runs), "B1-replace")["decision"] == REJECT
    spec_doc = copy.deepcopy(manifest["spec"])
    spec_doc["thresholds"]["cost_blocking"] = False
    from tests.v3_batch_fixtures import spec_doc as _sd

    doc = _sd()
    doc["thresholds"] = {"cost_blocking": False}
    m2 = make_manifest(doc=doc)[2]
    table, runs = scenario(
        m2, {"B1-replace": improved("choice", 0.80)}, gpu={"B1-replace": 150.0}
    )
    entry = verdict(decide(m2, table, runs), "B1-replace")
    assert status(entry, "cost") == UNRESOLVED and entry["decision"] == INVESTIGATE


def test_expansion_is_judged_against_the_matched_compute_control(manifest):
    # Both the expansion and its repeat-B0 control improved over B0: pure compute.
    ctrl = next(a["comparator"] for a in manifest["arms"] if a["arm_id"] == "B1-expand")
    boosted = improved("choice", 0.80)
    table, runs = scenario(manifest, {"B1-expand": boosted, ctrl: boosted})
    entry = verdict(decide(manifest, table, runs), "B1-expand")
    assert entry["comparator"] == ctrl
    assert status(entry, "target_gain") == FAIL and entry["decision"] == REJECT
    assert entry["vs_baseline_total_effect"]["delta"] > 10  # vs B0 it looks great
    # With a control that did not improve, the same arm is a real gain.
    table, runs = scenario(manifest, {"B1-expand": boosted})
    assert verdict(decide(manifest, table, runs), "B1-expand")["decision"] == PROMOTE


def test_tool_batch_targets_the_tool_slice_and_does_not_move_the_task_macro(manifest):
    table, runs = scenario(manifest, {"B4-replace": improved("tool_api", 0.85)})
    entry = verdict(decide(manifest, table, runs), "B4-replace")
    assert entry["decision"] == PROMOTE
    assert abs(entry["metrics_vs_comparator"]["macro_cc"]["delta"]) < 1e-9


def test_combined_arm_reports_interaction_but_decides_on_its_own_checks(manifest):
    acc = {t: 0.75 for t in ("choice", "noul", "score", "tool_api")}
    table, runs = scenario(manifest, {"B5-replace": acc})
    entry = verdict(decide(manifest, table, runs), "B5-replace")
    assert entry["target_metric"] == "macro" and entry["decision"] == PROMOTE


def test_multiplicity_widens_the_interval(manifest):
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.80)})
    report = decide(manifest, table, runs)
    assert report["family_size"] == 10 and report["interval_level"] == pytest.approx(
        0.995
    )
    none = decide(manifest, table, runs, thresholds=Thresholds(multiplicity="none"))
    assert none["family_size"] == 1 and none["interval_level"] == pytest.approx(0.95)


def test_unexpected_arms_in_results_are_surfaced(manifest):
    table, runs = scenario(manifest, {"B1-replace": improved("choice", 0.80)})
    rows = prediction_rows("rogue", 0, acc=BASE)
    extra = parse_predictions(json.dumps(r) for r in rows)
    table.runs.update(extra.runs)
    assert decide(manifest, table, runs)["unexpected_arms_in_results"] == ["rogue"]


# --- independent leakage gate is a precondition of every Promote -------------------


def _good(manifest):
    return scenario(manifest, {"B1-replace": improved("choice", 0.80)})


def test_no_leakage_report_means_no_promote(manifest):
    table, runs = _good(manifest)
    report = decide(manifest, table, runs, leakage_report=None)
    assert report["leakage_gate"]["status"] == "unusable"
    assert all(a["decision"] == INVESTIGATE for a in report["arms"])
    assert "leakage_gate" in verdict(report, "B1-replace")["reasons"]


def test_failing_leakage_gate_blocks_promote_and_says_why(manifest):
    table, runs = _good(manifest)
    rows = leakage_rows() + [
        {
            **leakage_rows()[0],
            "row_id": "stsb-test-00001",
            "pool": "eval",
            "split": "eval",
            "batch": "",
            "cluster_id": "c-s",
            "text": "a distinct sentence pair about weather today in the city",
            "item_sha256": "",
        }
    ]
    bad = leakage_report(manifest, rows)
    assert bad["result"] == "FAIL"
    report = decide(manifest, table, runs, leakage_report=bad)
    entry = verdict(report, "B1-replace")
    assert entry["decision"] == INVESTIGATE and "leakage_gate" in entry["reasons"]
    assert any("gate result is FAIL" in p for p in report["leakage_gate"]["problems"])


def test_leakage_report_bound_to_another_registry_is_refused(manifest):
    table, runs = _good(manifest)
    other = leakage_report(
        manifest,
        binding={
            "registry_sha256": "0" * 64,
            "dev_set_sha256": manifest["spec"]["evaluation"]["dev_set"]["sha256"],
        },
    )
    report = decide(manifest, table, runs, leakage_report=other)
    assert any("registry_sha256" in p for p in report["leakage_gate"]["problems"])
    assert verdict(report, "B1-replace")["decision"] == INVESTIGATE


def test_leakage_rows_that_do_not_hash_to_the_registry_batch_are_refused(manifest):
    table, runs = _good(manifest)
    rows = leakage_rows()
    rows[0] = {
        **rows[0],
        "row_id": "B0-row-swapped",
    }  # a row the registry never exported
    report = decide(
        manifest, table, runs, leakage_report=leakage_report(manifest, rows)
    )
    assert any(
        "batch B0" in p and "registry says" in p
        for p in report["leakage_gate"]["problems"]
    )


def test_rows_without_item_hashes_cannot_be_tied_to_the_registry(manifest):
    table, runs = _good(manifest)
    rows = leakage_rows()
    rows[0] = {k: v for k, v in rows[0].items() if k != "item_sha256"}
    report = decide(
        manifest, table, runs, leakage_report=leakage_report(manifest, rows)
    )
    assert any(
        "no recomputed content hash for batch B0" in p
        for p in report["leakage_gate"]["problems"]
    )


def test_report_with_no_eval_rows_is_refused(manifest):
    table, runs = _good(manifest)
    rows = [r for r in leakage_rows() if r["pool"] == "train"]
    assert (
        decide(manifest, table, runs, leakage_report=leakage_report(manifest, rows))[
            "leakage_gate"
        ]["status"]
        == "unusable"
    )


def test_clean_bound_report_is_recorded_in_the_decision(manifest):
    table, runs = _good(manifest)
    good = leakage_report(manifest)
    report = decide(manifest, table, runs, leakage_report=good)
    assert report["leakage_gate"] == {
        "status": "bound_pass",
        "problems": [],
        "report_sha256": good["report_sha256"],
    }
    assert verdict(report, "B1-replace")["decision"] == PROMOTE
