"""Consistency tests for the leakage remediation ledger, evidence and exploratory whitelist."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "research"
LEDGER = R / "74-leakage-remediation-ledger.json"
EVIDENCE = R / "74-leakage-remediation-evidence.json"
AUDIT = R / "73-canonical-v2-leakage-gate.json"
WL_ROW = R / "74-clean-eval-whitelist-row.json.gz"
WL_CLUSTER = R / "74-clean-eval-whitelist-cluster-disjoint.json.gz"
OPTIONS = R / "74-abstention-options-evidence.json"
P2_SUBSET = R / "74-p2-sensitivity-subset-plan-a20k.json.gz"

pytestmark = pytest.mark.skipif(not LEDGER.exists(), reason="ledger not present")


def load(path: Path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ptr(doc, path: str):
    for key in path.split("."):
        doc = doc[key]
    return doc


@pytest.fixture(scope="module")
def ledger():
    return load(LEDGER)


def test_pins_match_files(ledger):
    assert ledger["base"]["audit_evidence_sha256"] == sha(AUDIT)
    assert ledger["base"]["evidence_sha256"] == sha(EVIDENCE)
    assert ledger["base"]["options_evidence_sha256"] == sha(OPTIONS)


def test_entries_are_well_formed(ledger):
    ids = [e["id"] for e in ledger["entries"]]
    assert len(ids) == len(set(ids))
    for e in ledger["entries"]:
        assert e["status"] in ledger["statuses"], e["id"]
        assert e["claim"] and e["method"], e["id"]
        if e["approval_required"]:
            assert e.get("proposed_action"), f"{e['id']} needs approval but states no action"


def test_every_cited_value_resolves_and_matches(ledger):
    audit, evidence, options = load(AUDIT), load(EVIDENCE), load(OPTIONS)
    for e in ledger["entries"]:
        if "audit_ref" in e:
            assert ptr(audit, e["audit_ref"]) == e["audit_value"], e["id"]
        if "reverified_ref" in e:
            doc = options if e.get("reverified_doc") == "options_evidence" else evidence
            assert ptr(doc, e["reverified_ref"]) == e["reverified_value"], e["id"]


def test_status_agrees_with_the_numbers(ledger):
    for e in ledger["entries"]:
        if "audit_value" in e and "reverified_value" in e:
            same = e["audit_value"] == e["reverified_value"]
            if e["status"] == "reproduced":
                assert same, e["id"]
            if e["status"] in {"refined", "refuted_as_stated"}:
                assert not same, e["id"]


def test_new_findings_and_open_items_have_evidence(ledger):
    for e in ledger["entries"]:
        if e["status"] in {"new_finding", "open_review", "adjudication_proposed"}:
            assert "reverified_ref" in e, e["id"]


def test_gate_pass_is_never_claimed_for_the_audited_configs():
    ev = load(EVIDENCE)
    assert ev["gate_exact_jaccard"]["verdict"] == "FAIL"
    assert ev["gate_exact_jaccard"]["near_dup_basis"] == "exact_char5_jaccard"


@pytest.mark.parametrize("path", [WL_ROW, WL_CLUSTER])
def test_whitelist_is_labelled_exploratory_and_self_consistent(path):
    wl = load(path)
    assert wl["status"] == "exploratory"
    assert "P2" in wl["use"] and "must not replace" in wl["use"]
    assert wl["gate_near_dup_basis"] == "exact_char5_jaccard"
    for name, spec in wl["sets"].items():
        assert spec["clean_rows"] == len(spec["clean_ids"]) <= spec["rows"], name
        assert spec["clean_ids_sha256"] == hashlib.sha256(
            "\n".join(sorted(spec["clean_ids"])).encode()).hexdigest(), name


def test_whitelist_excludes_every_exact_id_the_audit_listed():
    audit = load(AUDIT)
    wl = load(WL_ROW)
    cluster = load(WL_CLUSTER)
    keys = ("id_hit_ids", "identical_ids", "label_conflict_ids", "state_hit_ids")
    checked = 0
    for name, spec in wl["sets"].items():
        if name.startswith("source:"):
            continue
        for tname, res in audit["eval_sets"][name]["exact"].items():
            bad = {i for k in keys for i in res.get(k, [])}
            for version in (spec, cluster["sets"][name]):
                assert not (bad & set(version["clean_ids"])), (name, tname)
            checked += len(bad)
    src_bad = set()
    for res in audit["source_aggregate_28_files"]["exact"].values():
        src_bad |= {i for k in keys for i in res.get(k, [])}
    for name, spec in wl["sets"].items():
        if name.startswith("source:"):
            assert not (src_bad & set(spec["clean_ids"])), name
    assert checked > 1000, "the audit lists thousands of exact ids; checking none means the test is vacuous"


def test_cluster_disjoint_whitelist_is_a_subset_of_the_row_whitelist():
    row, cluster = load(WL_ROW), load(WL_CLUSTER)
    for name, spec in cluster["sets"].items():
        assert set(spec["clean_ids"]) <= set(row["sets"][name]["clean_ids"]), name


def test_whitelist_counts_match_the_evidence_summary():
    ev, row = load(EVIDENCE), load(WL_ROW)
    for name, spec in ev["whitelist"]["row"]["sets"].items():
        assert spec["clean_rows"] == row["sets"][name]["clean_rows"], name
        assert spec["clean_ids_sha256"] == row["sets"][name]["clean_ids_sha256"], name
    assert ev["recheck"]["row"]["verdict"] == "PASS"
    assert ev["recheck"]["cluster_disjoint"]["verdict"] == "PASS"


def test_whitelists_are_unchanged_by_the_options_review():
    """The earlier whitelist digests are pinned in the evidence file; this review must not move them."""
    ev = load(EVIDENCE)
    assert ev["artifacts"]["whitelist:row"]["sha256"] == "87abb0934203f48aa4b17f96af50914476c062219a88c7cd119dcd4dc38fa94f"
    assert ev["artifacts"]["whitelist:cluster_disjoint"]["sha256"] == "f182424a0ae85d2cbc71ffa32f3d4d11cae05ce891fcb9db345bffe4e9f26dd7"
    for path, key in ((WL_ROW, "87abb093"), (WL_CLUSTER, "f182424a")):
        assert hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest().startswith(key)


def test_option_numbers_are_internally_consistent():
    o = load(OPTIONS)["abstention_options"]
    for plan in ("plan_a20k", "evalplan_train"):
        a = o["option_a"][plan]
        for key in ("A0_drop_eval_ids", "A1_drop_instrument_clusters"):
            assert a[key]["dropped_rows"] + a[key]["retained_rows"] == a["usable_rows"], (plan, key)
            assert a[key]["dropped"]["rows"] == a[key]["dropped_rows"]
            assert sum(a[key]["retained"]["by_qtype"].values()) == a[key]["retained_rows"]
    b = o["option_b"]
    for name, res in b.items():
        assert res["selected_rows"] <= 2 * res["selected_pairs"], name
    # the point of the review: no reselection reaches the instrument's own row floor
    assert not b["B1_avoid_plan_a20k_clusters"]["meets_row_floor_with_existing_pairs"]
    assert not b["B2_avoid_both_plans_clusters"]["meets_row_floor_with_existing_pairs"]
    assert b["B1_avoid_plan_a20k_clusters"]["training_rows_in_selected_clusters_plan_a20k"] == 0
    assert b["B2_avoid_both_plans_clusters"]["training_rows_in_selected_clusters_evalplan_train"] == 0


def test_p2_sensitivity_subsets_match_evidence_and_exclude_audit_exact_hits():
    sub = load(P2_SUBSET)
    ev = load(OPTIONS)["flagged_review"]["p2"]
    audit = load(AUDIT)
    assert sub["status"] == "exploratory" and "primary population is unchanged" in sub["use"]
    for key, spec in (("exact_clean", "subset_exact_clean"),
                      ("clean_both", "subset_clean_both_methods_cluster_propagated")):
        assert len(sub[key]) == ev[spec]["rows"]
        assert hashlib.sha256("\n".join(sorted(sub[key])).encode()).hexdigest() == ev[spec]["ids_sha256"]
    assert set(sub["clean_both"]) <= set(sub["exact_clean"])
    res = audit["eval_sets"]["evalplan_val_nonsynthetic"]["exact"]["plan_a20k"]
    bad = {i for k in ("id_hit_ids", "identical_ids", "label_conflict_ids", "state_hit_ids") for i in res[k]}
    assert bad and not (bad & set(sub["exact_clean"]))


def test_open_items_with_recommendations_need_an_owner_action():
    entries = {e["id"]: e for e in load(LEDGER)["entries"]}
    for i in ("L36", "L37", "L42", "L43", "L46", "L48"):
        assert entries[i]["approval_required"] and entries[i]["proposed_action"], i
