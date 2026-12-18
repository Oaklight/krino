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


def test_entries_are_well_formed(ledger):
    ids = [e["id"] for e in ledger["entries"]]
    assert len(ids) == len(set(ids))
    for e in ledger["entries"]:
        assert e["status"] in ledger["statuses"], e["id"]
        assert e["claim"] and e["method"], e["id"]
        if e["approval_required"]:
            assert e.get("proposed_action"), f"{e['id']} needs approval but states no action"


def test_every_cited_value_resolves_and_matches(ledger):
    audit, evidence = load(AUDIT), load(EVIDENCE)
    for e in ledger["entries"]:
        if "audit_ref" in e:
            assert ptr(audit, e["audit_ref"]) == e["audit_value"], e["id"]
        if "reverified_ref" in e:
            assert ptr(evidence, e["reverified_ref"]) == e["reverified_value"], e["id"]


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
