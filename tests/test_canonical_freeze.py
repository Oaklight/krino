"""Consistency checks for the frozen canonical artifacts and held-out metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(rel: str):
    return json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))


def test_freeze_manifest_is_complete_and_matches_freeze_state():
    manifest = _load("data/canonical_freeze_manifest.json")
    freeze = _load("data/canonical.freeze.json")
    assert manifest["schema_version"] == 1
    assert manifest["state"] == "frozen"
    assert manifest["verified"] is True
    assert manifest["unresolved"] == []
    for key in (
        "canonical_sha256",
        "split_variant",
        "split_decision",
        "plan_sha256",
        "eval_plan_sha256",
        "plan_rows",
        "plan_train_rows",
        "eval_plan_val_rows",
        "plan_split_field",
        "noul_gold",
    ):
        assert manifest.get(key), key
    assert len(manifest["canonical_sha256"]) == 64
    assert len(manifest["plan_sha256"]) == 64
    assert len(manifest["eval_plan_sha256"]) == 64
    assert manifest["plan_rows"] == 20000
    assert manifest["plan_train_rows"] == 19392
    assert manifest["eval_plan_val_rows"] == 9923
    assert manifest["plan_split_field"] == "internal_split"
    assert manifest["noul_gold"] == "role"
    assert manifest["split_variant"] == "published_v1_split"
    assert manifest["canonical_sha256"] == freeze["canonical_v2"]["sha256"]
    assert manifest["canonical_v1_sha256"] == freeze["canonical_v1"]["sha256"]
    pin = (REPO_ROOT / "data/canonical_corpus.sha256").read_text().split()[0]
    assert pin == manifest["canonical_v1_sha256"]
    plan_hashes = {plan["sha256"] for plan in _load("research/50-plans.json")["plans"]}
    assert manifest["plan_sha256"] in plan_hashes
    assert manifest["eval_plan_sha256"] in plan_hashes


def test_migration_map_is_split_only_and_counts_match():
    migration = _load("research/66-canonical-migration-map.json")
    assert migration["schema"] == "krino-canonical-migration-map/v1"
    assert migration["canonical_v1"]["sha256"] == (
        "8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6"
    )
    assert migration["canonical_v2"]["sha256"] == (
        "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
    )
    assert migration["canonical_v2"]["archived_variants"][0]["sha256"] == (
        "768c4e537092f9f27bde67d20344ed5a4ee765ee23c7fbc3e15a34147c61a6c7"
    )
    v1 = migration["v1_split_drift"]
    v2 = migration["v2_split_drift"]
    assert v1["rows"] == 591 and len(v1["rows_detail"]) == 591
    assert v1["removed_by_v2"] == 26 and len(v1["removed_ids"]) == 26
    assert v2["rows"] == 565 and len(v2["rows_detail"]) == 565
    assert v2["files_changed"] == ["split"]
    assert (
        v2["authoritative_transition_counts"]["train<-test"]
        + v2["authoritative_transition_counts"]["test<-train"]
        == 565
    )
    for row in v2["rows_detail"]:
        assert row["fields_changed"] == ["split"]
        assert row["authoritative_split"] != row["archived_variant_split"]
    removed = set(migration["canonical_v2"].get("_removed", []))  # not stored
    assert removed == set()
    v1_removed = {row["id"] for row in v1["rows_detail"] if row["removed_in_v2"]}
    assert v1_removed == set(v1["removed_ids"])
    for row in v1["rows_detail"]:
        assert row["fields_changed"] == ["split"]


def test_heldout_metadata_pins_authoritative_v1_without_id_changes():
    heldout = _load("model/experiments/canonical/heldout_6400.json")
    assert heldout["corpus_sha256"] == (
        "8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6"
    )
    assert heldout["selection_corpus_sha256"] == (
        "07600293087d207e1f60537f721a83d157a4f8091d300948aa3e1709bc6f1e53"
    )
    ids_sha = hashlib.sha256("\n".join(sorted(heldout["ids"])).encode()).hexdigest()
    assert ids_sha == heldout["ids_sha256"] == (
        "492ee0afd47bfe819dee690127b8cfc2fab8c39fe10c4ebd6293754a53dcf87b"
    )
    assert len(heldout["ids"]) == 6424
    assert len(heldout["clusters"]) == 928
    recorded = (REPO_ROOT / "model/experiments/canonical/heldout_6400.sha256").read_text().split()[0]
    actual = hashlib.sha256(
        (REPO_ROOT / "model/experiments/canonical/heldout_6400.json").read_bytes()
    ).hexdigest()
    assert recorded == actual
    migration = _load("research/66-canonical-migration-map.json")
    assert migration["heldout_update"]["file_sha256_after"] == actual
    assert migration["heldout_update"]["ids_changed"] is False
    assert migration["heldout_update"]["clusters_changed"] is False


def test_no_public_hostnames_or_operator_paths_in_new_governance_docs():
    files = [
        "data/canonical_freeze_manifest.json",
        "data/canonical.freeze.json",
        "research/66-canonical-migration-map.json",
        "research/66-canonical-freeze-and-data-governance.md",
        "research/66-data-storage-runbook.md",
        "research/71-benchmark-family-denylist-and-clean-v3.md",
        "data/benchmark_family_denylist.json",
        "data/bench1_freeze.json",
        "data/canonical_v3_manifest.json",
    ]
    forbidden = ("lambda10.cels", "rbh101.cels", "/home/pding", "/homes/pding", "/nfs/ml_lab")
    for rel in files:
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{rel} contains non-public token {token!r}"
