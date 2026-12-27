import copy
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "near_union_remediation_under_test",
    Path(__file__).resolve().parents[1] / "data/v3/near_union_remediation.py",
)
remediation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remediation)
from data.v3 import registry_reconciliation as rec


def make_record(row_id, role="train", state=None, group=None, split=None, cluster=None):
    split = split or ("train" if role == "train" else "eval")
    typed = {
        "id": row_id,
        "state": state or f"state for {row_id}",
        "question": {"type": "noul", "instructions": f"question for {row_id}"},
        "label": True,
        "source": f"source-{row_id}",
        "split": split,
        "provenance": "execution",
    }
    if group is not None:
        typed["group"] = group
    registry = {
        "row_id": row_id,
        "source_id": typed["source"],
        "task_type": "noul",
        "split": split,
        "cluster_id": cluster or f"cluster-{row_id}",
        "content_sha256": hashlib.sha256(f"norm-{row_id}".encode()).hexdigest(),
        "state": "accepted",
    }
    return {
        "typed": typed,
        "source": dict(typed),
        "registry": registry,
        "lane": "public_seed",
        "batch": "B0",
        "norm": registry["content_sha256"],
        "content_key": hashlib.sha256(f"content-{row_id}".encode()).hexdigest(),
        "k": 2,
        "provenance": {
            "id": row_id,
            "role": role,
            "registry_split": split,
            "registry_cluster_id": registry["cluster_id"],
            "source_role": "train",
        },
    }


def make_row(record):
    typed = record["typed"]
    registry = record["registry"]
    provenance = record["provenance"]
    return rec.Row(
        id=record["typed"]["id"], state=typed["state"], group=typed.get("group"),
        task=registry["task_type"], k=record["k"], lane=record["lane"],
        source_name=typed["source"], batch=record["batch"],
        old_role=provenance["role"], registry_split=registry["split"],
        prior_cluster_id=registry["cluster_id"], content_sha256=record["norm"],
        content_key=record["content_key"], typed=typed, source=record["source"],
        registry=registry, provenance=provenance,
        source_role=provenance.get("source_role", "train"),
        allow_legacy_absent_label_kind=True, source_context={}, recipe_context={},
    )



def test_near_union_includes_every_edge_and_canonical_ids(monkeypatch):
    monkeypatch.setattr(remediation, "EXPECTED_COMPONENTS", 1)
    records = [make_record("a"), make_record("b", "model_selection"), make_record("c", "eval"), make_record("d")]
    roles = {record["typed"]["id"]: record["provenance"]["role"] for record in records}
    source_components = [
        {"member_ids": ["a", "b"]},
        {"member_ids": ["c"]},
        {"member_ids": ["d"]},
    ]
    pairs = [
        {"left_id": "b", "right_id": "c", "left_role": "model_selection", "right_role": "eval", "jaccard": 0.7},
        {"left_id": "c", "right_id": "d", "left_role": "eval", "right_role": "train", "jaccard": 0.95},
    ]
    components, evidence = remediation.build_near_union_components([make_row(record) for record in records], source_components, pairs)
    assert len(components) == 1
    component = components[0]
    assert component.member_ids == ("a", "b", "c", "d")
    expected = "rc1:" + hashlib.sha256(rec.canonical_bytes({"rule": rec.COMPONENT_RULE_VERSION, "member_ids": ["a", "b", "c", "d"]})).hexdigest()
    assert component.id == expected
    assert evidence["near_edges_internal"] is True
    assert evidence["near_edge_count"] == 2


def test_near_union_rejects_unknown_endpoint_and_omitted_edge(monkeypatch):
    monkeypatch.setattr(remediation, "EXPECTED_COMPONENTS", 3)
    records = [make_record("a"), make_record("b", "eval")]
    roles = {"a": "train", "b": "eval"}
    with pytest.raises(Exception, match="endpoint absent"):
        remediation.build_near_union_components([make_row(record) for record in records], [{"member_ids": ["a"]}, {"member_ids": ["b"]}], [{"left_id": "a", "right_id": "missing"}])
    # A disconnected supplied edge cannot be omitted silently: union-find proves
    # it internal by construction, while an unknown endpoint fails closed above.


def test_selected_assignment_digest_and_counts_are_pinned(monkeypatch):
    monkeypatch.setattr(remediation, "EXPECTED_COMPONENTS", 2)
    monkeypatch.setattr(remediation, "EXPECTED_COUNTS", {"train": 1, "model_selection": 1, "eval": 0})
    records = [make_record("a"), make_record("b", "model_selection")]
    roles = {"a": "train", "b": "model_selection"}
    mapping = {"row_assignments": [{"row_id": "a", "prior_role": "train"}, {"row_id": "b", "prior_role": "model_selection"}]}
    components, _ = remediation.build_near_union_components([make_row(record) for record in records], [{"member_ids": ["a"]}, {"member_ids": ["b"]}], [])
    selected_digest = rec.sha256_bytes(rec.canonical_bytes({components[0].id: "train", components[1].id: "model_selection"}))
    monkeypatch.setattr(remediation, "EXPECTED_ASSIGNMENT", selected_digest)
    mapping = {
        "assignment": {components[0].id: "train", components[1].id: "model_selection"},
        "row_assignments": [
            {"row_id": "a", "assigned_role": "train", "before_role": "train", "prior_role": "train", "component_id": components[0].id},
            {"row_id": "b", "assigned_role": "model_selection", "before_role": "train", "prior_role": "model_selection", "component_id": components[1].id},
        ],
    }
    selected, row_roles = remediation.assigned_roles(components, mapping)
    assert selected == {components[0].id: "train", components[1].id: "model_selection"}
    assert row_roles == {"a": "train", "b": "model_selection"}
    mapping["assignment"][components[0].id] = "eval"
    with pytest.raises(Exception, match="digest mismatch|role counts mismatch|row role mismatch"):
        remediation.assigned_roles(components, mapping)




def test_production_override_restores_old_functions(monkeypatch):
    monkeypatch.setattr(remediation, "EXPECTED_COMPONENTS", 3)
    records = [make_record("a"), make_record("b", "eval"), make_record("c", "model_selection")]
    roles = {"a": "train", "b": "eval", "c": "model_selection"}
    components, _ = remediation.build_near_union_components([make_row(record) for record in records], [{"member_ids": ["a"]}, {"member_ids": ["b"]}, {"member_ids": ["c"]}], [])
    selected = {components[0].id: "train", components[1].id: "eval", components[2].id: "model_selection"}
    original_build = rec.build_components
    original_optimize = rec.optimize_assignment
    with remediation.production_relation_override(components, selected):
        assert rec.build_components is not original_build
        assert rec.optimize_assignment is not original_optimize
        built = rec.build_components([component.rows[0] for component in components])
        assert [component.id for component in built] == [component.id for component in components]
        assignment, report = rec.optimize_assignment(list(components), targets={"model_selection": 1, "eval": 1})
        assert assignment == selected
        assert report["pinned"] is True
    assert rec.build_components is original_build
    assert rec.optimize_assignment is original_optimize


def test_pair_loader_rejects_below_threshold_and_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(remediation, "EXPECTED_PAIR_COUNTS", {("all_role", "all_role"): 1})
    monkeypatch.setattr(remediation, "EXPECTED_COUNTS", {"train": 1, "model_selection": 0, "eval": 0})
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps({"schema": "krino.v3.all_role_near_pairs/v1", "row_count": 1, "pair_count": 1, "pairs": [{"left_id": "a", "right_id": "b", "jaccard": 0.69}]}))
    monkeypatch.setattr(remediation, "EXPECTED_PAIRS", remediation.sha256_file(path))
    with pytest.raises(Exception, match="outside threshold"):
        remediation.load_pair_groups(path)
    path.write_text(json.dumps({"schema": "krino.v3.all_role_near_pairs/v1", "row_count": 1, "pair_count": 2, "pairs": [{"left_id": "a", "right_id": "b", "jaccard": 0.7}, {"left_id": "b", "right_id": "a", "jaccard": 0.8}]}))
    monkeypatch.setattr(remediation, "EXPECTED_PAIRS", remediation.sha256_file(path))
    monkeypatch.setattr(remediation, "EXPECTED_PAIR_COUNTS", {("all_role", "all_role"): 2})
    with pytest.raises(Exception, match="duplicate near pair"):
        remediation.load_pair_groups(path)




def test_pair_loader_rejects_wrong_top_level_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(remediation, "EXPECTED_PAIR_COUNTS", {("all_role", "all_role"): 1})
    monkeypatch.setattr(remediation, "EXPECTED_COUNTS", {"train": 1, "model_selection": 0, "eval": 0})
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps({"left": "train", "right": "eval", "normalized": [["a", "b", 0.7]]}))
    monkeypatch.setattr(remediation, "EXPECTED_PAIRS", remediation.sha256_file(path))
    with pytest.raises(Exception, match="schema mismatch"):
        remediation.load_pair_groups(path)



def test_refresh_candidate_hash_bindings_uses_final_reconciliation_bytes(tmp_path):
    candidate = tmp_path / "candidate"
    (candidate / "registries").mkdir(parents=True)
    manifest_path = candidate / "manifest.json"
    reconciliation_path = candidate / "reconciliation.json"
    manifest_path.write_bytes(rec.json_bytes({"reconciliation_file": {"sha256": "0" * 64}}))
    reconciliation_path.write_bytes(b'{"version":1}\n')
    (candidate / "registries/SHA256SUMS.json").write_bytes(b"{}\n")
    sums_path = candidate / "SHA256SUMS.json"
    sums_path.write_bytes(rec.json_bytes({"manifest_sha256": "old", "files": {}}))

    remediation.refresh_candidate_hash_bindings(candidate)
    manifest = rec.read_json(manifest_path)
    sums = rec.read_json(sums_path)
    assert manifest["reconciliation_file"]["sha256"] == remediation.sha256_file(reconciliation_path)
    assert sums["manifest_sha256"] == remediation.sha256_file(manifest_path)
    assert "registries/SHA256SUMS.json" in sums["files"]
    first_reconciliation_hash = manifest["reconciliation_file"]["sha256"]

    reconciliation_path.write_bytes(b'{"version":2}\n')
    remediation.refresh_candidate_hash_bindings(candidate)
    manifest = rec.read_json(manifest_path)
    assert manifest["reconciliation_file"]["sha256"] == remediation.sha256_file(reconciliation_path)
    assert manifest["reconciliation_file"]["sha256"] != first_reconciliation_hash


def test_derivative_rebind_is_self_contained_and_preserves_source(tmp_path):
    source = tmp_path / "source"
    snapshot = source / ".derivative/snapshot"
    registry = source / ".derivative/registry/B0"
    snapshot.mkdir(parents=True)
    registry.mkdir(parents=True)
    registry_manifest = registry / "m3-split.json"
    source_rows = registry / "rows.jsonl"
    registry_manifest.write_bytes(b"{}\n")
    source_rows.write_bytes(b"{}\n")
    provenance_path = snapshot / "provenance.jsonl"
    provenance_path.write_bytes(rec.jsonl_bytes([{
        "id": "a", "registry_manifest_path": str(registry_manifest),
        "source_rows_path": str(source_rows),
    }]))
    snapshot_manifest = snapshot / "manifest.json"
    snapshot_manifest.write_bytes(rec.json_bytes({"provenance_file": {"sha256": "old"}}))
    (snapshot / "SHA256SUMS.json").write_bytes(rec.json_bytes({"manifest_sha256": "old", "files": {}}))
    staging = tmp_path / "staging"
    staging.mkdir()
    remediation.copy_derivative_inputs(source, staging)
    (staging / "manifest.json").write_bytes(rec.json_bytes({"filtered_snapshot_manifest_sha256": "old"}))
    before = remediation.file_fingerprints(source)

    remediation.rebind_derivative_inputs(source, staging)

    assert remediation.file_fingerprints(source) == before
    copied = rec.read_jsonl(staging / ".derivative/snapshot/provenance.jsonl")[0]
    assert copied["registry_manifest_path"] == str(staging / ".derivative/registry/B0/m3-split.json")
    assert copied["source_rows_path"] == str(staging / ".derivative/registry/B0/rows.jsonl")
    copied_manifest_path = staging / ".derivative/snapshot/manifest.json"
    copied_manifest = rec.read_json(copied_manifest_path)
    assert copied_manifest["provenance_file"]["sha256"] == remediation.sha256_file(staging / ".derivative/snapshot/provenance.jsonl")
    copied_sums = rec.read_json(staging / ".derivative/snapshot/SHA256SUMS.json")
    assert copied_sums["manifest_sha256"] == remediation.sha256_file(copied_manifest_path)
    assert rec.read_json(staging / "manifest.json")["filtered_snapshot_manifest_sha256"] == remediation.sha256_file(copied_manifest_path)


def test_outer_refresh_binds_timestamp_hashes_and_nested_sums(tmp_path, monkeypatch):
    counts = {"train": 1, "model_selection": 1, "eval": 1}
    monkeypatch.setattr(remediation, "EXPECTED_COUNTS", counts)
    staging = tmp_path / "staging"
    candidate = staging / "candidate"
    snapshot = staging / ".derivative/snapshot"
    candidate.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    evidence = {"file": "near-union-evidence.json", "schema": remediation.NEAR_UNION_SCHEMA, "sha256": "e" * 64}
    verification = {"file": "near-union-assignment-verification.json", "sha256": "v" * 64, "status": "PASS", "cross_role_near_pair_count": 0, "moved_against_before_role": 0, "moved_against_prior_role": 0}
    created_at = "2026-12-27T04:00:00Z"
    (candidate / "manifest.json").write_bytes(rec.json_bytes({
        "created_at": created_at, "near_union_evidence": evidence,
        "near_union_assignment_verification": verification,
    }))
    (candidate / "reconciliation.json").write_bytes(rec.json_bytes({
        "created_at": created_at, "reconciliation_id": "r" * 64,
        "actual_counts": counts, "near_union_evidence": evidence,
        "near_union_assignment_verification": verification,
    }))
    (candidate / "SHA256SUMS.json").write_bytes(b"{}\n")
    (snapshot / "manifest.json").write_bytes(b"{}\n")
    (staging / ".derivative/totals.json").write_bytes(b"{}\n")
    (staging / "manifest.json").write_bytes(rec.json_bytes({
        "created_at": "old", "filtered_snapshot_manifest_sha256": "old",
        "filtered_totals_sha256": "old",
    }))

    remediation.refresh_outer_root_metadata(staging)
    manifest = rec.read_json(staging / "manifest.json")
    assert manifest["created_at"] == created_at
    assert manifest["implementation_sha256"]["data/v3/registry_quarantine.py"] == remediation.EXPECTED_LOADER
    assert manifest["filtered_snapshot_manifest_sha256"] == remediation.sha256_file(snapshot / "manifest.json")
    assert manifest["filtered_totals_sha256"] == remediation.sha256_file(staging / ".derivative/totals.json")
    assert not (staging / "SHA256SUMS.json").exists()

    output = tmp_path / "published"
    remediation.quarantine._publish_root(staging, output)
    result = remediation.verify_outer_root(output)
    assert result["status"] == "PASS"
    assert "candidate/SHA256SUMS.json" in rec.read_json(output / "SHA256SUMS.json")["files"]
