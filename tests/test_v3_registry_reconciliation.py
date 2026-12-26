"""Contract tests for versioned whole-component registry reconciliation."""
from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from data.intake.leakage import ReferenceIndex
from data.intake.normalize import content_key, norm_sha256
from data.v3 import registry as registry_api
import data.v3.registry_reconciliation as reconciliation
from data.v3.recipe import MIGRATION_SCREENS, sha256_json, validate_catalog, validate_recipe
from data.v3.registry_reconciliation import (
    REGISTRY_SPLIT,
    _publish_noreplace,
    _validate_typed,
    _verify_row_binding,
    _copy_new_file,
    ROLES,
    PublicationCommitError,
    ReconciliationError,
    Row,
    build_components,
    heldout_component_overlaps,
    load_input,
    nfkc_state,
    optimize_assignment,
    read_json,
    subset_sum_closest,
    validate_assignment,
    write_reconciliation,
)
from model.training.group_split import normalise_state


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows))


def typed_row(row_id: str, state: str, group: str | None, task: str = "choice", split: str = "train", label_kind: bool = True) -> dict:
    if task == "choice":
        question = {"type": "choice", "instructions": "pick", "criteria": {"Z": "last", "A": "first"}}
        label = "Z"
        kind = "option"
    elif task == "score":
        question = {"type": "score", "instructions": "rate", "criteria": ["low", "high"]}
        label = 1.0
        kind = "level"
    else:
        question = {"type": "noul", "instructions": "decide"}
        label = True
        kind = None
    row = {
        "id": row_id,
        "state": state,
        "question": question,
        "label": label,
        "source": f"source-{row_id}",
        "split": split,
        "provenance": "execution",
    }
    if group is not None:
        row["group"] = group
    if label_kind and kind is not None:
        row["label_kind"] = kind
    return row


def registry_row(row: dict, batch: str, cluster: str) -> dict:
    return {
        "row_id": row["id"],
        "source_id": row["source"],
        "task_type": row["question"]["type"],
        "content_sha256": norm_sha256(row),
        "tags": [],
        "state": "accepted",
        "reason": "fixture",
        "cluster_id": cluster,
        "split": row["split"],
        "source_row_id": row["id"],
    }


def make_input(tmp_path: Path, specs: list[dict]) -> tuple[Path, Path, Path, dict]:
    """Build a hash-bound miniature of the production input contract."""
    snapshot = tmp_path / "snapshot"
    registry_root = tmp_path / "registry"
    registry_root.mkdir(parents=True)
    protected_dir = registry_root / "protected_refs"
    protected_dir.mkdir()
    reference_names = ("00-clean-calibration-fixture.jsonl", "07-protected_refs-fixture.jsonl")
    reference_manifest = {}
    reference_indexes = {"all": ReferenceIndex(adjudications=[]), "independent": ReferenceIndex(adjudications=[])}
    for index, name in enumerate(reference_names):
        path = protected_dir / name
        reference = typed_row(f"protected-{index}", f"protected reference state {index}", None, "noul" if index == 0 else "choice")
        write_jsonl(path, [reference])
        reference_manifest[name] = sha(path)
        reference_indexes["all"].add_file(path, origin=name)
        if not name.startswith(reconciliation.SAME_CORPUS_PREFIXES):
            reference_indexes["independent"].add_file(path, origin=name)
    write_json(registry_root / "protected_hashes.json", reference_manifest)
    protected_evidence = {}
    for scope, index in reference_indexes.items():
        hashes = index.protected_hashes()
        protected_evidence[scope] = {
            "count": len(hashes),
            "joined_sha256": reconciliation._protected_hash_digest(hashes),
        }
    totals_path = tmp_path / "totals.json"
    recipe_dir = tmp_path / "recipes"
    recipe_dir.mkdir(exist_ok=True)
    recipe = json.loads((Path(__file__).parents[1] / "data/v3/recipe.v3.3.json").read_text())
    recipe = copy.deepcopy(recipe)
    recipe["version"] = "v3.3-registry-reconciliation-fixture"
    # Keep the canonical v2 pin so V2 migration evidence remains valid.
    recipe["quarantined_corpora"]["corpora"] = [
        corpus for corpus in recipe["quarantined_corpora"]["corpora"]
        if corpus["id"] == "canonical_v2"
    ] + [{
        "id": "canonical_v1",
        "sha256": "c" * 64,
        "status": "quarantined",
    }]
    assert validate_recipe(recipe) == []
    write_json(recipe_dir / "recipe.fixture.json", recipe)
    batches = []
    totals_entries = []
    provenance = []
    role_rows = {role: [] for role in ROLES}
    row_lookup = {}
    for batch_index, spec in enumerate(specs):
        batch = spec.get("batch", f"B{batch_index}")
        lane = spec.get("lane", "public_seed")
        batch_recipe = copy.deepcopy(recipe)
        if spec.get("recipe_version"):
            batch_recipe["version"] = spec["recipe_version"]
        assert validate_recipe(batch_recipe) == []
        source_rows = []
        accepted_registry = []
        for item in spec["rows"]:
            row = copy.deepcopy(item["row"])
            if "provenance" in item:
                row["provenance"] = item["provenance"]
            old_role = item.get("old_role", "train" if row["split"] == "train" else "model_selection")
            row["split"] = item.get("registry_split", "train" if old_role == "train" else "eval")
            cluster = item.get("cluster", f"old-{row['id']}")
            source_rows.append({**row, "source": "different-source"} if item.get("source_name_mismatch") else row)
            reg = registry_row(row, batch, cluster)
            if item.get("registry_content_key"):
                reg["content_sha256"] = content_key(row)
            if item.get("registry_flags"):
                reg.update(item["registry_flags"])
            reg["provenance_tier"] = spec.get("registry_provenance_tier", row.get("provenance", "execution"))
            if lane == "v2_salvage":
                reg["public_release"] = "not_cleared"
                reg["migration"] = {
                    "v2_corpus_sha256": next(
                    corpus["sha256"] for corpus in batch_recipe["quarantined_corpora"]["corpora"]
                    if corpus["id"] == "canonical_v2"
                ),
                    "v2_id": row["id"],
                    "v2_row_sha256": norm_sha256(row),
                    "screens": {
                        name: {"passed": True, "evidence_sha256": "e" * 64}
                        for name in MIGRATION_SCREENS
                    },
                }
                if item.get("invalid_migration_screen"):
                    reg["migration"]["screens"]["exact_dedup"]["passed"] = False
                if not item.get("omit_v2_authorization"):
                    reg.update({
                        "internal_research_authorization": "owner-fixture",
                        "research_use_tier": "tier-fixture",
                        "upstream_dataset": "dataset-fixture",
                        "derivation_recipe": "recipe-fixture",
                    })
            if "registry_public_import" in item:
                reg["public_seed_registry_import"] = item["registry_public_import"]
            accepted_registry.append(reg)
            row_lookup[row["id"]] = (row, batch, lane, old_role, cluster, reg)
            frozen_row = copy.deepcopy(row)
            if item.get("reverse_frozen_criteria"):
                criteria = frozen_row["question"]["criteria"]
                frozen_row["question"]["criteria"] = {key: criteria[key] for key in reversed(list(criteria))}
            role_rows[old_role].append(frozen_row)
            provenance.append({
                "id": row["id"], "batch": batch, "lane": lane, "role": old_role,
                "registry_split": row["split"], "registry_cluster_id": cluster,
                "registry_content_sha256": norm_sha256(row),
                "recomputed_norm_sha256": norm_sha256(row),
                "recomputed_content_key": content_key(row), "task": row["question"]["type"],
                "k": 2 if row["question"]["type"] != "choice" else len(row["question"]["criteria"]),
                "source": row["source"], "source_row_id": row["id"],
                "state_char_length": len(row["state"]),
                "stored_source_content_sha256": row.get("content_sha256"),
                "stored_source_norm_sha256": row.get("norm_sha256"),
                "stored_hash_contract": "not_recorded" if row.get("content_sha256") is None else "stored_equals_norm",
            })
        directory = registry_root / f"{batch}-admitted"
        source_path = directory / "rows.jsonl"
        registry_path = directory / "m3-split.json"
        write_jsonl(source_path, source_rows)
        catalog = {
            "schema_version": 1,
            "sources": [
                {
                    "source_id": source_id,
                    "role": spec.get("catalog_role", "train"),
                    "task_types": spec.get("catalog_task_types", ["choice", "noul", "score"]),
                    "provenance_tier": spec.get("catalog_provenance_tier", "execution"),
                    "source_kind": "synthetic_derived" if lane == "v2_salvage" else "operational_record",
                    "origin": spec.get("catalog_origin", "canonical registry-reconciliation fixture"),
                    "license": {"verdict": "restrictive" if lane == "v2_salvage" else "permissive", "evidence": "fixture owner decision"},
                    "benchmark_screen": {"verdict": spec.get("benchmark_verdict", "not_benchmark"), "evidence": "fixture independent screen"},
                    **({"migration": True, "synthetic": True, "derived_from": ["canonical_v2"]} if lane == "v2_salvage" or spec.get("v2_catalog") else {}),
                }
                for source_id in sorted({row["source_id"] for row in accepted_registry} - set(spec.get("omit_catalog_sources", [])))
            ],
        }
        assert validate_catalog(catalog, batch_recipe) == []
        if spec.get("recipe_version"):
            write_json(directory / "recipe.json", batch_recipe)
        write_json(directory / "catalog.json", catalog)
        parent = {
            "schema_version": 1, "kind": "v3_batch_manifest", "batch_id": batch,
            "recipe_sha256": sha256_json(batch_recipe), "catalog_sha256": sha256_json(catalog),
            "parent_sha256": None, "changes": [], "screening": None,
            "rows": accepted_registry + spec.get("nonaccepted", []),
        }
        candidate = registry_api.seal(copy.deepcopy(parent))
        scope = "independent" if lane == "v2_salvage" else "all"
        evidence = protected_evidence[scope]
        screened = copy.deepcopy(candidate)
        screened["parent_sha256"] = candidate["manifest_sha256"]
        screened["screening"] = {
            "exact_dedup": True,
            "cluster_method": "fixture-exact",
            "protected_hash_count": evidence["count"],
            "protected_hashes_sha256": evidence["joined_sha256"],
            "known_hash_count": 0,
            "overlap_flag_count": 0,
            "overlap_cleared": 0,
            "adjudications_sha256": sha256_json([]),
            "unprotected": False,
        }
        screened = registry_api.seal(screened)
        accepted = copy.deepcopy(screened)
        accepted["parent_sha256"] = screened["manifest_sha256"]
        accepted = registry_api.seal(accepted)
        parent = copy.deepcopy(accepted)
        parent["parent_sha256"] = accepted["manifest_sha256"]
        parent = registry_api.seal(parent)
        write_json(directory / "m0-candidate.json", candidate)
        write_json(directory / "m1-screened.json", screened)
        write_json(directory / "m2-accepted.json", accepted)
        write_json(registry_path, parent)
        accepted = [row for row in parent["rows"] if row["state"] == "accepted"]
        report = {
            "verification": "PASS", "batch_id": batch,
            "registry_accepted": len(accepted),
            "accepted_by_type": dict(Counter(row["task_type"] for row in accepted)),
            "accepted_by_split": dict(Counter(row["split"] for row in accepted)),
            "final_manifest_file_sha256": sha(registry_path),
            "final_manifest_sha256": parent["manifest_sha256"],
        }
        write_json(directory / "admission-verification.json", report)
        entry = {
            "batch": batch, "lane": lane, "accepted": len(accepted),
            "accepted_by_task": dict(Counter(row["task_type"] for row in accepted)),
            "accepted_by_split": dict(Counter(row["split"] for row in accepted)),
            "registry_manifest": str(registry_path),
            "registry_manifest_sha256": sha(registry_path),
            "registry_manifest_content_sha256": parent["manifest_sha256"],
            "source_rows": str(source_path), "source_rows_sha256": sha(source_path),
            "admission_report": str(directory / "admission-verification.json"),
            "admission_report_sha256": sha(directory / "admission-verification.json"),
        }
        batches.append(entry)
        totals_entries.append({
            "batch": batch, "directory": directory.name, "accepted": len(accepted),
            "by_task": entry["accepted_by_task"], "by_split": entry["accepted_by_split"],
            "manifest_file_sha256": sha(registry_path),
            "manifest_sha256": parent["manifest_sha256"],
            "report_file_sha256": sha(directory / "admission-verification.json"),
        })
    for role, rows in role_rows.items():
        write_jsonl(snapshot / f"{role}.jsonl", rows)
    write_jsonl(snapshot / "provenance.jsonl", provenance)
    # Fill provenance file bindings after all source paths are known.
    provenance_path = snapshot / "provenance.jsonl"
    for item in provenance:
        row, batch, lane, old_role, cluster, reg = row_lookup[item["id"]]
        entry = next(entry for entry in batches if entry["batch"] == batch)
        item["registry_manifest_path"] = entry["registry_manifest"]
        item["registry_manifest_sha256"] = entry["registry_manifest_sha256"]
        item["source_rows_path"] = entry["source_rows"]
        item["source_rows_sha256"] = entry["source_rows_sha256"]
    for item in provenance:
        if item["lane"] == "v2_salvage":
            row, batch, lane, old_role, cluster, reg = row_lookup[item["id"]]
            item.update({
                "v2_status": "FAIL (unchanged)",
                "public_release": "not_cleared",
                "public_seed_registry_import": False,
            })
            for field in ("internal_research_authorization", "research_use_tier", "upstream_dataset", "derivation_recipe", "migration"):
                if field in reg:
                    item[field] = copy.deepcopy(reg[field])
    write_jsonl(provenance_path, provenance)
    counts = {role: len(role_rows[role]) for role in ROLES}
    counts.update({
        "total": len(provenance),
        "registry_train": sum(row["split"] == "train" for rows in role_rows.values() for row in rows),
        "registry_eval": sum(row["split"] == "eval" for rows in role_rows.values() for row in rows),
        "public_seed_total": sum(item["lane"] == "public_seed" for item in provenance),
        "v2_salvage_total": sum(item["lane"] == "v2_salvage" for item in provenance),
    })
    manifest = {
        "schema": "krino.v3.immutable_snapshot/v1", "snapshot_id": "fixture-source",
        "canonical_totals_sha256": "pending",
        "counts": counts,
        "role_files": {
            role: {"file": f"{role}.jsonl", "rows": len(role_rows[role]), "sha256": sha(snapshot / f"{role}.jsonl")}
            for role in ROLES
        },
        "provenance_file": {"file": "provenance.jsonl", "rows": len(provenance), "sha256": sha(provenance_path)},
        "batches": batches,
    }
    write_json(totals_path, {
        "generic_batches": [entry for entry in totals_entries if entry["batch"].startswith("G")],
        "public_batches": [entry for entry in totals_entries if not entry["batch"].startswith("G") and not entry["batch"].startswith("V")],
        "salvage_batches": [entry for entry in totals_entries if entry["batch"].startswith("V")],
    })
    manifest["canonical_totals_sha256"] = sha(totals_path)
    write_json(snapshot / "manifest.json", manifest)
    files = {path.name: sha(path) for path in snapshot.iterdir() if path.is_file()}
    write_json(snapshot / "SHA256SUMS.json", {
        "schema": "krino.v3.snapshot_sums/v1", "manifest_sha256": sha(snapshot / "manifest.json"), "files": files,
    })
    return snapshot, registry_root, totals_path, {"manifest": manifest, "parents": {entry["batch"]: entry for entry in batches}}


def load_fixture(tmp_path: Path, specs: list[dict]):
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    return load_input(
        snapshot, root, totals,
        expected_snapshot_sha256=sha(snapshot / "manifest.json"),
        expected_totals_sha256=sha(totals),
        recipe_dir=tmp_path / "recipes",
    )


def simple_specs(count: int = 12) -> list[dict]:
    rows = []
    for index in range(count):
        role = ("train", "model_selection", "eval")[index % 3]
        split = "train" if role == "train" else "eval"
        rows.append({"row": typed_row(f"r{index}", f"unique state {index}", f"group-{index}", ("choice", "noul", "score")[index % 3], split), "old_role": role})
    return [{"batch": "B0", "rows": rows}]


def test_nfkc_and_native_state_relations_are_both_enforced():
    assert nfkc_state("  Cafe\u0301\tWORLD ") == "café world"
    assert nfkc_state("x²") == "x2"
    assert normalise_state("Hello,   WORLD!") == normalise_state("hello world")


def test_components_are_transitive_stable_and_skip_absent_groups():
    rows = [
        Row("a", "Cafe\u0301", None, "choice", 2, "public_seed", "s", "B", "train", "train", "old-a", "1" * 64, "2" * 64, {}, {}, {}, {}),
        Row("b", "CAFÉ", None, "noul", 2, "public_seed", "s", "B", "eval", "eval", "old-b", "3" * 64, "4" * 64, {}, {}, {}, {}),
        Row("c", "different", None, "score", 2, "public_seed", "s", "B", "eval", "eval", "old-c", "5" * 64, "6" * 64, {}, {}, {}, {}),
        Row("d", "another", None, "choice", 2, "public_seed", "s", "B", "train", "train", "old-d", "7" * 64, "8" * 64, {}, {}, {}, {}),
        Row("e", "unique", None, "choice", 2, "public_seed", "s", "B", "train", "train", "old-e", "9" * 64, "a" * 64, {}, {}, {}, {}),
    ]
    # b/c share a prior cluster; c/d share content key, forming a transitive chain.
    rows[1] = Row(**{**rows[1].__dict__, "prior_cluster_id": "shared"})
    rows[2] = Row(**{**rows[2].__dict__, "prior_cluster_id": "shared", "content_key": rows[3].content_key})
    forward = build_components(rows)
    reverse = build_components(list(reversed(rows)))
    assert [component.member_ids for component in forward] == [component.member_ids for component in reverse]
    assert [component.id for component in forward] == [component.id for component in reverse]
    assert sorted(len(component.rows) for component in forward) == [1, 4]
    singleton = next(component for component in forward if component.member_ids == ("e",))
    assert singleton.member_ids == ("e",)  # absent groups do not merge through None


def test_subset_sum_targets_are_soft_and_allow_overshoot():
    rows = [
        Row(str(index), f"state {index}", None, "choice", 2, "public_seed", "s", "B", "eval", "eval", f"c{index}", hashlib.sha256(f"norm-{index}".encode()).hexdigest(), hashlib.sha256(f"content-{index}".encode()).hexdigest(), {}, {}, {}, {})
        for index in range(4)
    ]
    components = build_components(rows)
    class Sized:
        def __init__(self, component, size):
            self.id = component.id
            self.size = size
            self.old_roles = Counter({"eval": size})

    sized = [Sized(component, size) for component, size in zip(components, (6, 5, 4, 1))]
    selected = subset_sum_closest(sized, 3, preferred_role="eval")
    assert sum(component.size for component in selected) == 4
    exact = subset_sum_closest(sized, 5, preferred_role="eval")
    assert sum(component.size for component in exact) == 5


def test_optimizer_reports_approximate_counts_without_splitting_components(tmp_path):
    specs = simple_specs(6)
    # One indivisible four-row component plus two singleton rows.
    specs[0]["rows"] = [
        *[
            {"row": typed_row(f"shared{index}", "same state", "shared-group", "choice", "train" if index < 2 else "eval"), "old_role": "train" if index < 2 else "eval"}
            for index in range(4)
        ],
        {"row": typed_row("solo-a", "solo a", "solo-a", "noul", "train"), "old_role": "train"},
        {"row": typed_row("solo-b", "solo b", "solo-b", "score", "eval"), "old_role": "eval"},
    ]
    for index, item in enumerate(specs[0]["rows"][:4]):
        item["row"]["question"]["instructions"] = f"pick variant {index}"
    bundle = load_fixture(tmp_path, specs)
    components = build_components(bundle.rows)
    assignment, report = optimize_assignment(components, targets={"model_selection": 2, "eval": 2})
    acceptance = validate_assignment(bundle.rows, components, assignment)
    assert acceptance["status"] == "PASS"
    assert sum(component.size == 4 for component in components) == 1
    shared = next(component for component in components if component.size == 4)
    assert len({assignment[shared.id]}) == 1
    assert report["target_semantics"].startswith("soft targets")
    assert report["joint_optimality_claimed"] is False
    reversed_assignment, _ = optimize_assignment(list(reversed(components)), targets={"model_selection": 2, "eval": 2})
    assert reversed_assignment == assignment
    actual = Counter({role: 0 for role in ROLES})
    for component in components:
        actual[assignment[component.id]] += component.size
    assert actual["model_selection"] != 2 or actual["eval"] != 2
    result = write_reconciliation(bundle, tmp_path / "approximate", targets={"model_selection": 2, "eval": 2}, created_at="2026-12-25T00:00:00Z")
    assert result["target_status"] == "APPROXIMATE"
    assert any(value != 0 for value in result["target_deltas"].values())


def test_eval_only_rows_cannot_be_assigned_to_train():
    rows = [
        Row(str(index), f"unique {index}", None, "choice", 2, "public_seed", "s", "B", "eval", "eval", f"c{index}", hashlib.sha256(f"n{index}".encode()).hexdigest(), hashlib.sha256(f"c{index}".encode()).hexdigest(), {}, {}, {}, {}, "eval_only" if index == 0 else "train")
        for index in range(3)
    ]
    components = build_components(rows)
    assignment = {component.id: "train" for component in components}
    result = validate_assignment(rows, components, assignment)
    assert result["status"] == "FAIL"
    assert result["eval_only_train_rows"] == 1
    assert result["eval_only_unsupported_rows"] == 1
    assert any("eval_only rows assigned to train: 1" in error for error in result["errors"])
    assert any("require protected_eval" in error or "requires protected_eval" in error for error in result["errors"])

    protected_assignment = {component.id: "eval" for component in components}
    protected_result = validate_assignment(rows, components, protected_assignment)
    assert protected_result["status"] == "FAIL"
    assert protected_result["eval_only_train_rows"] == 0
    assert protected_result["eval_only_unsupported_rows"] == 1
    with pytest.raises(ReconciliationError, match="require protected_eval|requires protected_eval"):
        optimize_assignment(components, targets={"model_selection": 1, "eval": 1})


def test_duplicate_json_keys_are_rejected(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text('{"id":"a","id":"b"}')
    with pytest.raises(ReconciliationError, match="duplicate JSON key"):
        read_json(path)


def test_heldout_component_overlap_is_recomputed_not_trusted(tmp_path):
    specs = simple_specs(3)
    bundle = load_fixture(tmp_path, specs)
    heldout_typed = typed_row("external", bundle.rows[0].state, None, "choice", "test")
    heldout_typed["source"] = "external"
    heldout = Row(
        "external", heldout_typed["state"], None, "choice", 2, "external", "external", "H",
        "independent_holdout", "test", "external-cluster", norm_sha256(heldout_typed), content_key(heldout_typed),
        heldout_typed, heldout_typed, {}, {},
    )
    result = heldout_component_overlaps(bundle.rows, [heldout])
    assert result["status"] == "FAIL"
    assert result["overlaps"][0]["heldout_ids"] == ["external"]
    assert result["independent_holdout_certified"] is False


def test_end_to_end_versioned_output_preserves_sources_roles_and_no_overwrite(tmp_path):
    specs = simple_specs(12)
    absent_label_kind_ids = set()
    for index in (0, 1, 2):
        row = specs[0]["rows"][index]["row"]
        row.pop("label_kind", None)
        absent_label_kind_ids.add(row["id"])
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    original_rows = {
        row["id"]: row
        for role in ROLES
        for row in map(json.loads, (snapshot / f"{role}.jsonl").read_text().splitlines())
    }
    original_snapshot = {path.relative_to(snapshot): path.read_bytes() for path in snapshot.rglob("*") if path.is_file()}
    original_registries = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    bundle = load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")
    output = tmp_path / "new-artifact"
    result = write_reconciliation(
        bundle, output, targets={"model_selection": 4, "eval": 4},
        created_at="2026-12-25T00:00:00Z",
    )
    assert result["acceptance"]["status"] == "PASS"
    assert result["native_launch_allowed"] is False
    assert result["actual_counts"] == {"train": 4, "model_selection": 4, "eval": 4}
    assert result["target_status"] == "EXACT"
    assert {path.relative_to(snapshot): path.read_bytes() for path in snapshot.rglob("*") if path.is_file()} == original_snapshot
    assert {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == original_registries
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "RECONCILED_CANDIDATE_GATES_PENDING"
    assert manifest["independent_heldout_exported"] is False
    assert manifest["reference_isolation"]["status"] == "RERUN_REQUIRED_FOR_NEW_REGISTRY_VERSION"
    assert manifest["lane_metadata"]["v2_salvage"]["v2_status"] == "FAIL (unchanged)"
    assert manifest["lane_metadata"]["v2_salvage"]["public_release"] == "not_cleared"
    assert manifest["lane_metadata"]["v2_salvage"]["public_seed_registry_import"] is False
    assert manifest["rendered_profile"]["status"] == "TBD_UNBOUND"
    assert manifest["state_char_length"]["overall"]["count"] == 12
    assert sum(manifest["state_char_length"]["by_role"][role]["count"] for role in ROLES) == 12
    for role in ROLES:
        rows = [json.loads(line) for line in (output / f"{role}.jsonl").read_text().splitlines()]
        assert rows
        assert {row["split"] for row in rows} == {REGISTRY_SPLIT[role]}
        for line, row in zip((output / f"{role}.jsonl").read_text().splitlines(), rows):
            expected = copy.deepcopy(original_rows[row["id"]])
            expected["split"] = REGISTRY_SPLIT[role]
            assert line == json.dumps(expected, ensure_ascii=False, separators=(",", ":"))
            if row["id"] in absent_label_kind_ids:
                assert "label_kind" not in row
    provenance = [json.loads(line) for line in (output / "provenance.jsonl").read_text().splitlines()]
    assert len(provenance) == 12
    assert all(row["reconciliation_id"] == result["reconciliation_id"] for row in provenance)
    child_paths = list((output / "registries").rglob("m3-split.json"))
    assert len(child_paths) == 1
    child = json.loads(child_paths[0].read_text())
    parent = json.loads((root / "B0-admitted/m3-split.json").read_text())
    assert child["parent_sha256"] == parent["manifest_sha256"]
    assert child["parent_file_sha256"] == sha(root / "B0-admitted/m3-split.json")
    assert child["screening"]["status"] == "STRUCTURAL_CI_REPLAY_PASS_EXTERNAL_GATES_PENDING"
    assert child["screening"]["protected_hash_count"] > 0
    assert manifest["reference_isolation"]["status"] == "RERUN_REQUIRED_FOR_NEW_REGISTRY_VERSION"
    assert registry_api.verify_manifest(child) == []
    second = tmp_path / "second-artifact"
    second_result = write_reconciliation(
        bundle, second, targets={"model_selection": 4, "eval": 4},
        created_at="2026-12-25T00:00:00Z",
    )
    assert second_result["manifest_sha256"] == result["manifest_sha256"]
    first_files = {str(path.relative_to(output)): path.read_bytes() for path in output.rglob("*") if path.is_file()}
    second_files = {str(path.relative_to(second)): path.read_bytes() for path in second.rglob("*") if path.is_file()}
    assert first_files == second_files
    with pytest.raises(ReconciliationError, match="refusing to overwrite"):
        write_reconciliation(bundle, output, targets={"model_selection": 4, "eval": 4})


def test_parent_tampering_and_output_inside_source_are_rejected(tmp_path):
    specs = simple_specs(6)
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    bundle = load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")
    registry_path = root / "B0-admitted/m3-split.json"
    original_registry = registry_path.read_bytes()
    registry_path.write_text(registry_path.read_text() + "\n")
    with pytest.raises(ReconciliationError, match="source artifact changed"):
        write_reconciliation(bundle, tmp_path / "new", targets={"model_selection": 2, "eval": 2})
    registry_path.write_bytes(original_registry)
    bundle = load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")
    with pytest.raises(ReconciliationError, match="separate from the source registry root"):
        write_reconciliation(bundle, root / "child-output", targets={"model_selection": 2, "eval": 2})


def test_implementation_change_during_run_is_rejected(tmp_path, monkeypatch):
    specs = simple_specs(6)
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    bundle = load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")
    changed = dict(bundle.implementation_sha256)
    changed["data/v3/registry.py"] = "0" * 64
    monkeypatch.setattr(reconciliation, "implementation_hashes", lambda: changed)
    output = tmp_path / "must-not-publish"
    with pytest.raises(ReconciliationError, match="implementation code changed"):
        write_reconciliation(bundle, output, targets={"model_selection": 2, "eval": 2})
    assert not output.exists()


def test_batch_local_catalog_membership_is_required(tmp_path):
    shared_a = typed_row("a", "state a", "ga")
    shared_a["source"] = "shared-source"
    shared_b = typed_row("b", "state b", "gb", "noul", "eval")
    shared_b["source"] = "shared-source"
    other_b = typed_row("other", "other state", "other", "score", "eval")
    other_b["source"] = "other-source"
    specs = [
        {"batch": "A", "rows": [{"row": shared_a, "old_role": "train"}]},
        {"batch": "B", "omit_catalog_sources": ["shared-source"], "rows": [
            {"row": shared_b, "old_role": "model_selection"},
            {"row": other_b, "old_role": "eval"},
        ]},
    ]
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    with pytest.raises(ReconciliationError, match="missing from batch catalog"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")


def test_null_cluster_id_is_rejected():
    row = Row("a", "state", None, "choice", 2, "public_seed", "s", "B", "train", "train", None, "1" * 64, "2" * 64, {}, {}, {}, {})
    with pytest.raises(ReconciliationError, match="invalid prior cluster ID"):
        build_components([row])


def test_legacy_registry_content_key_has_explicit_scope_error(tmp_path):
    specs = simple_specs(3)
    specs[0]["rows"][0]["registry_content_key"] = True
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    with pytest.raises(ReconciliationError, match="outside the pinned norm_sha256 reconciliation contract"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")


def test_canonical_label_kind_withheld_legacy_and_overflow_boundaries():
    choice = typed_row("choice", "state", "g")
    choice["label_kind"] = "level"
    with pytest.raises(ReconciliationError, match="label_kind mismatch"):
        _validate_typed(choice, registry_row(choice, "B", "c"))

    withheld = typed_row("withheld", "state", "g")
    withheld["label"] = "withheld"
    withheld["answerable"] = False
    withheld["reason"] = "support_removed"
    withheld["label_kind"] = "withheld_gold"
    assert _validate_typed(withheld, registry_row(withheld, "B", "c")) == 2
    withheld.pop("label_kind")
    with pytest.raises(ReconciliationError, match="absent label_kind is ambiguous"):
        _validate_typed(withheld, registry_row(withheld, "B", "c"))

    legacy = typed_row("legacy", "state", "g")
    legacy.pop("label_kind")
    assert _validate_typed(legacy, registry_row(legacy, "B", "c")) == 2
    with pytest.raises(ReconciliationError, match="absent label_kind is ambiguous"):
        _validate_typed(legacy, registry_row(legacy, "B", "c"), allow_legacy_absent_label_kind=False)

    fractional = typed_row("fractional", "state", "g", "score")
    fractional["label"] = 0.5
    fractional["label_kind"] = "fractional"
    assert _validate_typed(fractional, registry_row(fractional, "B", "c")) == 2
    fractional.pop("label_kind")
    with pytest.raises(ReconciliationError, match="absent label_kind is ambiguous"):
        _validate_typed(fractional, registry_row(fractional, "B", "c"))

    noul = typed_row("noul", "state", "g", "noul")
    noul["label_kind"] = "option"
    with pytest.raises(ReconciliationError, match="Noul label_kind"):
        _validate_typed(noul, registry_row(noul, "B", "c"))

    huge = typed_row("huge", "state", "g", "score")
    huge["label"] = 10 ** 1000
    with pytest.raises(ReconciliationError, match="invalid Score label"):
        _validate_typed(huge, registry_row(huge, "B", "c"))


def test_nonfinite_overflow_json_is_rejected(tmp_path):
    path = tmp_path / "overflow.json"
    path.write_text('{"x":1e999}')
    with pytest.raises(ReconciliationError, match="non-finite JSON number"):
        read_json(path)


def test_contradictory_provenance_is_rejected(tmp_path):
    specs = simple_specs(3)
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    provenance_path = snapshot / "provenance.jsonl"
    rows = [json.loads(line) for line in provenance_path.read_text().splitlines()]
    rows[0]["task"] = "noul" if rows[0]["task"] != "noul" else "choice"
    write_jsonl(provenance_path, rows)
    manifest_path = snapshot / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["provenance_file"]["sha256"] = sha(provenance_path)
    write_json(manifest_path, manifest)
    sums_path = snapshot / "SHA256SUMS.json"
    sums = json.loads(sums_path.read_text())
    sums["files"]["provenance.jsonl"] = sha(provenance_path)
    sums["files"]["manifest.json"] = sha(manifest_path)
    sums["manifest_sha256"] = sha(manifest_path)
    write_json(sums_path, sums)
    with pytest.raises(ReconciliationError, match="provenance task mismatch"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(manifest_path), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")


def test_sums_manifest_file_checksum_is_enforced(tmp_path):
    specs = simple_specs(3)
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    sums_path = snapshot / "SHA256SUMS.json"
    sums = json.loads(sums_path.read_text())
    sums["files"]["manifest.json"] = "0" * 64
    write_json(sums_path, sums)
    with pytest.raises(ReconciliationError, match="manifest file hash mismatch"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")


def test_frozen_criteria_order_difference_is_reported_and_preserved(tmp_path):
    specs = simple_specs(3)
    specs[0]["rows"][0]["reverse_frozen_criteria"] = True
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    bundle = load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")
    assert bundle.criteria_order_report["different_rows"] == 1
    assert "NATIVE_REVIEW_REQUIRED" in bundle.criteria_order_report["status"]
    output = tmp_path / "new"
    write_reconciliation(bundle, output, targets={"model_selection": 1, "eval": 1})
    frozen = next(row for row in map(json.loads, (snapshot / "train.jsonl").read_text().splitlines()) if row["id"] == "r0")
    exported = next(
        row
        for role in ROLES
        for row in map(json.loads, (output / f"{role}.jsonl").read_text().splitlines())
        if row["id"] == "r0"
    )
    assert list(exported["question"]["criteria"]) == list(frozen["question"]["criteria"])


def test_single_timestamp_is_shared_by_both_artifacts(tmp_path, monkeypatch):
    specs = simple_specs(6)
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    bundle = load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")
    timestamps = iter(["2026-12-25T01:02:03Z", "2099-01-01T00:00:00Z"])
    monkeypatch.setattr(reconciliation, "utc_now", lambda: next(timestamps))
    output = tmp_path / "new"
    write_reconciliation(bundle, output, targets={"model_selection": 2, "eval": 2})
    first = json.loads((output / "reconciliation.json").read_text())
    second = json.loads((output / "manifest.json").read_text())
    assert first["created_at"] == second["created_at"] == "2026-12-25T01:02:03Z"


def test_atomic_publication_never_replaces_existing_empty_directory(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    with pytest.raises(OSError):
        _publish_noreplace(source, destination)
    assert source.is_dir() and destination.is_dir()


def test_type_aware_json_and_answerable_contracts():
    choice = typed_row("choice", "x", "g")
    choice["answerable"] = 0
    with pytest.raises(ReconciliationError, match="answerable must be boolean or null"):
        _validate_typed(choice, registry_row(choice, "B", "c"))

    explicit_null = typed_row("null", "x", "g")
    explicit_null["label_kind"] = None
    with pytest.raises(ReconciliationError, match="explicit null label_kind"):
        _validate_typed(explicit_null, registry_row(explicit_null, "B", "c"))

    row = Row("a", "x", None, "choice", 2, "public_seed", "s", "B", "train", "train", "c", "1" * 64, "2" * 64, {}, {}, {}, {})
    typed = typed_row("a", "x", None)
    typed["source"] = "s"
    typed["answerable"] = False
    frozen = replace(
        row,
        typed=typed,
        content_sha256=norm_sha256(typed),
        content_key=content_key(typed),
    )
    object.__setattr__(frozen, "group", 0)
    with pytest.raises(ReconciliationError, match="row group binding mismatch"):
        _verify_row_binding(frozen)


def test_bundle_and_row_payloads_are_immutable(tmp_path):
    bundle = load_fixture(tmp_path, simple_specs(3))
    with pytest.raises((FrozenInstanceError, TypeError)):
        bundle.rows[0].typed["group"] = "mutated"
    with pytest.raises(FrozenInstanceError):
        bundle.rows = ()
    with pytest.raises(FrozenInstanceError):
        bundle.rows[0].group = "mutated"


def test_rollback_does_not_delete_preexisting_destination_file(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "SHA256SUMS.json").write_text("marker")
    (source / "payload").write_text("payload")
    (destination / "payload").write_text("original")
    with pytest.raises(FileExistsError):
        _publish_noreplace(source, destination)
    assert (destination / "payload").read_text() == "original"
    assert (source / "payload").read_text() == "payload"


def test_write_time_rebinding_recomputes_k_and_provenance(tmp_path):
    bundle = load_fixture(tmp_path, simple_specs(3))
    row = bundle.rows[0]
    with pytest.raises(ReconciliationError, match="row K"):
        _verify_row_binding(replace(row, k=999))
    with pytest.raises(ReconciliationError, match="provenance task binding"):
        _verify_row_binding(replace(row, provenance={**row.provenance, "task": "noul" if row.task != "noul" else "choice"}))
    original_k = row.k
    object.__setattr__(row, "k", 999)
    try:
        with pytest.raises(ReconciliationError, match="row K"):
            bundle.verify_unchanged()
    finally:
        object.__setattr__(row, "k", original_k)


def test_legacy_v2_lane_fails_closed_before_authorization_or_publication(tmp_path):
    for missing_authorization in (False, True):
        root = tmp_path / str(missing_authorization)
        specs = simple_specs(3)
        specs[0]["batch"] = "V2"
        specs[0]["lane"] = "v2_salvage"
        if missing_authorization:
            specs[0]["rows"][0]["omit_v2_authorization"] = True
        snapshot, registry_root, totals, _ = make_input(root, specs)
        with pytest.raises(ReconciliationError, match="legacy V2 salvage evidence is outside"):
            load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=root / "recipes")
        assert not (root / "output").exists()

    # Defense in depth remains at row-write time for any future evidence-aware caller.
    bundle = load_fixture(tmp_path / "direct", simple_specs(3))
    row = bundle.rows[0]
    original = row.registry
    original_provenance = row.provenance
    try:
        changed = {**original, "public_seed_registry_import": False, "public_release": "not_cleared"}
        object.__setattr__(row, "registry", changed)
        object.__setattr__(row, "provenance", {**original_provenance, "lane": "v2_salvage", "public_seed_registry_import": False, "public_release": "not_cleared"})
        object.__setattr__(row, "lane", "v2_salvage")
        with pytest.raises(ReconciliationError, match="V2 status binding mismatch"):
            _verify_row_binding(row)
    finally:
        object.__setattr__(row, "registry", original)
        object.__setattr__(row, "provenance", original_provenance)
        object.__setattr__(row, "lane", "public_seed")


def test_short_copy_is_rehashed_and_removed(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.write_bytes(b"complete payload")
    def short_copy(reader, writer, length):
        writer.write(reader.read(2))
    monkeypatch.setattr(reconciliation.shutil, "copyfileobj", short_copy)
    with pytest.raises(ReconciliationError, match="published copy hash mismatch"):
        _copy_new_file(source, destination)
    assert not destination.exists()
    assert source.read_bytes() == b"complete payload"


def test_mid_publication_collision_enters_rollback_and_preserves_existing_file(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "a").write_text("new-a")
    (source / "b").write_text("new-b")
    (source / "SHA256SUMS.json").write_text("marker")
    real_copy = reconciliation._copy_new_file
    def collide(source_path, destination_path):
        if source_path.name == "b":
            destination_path.write_text("pre-existing-b")
        return real_copy(source_path, destination_path)
    monkeypatch.setattr(reconciliation, "_copy_new_file", collide)
    with pytest.raises(FileExistsError):
        _publish_noreplace(source, destination)
    assert not (destination / "a").exists()
    assert (destination / "b").read_text() == "pre-existing-b"
    assert (source / "a").read_text() == "new-a"
    assert (source / "b").read_text() == "new-b"


def test_corruption_before_commit_verification_rolls_back(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "payload.json").write_text('{"ok":true}\n')
    (source / "SHA256SUMS.json").write_text('{"schema":"krino.v3.reconciled_snapshot_sums/v1","manifest_sha256":"x","files":{}}')
    real_verify = reconciliation._verify_copied_artifact
    def corrupt_then_verify(source_path, destination_path, *, include_marker=True, bundle=None):
        result = real_verify(source_path, destination_path, include_marker=include_marker, bundle=bundle)
        if not include_marker:
            with (destination_path / "payload.json").open("ab") as handle:
                handle.write(b"corrupt")
        return result
    monkeypatch.setattr(reconciliation, "_verify_copied_artifact", corrupt_then_verify)
    with pytest.raises(ReconciliationError, match="file set or hashes|commit marker"):
        _publish_noreplace(source, destination)
    assert not destination.exists()
    assert (source / "payload.json").read_text() == '{"ok":true}\n'


def test_canonical_migration_screen_and_registry_import_flag_are_enforced(tmp_path):
    specs = simple_specs(3)
    specs[0]["rows"][0]["registry_public_import"] = True
    snapshot, registry_root, totals, _ = make_input(tmp_path, specs)
    with pytest.raises(ReconciliationError, match="registry public import flag must be absent or literal False"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")

    bundle = load_fixture(tmp_path / "migration", simple_specs(3))
    row = bundle.rows[0]
    recipe = reconciliation._json_value(row.recipe_context)
    source = reconciliation._json_value(row.source_context)
    source["migration"] = True
    registry = reconciliation._json_value(row.registry)
    registry["migration"] = {
        "v2_corpus_sha256": "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5",
        "v2_id": "original-id",
        "v2_row_sha256": "1" * 64,
        "screens": {name: {"passed": True, "evidence_sha256": "e" * 64} for name in MIGRATION_SCREENS},
    }
    registry["migration"]["screens"]["exact_dedup"]["passed"] = False
    from data.v3.recipe import migration_gate
    assert "migration_screen_failed:exact_dedup" in migration_gate(registry, source, recipe)

    specs = simple_specs(3)
    specs[0].update(batch="V2", lane="v2_salvage")
    snapshot, registry_root, totals, _ = make_input(tmp_path / "legacy", specs)
    with pytest.raises(ReconciliationError, match="legacy V2 salvage evidence is outside"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "legacy/recipes")


def test_marker_unlink_retry_preserves_original_error_and_removes_marker(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "payload").write_text("payload")
    write_json(source / "SHA256SUMS.json", {
        "schema": reconciliation.SUMS_SCHEMA,
        "manifest_sha256": None,
        "files": {"payload": sha(source / "payload")},
    })
    original_error = RuntimeError("marker hash failed")
    original_error._krino_copy_created = True
    real_copy = reconciliation._copy_new_file
    def fail_marker(source_path, destination_path):
        if source_path.name == "SHA256SUMS.json":
            destination_path.write_text("partial marker")
            raise original_error
        return real_copy(source_path, destination_path)
    monkeypatch.setattr(reconciliation, "_copy_new_file", fail_marker)
    real_unlink = Path.unlink
    attempts = []
    def flaky_unlink(path, *args, **kwargs):
        attempts.append(path.name)
        if reconciliation._is_commit_marker(path) and sum(reconciliation._is_commit_marker(Path(name)) for name in attempts) == 1:
            raise PermissionError("transient NFS unlink failure")
        return real_unlink(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    with pytest.raises(RuntimeError) as caught:
        _publish_noreplace(source, destination)
    assert caught.value is original_error
    assert attempts[0].startswith(".SHA256SUMS.json.pending-")
    assert sum(reconciliation._is_commit_marker(Path(name)) for name in attempts) >= 2
    assert not (destination / "SHA256SUMS.json").exists()
    assert not list(destination.glob(".SHA256SUMS.json.pending-*"))
    assert not (destination / "payload").exists()


def test_nonaccepted_rows_are_preserved_and_cannot_bridge_components(tmp_path):
    specs = simple_specs(6)
    rejected = {
        "row_id": "rejected", "source_id": "source-rejected", "task_type": "choice",
        "content_sha256": norm_sha256(specs[0]["rows"][0]["row"]), "tags": [], "state": "rejected", "reason": "duplicate",
        "cluster_id": "old-r0",
    }
    specs[0]["nonaccepted"] = [rejected]
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    bundle = load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")
    # The rejected row shares both old-r0's cluster and content identity. It is
    # excluded from the accepted graph and remains byte-identical in the child.
    output = tmp_path / "new"
    write_reconciliation(bundle, output, targets={"model_selection": 2, "eval": 2})
    child_path = next((output / "registries").rglob("m3-split.json"))
    child = json.loads(child_path.read_text())
    assert next(row for row in child["rows"] if row["row_id"] == "rejected") == rejected
    reconciliation = json.loads((output / "reconciliation.json").read_text())
    assert reconciliation["registries"][0]["nonaccepted_exclusion"]["rows"] == 1
    assert all(row["id"] != "rejected" for row in map(json.loads, (output / "provenance.jsonl").read_text().splitlines()))



def rebind_fixture_recipe(root: Path, recipe: dict) -> None:
    """Rebind a deliberately changed fixture recipe through every parent hash."""
    write_json(root / "recipes/recipe.fixture.json", recipe)
    digest = sha256_json(recipe)
    for registry_path in (root / "registry").glob("*/m3-split.json"):
        parent = read_json(registry_path)
        parent["recipe_sha256"] = digest
        registry_api.seal(parent)
        write_json(registry_path, parent)
        directory = registry_path.parent
        report_path = directory / "admission-verification.json"
        report = read_json(report_path)
        report["final_manifest_file_sha256"] = sha(registry_path)
        report["final_manifest_sha256"] = parent["manifest_sha256"]
        write_json(report_path, report)
        totals_path = root / "totals.json"
        totals = read_json(totals_path)
        for key in ("generic_batches", "public_batches", "salvage_batches"):
            for entry in totals[key]:
                if entry["directory"] != directory.name:
                    continue
                entry["manifest_file_sha256"] = sha(registry_path)
                entry["manifest_sha256"] = parent["manifest_sha256"]
                entry["report_file_sha256"] = sha(report_path)
        write_json(totals_path, totals)
        manifest_path = root / "snapshot/manifest.json"
        manifest = read_json(manifest_path)
        manifest["canonical_totals_sha256"] = sha(totals_path)
        for entry in manifest["batches"]:
            if entry["batch"] != parent["batch_id"]:
                continue
            entry["registry_manifest_sha256"] = sha(registry_path)
            entry["registry_manifest_content_sha256"] = parent["manifest_sha256"]
            entry["admission_report_sha256"] = sha(report_path)
        write_json(manifest_path, manifest)
        provenance_path = root / "snapshot/provenance.jsonl"
        provenance_rows = [json.loads(line) for line in provenance_path.read_text().splitlines()]
        for provenance in provenance_rows:
            if provenance["batch"] == parent["batch_id"]:
                provenance["registry_manifest_sha256"] = sha(registry_path)
        write_jsonl(provenance_path, provenance_rows)
        manifest["provenance_file"]["sha256"] = sha(provenance_path)
        write_json(manifest_path, manifest)
        sums_path = root / "snapshot/SHA256SUMS.json"
        sums = read_json(sums_path)
        sums["files"] = {path.name: sha(path) for path in (root / "snapshot").iterdir() if path.is_file() and path.name != "SHA256SUMS.json"}
        sums["manifest_sha256"] = sha(manifest_path)
        write_json(sums_path, sums)


def test_invalid_recipe_is_rejected_before_hash_resolution_or_migration(tmp_path):
    specs = simple_specs(3)
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    recipe = json.loads((tmp_path / "recipes/recipe.fixture.json").read_text())
    recipe["quarantined_corpora"]["row_level_salvage"]["requires_screens"] = []
    rebind_fixture_recipe(tmp_path, recipe)
    with pytest.raises(ReconciliationError, match="invalid recipe.*requires_screens"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")


def test_every_lane_recipe_and_source_context_is_rebound_at_write_time(tmp_path):
    bundle = load_fixture(tmp_path, simple_specs(3))
    row = bundle.rows[0]
    assert row.lane == "public_seed"
    permissive = reconciliation._json_value(bundle.recipes_by_batch[row.batch])
    permissive["quarantined_corpora"]["row_level_salvage"]["requires_screens"] = []
    with pytest.raises(ReconciliationError, match="invalid recipe.*requires_screens"):
        _verify_row_binding(replace(row, recipe_context=permissive))
    for context, message in (
        (permissive, "write-time recipe context mismatch"),
        ({**reconciliation._json_value(bundle.recipes_by_batch[row.batch]), "version": "fault-injected"}, "write-time recipe context mismatch"),
    ):
        changed = replace(row, recipe_context=context)
        with pytest.raises(ReconciliationError, match=message):
            bundle._verify_write_time_context(changed)
        object.__setattr__(row, "recipe_context", context)
        try:
            with pytest.raises(ReconciliationError, match=message):
                bundle.verify_unchanged()
        finally:
            object.__setattr__(row, "recipe_context", bundle.recipes_by_batch[row.batch])
    object.__setattr__(row, "source_context", {**reconciliation._json_value(row.source_context), "origin": "fault-injected"})
    try:
        with pytest.raises(ReconciliationError, match="write-time source context mismatch"):
            bundle.verify_unchanged()
    finally:
        object.__setattr__(row, "source_context", bundle.sources_by_batch[row.batch][row.source_name])
    output = tmp_path / "must-not-publish"
    object.__setattr__(row, "recipe_context", permissive)
    try:
        with pytest.raises(ReconciliationError, match="write-time recipe context mismatch"):
            write_reconciliation(bundle, output, targets={"model_selection": 1, "eval": 1})
        assert not output.exists()
    finally:
        object.__setattr__(row, "recipe_context", bundle.recipes_by_batch[row.batch])


def test_public_import_flag_rejects_numeric_and_nonboolean_values_at_load_and_write(tmp_path):
    values = (True, 1, 0, 1.0, 0.0, "false", "", None, [], {})
    for index, value in enumerate(values):
        root = tmp_path / f"load-{index}"
        specs = simple_specs(3)
        specs[0]["rows"][0]["registry_public_import"] = value
        snapshot, registry_root, totals, _ = make_input(root, specs)
        with pytest.raises(ReconciliationError, match="registry public import flag must be absent or literal False"):
            load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=root / "recipes")
    bundle = load_fixture(tmp_path / "write", simple_specs(3))
    row = bundle.rows[0]
    original_registry = row.registry
    try:
        for value in values:
            object.__setattr__(row, "registry", {**original_registry, "public_seed_registry_import": value})
            with pytest.raises(ReconciliationError, match="registry public import flag must be absent or literal False"):
                bundle.verify_unchanged()
            with pytest.raises(ReconciliationError, match="provenance public import flag must be literal False"):
                reconciliation._verify_public_import_flag(original_registry, row.id, {"lane": "v2_salvage", "public_seed_registry_import": value})
    finally:
        object.__setattr__(row, "registry", original_registry)


def test_local_recipe_and_catalog_are_validated_before_hashing(tmp_path, monkeypatch):
    specs = simple_specs(3)
    specs[0]["recipe_version"] = "fixture-local-ordering"
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    local_recipe = root / "B0-admitted/recipe.json"
    local_catalog = root / "B0-admitted/catalog.json"
    events = []
    real_verify_recipe = reconciliation._verify_recipe
    real_verify_catalog = reconciliation._verify_catalog
    real_sha256_file = reconciliation.sha256_file

    def record_recipe(recipe, label):
        if Path(label) == local_recipe:
            events.append("validate-recipe")
        return real_verify_recipe(recipe, label)

    def record_catalog(catalog, recipe, label):
        if label == "B0":
            events.append("validate-catalog")
        return real_verify_catalog(catalog, recipe, label)

    def record_hash(path):
        if path == local_recipe:
            events.append("hash-recipe")
        elif path == local_catalog:
            events.append("hash-catalog")
        return real_sha256_file(path)

    monkeypatch.setattr(reconciliation, "_verify_recipe", record_recipe)
    monkeypatch.setattr(reconciliation, "_verify_catalog", record_catalog)
    monkeypatch.setattr(reconciliation, "sha256_file", record_hash)
    load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")
    assert events.index("validate-recipe") < events.index("hash-recipe")
    assert events.index("validate-catalog") < events.index("hash-catalog")


def test_distinct_batch_contexts_are_rebound_for_every_row(tmp_path):
    public = simple_specs(3)
    public[0].update(batch="PUBLIC", recipe_version="fixture-public", catalog_origin="public-origin")
    other = simple_specs(3)
    other[0].update(batch="OTHER", recipe_version="fixture-other", catalog_origin="other-origin")
    for item in other[0]["rows"]:
        item["row"]["id"] = "other-" + item["row"]["id"]
        item["row"]["state"] = "other-" + item["row"]["state"]
        item["row"]["source"] = "other-" + item["row"]["source"]
    bundle = load_fixture(tmp_path, public + other)
    assert len({sha256_json(reconciliation._json_value(recipe)) for recipe in bundle.recipes_by_batch.values()}) == 2
    assert {row.lane for row in bundle.rows} == {"public_seed"}
    for row in bundle.rows:
        other_batch = "OTHER" if row.batch == "PUBLIC" else "PUBLIC"
        with pytest.raises(ReconciliationError, match="write-time recipe context mismatch"):
            bundle._verify_write_time_context(replace(row, recipe_context=bundle.recipes_by_batch[other_batch]))
        other_source = next(iter(bundle.sources_by_batch[other_batch].values()))
        with pytest.raises(ReconciliationError, match="write-time source context mismatch"):
            bundle._verify_write_time_context(replace(row, source_context=other_source))
        permissive = reconciliation._json_value(row.recipe_context)
        permissive["quarantined_corpora"]["row_level_salvage"]["requires_screens"] = []
        with pytest.raises(ReconciliationError, match="invalid recipe.*requires_screens"):
            _verify_row_binding(replace(row, recipe_context=permissive))


def assert_semantic_corruption_rejected(tmp_path: Path, mutate, message: str, prepare=None) -> None:
    import shutil

    bundle = load_fixture(tmp_path / "input", simple_specs(6))
    output = tmp_path / "valid"
    write_reconciliation(bundle, output, targets={"model_selection": 2, "eval": 2}, created_at="2026-12-25T00:00:00Z")
    staged = tmp_path / "staged"
    shutil.copytree(output, staged)
    manifest_path = staged / "manifest.json"
    reconciliation_path = staged / "reconciliation.json"
    manifest = read_json(manifest_path)
    report = read_json(reconciliation_path)
    mutate(manifest, report)
    if prepare is not None:
        prepare(staged, manifest, report)
    # Keep mirrored file bindings and every ordinary checksum correct so only
    # semantic validation can reject the internally inconsistent artifact.
    manifest["reconciliation_file"]["sha256"] = sha(reconciliation_path)
    write_json(reconciliation_path, report)
    manifest["reconciliation_file"]["sha256"] = sha(reconciliation_path)
    write_json(manifest_path, manifest)
    sums_path = staged / "SHA256SUMS.json"
    sums = read_json(sums_path)
    sums["files"] = {
        str(path.relative_to(staged)): sha(path)
        for path in staged.rglob("*") if path.is_file() and path.name != "SHA256SUMS.json"
    }
    sums["manifest_sha256"] = sha(manifest_path)
    write_json(sums_path, sums)
    destination = tmp_path / "corrupt"
    with pytest.raises(ReconciliationError, match=message):
        _publish_noreplace(staged, destination, bundle=bundle)
    assert not destination.exists()


def test_semantically_inconsistent_role_count_is_rejected_with_valid_sums(tmp_path):
    def mutate(manifest, report):
        role = next(role for role in ROLES if manifest["role_files"][role]["rows"])
        manifest["role_files"][role]["rows"] += 1
    assert_semantic_corruption_rejected(tmp_path, mutate, "semantic role rows")


def test_semantic_verification_rejects_launch_flag_tampering_with_valid_sums(tmp_path):
    def mutate(manifest, report):
        manifest["native_launch_allowed"] = True
    assert_semantic_corruption_rejected(tmp_path, mutate, "semantic native launch flag mismatch")


def test_semantic_verification_rejects_numeric_acceptance_counts_with_valid_sums(tmp_path):
    def mutate(manifest, report):
        role = next(role for role in ROLES if type(report["acceptance"]["role_counts"][role]) is int)
        report["acceptance"]["role_counts"][role] = float(report["acceptance"]["role_counts"][role])
        manifest["identity_isolation"] = copy.deepcopy(report["acceptance"])
    assert_semantic_corruption_rejected(tmp_path, mutate, "semantic acceptance differs from recomputed isolation|semantic acceptance role counts mismatch")


def test_semantic_verification_rejects_numeric_component_counts_with_valid_sums(tmp_path):
    def mutate(manifest, report):
        manifest["components_file"]["rows"] = float(manifest["components_file"]["rows"])
        report["components_file"]["rows"] = float(report["components_file"]["rows"])
    assert_semantic_corruption_rejected(tmp_path, mutate, "semantic manifest component rows")


def test_semantic_verification_rejects_numeric_child_registry_counts_with_valid_sums(tmp_path):
    def mutate(manifest, report):
        pass

    def prepare(staged, manifest, report):
        entry = report["registries"][0]
        child_path = staged / entry["child_path"]
        child = read_json(child_path)
        child["row_count"] = float(child["row_count"])
        body = {key: value for key, value in child.items() if key != "manifest_sha256"}
        child["manifest_sha256"] = sha256_json(body)
        assert registry_api.verify_manifest(child) == []  # Numeric coercion alone is insufficient.
        write_json(child_path, child)
        for container in (manifest, report):
            bound = next(item for item in container["registries"] if item["batch"] == entry["batch"])
            bound["child_file_sha256"] = sha(child_path)
            bound["child_manifest_sha256"] = child["manifest_sha256"]
        provenance_path = staged / "provenance.jsonl"
        provenance_rows = [json.loads(line) for line in provenance_path.read_text().splitlines()]
        for provenance in provenance_rows:
            if provenance["batch"] == entry["batch"]:
                provenance["registry_manifest_sha256"] = sha(child_path)
                provenance["registry_manifest_content_sha256"] = child["manifest_sha256"]
        write_jsonl(provenance_path, provenance_rows)
        manifest["provenance_file"]["sha256"] = sha(provenance_path)

    assert_semantic_corruption_rejected(
        tmp_path, mutate, "registry row_count", prepare=prepare,
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("native_validation_required", False, "semantic native validation requirement mismatch"),
        ("training_status", "STARTED", "semantic training recipe status mismatch"),
        ("trainer_started", True, "semantic training recipe exporter flag mismatch"),
    ],
)
def test_semantic_verification_rejects_training_safety_tampering_with_valid_sums(tmp_path, field, value, message):
    def mutate(manifest, report):
        if field == "native_validation_required":
            manifest[field] = value
        elif field == "training_status":
            manifest["training_recipe"]["status"] = value
        else:
            manifest["training_recipe"]["trainer_started_by_exporter"] = value
    assert_semantic_corruption_rejected(tmp_path, mutate, message)


def test_public_lane_numeric_import_flag_is_rejected_at_write_time(tmp_path):
    bundle = load_fixture(tmp_path, simple_specs(3))
    row = bundle.rows[0]
    assert row.lane == "public_seed"
    original = row.registry
    try:
        for value in (True, 1, 0, 1.0, 0.0, "false", "", None, [], {}):
            object.__setattr__(row, "registry", {**original, "public_seed_registry_import": value})
            with pytest.raises(ReconciliationError, match="registry public import flag must be absent or literal False"):
                bundle.verify_unchanged()
    finally:
        object.__setattr__(row, "registry", original)



def test_nonaccepted_numeric_import_flag_is_rejected_at_load(tmp_path):
    specs = simple_specs(3)
    rejected = {
        "row_id": "rejected", "source_id": "source-rejected", "task_type": "choice",
        "content_sha256": norm_sha256(specs[0]["rows"][0]["row"]), "tags": [],
        "state": "rejected", "reason": "duplicate", "cluster_id": "old-r0",
        "public_seed_registry_import": 1,
    }
    specs[0]["nonaccepted"] = [rejected]
    snapshot, root, totals, _ = make_input(tmp_path, specs)
    with pytest.raises(ReconciliationError, match="registry public import flag must be absent or literal False"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")



def test_lane_source_role_and_group_contradictions_fail_closed(tmp_path):
    specs = simple_specs(3)
    specs[0]["v2_catalog"] = True
    snapshot, root, totals, _ = make_input(tmp_path / "lane", specs)
    with pytest.raises(ReconciliationError, match="catalog/V2 lane mismatch"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "lane/recipes")

    specs = simple_specs(3)
    specs[0]["rows"][0]["source_name_mismatch"] = True
    snapshot, root, totals, _ = make_input(tmp_path / "source", specs)
    with pytest.raises(ReconciliationError, match="source/registry source identity mismatch"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "source/recipes")

    specs = simple_specs(3)
    specs[0]["rows"][0]["old_role"] = "model_selection"
    specs[0]["rows"][0]["registry_split"] = "train"
    snapshot, root, totals, _ = make_input(tmp_path / "role", specs)
    with pytest.raises(ReconciliationError, match="frozen role/physical split mismatch"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "role/recipes")

    specs = simple_specs(3)
    specs[0]["catalog_role"] = "eval_only"
    snapshot, root, totals, _ = make_input(tmp_path / "protected", specs)
    with pytest.raises(ReconciliationError, match="require protected_eval|requires protected_eval"):
        load_input(snapshot, root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "protected/recipes")

    typed = typed_row("numeric-group", "state", 1)
    with pytest.raises(ReconciliationError, match="group must be string or null"):
        _validate_typed(typed, registry_row(typed, "B", "c"))
    rows = [
        Row(str(index), f"unique {index}", 1 if index == 0 else "1", "choice", 2, "public_seed", "s", "B", "train", "train", f"c{index}", hashlib.sha256(f"n{index}".encode()).hexdigest(), hashlib.sha256(f"c{index}".encode()).hexdigest(), {}, {}, {}, {})
        for index in range(2)
    ]
    with pytest.raises(ReconciliationError, match="group must be string or null"):
        build_components(rows)


def test_parent_ci_replay_rejects_gate_violations_and_reference_tampering(tmp_path):
    for flags in ({"benchmark_family": "JevBench"}, {"label_sentinel": True}):
        root = tmp_path / next(iter(flags))
        specs = simple_specs(3)
        specs[0]["rows"][0]["registry_flags"] = flags
        snapshot, registry_root, totals, _ = make_input(root, specs)
        with pytest.raises(ReconciliationError, match="parent registry CI replay failed"):
            load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=root / "recipes")

    specs = simple_specs(3)
    specs[0]["benchmark_verdict"] = "unknown"
    snapshot, registry_root, totals, _ = make_input(tmp_path / "unknown-screen", specs)
    with pytest.raises(ReconciliationError, match="parent registry CI replay failed"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "unknown-screen/recipes")

    specs = simple_specs(3)
    specs[0]["rows"][0]["row"] = typed_row("overlap", "protected reference state 1", None, "choice")
    snapshot, registry_root, totals, _ = make_input(tmp_path / "overlap", specs)
    with pytest.raises(ReconciliationError, match="protected (norm hash|decision content) accepted|parent registry CI replay failed"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "overlap/recipes")

    public = simple_specs(3)
    public[0]["batch"] = "PUBLIC"
    other = simple_specs(3)
    other[0]["batch"] = "OTHER"
    for item in other[0]["rows"]:
        item["row"]["id"] = "other-" + item["row"]["id"]
        item["row"]["source"] = "other-" + item["row"]["source"]
    snapshot, registry_root, totals, _ = make_input(tmp_path / "duplicates", public + other)
    with pytest.raises(ReconciliationError, match="exact duplicate accepted|exact decision content duplicated"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "duplicates/recipes")

    snapshot, registry_root, totals, _ = make_input(tmp_path / "tampered", simple_specs(3))
    reference = registry_root / "protected_refs/07-protected_refs-fixture.jsonl"
    reference.write_text(reference.read_text() + "\n")
    with pytest.raises(ReconciliationError, match="input hash mismatch"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "tampered/recipes")

    snapshot, registry_root, totals, _ = make_input(tmp_path / "empty", simple_specs(3))
    write_json(registry_root / "protected_hashes.json", {})
    with pytest.raises(ReconciliationError, match="protected reference manifest is empty"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "empty/recipes")


def test_catalog_task_tier_replay_and_reference_identity_are_enforced(tmp_path):
    specs = simple_specs(3)
    specs[0]["catalog_task_types"] = ["noul", "score"]
    snapshot, registry_root, totals, _ = make_input(tmp_path / "task", specs)
    with pytest.raises(ReconciliationError, match="catalog task restriction mismatch"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "task/recipes")

    specs = simple_specs(3)
    specs[0]["catalog_provenance_tier"] = "teacher"
    specs[0]["rows"][0]["provenance"] = "gold"
    snapshot, registry_root, totals, _ = make_input(tmp_path / "tier", specs)
    with pytest.raises(ReconciliationError, match="row/catalog provenance tier mismatch"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "tier/recipes")

    specs = simple_specs(3)
    specs[0]["catalog_provenance_tier"] = "teacher"
    specs[0]["registry_provenance_tier"] = "execution"
    for item in specs[0]["rows"]:
        item["provenance"] = "teacher"
    snapshot, registry_root, totals, _ = make_input(tmp_path / "registry-tier", specs)
    with pytest.raises(ReconciliationError, match="registry/catalog provenance tier mismatch"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "registry-tier/recipes")

    bundle = load_fixture(tmp_path / "replay", simple_specs(3))
    replay = reconciliation._json_value(bundle.admission_replay)
    replay["status"] = "FAIL"
    with pytest.raises(ReconciliationError, match="admission replay binding mismatch"):
        replace(bundle, admission_replay=replay)

    index = bundle.reference_indexes["all"]
    original_content = index.content
    try:
        index.content = {hashlib.sha256(str(key).encode()).hexdigest(): str(key) for key in range(len(original_content))}
        with pytest.raises(ReconciliationError, match="reference content identity mismatch"):
            bundle.verify_unchanged()
    finally:
        index.content = original_content


def test_legacy_program_gold_alias_is_preserved_and_disclosed(tmp_path):
    specs = simple_specs(3)
    specs[0]["registry_provenance_tier"] = "execution"
    specs[0]["rows"][0]["provenance"] = "program_gold"
    bundle = load_fixture(tmp_path, specs)
    report = bundle.provenance_compatibility
    assert report["legacy_alias_rows"] == 1
    assert report["status"] == "LEGACY_PROVENANCE_ALIAS_NATIVE_COMPATIBILITY_PENDING"
    output = tmp_path / "output"
    write_reconciliation(bundle, output, targets={"model_selection": 1, "eval": 1})
    exported = [json.loads(line) for role in ROLES for line in (output / f"{role}.jsonl").read_text().splitlines()]
    row = next(row for row in exported if row["id"] == "r0")
    assert row["provenance"] == "program_gold"
    manifest = read_json(output / "manifest.json")
    assert reconciliation._json_type_equal(manifest["provenance_compatibility"], report)
    assert any("program_gold/execution" in blocker for blocker in manifest["blockers"])


def test_semantic_release_and_profile_reports_are_recomputed(tmp_path):
    def clear_release(manifest, report):
        for document in (manifest, report):
            document["lane_metadata"]["public_seed"]["release"] = "cleared"
            document["lane_metadata"]["v2_salvage"]["v2_status"] = "PASS"
            document["lane_metadata"]["v2_salvage"]["public_release"] = "cleared"
    assert_semantic_corruption_rejected(tmp_path / "release", clear_release, "semantic .*release metadata mismatch")

    def remove_blockers(manifest, report):
        manifest["blockers"] = []
        report["blockers"] = []
    assert_semantic_corruption_rejected(tmp_path / "blockers", remove_blockers, "semantic mandatory blockers mismatch|semantic reconciliation mandatory blockers mismatch")

    def clear_composition(manifest, report):
        manifest["strata"] = {}
        report["composition"] = {}
    assert_semantic_corruption_rejected(tmp_path / "composition", clear_composition, "semantic composition differs from recomputed rows")

    def false_state_lengths(manifest, report):
        manifest["state_char_length"] = {}
        report["state_char_length"] = {}
    assert_semantic_corruption_rejected(tmp_path / "lengths", false_state_lengths, "semantic state lengths differ from recomputed rows")


def test_manifest_chain_tampering_is_rejected(tmp_path):
    snapshot, registry_root, totals, _ = make_input(tmp_path, simple_specs(3))
    path = registry_root / "B0-admitted/m1-screened.json"
    document = read_json(path)
    document["parent_sha256"] = "0" * 64
    write_json(path, document)
    with pytest.raises(ReconciliationError, match="registry invalid|registry chain parent link mismatch"):
        load_input(snapshot, registry_root, totals, expected_snapshot_sha256=sha(snapshot / "manifest.json"), expected_totals_sha256=sha(totals), recipe_dir=tmp_path / "recipes")


def test_typed_provenance_abstention_and_teacher_contracts():
    row = typed_row("typed", "state", "g")
    row["provenance"] = "teacherr"
    with pytest.raises(ReconciliationError, match="unknown provenance tier"):
        _validate_typed(row, registry_row(row, "B", "c"))
    row = typed_row("typed", "state", "g")
    row["answerable"] = False
    with pytest.raises(ReconciliationError, match="canonical abstention reason"):
        _validate_typed(row, registry_row(row, "B", "c"))
    row["reason"] = "invented"
    with pytest.raises(ReconciliationError, match="canonical abstention reason"):
        _validate_typed(row, registry_row(row, "B", "c"))
    row = typed_row("typed", "state", "g")
    row["teacher_probs"] = {"Z": 0.5, "A": float("nan")}
    with pytest.raises(ReconciliationError, match="invalid teacher probability"):
        _validate_typed(row, registry_row(row, "B", "c"))
    row["teacher_probs"] = {"Z": 0.5, "wrong": 0.5}
    with pytest.raises(ReconciliationError, match="teacher options do not match"):
        _validate_typed(row, registry_row(row, "B", "c"))
    row["teacher_probs"] = {"Z": 0.25, "A": 0.75}
    assert _validate_typed(row, registry_row(row, "B", "c")) == 2
    legacy = typed_row("legacy", "state", "g")
    legacy["provenance"] = "program_gold"
    assert _validate_typed(legacy, registry_row(legacy, "B", "c")) == 2


def rebind_staged_marker(root: Path) -> None:
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    for role in ROLES:
        path = root / f"{role}.jsonl"
        manifest["role_files"][role]["sha256"] = sha(path)
        manifest["role_files"][role]["rows"] = len(path.read_text().splitlines())
    provenance_path = root / "provenance.jsonl"
    manifest["provenance_file"]["sha256"] = sha(provenance_path)
    manifest["provenance_file"]["rows"] = len(provenance_path.read_text().splitlines())
    reconciliation_path = root / "reconciliation.json"
    report = read_json(reconciliation_path)
    report["components_file"]["sha256"] = sha(root / "components.jsonl")
    manifest["components_file"]["sha256"] = report["components_file"]["sha256"]
    write_json(reconciliation_path, report)
    manifest["reconciliation_file"]["sha256"] = sha(reconciliation_path)
    write_json(manifest_path, manifest)
    files = {
        str(path.relative_to(root)): sha(path)
        for path in root.rglob("*") if path.is_file() and path.name != "SHA256SUMS.json"
    }
    write_json(root / "SHA256SUMS.json", {"schema": reconciliation.SUMS_SCHEMA, "manifest_sha256": sha(manifest_path), "files": files})


def test_bundle_bound_semantic_verification_rejects_checksum_valid_mutations(tmp_path):
    bundle = load_fixture(tmp_path / "input", simple_specs(6))
    valid = tmp_path / "valid"
    write_reconciliation(bundle, valid, targets={"model_selection": 2, "eval": 2}, created_at="2026-12-26T00:00:00Z")
    mutations = ("group", "label_kind", "provenance_tier", "teacher_probs", "criteria_order", "prior_role")
    for mutation in mutations:
        staged = tmp_path / f"staged-{mutation}"
        import shutil
        shutil.copytree(valid, staged)
        if mutation == "prior_role":
            path = staged / "provenance.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            rows[0]["prior_role"] = "invented"
            write_jsonl(path, rows)
        else:
            role = "train"
            path = staged / f"{role}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            row = rows[0]
            if mutation == "group":
                other = next(json.loads(line) for line in (staged / "eval.jsonl").read_text().splitlines())
                row["group"] = other.get("group") or "cross-role-group"
                other_path = staged / "eval.jsonl"
                other_rows = [json.loads(line) for line in other_path.read_text().splitlines()]
                next(item for item in other_rows if item["id"] == other["id"])["group"] = row["group"]
                write_jsonl(other_path, other_rows)
            elif mutation == "label_kind":
                row["label_kind"] = "level"
            elif mutation == "provenance_tier":
                row["provenance"] = "teacher"
            elif mutation == "teacher_probs":
                row["teacher_probs"] = {"a": 1.0}
            elif mutation == "criteria_order":
                criteria = row["question"]["criteria"]
                row["question"]["criteria"] = {key: criteria[key] for key in reversed(list(criteria))}
            write_jsonl(path, rows)
        rebind_staged_marker(staged)
        destination = tmp_path / f"destination-{mutation}"
        with pytest.raises(ReconciliationError):
            _publish_noreplace(staged, destination, bundle=bundle)
        assert not destination.exists()


def test_post_commit_durability_failure_is_explicit_and_retains_valid_marker(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "payload.json").write_text('{"ok":true}\n')
    write_json(source / "SHA256SUMS.json", {
        "schema": reconciliation.SUMS_SCHEMA,
        "manifest_sha256": None,
        "files": {"payload.json": sha(source / "payload.json")},
    })
    real_fsync = reconciliation._fsync_directory
    def fail_after_commit(path):
        if path == destination and (destination / "SHA256SUMS.json").exists():
            raise OSError("injected post-commit fsync failure")
        return real_fsync(path)
    monkeypatch.setattr(reconciliation, "_fsync_directory", fail_after_commit)
    with pytest.raises(PublicationCommitError, match="COMMITTED_DURABILITY_UNCONFIRMED") as caught:
        _publish_noreplace(source, destination)
    assert caught.value.commit_status == "COMMITTED_DURABILITY_UNCONFIRMED"
    assert (destination / "SHA256SUMS.json").is_file()
    assert (destination / "payload.json").read_bytes() == (source / "payload.json").read_bytes()


def test_persistent_marker_cleanup_failure_reports_unknown_commit(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "payload.json").write_text('{"ok":true}\n')
    write_json(source / "SHA256SUMS.json", {
        "schema": reconciliation.SUMS_SCHEMA,
        "manifest_sha256": None,
        "files": {"payload.json": sha(source / "payload.json")},
    })
    real_copy = reconciliation._copy_new_file
    def fail_marker_after_copy(source_path, destination_path):
        result = real_copy(source_path, destination_path)
        if source_path.name == "SHA256SUMS.json":
            error = OSError("injected marker copy failure")
            error._krino_copy_created = True
            raise error
        return result
    real_unlink = Path.unlink
    def fail_marker_unlink(path, *args, **kwargs):
        if reconciliation._is_commit_marker(path) and path.parent == destination:
            raise OSError("persistent marker unlink failure")
        return real_unlink(path, *args, **kwargs)
    monkeypatch.setattr(reconciliation, "_copy_new_file", fail_marker_after_copy)
    monkeypatch.setattr(Path, "unlink", fail_marker_unlink)
    with pytest.raises(PublicationCommitError, match="COMMIT_OUTCOME_UNKNOWN_MARKER_CLEANUP_FAILED"):
        _publish_noreplace(source, destination)
    assert not (destination / "SHA256SUMS.json").exists()
    assert list(destination.glob(".SHA256SUMS.json.pending-*"))



def test_commit_marker_is_never_visible_while_copy_is_partial(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "payload").write_text("payload")
    marker = {"schema": reconciliation.SUMS_SCHEMA, "manifest_sha256": None, "files": {"payload": sha(source / "payload")}}
    write_json(source / "SHA256SUMS.json", marker)
    marker_bytes = (source / "SHA256SUMS.json").read_bytes()
    real_copy = reconciliation._copy_new_file
    observations = []
    def controlled_copy(source_path, destination_path):
        if source_path.name != "SHA256SUMS.json":
            return real_copy(source_path, destination_path)
        data = source_path.read_bytes()
        destination_path.write_bytes(data[:7])
        observations.append((destination_path.read_bytes(), (destination / "SHA256SUMS.json").exists()))
        destination_path.write_bytes(data)
        return destination_path
    monkeypatch.setattr(reconciliation, "_copy_new_file", controlled_copy)
    _publish_noreplace(source, destination)
    assert len(observations) == 1
    assert observations[0][0] == marker_bytes[:7]
    assert observations[0][1] is False

    assert (destination / "SHA256SUMS.json").is_file()
    assert read_json(destination / "SHA256SUMS.json") == marker
    assert not list(destination.glob(".SHA256SUMS.json.pending-*"))



def test_ambiguous_hard_link_result_preserves_marker_and_payload(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "payload").write_text("payload")
    write_json(source / "SHA256SUMS.json", {
        "schema": reconciliation.SUMS_SCHEMA,
        "manifest_sha256": None,
        "files": {"payload": sha(source / "payload")},
    })
    real_link = reconciliation.os.link
    def ambiguous_link(pending, final):
        real_link(pending, final)
        raise OSError("link result lost after creation")
    monkeypatch.setattr(reconciliation.os, "link", ambiguous_link)
    with pytest.raises(PublicationCommitError, match="COMMIT_OUTCOME_UNKNOWN_LINK_RESULT") as caught:
        _publish_noreplace(source, destination)
    assert caught.value.commit_status == "COMMIT_OUTCOME_UNKNOWN_LINK_RESULT"
    assert (destination / "SHA256SUMS.json").is_file()
    assert (destination / "payload").read_text() == "payload"


def test_implementation_hash_binds_all_direct_gate_dependencies():
    hashes = reconciliation.implementation_hashes()
    assert {
        "data/intake/leakage.py",
        "data/intake/quality.py",
        "data/provenance.py",
        "model/src/feature_flags.py",
        "data/v3/registry.py",
        "data/v3/recipe.py",
    } <= set(hashes)
    assert all(len(value) == 64 for value in hashes.values())



def test_dangling_final_marker_symlink_preserves_payload_and_reports_unknown(tmp_path, monkeypatch):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "payload").write_text("payload")
    write_json(source / "SHA256SUMS.json", {
        "schema": reconciliation.SUMS_SCHEMA,
        "manifest_sha256": None,
        "files": {"payload": sha(source / "payload")},
    })
    def dangling_link(pending, final):
        final.symlink_to(destination / "missing-target")
        raise FileExistsError("ambiguous final marker entry")
    monkeypatch.setattr(reconciliation.os, "link", dangling_link)
    with pytest.raises(PublicationCommitError, match="COMMIT_OUTCOME_UNKNOWN_LINK_RESULT"):
        _publish_noreplace(source, destination)
    assert (destination / "SHA256SUMS.json").is_symlink()
    assert (destination / "payload").read_text() == "payload"
