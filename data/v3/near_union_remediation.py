"""Build a new candidate from a pinned, independently verified near-union mapping.

The source candidate and all failed evidence are read-only. This module does not
relax the existing whole_component/v1 identity contract. It adds an explicit
near-union evidence contract, proves every supplied near edge is internal to the
rebuilt components, and refuses publication unless the selected assignment has
exact targets, production structural PASS, and zero cross-role near pairs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data.v3 import registry_reconciliation as rec
from data.v3 import registry_quarantine as quarantine

NEAR_UNION_SCHEMA = "krino.v3.near_union_evidence/v1"
NEAR_UNION_RULE = "krino.v3.whole_component/v1+near_union_evidence/v1"
EXPECTED_SOURCE_ROOT = "59ef7516ca3a038224a64133e45b99570ec5fca5153732bff3afe8bc9c355afe"
EXPECTED_SOURCE_CANDIDATE = "43cc584cff7af88a061222741ba11e12acca9d3521990dbcbdccd500aa2d665b"
EXPECTED_LOADER = "99e3c1f15bb548281ae584015fc1f67df080e4bd1199377e3404f95bc824cf2c"
EXPECTED_MAPPING = "e34f47ebed6c2f1d50bc8f394986ba6b53bad3d05ec79368bdd51f9c70aaa737"
EXPECTED_PAIRS = "0b0de71074446364b7b85b81f737695bfa1b11bafc44f71cf2c70354c2233fdf"
EXPECTED_ASSIGNMENT = "a2911fe88023d94df8377e41fb9d79e704bc451914d67f2a82ca47035adca214"
EXPECTED_COUNTS = {"train": 16211, "model_selection": 542, "eval": 532}
EXPECTED_MOVED_BEFORE = 2048
EXPECTED_MOVED_PRIOR = 1869
EXPECTED_COMPONENTS = 15282
EXPECTED_MIXED_COMPONENTS = 83
EXPECTED_MIXED_ROWS = 1416
EXPECTED_PAIR_COUNTS = {("train", "model_selection"): 1217, ("train", "eval"): 848, ("model_selection", "eval"): 49, ("all_role", "all_role"): 9510}
ROLES = rec.ROLES


def require(condition: bool, message: str) -> None:
    rec.require(condition, message)


def sha256_file(path: Path) -> str:
    return rec.sha256_file(path)


def read_json(path: Path) -> Any:
    value = json.loads(path.read_text(encoding="utf-8"))
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return rec.read_jsonl(path)


def canonical(value: Any) -> bytes:
    return rec.canonical_bytes(rec._json_value(value))


def file_fingerprints(root: Path) -> dict[str, str]:
    require(root.is_dir() and not root.is_symlink(), f"artifact root missing or symlinked: {root}")
    return {str(path.relative_to(root)): sha256_file(path) for path in sorted(root.rglob("*")) if path.is_file()}


def implementation_hashes() -> dict[str, str]:
    """Bind the root to the exact Native-compatible build/verification loader."""
    loader_path = Path(quarantine.__file__).resolve()
    loader_sha256 = sha256_file(loader_path)
    require(loader_sha256 == EXPECTED_LOADER, f"near-union loader hash mismatch: {loader_sha256}")
    return {
        **rec.implementation_hashes(),
        "data/v3/registry_quarantine.py": loader_sha256,
    }


def load_selected_mapping(path: Path, pairs_path: Path) -> dict[str, Any]:
    require(sha256_file(path) == EXPECTED_MAPPING, "selected mapping hash mismatch")
    require(sha256_file(pairs_path) == EXPECTED_PAIRS, "selected near-pair hash mismatch")
    mapping = read_json(path)
    require(mapping.get("schema") == "krino.v3.all_role_near_fixedpoint_analysis/v1", "selected mapping schema mismatch")
    require(mapping.get("fixed_point_status") == "COMPLETE_GRAPH_COMPONENTS_ASSIGNED_FINAL_CANONICAL_ZERO", "selected mapping is not final canonical zero")
    require(mapping.get("candidate_root_sha256", mapping.get("input_hashes", {}).get(str(Path(mapping["candidate_root"]) / "manifest.json"))) == EXPECTED_SOURCE_ROOT, "selected mapping source root mismatch")
    require(mapping.get("candidate_manifest_sha256", mapping.get("input_hashes", {}).get(str(Path(mapping["candidate_root"]) / "candidate/manifest.json"))) == EXPECTED_SOURCE_CANDIDATE, "selected mapping candidate mismatch")
    require(mapping.get("row_count") == sum(EXPECTED_COUNTS.values()), "selected mapping row count mismatch")
    require(mapping.get("component_count") == EXPECTED_COMPONENTS, "selected mapping component count mismatch")
    require(mapping.get("assigned_role_counts") == EXPECTED_COUNTS, "selected mapping role counts mismatch")
    require(mapping.get("exact_target_feasibility", {}).get("feasible") is True, "selected mapping does not match exact targets")
    require(mapping.get("assignment_digest") == EXPECTED_ASSIGNMENT, "selected assignment digest mismatch")
    require(mapping.get("moved_against_before_role") == EXPECTED_MOVED_BEFORE, "selected before-role moved count mismatch")
    require(mapping.get("moved_against_prior_role") == EXPECTED_MOVED_PRIOR, "selected prior-role moved count mismatch")
    require(mapping.get("remaining_cross_role_near_pair_count") == 0, "selected mapping has remaining cross-role pairs")
    require(mapping.get("candidate_unchanged_during_analysis") is True and mapping.get("candidate_modified") is False, "selected analysis changed candidate")
    rows = mapping.get("row_assignments")
    components = mapping.get("components")
    edges = mapping.get("all_role_pairs")
    require(isinstance(rows, list) and len(rows) == sum(EXPECTED_COUNTS.values()), "row assignment inventory mismatch")
    require(isinstance(components, list) and len(components) == EXPECTED_COMPONENTS, "component inventory mismatch")
    require(isinstance(edges, list) and len(edges) == EXPECTED_PAIR_COUNTS[("all_role", "all_role")], "near edge inventory mismatch")
    return mapping


def load_pair_groups(path: Path) -> list[dict[str, Any]]:
    require(sha256_file(path) == EXPECTED_PAIRS, "near-pair graph hash mismatch")
    graph = read_json(path)
    require(graph.get("schema") == "krino.v3.all_role_near_pairs/v1", "near graph schema mismatch")
    require(graph.get("row_count") == sum(EXPECTED_COUNTS.values()), "near graph row count mismatch")
    records = graph.get("pairs")
    require(isinstance(records, list) and graph.get("pair_count") == len(records) == EXPECTED_PAIR_COUNTS[("all_role", "all_role")], "near graph pair count mismatch")
    output = []
    for record in records:
        a, b, score = record["left_id"], record["right_id"], record["jaccard"]
        require(isinstance(a, str) and isinstance(b, str) and a != b, "invalid near-pair endpoint")
        require(type(score) in (int, float) and 0.7 <= score <= 1.0, "near-pair score outside threshold")
        output.append({"left_id": a, "right_id": b, "jaccard": score, "shingle_chars": 5, "threshold": 0.7})
    require(len(output) == EXPECTED_PAIR_COUNTS[("all_role", "all_role")], "near-pair total mismatch")
    require(len({(min(row["left_id"], row["right_id"]), max(row["left_id"], row["right_id"])) for row in output}) == len(output), "duplicate near pair")
    return output


def load_source_candidate(root: Path, repo: Path, wrapper_path: Path, exporter_path: Path):
    """Use the failed audit's verified loader to join the immutable candidate."""
    before = file_fingerprints(root)
    require(before["manifest.json"] == EXPECTED_SOURCE_ROOT, "source root hash mismatch")
    require(before["candidate/manifest.json"] == EXPECTED_SOURCE_CANDIDATE, "source candidate hash mismatch")
    import importlib.util
    spec = importlib.util.spec_from_file_location("near_union_audit_loader", wrapper_path)
    require(spec is not None and spec.loader is not None, "cannot load verified audit wrapper")
    wrapper = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = wrapper
    spec.loader.exec_module(wrapper)
    require(sha256_file(wrapper_path) == "54f95560735284cf2af463f6d4cd77cf3cc9646df8d14d9c17ad2c5b8e6db338", "audit wrapper hash mismatch")
    require(sha256_file(exporter_path) == "7b7c304c5343b4e35e99f297f67d310bacfc974b482b86fb0ef2e8c8838b40ad", "pinned exporter hash mismatch")
    exporter = wrapper.load_exporter(exporter_path)
    dep = exporter.load_dependencies(repo)
    records, roles, loader_before, source_bindings = wrapper.load_candidate(root, exporter, dep)
    require(loader_before == before, "verified loader fingerprint mismatch")
    require(file_fingerprints(root) == before, "source candidate changed during load")
    return records, roles, before, source_bindings, wrapper, exporter, dep


def build_near_union_components(rows: Sequence[rec.Row], source_components: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> tuple[list[rec.Component], dict[str, Any]]:
    """Union production derivative rows using existing components and every near edge."""
    row_by_id = {row.id: row for row in rows}
    require(len(row_by_id) == len(rows), "duplicate production row ID")
    parent = {row_id: row_id for row_id in row_by_id}
    size = {row_id: 1 for row_id in row_by_id}

    def find(row_id: str) -> str:
        root = row_id
        while parent[root] != root:
            root = parent[root]
        while parent[row_id] != row_id:
            next_id = parent[row_id]
            parent[row_id] = root
            row_id = next_id
        return root

    def union(left: str, right: str) -> None:
        require(left in parent and right in parent, f"near edge endpoint absent from candidate: {left}/{right}")
        left, right = find(left), find(right)
        if left == right:
            return
        if size[left] < size[right]:
            left, right = right, left
        parent[right] = left
        size[left] += size[right]

    for component in source_components:
        members = component["member_ids"]
        require(members, "empty source component")
        for row_id in members:
            require(row_id in row_by_id, f"source component row absent: {row_id}")
        for row_id in members[1:]:
            union(members[0], row_id)
    for pair in pairs:
        union(pair["left_id"], pair["right_id"])
    omitted = [pair for pair in pairs if find(pair["left_id"]) != find(pair["right_id"])]
    require(not omitted, f"near edges omitted from union: {omitted[:20]}")

    grouped = defaultdict(list)
    for row_id in row_by_id:
        grouped[find(row_id)].append(row_id)
    components = []
    for members in grouped.values():
        members.sort()
        member_ids = tuple(members)
        component_id = "rc1:" + rec.sha256_bytes(canonical({"rule": rec.COMPONENT_RULE_VERSION, "member_ids": member_ids}))
        component_rows = tuple(row_by_id[row_id] for row_id in member_ids)
        strata = {dimension: Counter() for dimension in rec.DIMENSIONS}
        old_roles = Counter(row.old_role for row in component_rows)
        for row in component_rows:
            for dimension, value in rec._dimension_values(row).items():
                strata[dimension][value] += 1
        components.append(rec.Component(component_id, component_rows, strata, old_roles))
    components.sort(key=lambda component: component.id)
    require(len(components) == EXPECTED_COMPONENTS, f"near-union component count mismatch: {len(components)}")
    require(len({component.id for component in components}) == len(components), "near-union component ID collision")
    require(sum(component.size for component in components) == len(rows), "near-union row conservation failed")
    evidence = {
        "schema": NEAR_UNION_SCHEMA,
        "component_rule": rec.COMPONENT_RULE_VERSION,
        "near_union_rule": NEAR_UNION_RULE,
        "source_component_count": len(source_components),
        "near_union_component_count": len(components),
        "near_edge_count": len(pairs),
        "near_edges_internal": True,
        "pair_sha256": EXPECTED_PAIRS,
        "threshold": 0.7,
        "shingle_chars": 5,
        "directions": "both directions per operational role pair, normalized undirected endpoints",
        "member_order": "lexicographic row ID",
        "component_id_contract": "rc1:+SHA256(canonical_bytes({rule: krino.v3.whole_component/v1, member_ids: sorted_member_ids}))",
    }
    return components, evidence


def assigned_roles(components: Sequence[rec.Component], mapping: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    selected = dict(mapping["assignment"])
    require(len(selected) == EXPECTED_COMPONENTS, "selected assignment component count mismatch")
    require(set(selected) == {component.id for component in components}, "selected/rebuilt component ID sets differ")
    require(set(selected.values()) <= set(ROLES), "selected assignment contains invalid role")
    row_roles = {row.id: selected[component.id] for component in components for row in component.rows}
    require(len(row_roles) == sum(EXPECTED_COUNTS.values()), "selected row assignment count mismatch")
    require(Counter(row_roles.values()) == Counter(EXPECTED_COUNTS), "selected row role counts mismatch")
    digest = rec.sha256_bytes(canonical(dict(sorted(selected.items()))))
    require(digest == EXPECTED_ASSIGNMENT, f"selected assignment digest mismatch: {digest}")
    reported_rows = {row["row_id"]: row for row in mapping["row_assignments"]}
    require(set(reported_rows) == set(row_roles), "selected row assignment ID coverage mismatch")
    row_component = {row.id: component.id for component in components for row in component.rows}
    for row_id, assigned in row_roles.items():
        report = reported_rows[row_id]
        require(report["assigned_role"] == assigned, f"selected row role mismatch: {row_id}")
        require(report["component_id"] == row_component[row_id], f"selected row component mismatch: {row_id}")
    return selected, row_roles


def validate_selected_assignment(rows: Sequence[rec.Row], before_roles: Mapping[str, str], components: Sequence[rec.Component], selected: Mapping[str, str], row_roles: Mapping[str, str], pairs: list[dict[str, Any]], mapping: Mapping[str, Any], repo: Path) -> dict[str, Any]:
    flat_rows = list(rows)
    row_by_id = {row.id: row for row in flat_rows}
    require(len(row_by_id) == len(flat_rows) and set(row_by_id) == set(before_roles) == set(row_roles), "production/before/assigned row ID sets differ")
    acceptance = rec.validate_assignment(flat_rows, list(components), selected)
    require(acceptance["status"] == "PASS", f"selected structural assignment failed: {acceptance['errors']}")
    require(acceptance["role_counts"] == EXPECTED_COUNTS, "structural role counts mismatch")
    require(acceptance["component_count"] == EXPECTED_COMPONENTS, "structural component count mismatch")
    require(acceptance["mixed_old_registry_components"] == EXPECTED_MIXED_COMPONENTS and acceptance["mixed_old_registry_rows"] == EXPECTED_MIXED_ROWS, "structural mixed-component counts mismatch")
    moved_before = sum(row_roles[row_id] != before_roles[row_id] for row_id in row_roles)
    require(moved_before == mapping["moved_against_before_role"] == EXPECTED_MOVED_BEFORE, f"selected before-role moved mismatch: {moved_before}")
    prior_roles = {row["row_id"]: row["prior_role"] for row in mapping["row_assignments"]}
    production_prior_roles = {row.id: row.old_role for row in flat_rows}
    require(production_prior_roles == prior_roles, "mapping prior-role baseline differs from production derivative rows")
    moved_prior = sum(row_roles[row_id] != prior_roles[row_id] for row_id in row_roles)
    require(moved_prior == mapping["moved_against_prior_role"] == EXPECTED_MOVED_PRIOR, f"selected prior-role moved mismatch: {moved_prior}")
    formula = sum(component.size - component.old_roles[selected[component.id]] for component in components)
    require(formula == moved_prior, f"production moved_rows formula mismatch: {formula} vs prior {moved_prior}")

    before_pair_counts = Counter()
    for pair in pairs:
        left_role = before_roles[pair["left_id"]]
        right_role = before_roles[pair["right_id"]]
        if left_role != right_role:
            require(left_role in ROLES and right_role in ROLES, "near edge has invalid before role")
            key = (left_role, right_role) if ROLES.index(left_role) < ROLES.index(right_role) else (right_role, left_role)
            before_pair_counts[key] += 1
    expected_before_counts = {key: value for key, value in EXPECTED_PAIR_COUNTS.items() if key != ("all_role", "all_role")}
    require(dict(before_pair_counts) == expected_before_counts, f"complete-graph before-role pair counts mismatch: {dict(before_pair_counts)}")

    sys.path.insert(0, str(repo.resolve()))
    from model.evaluation.v3_batch import leakage_gate as lg
    parsed = {}
    for role in ROLES:
        role_rows = []
        for row_id, assigned in row_roles.items():
            if assigned != role:
                continue
            row = row_by_id[row_id]
            source = rec._json_value(row.source)
            role_rows.append({
                "row_id": row_id, "pool": "train" if role == "train" else "eval",
                "batch": row.batch, "split": row.registry_split,
                "cluster_id": row.prior_cluster_id, "source_id": row.source_name,
                "source_family": row.source_name, "origin_split": row.registry_split,
                "label": source.get("label"), "text": row.state,
            })
        parsed[role] = lg.parse_rows(json.dumps(row, sort_keys=True) for row in role_rows)
    remaining = []
    for index, left in enumerate(ROLES):
        for right in ROLES[index + 1:]:
            forward = lg.near_pairs(parsed[left], parsed[right], 0.7, 5)
            reverse = lg.near_pairs(parsed[right], parsed[left], 0.7, 5)
            normalized = {(min(a, b), max(a, b), score) for a, b, score in forward + reverse}
            remaining.extend({"left_id": a, "right_id": b, "left_role": left, "right_role": right, "jaccard": score} for a, b, score in sorted(normalized))
    require(not remaining, f"selected assignment has cross-role near pairs: {remaining[:20]}")
    return {
        "schema": "krino.v3.near_union_assignment_verification/v1",
        "status": "PASS",
        "structural_acceptance": acceptance,
        "exact_role_counts": dict(Counter(row_roles.values())),
        "moved_against_before_role": moved_before,
        "moved_against_prior_role": moved_prior,
        "production_moved_rows_formula_prior_role": formula,
        "assignment_digest": EXPECTED_ASSIGNMENT,
        "cross_role_near_pair_count": len(remaining),
        "cross_role_near_pairs": remaining,
        "recomputed_pair_counts_before_assignment": {f"{left}|{right}": before_pair_counts[(left, right)] for left, right in expected_before_counts},
        "near_edge_count_verified": len(pairs),
        "baseline_note": "before_role is the previous candidate current role; prior_role is the production derivative historical role; 296 rows differ",
        "native_launch_allowed": False,
    }


def copy_derivative_inputs(source: Path, staging: Path) -> None:
    """Copy the verified derivative without following symlinks or overwriting."""
    derivative = source / ".derivative"
    require(derivative.is_dir() and not derivative.is_symlink(), "source derivative missing")
    destination = staging / ".derivative"
    destination.mkdir()
    for path in sorted(derivative.rglob("*")):
        relative = path.relative_to(derivative)
        target = destination / relative
        require(not path.is_symlink() and not target.is_symlink(), f"symlink in derivative inputs: {path}")
        if path.is_dir():
            target.mkdir(exist_ok=True)
        else:
            require(path.is_file(), f"non-file derivative entry: {path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            quarantine._copy_file_no_symlink(path, target)


def write_near_union_candidate(source: Path, mapping_path: Path, pairs_path: Path, repo: Path, wrapper_path: Path, exporter_path: Path, output: Path, temporary_parent: Path, created_at: str | None = None) -> dict[str, Any]:
    """Publish a NEW root only after all selected-mapping checks pass."""
    source = source.resolve()
    output = output.resolve()
    temporary_parent = temporary_parent.resolve()
    expected_implementation = implementation_hashes()
    require(not output.exists(), f"refusing to overwrite remediation output: {output}")
    require(output != source and source not in output.parents and output not in source.parents, "remediation output overlaps source candidate")
    require(not temporary_parent.exists(), f"temporary parent already exists: {temporary_parent}")
    require(temporary_parent != output and output not in temporary_parent.parents and temporary_parent not in output.parents, "temporary parent overlaps output")
    mapping = load_selected_mapping(mapping_path, pairs_path)
    pairs = load_pair_groups(pairs_path)
    _records, before_roles, before, source_bindings, wrapper, exporter, dep = load_source_candidate(source, repo, wrapper_path, exporter_path)
    candidate_provenance = read_jsonl(source / "candidate/provenance.jsonl")
    require(before_roles == {row["id"]: row["role"] for row in candidate_provenance}, "verified loader/current candidate role mismatch")

    temporary_parent.mkdir(parents=True)
    nested_root = temporary_parent / "nested-root"
    nested_root.mkdir()
    outer_staging = temporary_parent / "outer-staging"
    outer_staging.mkdir()
    try:
        copy_derivative_inputs(source, outer_staging)
        quarantine._copy_file_no_symlink(source / "quarantine.json", outer_staging / "quarantine.json")
        quarantine._copy_file_no_symlink(source / "manifest.json", outer_staging / "manifest.json")
        rebind_derivative_inputs(source, outer_staging)
        bundle = load_production_bundle(outer_staging)
        source_components = read_jsonl(source / "candidate/components.jsonl")
        components, evidence = build_near_union_components(bundle.rows, source_components, pairs)
        selected, row_roles = assigned_roles(components, mapping)
        verification = validate_selected_assignment(bundle.rows, before_roles, components, selected, row_roles, pairs, mapping, repo)
        require(file_fingerprints(source) == before, "source candidate changed during validation")

        # The production writer publishes only the nested candidate into its own
        # staging root. The outer root is assembled separately below.
        with production_relation_override(components, selected):
            result = rec._write_reconciliation_unlocked(
                bundle, nested_root / "candidate",
                targets={"model_selection": EXPECTED_COUNTS["model_selection"], "eval": EXPECTED_COUNTS["eval"]},
                created_at=created_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                max_subset_values=64, max_order_trials=16,
                expected_component_count=EXPECTED_COMPONENTS,
                expected_mixed_components=EXPECTED_MIXED_COMPONENTS,
                expected_mixed_rows=EXPECTED_MIXED_ROWS,
            )
        require(result["assignment_canonical_sha256"] == EXPECTED_ASSIGNMENT, "serialized assignment digest differs from selected mapping")
        require(result["actual_counts"] == EXPECTED_COUNTS, "serialized role counts differ")
        require(result["acceptance"]["status"] == "PASS", "serialized structural acceptance failed")
        nested_candidate = nested_root / "candidate"
        add_near_union_evidence(nested_candidate, evidence, verification, mapping_path, pairs_path, before, source_bindings)
        with production_relation_override(components, selected):
            rec._verify_semantic_artifact(nested_candidate, bundle=bundle)
        verify_near_union_artifact(nested_candidate, components, selected, row_roles, pairs, verification)

        # Move the verified candidate beside its derivative, rebind every
        # path-dependent hash to the final root, then publish atomically.
        nested_candidate.rename(outer_staging / "candidate")
        quarantine._rebind_published_paths(outer_staging, output)
        rebind_near_union_evidence(outer_staging, output)
        refresh_outer_root_metadata(outer_staging)
        require(root_manifest_implementation(outer_staging) == expected_implementation, "staged root implementation binding mismatch")
        quarantine._publish_root(outer_staging, output)
        require(file_fingerprints(source) == before, "source candidate changed during publication")
        temporary_prefix = os.fsencode(str(temporary_parent))
        for path in output.rglob("*"):
            if path.is_file():
                require(temporary_prefix not in path.read_bytes(), f"temporary path survived publication: {path}")

        # Reconstruct the production bundle from the actual published derivative.
        # This is the same rec.load_input path used by Native's exact loader.
        published_bundle = load_production_bundle(output)
        with production_relation_override(components, selected):
            rec._verify_semantic_artifact(output / "candidate", bundle=published_bundle)
        published_verification = verify_near_union_artifact(output / "candidate", components, selected, row_roles, pairs, verification)
        require(published_verification["status"] == "PASS", "published near-union verification failed")
        published_outer_verification = verify_outer_root(output)
        native_loader_verification = quarantine.verify_quarantine_candidate(output)
        require(native_loader_verification["status"] == "LIMITED_STATIC_PASS_ORIGINAL_RECOMPUTATION_REQUIRED" and native_loader_verification["native_launch_allowed"] is False, "exact Native loader verification failed")
        return {
            "output": str(output), "candidate": str(output / "candidate"),
            "root_manifest_sha256": sha256_file(output / "manifest.json"),
            "candidate_manifest_sha256": sha256_file(output / "candidate/manifest.json"),
            "root_sums_sha256": sha256_file(output / "SHA256SUMS.json"),
            "candidate_sums_sha256": sha256_file(output / "candidate/SHA256SUMS.json"),
            "assignment_canonical_sha256": EXPECTED_ASSIGNMENT,
            "role_files": read_json(output / "candidate/manifest.json")["role_files"],
            "provenance_sha256": read_json(output / "candidate/manifest.json")["provenance_file"]["sha256"],
            "verification": published_verification,
            "outer_verification": published_outer_verification,
            "native_loader_verification": native_loader_verification,
            "implementation_sha256": expected_implementation,
            "source_unchanged": True,
            "native_launch_allowed": False,
        }
    except Exception:
        shutil.rmtree(outer_staging, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(temporary_parent, ignore_errors=True)


class production_relation_override:
    """Scope the existing writer/verifier to a pinned near-union relation."""

    def __init__(self, components: Sequence[rec.Component], assignment: Mapping[str, str]):
        self.components = list(components)
        self.assignment = dict(assignment)
        self.original_build = rec.build_components
        self.original_optimize = rec.optimize_assignment

    def __enter__(self):
        components = self.components
        assignment = self.assignment

        def build_override(rows, **kwargs):
            require({row.id for row in rows} == {row.id for component in components for row in component.rows}, "override row set differs from pinned near-union components")
            return list(components)

        def optimize_override(built_components, **kwargs):
            built = list(built_components)
            require(len(built) == len(components) and all(actual is expected for actual, expected in zip(built, components)), "optimizer substituted the pinned near-union relation")
            require({component.id for component in built} == set(assignment), "override assignment component set mismatch")
            flat_rows = [row for component in built for row in component.rows]
            acceptance = rec.validate_assignment(flat_rows, built, assignment)
            require(acceptance["status"] == "PASS", f"override structural validation failed: {acceptance['errors']}")
            report = {
                "algorithm": "pinned independently verified near-union assignment",
                "joint_optimality_claimed": False,
                "targets": kwargs.get("targets", rec.DEFAULT_TARGETS),
                "target_semantics": "exact selected mapping; no optimizer substitution",
                "assignment_digest": rec.sha256_bytes(rec._assignment_canonical(assignment)),
                "pinned": True,
            }
            return dict(assignment), report

        rec.build_components = build_override
        rec.optimize_assignment = optimize_override
        return self

    def __exit__(self, exc_type, exc, tb):
        rec.build_components = self.original_build
        rec.optimize_assignment = self.original_optimize
        return False


def rebind_derivative_inputs(source: Path, staging: Path) -> None:
    """Make a copied derivative self-contained and refresh its hash chain."""
    source_derivative = source / ".derivative"
    derivative = staging / ".derivative"
    snapshot_dir = derivative / "snapshot"
    provenance_path = snapshot_dir / "provenance.jsonl"
    provenance = read_jsonl(provenance_path)
    for row in provenance:
        for key in ("registry_manifest_path", "source_rows_path"):
            value = Path(row[key])
            require(value.is_absolute() and source_derivative in value.parents, f"derivative provenance path escape: {value}")
            row[key] = str(derivative / value.relative_to(source_derivative))
    provenance_path.write_bytes(rec.jsonl_bytes(provenance))

    manifest_path = snapshot_dir / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["provenance_file"]["sha256"] = sha256_file(provenance_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    manifest_sha256 = sha256_file(manifest_path)
    sums_path = snapshot_dir / "SHA256SUMS.json"
    sums = read_json(sums_path)
    sums["manifest_sha256"] = manifest_sha256
    sums["files"] = {
        path.name: sha256_file(path)
        for path in sorted(snapshot_dir.iterdir())
        if path.is_file() and path.name != "SHA256SUMS.json"
    }
    sums_path.write_bytes(rec.json_bytes(sums))

    root_manifest_path = staging / "manifest.json"
    root_manifest = read_json(root_manifest_path)
    root_manifest["filtered_snapshot_manifest_sha256"] = manifest_sha256
    root_manifest_path.write_bytes(rec.json_bytes(root_manifest))
    source_prefix = os.fsencode(str(source))
    for path in derivative.rglob("*"):
        if path.is_file():
            require(source_prefix not in path.read_bytes(), f"source path survived derivative rebind: {path}")


def load_production_bundle(root: Path) -> rec.InputBundle:
    """Load the exact production inputs used by Native's independent verifier."""
    implementation_hashes()
    root = root.resolve()
    manifest = read_json(root / "manifest.json")
    derivative = root / ".derivative"
    totals_path = derivative / "totals.json"
    totals = read_json(totals_path)
    batch_count = sum(len(totals.get(key, [])) for key in ("generic_batches", "public_batches", "salvage_batches"))
    return rec.load_input(
        derivative / "snapshot", derivative / "registry", totals_path,
        expected_snapshot_sha256=manifest["filtered_snapshot_manifest_sha256"],
        expected_totals_sha256=manifest["filtered_totals_sha256"],
        expected_batch_count=batch_count,
        expected_total=manifest["retained_row_count"],
        allow_legacy_absent_label_kind=True,
        recipe_dir=derivative / "recipes",
        protected_manifest=derivative / "protected/protected_hashes.json",
        protected_dir=derivative / "protected/ref",
    )


def refresh_candidate_hash_bindings(candidate: Path) -> None:
    """Bind the final reconciliation bytes, then manifest, then nested SUMS."""
    manifest_path = candidate / "manifest.json"
    reconciliation_path = candidate / "reconciliation.json"
    manifest = read_json(manifest_path)
    manifest["reconciliation_file"]["sha256"] = sha256_file(reconciliation_path)
    manifest_path.write_bytes(rec.json_bytes(manifest))
    sums_path = candidate / "SHA256SUMS.json"
    sums = read_json(sums_path)
    sums["manifest_sha256"] = sha256_file(manifest_path)
    sums["files"] = {
        str(path.relative_to(candidate)): sha256_file(path)
        for path in sorted(candidate.rglob("*"))
        if path.is_file() and str(path.relative_to(candidate)) != "SHA256SUMS.json"
    }
    sums_path.write_bytes(rec.json_bytes(sums))


def add_near_union_evidence(candidate: Path, evidence: Mapping[str, Any], verification: Mapping[str, Any], mapping_path: Path, pairs_path: Path, source_fingerprints: Mapping[str, str], source_bindings: Mapping[str, Any]) -> None:
    """Add explicit near-union inputs and verification without granting launch."""
    payload = {
        **evidence,
        "selected_mapping_path": str(mapping_path),
        "selected_mapping_sha256": sha256_file(mapping_path),
        "selected_pairs_path": str(pairs_path),
        "selected_pairs_sha256": sha256_file(pairs_path),
        "source_candidate_fingerprints": dict(sorted(source_fingerprints.items())),
        "source_byte_bindings": source_bindings,
        "assignment_verification": verification,
        "external_gates": "PENDING_NOT_CERTIFIED",
        "independent_heldout_exported": False,
        "native_launch_allowed": False,
        "native_launch_clearance": "NOT_GRANTED",
    }
    rec.write_new(candidate / "near-union-evidence.json", rec.json_bytes(payload))
    rec.write_new(candidate / "near-union-assignment-verification.json", rec.json_bytes(verification))
    # Bind the additional evidence into both manifests and the nested SUMS.
    for name in ("manifest.json", "reconciliation.json"):
        path = candidate / name
        value = read_json(path)
        value["near_union_evidence"] = {
            "file": "near-union-evidence.json",
            "schema": NEAR_UNION_SCHEMA,
            "sha256": sha256_file(candidate / "near-union-evidence.json"),
        }
        value["near_union_assignment_verification"] = {
            "file": "near-union-assignment-verification.json",
            "sha256": sha256_file(candidate / "near-union-assignment-verification.json"),
            "status": verification["status"],
            "cross_role_near_pair_count": verification["cross_role_near_pair_count"],
            "moved_against_before_role": verification["moved_against_before_role"],
            "moved_against_prior_role": verification["moved_against_prior_role"],
        }
        path.write_bytes(rec.json_bytes(value))
    refresh_candidate_hash_bindings(candidate)


def rebind_near_union_evidence(staging: Path, output: Path) -> None:
    """Rebind evidence paths and all dependent manifest/SUMS hashes."""
    candidate = staging / "candidate"
    evidence_path = candidate / "near-union-evidence.json"
    evidence = read_json(evidence_path)
    prefix = str(staging)
    def rebind(value):
        if isinstance(value, str) and (value == prefix or value.startswith(prefix + "/")):
            return str(output) + value[len(prefix):]
        if isinstance(value, list):
            return [rebind(item) for item in value]
        if isinstance(value, dict):
            return {key: rebind(item) for key, item in value.items()}
        return value
    evidence = rebind(evidence)
    evidence_path.write_bytes(rec.json_bytes(evidence))
    for name in ("manifest.json", "reconciliation.json"):
        path = candidate / name
        value = read_json(path)
        value["near_union_evidence"]["sha256"] = sha256_file(evidence_path)
        value["near_union_assignment_verification"]["sha256"] = sha256_file(candidate / "near-union-assignment-verification.json")
        path.write_bytes(rec.json_bytes(value))
    refresh_candidate_hash_bindings(candidate)


def refresh_outer_root_metadata(staging: Path) -> None:
    """Refresh root quarantine metadata and SUMS after nested remediation."""
    candidate = staging / "candidate"
    nested_manifest = read_json(candidate / "manifest.json")
    nested_reconciliation = read_json(candidate / "reconciliation.json")
    root_manifest_path = staging / "manifest.json"
    root_manifest = read_json(root_manifest_path)
    root_manifest["candidate"] = {
        "directory": "candidate",
        "manifest_sha256": sha256_file(candidate / "manifest.json"),
        "reconciliation_id": nested_reconciliation["reconciliation_id"],
    }
    root_manifest["created_at"] = nested_manifest["created_at"]
    root_manifest["filtered_snapshot_manifest_sha256"] = sha256_file(staging / ".derivative/snapshot/manifest.json")
    root_manifest["filtered_totals_sha256"] = sha256_file(staging / ".derivative/totals.json")
    root_manifest["role_counts"] = nested_reconciliation["actual_counts"]
    root_manifest["retained_row_count"] = sum(nested_reconciliation["actual_counts"].values())
    root_manifest["implementation_sha256"] = implementation_hashes()
    root_manifest["near_union_evidence"] = nested_manifest["near_union_evidence"]
    root_manifest["near_union_assignment_verification"] = nested_manifest["near_union_assignment_verification"]
    root_manifest["external_gates"] = "PENDING_NOT_CERTIFIED"
    root_manifest["native_launch_allowed"] = False
    root_manifest["native_launch_clearance"] = "NOT_GRANTED"
    root_manifest["independent_heldout_exported"] = False
    root_manifest["heldout_contamination_status"] = "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED"
    root_manifest_path.write_bytes(rec.json_bytes(root_manifest))
    # _publish_root creates the final root SUMS write-once after this manifest
    # is final. A preexisting marker would make publication fail or go stale.
    require(not (staging / "SHA256SUMS.json").exists(), "outer root SUMS must be created by publisher")


def root_manifest_implementation(staging: Path) -> dict[str, str]:
    return read_json(staging / "manifest.json")["implementation_sha256"]


def verify_outer_root(root: Path) -> dict[str, Any]:
    """Fail closed on root implementation, candidate, evidence, and SUMS bindings."""
    manifest = read_json(root / "manifest.json")
    candidate_manifest = read_json(root / "candidate/manifest.json")
    reconciliation = read_json(root / "candidate/reconciliation.json")
    require(manifest["implementation_sha256"] == implementation_hashes(), "published root implementation hash mismatch")
    require(manifest["candidate"]["manifest_sha256"] == sha256_file(root / "candidate/manifest.json"), "published root candidate manifest hash mismatch")
    require(manifest["candidate"]["reconciliation_id"] == reconciliation["reconciliation_id"], "published root reconciliation ID mismatch")
    require(manifest["role_counts"] == EXPECTED_COUNTS and manifest["retained_row_count"] == sum(EXPECTED_COUNTS.values()), "published root role counts mismatch")
    require(manifest["near_union_evidence"] == candidate_manifest["near_union_evidence"] == reconciliation["near_union_evidence"], "published root near-union evidence binding mismatch")
    require(manifest["near_union_assignment_verification"] == candidate_manifest["near_union_assignment_verification"] == reconciliation["near_union_assignment_verification"], "published root near-union verification binding mismatch")
    require(manifest["native_launch_allowed"] is False and manifest["external_gates"] == "PENDING_NOT_CERTIFIED", "published root grants launch")
    sums = read_json(root / "SHA256SUMS.json")
    actual = {
        str(path.relative_to(root)): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and str(path.relative_to(root)) != "SHA256SUMS.json"
    }
    require(sums["files"] == actual, "published root SUMS file map mismatch")
    require(sums["manifest_sha256"] == actual["manifest.json"], "published root SUMS manifest hash mismatch")
    require("candidate/SHA256SUMS.json" in actual, "published root SUMS omits nested SUMS")
    return {"status": "PASS", "root_manifest_sha256": actual["manifest.json"], "root_sums_sha256": sha256_file(root / "SHA256SUMS.json"), "implementation_sha256": manifest["implementation_sha256"], "native_launch_allowed": False}


def verify_near_union_artifact(candidate: Path, components: Sequence[rec.Component], selected: Mapping[str, str], row_roles: Mapping[str, str], pairs: Sequence[Mapping[str, Any]], verification: Mapping[str, Any]) -> dict[str, Any]:
    """Fail closed on any assignment, evidence, hash, or near-gate mismatch."""
    candidate = candidate.resolve()
    manifest = read_json(candidate / "manifest.json")
    reconciliation = read_json(candidate / "reconciliation.json")
    assignment = read_json(candidate / "assignment.json")
    components_data = read_jsonl(candidate / "components.jsonl")
    require(assignment == dict(sorted(selected.items())), "published assignment differs from selected mapping")
    require(rec.sha256_bytes(rec._assignment_canonical(assignment)) == EXPECTED_ASSIGNMENT, "published assignment digest mismatch")
    require(len(components_data) == len(components) == EXPECTED_COMPONENTS, "published component count mismatch")
    expected_components = {component.id: component for component in components}
    require({item["component_id"] for item in components_data} == set(expected_components), "published component ID set mismatch")
    for item in components_data:
        component = expected_components[item["component_id"]]
        require(item["member_ids"] == list(component.member_ids), f"published component members mismatch: {component.id}")
        require(item["rule"] == rec.COMPONENT_RULE_VERSION, f"published component rule mismatch: {component.id}")
        require(item["assigned_role"] == selected[component.id], f"published component role mismatch: {component.id}")
        require(item["assigned_registry_split"] == rec.REGISTRY_SPLIT[selected[component.id]], f"published component split mismatch: {component.id}")
        expected_id = "rc1:" + rec.sha256_bytes(canonical({"rule": rec.COMPONENT_RULE_VERSION, "member_ids": item["member_ids"]}))
        require(item["component_id"] == expected_id, f"published component identity mismatch: {component.id}")
    require(reconciliation["actual_counts"] == EXPECTED_COUNTS, "published role counts mismatch")
    require(manifest["reconciliation_file"]["sha256"] == sha256_file(candidate / "reconciliation.json"), "published reconciliation file hash mismatch")
    require(manifest["counts"]["total"] == sum(EXPECTED_COUNTS.values()), "published total count mismatch")
    require(manifest["counts"]["registry_train"] == EXPECTED_COUNTS["train"], "published registry train count mismatch")
    require(manifest["counts"]["registry_eval"] == EXPECTED_COUNTS["model_selection"] + EXPECTED_COUNTS["eval"], "published registry eval count mismatch")
    require(manifest["native_launch_allowed"] is False and reconciliation["native_launch_allowed"] is False, "published launch flag changed")
    require(manifest["independent_heldout_exported"] is False, "published heldout export flag changed")
    require(manifest["status"] == "RECONCILED_CANDIDATE_GATES_PENDING", "published candidate status changed")
    require(reconciliation["status"] == "STRUCTURAL_PASS_GATES_PENDING", "published reconciliation status changed")

    evidence = read_json(candidate / "near-union-evidence.json")
    require(evidence["schema"] == NEAR_UNION_SCHEMA, "near-union evidence schema mismatch")
    require(evidence["near_edges_internal"] is True and evidence["near_edge_count"] == len(pairs), "near-union edge evidence mismatch")
    require(evidence["selected_mapping_sha256"] == EXPECTED_MAPPING and evidence["selected_pairs_sha256"] == EXPECTED_PAIRS, "near-union input hash mismatch")
    require(evidence["assignment_verification"]["cross_role_near_pair_count"] == 0, "near-union verification reports cross-role pairs")
    require(evidence["assignment_verification"]["moved_against_before_role"] == EXPECTED_MOVED_BEFORE, "near-union before-role moved evidence mismatch")
    require(evidence["assignment_verification"]["moved_against_prior_role"] == EXPECTED_MOVED_PRIOR, "near-union prior-role moved evidence mismatch")
    require(evidence["native_launch_allowed"] is False and evidence["external_gates"] == "PENDING_NOT_CERTIFIED", "near-union evidence grants launch")
    require(manifest["near_union_evidence"]["sha256"] == sha256_file(candidate / "near-union-evidence.json"), "manifest near-union evidence hash mismatch")
    require(reconciliation["near_union_evidence"]["sha256"] == sha256_file(candidate / "near-union-evidence.json"), "reconciliation near-union evidence hash mismatch")
    sums = read_json(candidate / "SHA256SUMS.json")
    actual = {
        str(path.relative_to(candidate)): sha256_file(path)
        for path in sorted(candidate.rglob("*"))
        if path.is_file() and str(path.relative_to(candidate)) != "SHA256SUMS.json"
    }
    require(sums["files"] == actual, "published nested SUMS file map mismatch")
    require(sums["manifest_sha256"] == actual["manifest.json"], "published nested SUMS manifest hash mismatch")

    # Recompute all supplied near edges against the published row roles.
    provenance = {row["id"]: row for row in read_jsonl(candidate / "provenance.jsonl")}
    require(set(provenance) == set(row_roles), "published provenance/assignment ID sets differ")
    for row_id, role in row_roles.items():
        require(provenance[row_id]["role"] == role, f"published provenance role mismatch: {row_id}")
    remaining = [pair for pair in pairs if provenance[pair["left_id"]]["role"] != provenance[pair["right_id"]]["role"]]
    require(not remaining, f"published assignment has cross-role near pairs: {remaining[:20]}")
    return {
        "status": "PASS",
        "schema": "krino.v3.near_union_artifact_verification/v1",
        "candidate_manifest_sha256": sha256_file(candidate / "manifest.json"),
        "candidate_sums_sha256": sha256_file(candidate / "SHA256SUMS.json"),
        "assignment_digest": EXPECTED_ASSIGNMENT,
        "component_count": len(components_data),
        "row_count": len(provenance),
        "role_counts": dict(Counter(row["role"] for row in provenance.values())),
        "cross_role_near_pair_count": len(remaining),
        "moved_against_before_role": verification["moved_against_before_role"],
        "moved_against_prior_role": verification["moved_against_prior_role"],
        "native_launch_allowed": False,
        "external_gates": "PENDING_NOT_CERTIFIED",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--wrapper", type=Path, required=True)
    parser.add_argument("--exporter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temporary-parent", type=Path, required=True)
    parser.add_argument("--created-at")
    args = parser.parse_args(argv)
    result = write_near_union_candidate(args.source, args.mapping, args.pairs, args.repo, args.wrapper, args.exporter, args.output, args.temporary_parent, args.created_at)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
