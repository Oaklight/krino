"""Immutable public-only candidate with explicit legacy-V2 quarantine evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data.intake.normalize import content_key, norm_sha256
from data.v3 import registry_reconciliation as rec
from model.evaluation.order_sensitivity import option_count

SCHEMA = "krino.v3.registry_quarantine/v1"
SUMS_SCHEMA = "krino.v3.registry_quarantine_sums/v1"
REASON = "CURRENT_REVIEWED_ORIGINAL_ROW_AND_PROTECTED_SCREEN_EVIDENCE_UNAVAILABLE"
ROLES = rec.ROLES
MANDATORY_BLOCKERS = [
    "Reference, near-duplicate, generic protected, train-only, rendered-profile, and independent-heldout gates must be rerun and bound to this exact root artifact.",
    "Quarantined rows require newly rebuilt original-row and protected-reference evidence or continued quarantine; no gate is waived.",
    "Native adapter and owner review are required; this candidate is not launch eligible.",
]
RECONCILIATION_FIELDS = {
    "schema", "status", "created_at", "reconciliation_id", "component_rule",
    "source_snapshot", "source_snapshot_sha256", "canonical_totals_path", "canonical_totals_sha256",
    "registry_hash_contract", "parent_file_sha256", "parent_split_gate", "registries",
    "assignment_file", "assignment_canonical_sha256", "components_file", "composition",
    "state_char_length", "optimizer", "targets", "target_deltas", "target_status", "actual_counts",
    "acceptance", "admission_replay", "reference_evidence", "label_kind_compatibility",
    "criteria_order_report", "lane_metadata", "provenance_compatibility", "implementation_sha256",
    "blockers", "native_launch_allowed", "independent_heldout_exported", "heldout_contamination_status",
}
ROOT_FIELDS = {
    "schema", "status", "created_at", "reason", "original_snapshot_manifest_sha256",
    "original_totals_sha256", "filtered_snapshot_manifest_sha256", "filtered_totals_sha256",
    "filtered_source_sha256", "derivative_root", "path_map", "recipe_dir",
    "protected_manifest", "protected_dir", "quarantine_file", "candidate", "role_counts",
    "retained_row_count", "quarantined_row_count", "implementation_sha256",
    "native_launch_allowed", "independent_heldout_exported", "wave3_certified",
    "native_launch_clearance", "heldout_contamination_status", "external_gates", "blockers",
    "auxiliary_original_evidence", "expected_external_evidence", "expected_recipe_batches",
}
# The only permitted root-field additions are the exact near-union evidence
# objects emitted by the independently tested remediation builder.  Anything
# else still fails closed.
NEAR_UNION_ROOT_FIELDS = {"near_union_evidence", "near_union_assignment_verification"}
NEAR_UNION_EVIDENCE_SCHEMA = "krino.v3.near_union_evidence/v1"
NEAR_UNION_VERIFICATION_SCHEMA = "krino.v3.near_union_assignment_verification/v1"
NEAR_UNION_SOURCE_ROOT_SHA256 = "59ef7516ca3a038224a64133e45b99570ec5fca5153732bff3afe8bc9c355afe"
NEAR_UNION_SOURCE_CANDIDATE_SHA256 = "43cc584cff7af88a061222741ba11e12acca9d3521990dbcbdccd500aa2d665b"
NEAR_UNION_MAPPING_SHA256 = "e34f47ebed6c2f1d50bc8f394986ba6b53bad3d05ec79368bdd51f9c70aaa737"
NEAR_UNION_PAIRS_SHA256 = "0b0de71074446364b7b85b81f737695bfa1b11bafc44f71cf2c70354c2233fdf"
NEAR_UNION_ASSIGNMENT_SHA256 = "a2911fe88023d94df8377e41fb9d79e704bc451914d67f2a82ca47035adca214"
NEAR_UNION_COUNTS = {"train": 16211, "model_selection": 542, "eval": 532}
NEAR_UNION_COMPONENTS = 15282
NEAR_UNION_MOVED_BEFORE = 2048
NEAR_UNION_MOVED_PRIOR = 1869


def _require_root_fields(manifest: Mapping[str, Any]) -> None:
    """Require the legacy exact root fields plus the pinned near-union objects."""
    fields = set(manifest)
    require(fields == ROOT_FIELDS or fields == ROOT_FIELDS | NEAR_UNION_ROOT_FIELDS, "quarantine root schema fields mismatch")
    if fields == ROOT_FIELDS:
        return
    evidence = manifest.get("near_union_evidence")
    verification = manifest.get("near_union_assignment_verification")
    require(isinstance(evidence, dict) and set(evidence) == {"file", "schema", "sha256"}, "near-union root evidence fields mismatch")
    require(evidence.get("file") == "near-union-evidence.json" and evidence.get("schema") == NEAR_UNION_EVIDENCE_SCHEMA, "near-union root evidence identity mismatch")
    require(isinstance(verification, dict) and set(verification) == {"file", "sha256", "status", "cross_role_near_pair_count", "moved_against_before_role", "moved_against_prior_role"}, "near-union root verification fields mismatch")
    require(verification.get("file") == "near-union-assignment-verification.json" and verification.get("status") == "PASS", "near-union root verification identity mismatch")
    require(verification.get("cross_role_near_pair_count") == 0, "near-union root verification has cross-role pairs")
    require(verification.get("moved_against_before_role") == NEAR_UNION_MOVED_BEFORE and verification.get("moved_against_prior_role") == NEAR_UNION_MOVED_PRIOR, "near-union root moved counts mismatch")


def _near_union_components_from_candidate(candidate: Path, bundle_rows: Sequence[rec.Row]) -> list[rec.Component]:
    """Rebuild candidate component objects from verified rows and member IDs.

    The near-union relation itself is independently certified by the external
    audit; this lets the ordinary semantic verifier validate every other
    invariant against the exact candidate components instead of recomputing a
    different relation from derivative rows.  Candidate provenance is the
    authority for current/prior role and cluster bindings.
    """
    rows_by_id = {row.id: row for row in bundle_rows}
    provenance_by_id = {
        row.get("id"): row for row in rec.read_jsonl(candidate / "provenance.jsonl")
    }
    components = []
    for item in rec.read_jsonl(candidate / "components.jsonl"):
        member_ids = item.get("member_ids")
        require(isinstance(member_ids, list) and member_ids, "near-union component members missing")
        rows = []
        old_roles: Counter = Counter()
        for row_id in member_ids:
            require(row_id in rows_by_id, f"near-union component row absent from verified derivative: {row_id}")
            source = rows_by_id[row_id]
            provenance = provenance_by_id.get(row_id)
            require(isinstance(provenance, dict), f"near-union candidate provenance missing: {row_id}")
            # The builder binds Row to the old candidate's current role and
            # child-registry cluster. The separate old_roles counter uses the
            # prior role, exactly as the production optimizer does.
            row = rec.Row(
                id=source.id,
                state=source.state,
                group=source.group,
                task=source.task,
                k=source.k,
                lane=source.lane,
                source_name=source.source_name,
                batch=source.batch,
                old_role=source.old_role,
                registry_split=source.registry_split,
                prior_cluster_id=source.prior_cluster_id,
                content_sha256=source.content_sha256,
                content_key=source.content_key,
                typed=source.typed,
                source=source.source,
                registry=source.registry,
                provenance=provenance,
                source_role=provenance.get("source_role", source.source_role),
                allow_legacy_absent_label_kind=True,
                source_context=source.source_context,
                recipe_context=source.recipe_context,
            )
            prior_role = provenance.get("prior_role", source.old_role)
            require(prior_role in rec.ROLES, f"near-union prior role invalid: {row_id}")
            rows.append(row)
            old_roles[prior_role] += 1
        strata = {dimension: Counter() for dimension in rec.DIMENSIONS}
        for row in rows:
            for dimension, value in rec._dimension_values(row).items():
                strata[dimension][value] += 1
        components.append(rec.Component(item["component_id"], tuple(rows), strata, old_roles))
    return components


class _near_union_component_relation:
    """Scope the semantic verifier to the exact candidate near-union components."""

    def __init__(self, components: Sequence[rec.Component]):
        self.components = list(components)
        self.original_build = rec.build_components

    def __enter__(self) -> None:
        components = self.components

        def build_override(rows, **kwargs):
            require(
                {row.id for row in rows} == {row.id for component in components for row in component.rows},
                "near-union component row set differs from verified derivative",
            )
            return list(components)

        rec.build_components = build_override

    def __exit__(self, exc_type, exc, tb) -> bool:
        rec.build_components = self.original_build
        return False


def _require_near_union_artifacts(root: Path, manifest: Mapping[str, Any], candidate: Path, reconciliation: Mapping[str, Any], candidate_manifest: Mapping[str, Any]) -> None:
    """Verify the exact pinned near-union evidence and assignment before acceptance."""
    if "near_union_evidence" not in manifest:
        require(not (candidate / "near-union-evidence.json").exists() and not (candidate / "near-union-assignment-verification.json").exists(), "unexpected near-union artifacts in legacy candidate")
        return
    evidence_path = candidate / "near-union-evidence.json"
    verification_path = candidate / "near-union-assignment-verification.json"
    require(evidence_path.is_file() and verification_path.is_file(), "near-union artifacts missing")
    evidence = rec.read_json(evidence_path)
    verification = rec.read_json(verification_path)
    required_evidence = {
        "schema", "component_rule", "near_union_rule", "source_component_count",
        "near_union_component_count", "near_edge_count", "near_edges_internal",
        "pair_sha256", "threshold", "shingle_chars", "directions", "member_order",
        "component_id_contract", "selected_mapping_path", "selected_mapping_sha256",
        "selected_pairs_path", "selected_pairs_sha256", "source_candidate_fingerprints",
        "source_byte_bindings", "assignment_verification", "external_gates",
        "independent_heldout_exported", "native_launch_allowed", "native_launch_clearance",
    }
    require(set(evidence) == required_evidence, "near-union evidence fields mismatch")
    require(evidence.get("schema") == NEAR_UNION_EVIDENCE_SCHEMA, "near-union evidence schema mismatch")
    require(evidence.get("component_rule") == rec.COMPONENT_RULE_VERSION, "near-union component rule mismatch")
    require(evidence.get("near_union_rule") == "krino.v3.whole_component/v1+near_union_evidence/v1", "near-union rule mismatch")
    require(evidence.get("near_edges_internal") is True and evidence.get("near_edge_count") == 9510, "near-union edge evidence mismatch")
    require(evidence.get("pair_sha256") == NEAR_UNION_PAIRS_SHA256, "near-union pair hash mismatch")
    require(evidence.get("threshold") == 0.7 and evidence.get("shingle_chars") == 5, "near-union threshold mismatch")
    require(evidence.get("near_union_component_count") == NEAR_UNION_COMPONENTS, "near-union component count mismatch")
    require(evidence.get("selected_mapping_sha256") == NEAR_UNION_MAPPING_SHA256, "near-union mapping hash mismatch")
    require(evidence.get("selected_pairs_sha256") == NEAR_UNION_PAIRS_SHA256, "near-union pairs hash mismatch")
    require(evidence.get("external_gates") == "PENDING_NOT_CERTIFIED" and evidence.get("native_launch_allowed") is False and evidence.get("native_launch_clearance") == "NOT_GRANTED", "near-union evidence grants launch")
    require(evidence.get("independent_heldout_exported") is False, "near-union evidence exports heldout")
    require(manifest["near_union_evidence"]["sha256"] == rec.sha256_file(evidence_path), "root near-union evidence binding mismatch")
    require(candidate_manifest["near_union_evidence"]["sha256"] == rec.sha256_file(evidence_path), "candidate near-union evidence binding mismatch")
    require(reconciliation["near_union_evidence"]["sha256"] == rec.sha256_file(evidence_path), "reconciliation near-union evidence binding mismatch")
    require(manifest["near_union_assignment_verification"]["sha256"] == rec.sha256_file(verification_path), "root near-union verification binding mismatch")
    require(candidate_manifest["near_union_assignment_verification"]["sha256"] == rec.sha256_file(verification_path), "candidate near-union verification binding mismatch")
    require(reconciliation["near_union_assignment_verification"]["sha256"] == rec.sha256_file(verification_path), "reconciliation near-union verification binding mismatch")
    require(evidence.get("assignment_verification") == verification, "near-union verification embedded mismatch")
    require(set(verification) == {
        "schema", "status", "structural_acceptance", "exact_role_counts",
        "moved_against_before_role", "moved_against_prior_role",
        "production_moved_rows_formula_prior_role", "assignment_digest",
        "cross_role_near_pair_count", "cross_role_near_pairs",
        "recomputed_pair_counts_before_assignment", "near_edge_count_verified",
        "baseline_note", "native_launch_allowed",
    }, "near-union verification fields mismatch")
    require(verification.get("schema") == NEAR_UNION_VERIFICATION_SCHEMA and verification.get("status") == "PASS", "near-union verification schema/status mismatch")
    require(verification.get("assignment_digest") == NEAR_UNION_ASSIGNMENT_SHA256, "near-union assignment digest mismatch")
    require(verification.get("exact_role_counts") == NEAR_UNION_COUNTS, "near-union role counts mismatch")
    require(verification.get("moved_against_before_role") == NEAR_UNION_MOVED_BEFORE and verification.get("moved_against_prior_role") == NEAR_UNION_MOVED_PRIOR, "near-union moved counts mismatch")
    require(verification.get("production_moved_rows_formula_prior_role") == NEAR_UNION_MOVED_PRIOR, "near-union moved formula mismatch")
    require(verification.get("cross_role_near_pair_count") == 0 and verification.get("cross_role_near_pairs") == [], "near-union verification has cross-role pairs")
    require(verification.get("near_edge_count_verified") == 9510, "near-union verified edge count mismatch")
    require(verification.get("native_launch_allowed") is False, "near-union verification grants launch")
    require(evidence.get("source_candidate_fingerprints", {}).get("manifest.json") == NEAR_UNION_SOURCE_ROOT_SHA256, "near-union source root mismatch")
    require(evidence.get("source_candidate_fingerprints", {}).get("candidate/manifest.json") == NEAR_UNION_SOURCE_CANDIDATE_SHA256, "near-union source candidate mismatch")
    assignment = rec.read_json(candidate / "assignment.json")
    require(rec.sha256_bytes(rec._assignment_canonical(assignment)) == NEAR_UNION_ASSIGNMENT_SHA256, "near-union assignment file digest mismatch")


def _require_reconciliation_fields(reconciliation: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    if "near_union_evidence" not in manifest:
        require(set(reconciliation) == RECONCILIATION_FIELDS, "nested reconciliation schema fields mismatch")
        return
    require(set(reconciliation) == RECONCILIATION_FIELDS | NEAR_UNION_ROOT_FIELDS, "near-union reconciliation schema fields mismatch")
    require(reconciliation.get("near_union_evidence") == manifest["near_union_evidence"], "near-union reconciliation evidence mismatch")
    require(reconciliation.get("near_union_assignment_verification") == manifest["near_union_assignment_verification"], "near-union reconciliation verification mismatch")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise rec.ReconciliationError(message)


def _json(value: Any) -> Any:
    return rec._json_value(value)


def _write_json(path: Path, value: Any) -> None:
    rec.write_new(path, rec.json_bytes(value))


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    rec.write_new(path, rec.jsonl_bytes(rows))


def _require_no_symlink_components(path: Path) -> None:
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        require(not current.is_symlink(), f"symlink forbidden in path components: {current}")


def _validate_batch_entry(entry: Mapping[str, Any]) -> tuple[str, str]:
    batch = entry.get("batch")
    directory = entry.get("directory")
    for value, label in ((batch, "batch"), (directory, "directory")):
        require(
            isinstance(value, str) and bool(value) and Path(value).name == value
            and value not in (".", "..") and "/" not in value and "\\" not in value and "\x00" not in value,
            f"unsafe {label} path component: {value}",
        )
    return batch, directory


def _contained_batch_directory(root: Path, entry: Mapping[str, Any]) -> Path:
    _batch, directory = _validate_batch_entry(entry)
    root = root.absolute()
    path = (root / directory).absolute()
    require(root in path.parents, f"batch directory escapes registry root: {directory}")
    _require_no_symlink_components(path)
    require(path.resolve() == path, f"batch directory resolves outside lexical root: {directory}")
    return path


def _contained_source_path(root: Path, entry: Mapping[str, Any]) -> Path:
    batch, _directory = _validate_batch_entry(entry)
    directory = _contained_batch_directory(root, entry)
    root = root.absolute()
    if directory.name.endswith("-registry-admitted"):
        path = (root / f"{batch}-merged/rows.jsonl").absolute()
    else:
        path = directory / "rows.jsonl"
    require(root in path.parents, f"source path escapes registry root: {batch}")
    _require_no_symlink_components(path)
    require(path.resolve() == path, f"source path resolves outside lexical root: {batch}")
    return path


def _read_original(snapshot: Path, root: Path, totals_path: Path) -> dict[str, Any]:
    snapshot = snapshot.absolute()
    root = root.absolute()
    totals_path = totals_path.absolute()
    _require_no_symlink_components(snapshot)
    _require_no_symlink_components(root)
    _require_no_symlink_components(totals_path)
    _require_directory_without_symlinks(snapshot)
    require(root.is_dir() and not root.is_symlink(), f"original registry root missing or symlinked: {root}")
    require(totals_path.is_file() and not totals_path.is_symlink() and totals_path.resolve() == totals_path, "original totals path is missing or symlinked")
    snapshot = snapshot.resolve()
    root = root.resolve()
    totals_path = totals_path.resolve()
    declared_paths: set[Path] = set()
    required_paths: set[Path] = set()
    original_directories: set[Path] = set()
    auxiliary_directories: set[Path] = set()
    manifest_path = snapshot / "manifest.json"
    manifest = rec.read_json(manifest_path)
    require(manifest.get("schema") == "krino.v3.immutable_snapshot/v1", "original snapshot schema mismatch")
    manifest_sha = rec.sha256_file(manifest_path)
    sums = rec.read_json(snapshot / "SHA256SUMS.json")
    require(sums.get("schema") == "krino.v3.snapshot_sums/v1", "original sums schema mismatch")
    require(sums.get("manifest_sha256") == manifest_sha == sums.get("files", {}).get("manifest.json"), "original manifest hash mismatch")
    expected = {"manifest.json", "provenance.jsonl", *(f"{role}.jsonl" for role in ROLES)}
    require(set(sums.get("files", {})) == expected, "original snapshot file set mismatch")
    _inventory_snapshot(snapshot, expected | {"SHA256SUMS.json"}, declared_paths, required_paths, original_directories, auxiliary_directories)
    declared_paths.add(totals_path)
    required_paths.add(totals_path)
    roles: dict[str, list[dict[str, Any]]] = {}
    raw_lines: dict[str, list[bytes]] = {}
    for role in ROLES:
        path = snapshot / f"{role}.jsonl"
        actual = rec.sha256_file(path)
        require(sums["files"][path.name] == actual == manifest["role_files"][role]["sha256"], f"original role hash mismatch: {role}")
        lines = path.read_bytes().splitlines(keepends=True)
        require(all(line.strip() for line in lines), f"blank line in original frozen role file: {role}")
        rows = [rec._json_loads(line) for line in lines]
        rec._require_count(manifest["role_files"][role]["rows"], len(rows), f"original role count: {role}")
        require(len(lines) == len(rows), f"original frozen role line/row mismatch: {role}")
        roles[role] = rows
        raw_lines[role] = lines
    provenance_path = snapshot / "provenance.jsonl"
    provenance_sha = rec.sha256_file(provenance_path)
    require(sums["files"]["provenance.jsonl"] == provenance_sha == manifest["provenance_file"]["sha256"], "original provenance hash mismatch")
    provenance_rows = rec.read_jsonl(provenance_path)
    rec._require_count(manifest["provenance_file"]["rows"], len(provenance_rows), "original provenance count")
    provenance = {row["id"]: row for row in provenance_rows}
    require(len(provenance) == len(provenance_rows), "duplicate original provenance ID")
    totals_sha = rec.sha256_file(totals_path)
    require(manifest.get("canonical_totals_sha256") == totals_sha, "original totals binding mismatch")
    totals = rec.read_json(totals_path)
    frozen = {row["id"]: row for role_rows in roles.values() for row in role_rows}
    require(len(frozen) == sum(len(rows) for rows in roles.values()), "duplicate frozen row ID")
    require(set(frozen) == set(provenance), "frozen/provenance ID sets differ")
    old_roles = {row["id"]: role for role, rows in roles.items() for row in rows}
    entries = {}
    for key, lane in (("generic_batches", "public_seed"), ("public_batches", "public_seed"), ("salvage_batches", "v2_salvage")):
        for entry in totals.get(key, []):
            batch, _directory = _validate_batch_entry(entry)
            require(batch not in entries, f"duplicate totals batch: {batch}")
            entries[batch] = {**entry, "lane": lane}
    snapshot_batches = {entry["batch"]: entry for entry in manifest["batches"]}
    require(len(snapshot_batches) == len(manifest["batches"]), "duplicate original snapshot batch entry")
    require(set(snapshot_batches) == set(entries), "snapshot/totals batch sets differ")

    rows = []
    source_lines: dict[tuple[str, str], bytes] = {}
    source_id_batch: dict[str, str] = {}
    registry_evidence: dict[str, Any] = {}
    for batch, entry in entries.items():
        directory = _contained_batch_directory(root, entry)
        optional = {"recipe.json", "rows.jsonl"}
        _inventory_original_directory(
            directory, batch, mandatory=REGISTRY_MANDATORY_FILES, optional=optional,
            declared_paths=declared_paths, required_paths=required_paths,
            original_directories=original_directories, auxiliary_directories=auxiliary_directories,
        )
        registry_path = directory / "m3-split.json"
        registry_file_sha = rec.sha256_file(registry_path)
        require(registry_file_sha == entry["manifest_file_sha256"] == snapshot_batches[batch]["registry_manifest_sha256"], f"registry file binding mismatch: {batch}")
        registry = rec.read_json(registry_path)
        rec._verify_registry_manifest_strict(registry, f"original registry {batch}")
        require(registry.get("kind") == "v3_batch_manifest" and registry.get("batch_id") == batch, f"original registry identity mismatch: {batch}")
        registry_ids = [row["row_id"] for row in registry["rows"]]
        require(len(registry_ids) == len(set(registry_ids)), f"duplicate original registry row ID: {batch}")
        report_path = directory / "admission-verification.json"
        report_sha = rec.sha256_file(report_path)
        require(report_sha == entry["report_file_sha256"] == snapshot_batches[batch]["admission_report_sha256"], f"admission report hash binding mismatch: {batch}")
        report = rec.read_json(report_path)
        require(report.get("verification") == "PASS" and report.get("batch_id") == batch, f"original admission report not PASS/bound: {batch}")
        require(report.get("final_manifest_file_sha256") == registry_file_sha and report.get("final_manifest_sha256") == registry["manifest_sha256"], f"admission report registry binding mismatch: {batch}")
        registry_evidence[batch] = {
            "directory": entry["directory"],
            "file_sha256": registry_file_sha,
            "manifest_sha256": registry["manifest_sha256"],
            "admission_report_sha256": report_sha,
        }
        require(registry["manifest_sha256"] == entry["manifest_sha256"] == snapshot_batches[batch]["registry_manifest_content_sha256"], f"registry content binding mismatch: {batch}")
        source_path = _contained_source_path(root, entry)
        if source_path.parent != directory:
            _inventory_original_directory(
                source_path.parent, batch, mandatory={"rows.jsonl"}, optional=set(),
                declared_paths=declared_paths, required_paths=required_paths,
                original_directories=original_directories, auxiliary_directories=auxiliary_directories,
            )
        else:
            declared_paths.add(source_path)
            required_paths.add(source_path)
        source_sha = rec.sha256_file(source_path)
        require(source_sha == snapshot_batches[batch]["source_rows_sha256"], f"source hash binding mismatch: {batch}")
        lines = source_path.read_bytes().splitlines(keepends=True)
        source_ids = set()
        for line in lines:
            if not line.strip():
                continue
            source = rec._json_loads(line)
            source_id = source.get("id")
            require(isinstance(source_id, str) and source_id and source_id not in source_ids, f"duplicate original source row ID: {batch}/{source_id}")
            source_ids.add(source_id)
            require(source_id not in source_id_batch, f"cross-batch original source row ID collision: {source_id_batch.get(source_id)}/{batch}/{source_id}")
            source_id_batch[source_id] = batch
            source_lines[(batch, source_id)] = line
        accepted_list = [row for row in registry["rows"] if row.get("state") == "accepted"]
        accepted = {row["row_id"]: row for row in accepted_list}
        require(len(accepted) == len(accepted_list), f"duplicate accepted registry row ID: {batch}")
        require(len(accepted_list) == len(registry["rows"]), f"nonaccepted registry rows require separate quarantine review: {batch}")
        require(set(source_ids) == set(accepted), f"original source/accepted ID sets differ: {batch}")
        require(len(source_ids) == len(accepted_list), f"original source/accepted counts differ: {batch}")
        for row_id, registry_row in accepted.items():
            require(row_id in frozen and row_id in provenance, f"accepted row absent from frozen input: {row_id}")
            typed = frozen[row_id]
            prov = provenance[row_id]
            require(prov["batch"] == batch and prov["lane"] == entry["lane"], f"provenance batch/lane mismatch: {row_id}")
            require(prov["role"] == old_roles[row_id] and prov["registry_split"] == registry_row["split"] == typed["split"], f"role/split mismatch: {row_id}")
            require(prov["registry_cluster_id"] == registry_row["cluster_id"], f"cluster mismatch: {row_id}")
            require(typed["source"] == registry_row["source_id"] == prov["source"], f"source identity mismatch: {row_id}")
            require(registry_row["content_sha256"] == norm_sha256(typed) == prov["recomputed_norm_sha256"], f"norm hash mismatch: {row_id}")
            require(content_key(typed) == prov["recomputed_content_key"], f"content key mismatch: {row_id}")
            require((batch, row_id) in source_lines, f"accepted source row missing: {row_id}")
            source = rec._json_loads(source_lines[(batch, row_id)])
            projected = {key: source[key] for key in rec.TYPED_FIELDS if key in source}
            projected["id"] = row_id
            projected["source"] = registry_row["source_id"]
            projected["split"] = registry_row["split"]
            require(rec._json_type_equal(projected, typed), f"source/frozen TypedQuestion mismatch: {row_id}")
            require(norm_sha256(source) == registry_row["content_sha256"], f"source norm hash mismatch: {row_id}")
            require(content_key(source) == content_key(typed), f"source content key mismatch: {row_id}")
            k = option_count(typed["question"], typed.get("teacher_probs"))
            rec._require_count(prov["k"], k, f"K mismatch: {row_id}")
            rows.append(rec.Row(
                id=row_id, state=typed["state"], group=typed.get("group"), task=typed["question"]["type"], k=k,
                lane=entry["lane"], source_name=typed["source"], batch=batch, old_role=old_roles[row_id],
                registry_split=registry_row["split"], prior_cluster_id=registry_row["cluster_id"],
                content_sha256=registry_row["content_sha256"], content_key=content_key(typed), typed=typed,
                source=rec._json_loads(source_lines[(batch, row_id)]), registry=registry_row, provenance=prov,
                source_role="train", allow_legacy_absent_label_kind=True,
                source_context={}, recipe_context={},
            ))
    require(len(rows) == len(frozen), "accepted/frozen row count mismatch")
    auxiliary_files = declared_paths - required_paths
    original_hashes = {path: rec.sha256_file(path) for path in sorted(declared_paths)}
    return {
        "snapshot": snapshot, "root": root, "totals_path": totals_path, "original_hashes": original_hashes,
        "manifest": manifest, "manifest_sha256": manifest_sha, "sums": sums,
        "totals": totals, "totals_sha256": totals_sha, "entries": entries,
        "snapshot_batches": snapshot_batches, "roles": roles, "raw_lines": raw_lines,
        "provenance_rows": provenance_rows, "provenance": provenance, "provenance_sha256": provenance_sha,
        "rows": rows, "source_lines": source_lines, "registry_evidence": registry_evidence,
        "required_paths": required_paths, "auxiliary_files": auxiliary_files,
        "original_directories": original_directories, "auxiliary_directories": auxiliary_directories,
    }


def _component_quarantine(original: Mapping[str, Any]) -> tuple[dict[str, Any], set[str]]:
    rows = original["rows"]
    components = rec.build_components(rows)
    affected = []
    quarantined_ids = set()
    for component in components:
        lanes = {row.lane for row in component.rows}
        if "v2_salvage" not in lanes:
            continue
        require(lanes == {"v2_salvage"}, f"cross-lane whole component requires separate review: {component.id} lanes={sorted(lanes)}")
        affected.append(component)
        quarantined_ids.update(component.member_ids)
    expected_v2 = {row.id for row in rows if row.lane == "v2_salvage"}
    require(quarantined_ids == expected_v2, "quarantined IDs do not exactly equal V2 provenance IDs")
    row_by_id = {row.id: row for row in rows}
    component_rows = []
    for component in sorted(affected, key=lambda item: item.id):
        component_rows.append({
            "component_id": component.id,
            "rule": rec.COMPONENT_RULE_VERSION,
            "member_ids": list(component.member_ids),
            "rows": component.size,
            "lanes": sorted({row.lane for row in component.rows}),
            "disposition": "QUARANTINED_EXCLUDED_FROM_ALL_ROLES",
        })
    quarantined_rows = []
    for row_id in sorted(quarantined_ids):
        row = row_by_id[row_id]
        quarantined_rows.append({
            "id": row_id, "batch": row.batch, "lane": row.lane, "source": row.source_name,
            "task": row.task, "old_role": row.old_role, "registry_split": row.registry_split,
            "registry_cluster_id": row.prior_cluster_id,
            "content_sha256": row.content_sha256, "content_key": row.content_key,
            "source_jsonl_line_sha256": hashlib.sha256(original["source_lines"][(row.batch, row_id)]).hexdigest(),
            "registry_file_sha256": original["registry_evidence"][row.batch]["file_sha256"],
            "registry_manifest_sha256": original["registry_evidence"][row.batch]["manifest_sha256"],
            "reason": REASON,
        })
    report = {
        "schema": SCHEMA,
        "status": "QUARANTINED_CANDIDATE_GATES_PENDING",
        "reason": REASON,
        "reason_detail": "Current reviewed original-row and protected-screen evidence is unavailable; no admission or gate waiver is inferred.",
        "original_snapshot_manifest_sha256": original["manifest_sha256"],
        "original_totals_sha256": original["totals_sha256"],
        "original_provenance_sha256": original["provenance_sha256"],
        "component_rule": rec.COMPONENT_RULE_VERSION,
        "all_component_count": len(components),
        "quarantined_component_count": len(affected),
        "quarantined_row_count": len(quarantined_ids),
        "retained_row_count": len(rows) - len(quarantined_ids),
        "cross_lane_component_count": 0,
        "components": component_rows,
        "rows": quarantined_rows,
        "registry_evidence": original["registry_evidence"],
        "native_launch_allowed": False,
        "independent_heldout_exported": False,
        "external_gates": "PENDING_NOT_CERTIFIED",
    }
    return report, quarantined_ids


REGISTRY_REQUIRED_FILES = {
    "m0-candidate.json", "m1-screened.json", "m2-accepted.json", "m3-split.json",
    "catalog.json", "admission-verification.json", "recipe.json",
}
REGISTRY_MANDATORY_FILES = REGISTRY_REQUIRED_FILES - {"recipe.json"}
AUXILIARY_STATUS = "ORIGINAL_ONLY_NOT_EVALUATED_NOT_COPIED"


def _inventory_original_directory(
    directory: Path,
    batch: str,
    *,
    mandatory: set[str],
    optional: set[str],
    declared_paths: set[Path],
    required_paths: set[Path],
    original_directories: set[Path],
    auxiliary_directories: set[Path],
) -> None:
    """Inventory original files without semantically accepting auxiliary payloads."""
    _require_no_symlink_components(directory)
    _require_directory_without_symlinks(directory)
    original_directories.add(directory)
    present = set()
    for path in directory.rglob("*"):
        relative = path.relative_to(directory)
        require(not path.is_symlink(), f"symlink forbidden in declared original artifact: {batch}/{relative}")
        if path.is_dir():
            original_directories.add(path)
            auxiliary_directories.add(path)
            continue
        require(path.is_file(), f"unexpected declared original entry: {batch}/{relative}")
        declared_paths.add(path)
        present.add(relative.name)
        if len(relative.parts) == 1 and relative.name in mandatory | optional:
            required_paths.add(path)
    require(mandatory <= present, f"required original registry file missing: {batch}/{sorted(mandatory - present)}")


def _inventory_snapshot(snapshot: Path, expected: set[str], declared_paths: set[Path], required_paths: set[Path], original_directories: set[Path], auxiliary_directories: set[Path]) -> None:
    _require_no_symlink_components(snapshot)
    _require_directory_without_symlinks(snapshot)
    original_directories.add(snapshot)
    files = set()
    for path in snapshot.rglob("*"):
        require(not path.is_symlink(), f"symlink forbidden in original snapshot: {path}")
        if path.is_dir():
            original_directories.add(path)
            auxiliary_directories.add(path)
            continue
        require(path.is_file() and path.parent == snapshot, f"unexpected nested original snapshot payload: {path}")
        files.add(path.name)
        declared_paths.add(path)
        required_paths.add(path)
    require(files == expected, f"original snapshot recursive file set mismatch: {sorted(files ^ expected)}")


def _auxiliary_manifest(original: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": AUXILIARY_STATUS,
        "files": [
            {"path": str(path), "sha256": original["original_hashes"][path]}
            for path in sorted(original["auxiliary_files"])
        ],
        "directories": [str(path) for path in sorted(original["auxiliary_directories"])],
    }


def _validate_derivative_directory(directory: Path, batch: str, expected_files: set[str]) -> None:
    _require_no_symlink_components(directory)
    _require_directory_without_symlinks(directory)
    actual_files = set()
    for path in directory.rglob("*"):
        relative = path.relative_to(directory)
        require(not path.is_symlink(), f"symlink forbidden in derivative artifact: {batch}/{relative}")
        require(path.is_file() and len(relative.parts) == 1, f"unexpected derivative directory payload: {batch}/{relative}")
        actual_files.add(relative.name)
    require(actual_files == expected_files, f"derivative file inventory mismatch: {batch}: missing={sorted(expected_files - actual_files)}, unexpected={sorted(actual_files - expected_files)}")



def _filtered_view(original: Mapping[str, Any], quarantined_ids: set[str], parent: Path) -> dict[str, Any]:
    for entry in original["entries"].values():
        _validate_batch_entry(entry)
        _contained_batch_directory(original["root"], entry)
        _contained_source_path(original["root"], entry)
    view = parent / "filtered-input"
    require(not view.exists(), f"filtered view already exists: {view}")
    snapshot = view / "snapshot"
    registry_root = view / "registry"
    snapshot.mkdir(parents=True)
    registry_root.mkdir()
    retained_by_role = {}
    for role in ROLES:
        retained = []
        retained_lines = []
        for row, line in zip(original["roles"][role], original["raw_lines"][role]):
            if row["id"] not in quarantined_ids:
                retained.append(row)
                retained_lines.append(line)
        retained_by_role[role] = retained
        rec.write_new(snapshot / f"{role}.jsonl", b"".join(retained_lines))
    retained_entries = {batch: entry for batch, entry in original["entries"].items() if entry["lane"] != "v2_salvage"}
    retained_ids = {row["id"] for rows in retained_by_role.values() for row in rows}
    require(len(retained_ids) == sum(len(rows) for rows in retained_by_role.values()), "duplicate retained row ID")
    require(not (retained_ids & quarantined_ids), "quarantined ID retained in filtered view")
    original_row_by_id = {row.id: row for row in original["rows"]}
    derivative_source_hashes = {}
    required_files = REGISTRY_REQUIRED_FILES
    for batch, entry in retained_entries.items():
        source = _contained_batch_directory(original["root"], entry)
        destination = _contained_batch_directory(registry_root, entry)
        destination.mkdir()
        for name in sorted(required_files):
            source_file = source / name
            if source_file.is_file():
                require(source_file in original["required_paths"], f"required registry file not captured: {batch}/{name}")
                _copy_file_no_symlink(source_file, destination / name)
        require(rec.sha256_file(destination / "m3-split.json") == rec.sha256_file(source / "m3-split.json"), f"copied registry mismatch: {batch}")
        registry = rec.read_json(destination / "m3-split.json")
        accepted_ids = [row["row_id"] for row in registry["rows"] if row.get("state") == "accepted"]
        require(len(accepted_ids) == len(registry["rows"]), f"nonaccepted registry rows require separate derivative review: {batch}")
        require(set(accepted_ids) <= retained_ids, f"accepted retained registry ID mismatch: {batch}")
        original_source_path = _contained_source_path(original["root"], entry)
        require(original_source_path in original["required_paths"], f"primary source not captured: {batch}")
        original_source_rows = [rec._json_loads(line) for line in original_source_path.read_bytes().splitlines() if line.strip()]
        require({row.get("id") for row in original_source_rows} == set(accepted_ids), f"original source/accepted ID sets differ: {batch}")
        require(len(original_source_rows) == len(accepted_ids), f"duplicate original source IDs: {batch}")
        derivative_source_path = _contained_source_path(registry_root, entry)
        require(registry_root.absolute() in derivative_source_path.parents, f"derivative source escapes staging: {batch}")
        derivative_source_path.parent.mkdir(parents=True, exist_ok=True)
        # Emit only verified retained accepted rows, in original source order and with exact original line bytes.
        retained_source_lines = []
        for line in original_source_path.read_bytes().splitlines(keepends=True):
            if not line.strip():
                continue
            source_row = rec._json_loads(line)
            source_id = source_row.get("id")
            if source_id not in retained_ids:
                require(source_id in quarantined_ids, f"unclassified source row in retained batch: {batch}/{source_id}")
                continue
            source_row_original = original_row_by_id[source_id]
            require(source_row_original.batch == batch, f"source row batch mismatch: {batch}/{source_id}")
            require(rec._json_type_equal(source_row, source_row_original.source), f"source payload changed: {batch}/{source_id}")
            require(norm_sha256(source_row) == source_row_original.content_sha256, f"source norm identity mismatch: {batch}/{source_id}")
            require(content_key(source_row) == source_row_original.content_key, f"source content identity mismatch: {batch}/{source_id}")
            retained_source_lines.append(line)
        require(len(retained_source_lines) == len(accepted_ids), f"retained source count mismatch: {batch}")
        rec.write_new(derivative_source_path, b"".join(retained_source_lines))
        derivative_source_hashes[batch] = rec.sha256_file(derivative_source_path)
        for chain_name in ("m0-candidate.json", "m1-screened.json", "m2-accepted.json", "m3-split.json"):
            chain = rec.read_json(destination / chain_name)
            leaked = [row["row_id"] for row in chain.get("rows", []) if row.get("row_id") in quarantined_ids]
            require(not leaked, f"quarantined IDs in retained registry chain {batch}/{chain_name}: {leaked[:5]}")
    provenance_rows = []
    for original_row in original["provenance_rows"]:
        if original_row["id"] in quarantined_ids:
            continue
        row = _json(original_row)
        entry = retained_entries[row["batch"]]
        row["registry_manifest_path"] = str(registry_root / entry["directory"] / "m3-split.json")
        row["source_rows_path"] = str(_contained_source_path(registry_root, entry))
        row["source_rows_sha256"] = derivative_source_hashes[row["batch"]]
        provenance_rows.append(row)
    _write_jsonl(snapshot / "provenance.jsonl", provenance_rows)
    totals = _json(original["totals"])
    totals["salvage_batches"] = []
    totals["schema"] = "krino.v3.quarantine_derivative_admission_totals/v1"
    totals["derivative_of_sha256"] = original["totals_sha256"]
    totals["quarantine_reason"] = REASON
    totals["native_launch_allowed"] = False
    for key in ("combined_public_seed_and_v2_salvage", "v2_salvage", "shared_v2_registry", "v2_status"):
        totals.pop(key, None)
    totals_path = view / "totals.json"
    _write_json(totals_path, totals)
    totals_sha = rec.sha256_file(totals_path)
    manifest = _json(original["manifest"])
    manifest["snapshot_id"] = f"quarantine-filtered-{original['manifest_sha256'][:12]}"
    manifest["status"] = "QUARANTINE_DERIVATIVE_GATES_PENDING"
    manifest["data_integrity_status"] = "PENDING_FULL_VERIFICATION"
    manifest["native_launch_allowed"] = False
    manifest["native_launch_clearance"] = "NOT_GRANTED"
    manifest["canonical_totals_sha256"] = totals_sha
    manifest["batches"] = [entry for entry in manifest["batches"] if entry["batch"] in retained_entries]
    for batch_entry in manifest["batches"]:
        batch_entry["source_rows_sha256"] = derivative_source_hashes[batch_entry["batch"]]
    manifest["quarantine_derivative"] = True
    manifest["quarantined_row_count"] = len(quarantined_ids)
    manifest["blockers"] = ["Quarantine derivative only; external reference/near/train-only/rendered/independent-heldout gates and native review remain required."]
    counts = {
        "total": len(retained_ids),
        "public_seed_total": len(retained_ids),
        "v2_salvage_total": 0,
        "registry_train": sum(row["split"] == "train" for rows in retained_by_role.values() for row in rows),
        "registry_eval": sum(row["split"] == "eval" for rows in retained_by_role.values() for row in rows),
    }
    for role in ROLES:
        rows = retained_by_role[role]
        counts[role] = len(rows)
        manifest["role_files"][role] = {"file": f"{role}.jsonl", "rows": len(rows), "sha256": rec.sha256_file(snapshot / f"{role}.jsonl")}
    manifest["counts"] = counts
    manifest["provenance_file"] = {"file": "provenance.jsonl", "rows": len(provenance_rows), "sha256": rec.sha256_file(snapshot / "provenance.jsonl")}
    _write_json(snapshot / "manifest.json", manifest)
    manifest_sha = rec.sha256_file(snapshot / "manifest.json")
    files = {path.name: rec.sha256_file(path) for path in snapshot.iterdir() if path.is_file() and path.name != "SHA256SUMS.json"}
    _write_json(snapshot / "SHA256SUMS.json", {"schema": "krino.v3.snapshot_sums/v1", "manifest_sha256": manifest_sha, "files": files})
    return {
        "view": view, "snapshot": snapshot, "registry_root": registry_root, "totals_path": totals_path,
        "manifest_sha256": manifest_sha, "totals_sha256": totals_sha,
        "retained_ids": retained_ids, "batch_count": len(retained_entries),
        "source_hashes": derivative_source_hashes,
    }


def _path_map() -> dict[str, str]:
    return {
        "derivative_root": ".derivative",
        "snapshot": ".derivative/snapshot",
        "registry_root": ".derivative/registry",
        "totals": ".derivative/totals.json",
        "recipe_dir": ".derivative/recipes",
        "protected_manifest": ".derivative/protected/protected_hashes.json",
        "protected_dir": ".derivative/protected/ref",
    }


def _require_directory_without_symlinks(root: Path) -> None:
    _require_no_symlink_components(root)
    require(root.is_dir() and not root.is_symlink(), f"artifact directory missing or symlinked: {root}")
    for path in root.rglob("*"):
        require(not path.is_symlink(), f"symlink forbidden in immutable artifact: {path}")


def _copy_file_no_symlink(source: Path, destination: Path) -> None:
    _require_no_symlink_components(source)
    _require_no_symlink_components(destination)
    require(source.is_file() and not source.is_symlink(), f"input file missing or symlinked: {source}")
    require(not destination.exists() and not destination.is_symlink(), f"refusing to overwrite input copy: {destination}")
    rec._copy_new_file(source, destination)
    require(rec.sha256_file(source) == rec.sha256_file(destination), f"input copy hash mismatch: {source}")


def _stage_verification_inputs(
    staging: Path,
    bundle: rec.InputBundle,
    recipe_dir: Path,
    protected_manifest: Path | None,
    protected_dir: Path | None,
) -> dict[str, Path]:
    """Copy every external semantic input into the immutable derivative."""
    recipe_source = recipe_dir.resolve()
    protected_manifest_source = (protected_manifest or bundle.registry_root / "protected_hashes.json").resolve()
    protected_dir_source = (protected_dir or bundle.registry_root / "protected_refs").resolve()
    _require_directory_without_symlinks(recipe_source)
    _require_directory_without_symlinks(protected_dir_source)
    require(protected_manifest_source.is_file() and not protected_manifest_source.is_symlink(), "protected manifest missing or symlinked")
    derivative = staging / ".derivative"
    recipe_dest = derivative / "recipes"
    protected_dest = derivative / "protected"
    protected_files_dest = protected_dest / "ref"
    recipe_dest.mkdir()
    protected_files_dest.mkdir(parents=True)
    recipe_paths = {}
    recipe_destinations = {}
    for batch, recorded in sorted(bundle.recipe_paths_by_batch.items()):
        source = Path(recorded).absolute()
        require(source.is_file() and not source.is_symlink() and source.resolve() == source, f"recipe missing or symlinked: {batch}")
        local_recipe = bundle.registry_root / bundle.entries[batch]["directory"] / "recipe.json"
        if source == local_recipe.absolute():
            # load_input discovers registry-local recipes beside catalog.json.
            destination = derivative / "registry" / bundle.entries[batch]["directory"] / "recipe.json"
        else:
            require(recipe_source in source.parents, f"recipe escapes pinned directory: {batch}")
            # Shared canonical-hash recipes are deduplicated by content hash.
            source_sha = rec.sha256_file(source)
            destination = recipe_destinations.get(source_sha)
            if destination is None:
                destination = recipe_dest / f"{source_sha}.json"
                recipe_destinations[source_sha] = destination
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            _copy_file_no_symlink(source, destination)
        else:
            require(rec.sha256_file(destination) == rec.sha256_file(source), f"shared recipe copy mismatch: {batch}")
        recipe_paths[batch] = destination
    _copy_file_no_symlink(protected_manifest_source, protected_dest / "protected_hashes.json")
    reference_manifest = rec.read_json(protected_manifest_source)
    require(isinstance(reference_manifest, dict) and reference_manifest, "protected reference manifest is empty")
    for name in reference_manifest:
        require(Path(name).name == name, f"unsafe protected reference name: {name}")
        _copy_file_no_symlink(protected_dir_source / name, protected_files_dest / name)
    _require_directory_without_symlinks(derivative)
    return {
        "recipe_dir": recipe_dest,
        "protected_manifest": protected_dest / "protected_hashes.json",
        "protected_dir": protected_files_dest,
        "recipe_paths": recipe_paths,
    }


def _rewrite_json(path: Path, value: Any) -> None:
    path.write_bytes(rec.json_bytes(value))


def _rebind_verification_inputs(staging: Path, inputs: Mapping[str, Any]) -> None:
    """Point nested semantic verification only at staged derivative copies."""
    reconciliation_path = staging / "candidate/reconciliation.json"
    reconciliation = rec.read_json(reconciliation_path)
    reference = reconciliation["reference_evidence"]
    reference["manifest_path"] = str(inputs["protected_manifest"])
    reference["reference_dir"] = str(inputs["protected_dir"])
    for entry in reconciliation["registries"]:
        entry["recipe_path"] = str(inputs["recipe_paths"][entry["batch"]])
    _rewrite_json(reconciliation_path, reconciliation)
    # Recompute every dependent hash in the same order as publication rebinding.
    manifest_path = staging / "candidate/manifest.json"
    manifest = rec.read_json(manifest_path)
    manifest["registries"] = reconciliation["registries"]
    for key in ("optimizer", "label_kind_compatibility", "criteria_order_report", "lane_metadata", "targets", "target_deltas", "target_status", "admission_replay", "reference_evidence", "provenance_compatibility"):
        manifest[key] = reconciliation[key]
    if "reconciliation_file" in manifest:
        manifest["reconciliation_file"]["sha256"] = rec.sha256_file(reconciliation_path)
    _rewrite_json(manifest_path, manifest)
    core_keys = (
        "schema", "component_rule", "source_snapshot_sha256", "canonical_totals_sha256",
        "registry_hash_contract", "label_kind_compatibility", "criteria_order_report",
        "parent_split_gate", "admission_replay", "reference_evidence",
        "composition", "state_char_length", "lane_metadata", "provenance_compatibility",
        "blockers", "implementation_sha256", "parent_file_sha256",
        "assignment_canonical_sha256", "targets",
    )
    reconciliation_id = rec.sha256_bytes(rec.canonical_bytes({key: reconciliation[key] for key in core_keys}))
    reconciliation["reconciliation_id"] = reconciliation_id
    _rewrite_json(reconciliation_path, reconciliation)
    manifest["snapshot_id"] = f"v3-reconciled-{reconciliation_id}"
    manifest["registries"] = reconciliation["registries"]
    if "reconciliation_file" in manifest:
        manifest["reconciliation_file"]["sha256"] = rec.sha256_file(reconciliation_path)
    for entry in reconciliation["registries"]:
        child_path = staging / "candidate" / entry["child_path"]
        child = rec.read_json(child_path)
        child["reconciliation"]["reconciliation_id"] = reconciliation_id
        child = rec.registry_api.seal(child)
        rec._verify_registry_manifest_strict(child, f"verification-input child {entry['batch']}")
        _rewrite_json(child_path, child)
        entry["child_file_sha256"] = rec.sha256_file(child_path)
        entry["child_manifest_sha256"] = child["manifest_sha256"]
    _rewrite_json(reconciliation_path, reconciliation)
    provenance_path = staging / "candidate/provenance.jsonl"
    provenance = rec.read_jsonl(provenance_path)
    entries = {entry["batch"]: entry for entry in reconciliation["registries"]}
    for row in provenance:
        row["reconciliation_id"] = reconciliation_id
        entry = entries[row["batch"]]
        row["registry_manifest_sha256"] = entry["child_file_sha256"]
        row["registry_manifest_content_sha256"] = entry["child_manifest_sha256"]
    provenance_path.write_bytes(rec.jsonl_bytes(provenance))
    manifest["registries"] = reconciliation["registries"]
    manifest["provenance_file"]["sha256"] = rec.sha256_file(provenance_path)
    manifest["reconciliation_file"]["sha256"] = rec.sha256_file(reconciliation_path)
    _rewrite_json(manifest_path, manifest)
    sums_path = staging / "candidate/SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = rec.sha256_file(manifest_path)
    sums["files"] = {
        str(path.relative_to(staging / "candidate")): rec.sha256_file(path)
        for path in (staging / "candidate").rglob("*")
        if path.is_file() and path.name != "SHA256SUMS.json"
    }
    _rewrite_json(sums_path, sums)


def _require_publication_clean(root: Path) -> None:
    _require_directory_without_symlinks(root)
    for path in root.rglob("*"):
        require(not path.name.endswith(".lock") and not path.name.startswith(".SHA256SUMS.json.pending-"), f"temporary/lock file forbidden in publication tree: {path}")


def _root_sums(root: Path) -> dict[str, Any]:
    _require_publication_clean(root)
    manifest_sha = rec.sha256_file(root / "manifest.json")
    files = {
        str(path.relative_to(root)): rec.sha256_file(path)
        for path in sorted(root.rglob("*")) if path.is_file() and str(path.relative_to(root)) != "SHA256SUMS.json"
    }
    return {"schema": SUMS_SCHEMA, "manifest_sha256": manifest_sha, "files": files}


def _publish_root(staging: Path, output: Path) -> None:
    require(not output.exists(), f"refusing to overwrite quarantine output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _require_publication_clean(staging)
    _write_json(staging / "SHA256SUMS.json", _root_sums(staging))
    output.mkdir()
    moved = []
    created_directories = []
    commit_visible = False
    try:
        for source_directory in sorted((path for path in staging.rglob("*") if path.is_dir()), key=lambda path: len(path.parts)):
            target_directory = output / source_directory.relative_to(staging)
            target_directory.mkdir()
            created_directories.append(target_directory)
        paths = sorted((p for p in staging.rglob("*") if p.is_file()), key=lambda p: (str(p.relative_to(staging)) == "SHA256SUMS.json", str(p.relative_to(staging))))
        for source in paths:
            relative = source.relative_to(staging)
            target = output / relative
            missing = []
            parent = target.parent
            while parent != output and not parent.exists():
                missing.append(parent)
                parent = parent.parent
            for directory in reversed(missing):
                if not directory.exists():
                    directory.mkdir()
                    created_directories.append(directory)
            is_marker = str(relative) == "SHA256SUMS.json"
            if is_marker:
                target = output / f".SHA256SUMS.json.pending-{os.getpid()}"
            try:
                rec._copy_new_file(source, target)
            except Exception as error:
                if getattr(error, "_krino_copy_created", False):
                    moved.append(target)
                raise
            moved.append(target)
            require(rec.sha256_file(source) == rec.sha256_file(target), f"quarantine copy hash mismatch: {relative}")
            if is_marker:
                final = output / "SHA256SUMS.json"
                for directory in [output, *(path for path in output.rglob("*") if path.is_dir())]:
                    rec._fsync_directory(directory)
                try:
                    os.link(target, final)
                except Exception as error:
                    if os.path.lexists(final):
                        commit_visible = True
                        moved.append(final)
                        raise rec.PublicationCommitError(output, error, "COMMIT_OUTCOME_UNKNOWN_LINK_RESULT") from error
                    raise
                commit_visible = True
                moved.append(final)
                target.unlink()
                rec._fsync_directory(output)
                rec._fsync_directory(output.parent)
        shutil.rmtree(staging, ignore_errors=True)
    except Exception as error:
        if isinstance(error, rec.PublicationCommitError):
            raise
        if commit_visible:
            raise rec.PublicationCommitError(output, error) from error
        for path in reversed(moved):
            try:
                path.unlink()
            except OSError:
                pass
        for directory in reversed(created_directories):
            try:
                directory.rmdir()
            except OSError:
                pass
        if any(os.path.lexists(path) for path in moved):
            raise rec.PublicationCommitError(output, error, "COMMIT_OUTCOME_UNKNOWN_MARKER_CLEANUP_FAILED") from error
        try:
            output.rmdir()
        except OSError:
            pass
        raise


def _rebind_published_paths(staging: Path, output: Path) -> None:
    """Rebind only explicit metadata path fields, never row payload strings."""
    def rebind(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        prefix = str(staging)
        if value == prefix or value.startswith(prefix + "/"):
            return str(output) + value[len(prefix):]
        return value

    reconciliation_path = staging / "candidate/reconciliation.json"
    reconciliation = rec.read_json(reconciliation_path)
    reconciliation["source_snapshot"]["path"] = rebind(reconciliation["source_snapshot"]["path"])
    reconciliation["canonical_totals_path"] = rebind(reconciliation["canonical_totals_path"])
    reconciliation["reference_evidence"]["manifest_path"] = rebind(reconciliation["reference_evidence"]["manifest_path"])
    reconciliation["reference_evidence"]["reference_dir"] = rebind(reconciliation["reference_evidence"]["reference_dir"])
    for entry in reconciliation["registries"]:
        entry["parent_path"] = rebind(entry["parent_path"])
        entry["recipe_path"] = rebind(entry["recipe_path"])
    reconciliation_path.write_bytes(rec.json_bytes(reconciliation))

    manifest_path = staging / "candidate/manifest.json"
    manifest = rec.read_json(manifest_path)
    manifest["supersedes"]["manifest_path"] = rebind(manifest["supersedes"]["manifest_path"])
    manifest_path.write_bytes(rec.json_bytes(manifest))

    provenance_path = staging / "candidate/provenance.jsonl"
    provenance = rec.read_jsonl(provenance_path)
    for row in provenance:
        row["source_rows_path"] = rebind(row["source_rows_path"])
        if not row["registry_manifest_path"].startswith("registries/"):
            row["registry_manifest_path"] = rebind(row["registry_manifest_path"])
    provenance_path.write_bytes(rec.jsonl_bytes(provenance))

    candidate_manifest_path = staging / "candidate/manifest.json"
    candidate_manifest = rec.read_json(candidate_manifest_path)
    reconciliation_path = staging / "candidate/reconciliation.json"
    reconciliation = rec.read_json(reconciliation_path)
    for entry in reconciliation["registries"]:
        child_path = staging / "candidate" / entry["child_path"]
        entry["child_file_sha256"] = rec.sha256_file(child_path)
        child = rec.read_json(child_path)
        entry["child_manifest_sha256"] = child["manifest_sha256"]
    candidate_manifest["registries"] = reconciliation["registries"]
    if "reconciliation_file" in candidate_manifest:
        candidate_manifest["reconciliation_file"]["sha256"] = rec.sha256_file(reconciliation_path)
    candidate_manifest_path.write_bytes(rec.json_bytes(candidate_manifest))
    reconciliation_path.write_bytes(rec.json_bytes(reconciliation))
    candidate_provenance_path = staging / "candidate/provenance.jsonl"
    candidate_provenance = rec.read_jsonl(candidate_provenance_path)
    entries = {entry["batch"]: entry for entry in reconciliation["registries"]}
    for row in candidate_provenance:
        if "batch" not in row:
            continue
        entry = entries[row["batch"]]
        row["registry_manifest_sha256"] = entry["child_file_sha256"]
        row["registry_manifest_content_sha256"] = entry["child_manifest_sha256"]
    candidate_provenance_path.write_bytes(rec.jsonl_bytes(candidate_provenance))
    if "provenance_file" in candidate_manifest:
        candidate_manifest["provenance_file"]["sha256"] = rec.sha256_file(candidate_provenance_path)
    candidate_manifest_path.write_bytes(rec.json_bytes(candidate_manifest))
    candidate_sums_path = staging / "candidate/SHA256SUMS.json"
    if not candidate_sums_path.exists():
        return
    candidate_sums = rec.read_json(candidate_sums_path)
    candidate_sums["manifest_sha256"] = rec.sha256_file(candidate_manifest_path)
    candidate_sums["files"] = {
        str(path.relative_to(staging / "candidate")): rec.sha256_file(path)
        for path in (staging / "candidate").rglob("*") if path.is_file() and path.name != "SHA256SUMS.json"
    }
    candidate_sums_path.write_bytes(rec.json_bytes(candidate_sums))

    derivative = staging / ".derivative"
    snapshot = derivative / "snapshot"
    derivative_provenance_path = snapshot / "provenance.jsonl"
    derivative_provenance = rec.read_jsonl(derivative_provenance_path)
    for row in derivative_provenance:
        row["registry_manifest_path"] = rebind(row["registry_manifest_path"])
        row["source_rows_path"] = rebind(row["source_rows_path"])
    derivative_provenance_path.write_bytes(rec.jsonl_bytes(derivative_provenance))
    derivative_manifest_path = snapshot / "manifest.json"
    derivative_manifest = rec.read_json(derivative_manifest_path)
    derivative_manifest["provenance_file"]["sha256"] = rec.sha256_file(snapshot / "provenance.jsonl")
    derivative_manifest_path.write_bytes(rec.json_bytes(derivative_manifest))
    manifest_sha = rec.sha256_file(derivative_manifest_path)
    sums_path = snapshot / "SHA256SUMS.json"
    sums = rec.read_json(sums_path)
    sums["manifest_sha256"] = manifest_sha
    sums["files"] = {
        path.name: rec.sha256_file(path)
        for path in snapshot.iterdir() if path.is_file() and path.name != "SHA256SUMS.json"
    }
    sums_path.write_bytes(rec.json_bytes(sums))
    derivative_manifest_sha = rec.sha256_file(derivative_manifest_path)
    reconciliation["source_snapshot_sha256"] = derivative_manifest_sha
    reconciliation["source_snapshot"]["manifest_sha256"] = derivative_manifest_sha
    for entry in reconciliation["registries"]:
        child_path = staging / "candidate" / entry["child_path"]
        child = rec.read_json(child_path)
        child["reconciliation"]["source_snapshot_sha256"] = derivative_manifest_sha
        child = rec.registry_api.seal(child)
        rec._verify_registry_manifest_strict(child, f"rebound child {entry['batch']}")
        child_path.write_bytes(rec.json_bytes(child))
        entry["child_file_sha256"] = rec.sha256_file(child_path)
        entry["child_manifest_sha256"] = child["manifest_sha256"]
    reconciliation_path.write_bytes(rec.json_bytes(reconciliation))
    for row in candidate_provenance:
        entry = entries[row["batch"]]
        row["registry_manifest_sha256"] = entry["child_file_sha256"]
        row["registry_manifest_content_sha256"] = entry["child_manifest_sha256"]
    candidate_provenance_path.write_bytes(rec.jsonl_bytes(candidate_provenance))
    if "provenance_file" in candidate_manifest:
        candidate_manifest["provenance_file"]["sha256"] = rec.sha256_file(candidate_provenance_path)
    if "supersedes" in candidate_manifest:
        candidate_manifest["supersedes"]["manifest_sha256"] = derivative_manifest_sha
    if "reconciliation_file" in candidate_manifest:
        candidate_manifest["reconciliation_file"]["sha256"] = rec.sha256_file(reconciliation_path)
    candidate_manifest["registries"] = reconciliation["registries"]
    candidate_manifest_path.write_bytes(rec.json_bytes(candidate_manifest))
    candidate_sums["manifest_sha256"] = rec.sha256_file(candidate_manifest_path)
    candidate_sums["files"] = {
        str(path.relative_to(staging / "candidate")): rec.sha256_file(path)
        for path in (staging / "candidate").rglob("*") if path.is_file() and path.name != "SHA256SUMS.json"
    }
    candidate_sums_path.write_bytes(rec.json_bytes(candidate_sums))
    core_keys = (
        "schema", "component_rule", "source_snapshot_sha256", "canonical_totals_sha256",
        "registry_hash_contract", "label_kind_compatibility", "criteria_order_report",
        "parent_split_gate", "admission_replay", "reference_evidence",
        "composition", "state_char_length", "lane_metadata", "provenance_compatibility",
        "blockers", "implementation_sha256", "parent_file_sha256",
        "assignment_canonical_sha256", "targets",
    )
    reconciliation_id = rec.sha256_bytes(rec.canonical_bytes({key: reconciliation[key] for key in core_keys}))
    reconciliation["reconciliation_id"] = reconciliation_id
    reconciliation_path.write_bytes(rec.json_bytes(reconciliation))
    if "snapshot_id" in candidate_manifest:
        candidate_manifest["snapshot_id"] = f"v3-reconciled-{reconciliation_id}"
    for entry in reconciliation["registries"]:
        child_path = staging / "candidate" / entry["child_path"]
        child = rec.read_json(child_path)
        child["reconciliation"]["reconciliation_id"] = reconciliation_id
        child = rec.registry_api.seal(child)
        rec._verify_registry_manifest_strict(child, f"rebound ID child {entry['batch']}")
        child_path.write_bytes(rec.json_bytes(child))
        entry["child_file_sha256"] = rec.sha256_file(child_path)
        entry["child_manifest_sha256"] = child["manifest_sha256"]
    reconciliation_path.write_bytes(rec.json_bytes(reconciliation))
    for row in candidate_provenance:
        row["reconciliation_id"] = reconciliation_id
        if "batch" not in row:
            continue
        entry = entries[row["batch"]]
        row["registry_manifest_sha256"] = entry["child_file_sha256"]
        row["registry_manifest_content_sha256"] = entry["child_manifest_sha256"]
    candidate_provenance_path.write_bytes(rec.jsonl_bytes(candidate_provenance))
    candidate_manifest["registries"] = reconciliation["registries"]
    candidate_manifest["reference_evidence"] = reconciliation["reference_evidence"]
    if "provenance_file" in candidate_manifest:
        candidate_manifest["provenance_file"]["sha256"] = rec.sha256_file(candidate_provenance_path)
    if "reconciliation_file" in candidate_manifest:
        candidate_manifest["reconciliation_file"]["sha256"] = rec.sha256_file(reconciliation_path)
    candidate_manifest_path.write_bytes(rec.json_bytes(candidate_manifest))
    candidate_sums["manifest_sha256"] = rec.sha256_file(candidate_manifest_path)
    candidate_sums["files"] = {
        str(path.relative_to(staging / "candidate")): rec.sha256_file(path)
        for path in (staging / "candidate").rglob("*") if path.is_file() and path.name != "SHA256SUMS.json"
    }
    candidate_sums_path.write_bytes(rec.json_bytes(candidate_sums))



def capture_external_evidence(
    original: dict[str, Any],
    *,
    recipe_paths: Iterable[Path],
    protected_manifest: Path,
    protected_dir: Path,
    expected_recipe_batches: set[str] | None = None,
) -> None:
    """Complete the public original mapping with all external preservation evidence."""
    require("external_evidence_paths" not in original, "external evidence already captured")
    protected_manifest = protected_manifest.absolute()
    protected_dir = protected_dir.absolute()
    _require_no_symlink_components(protected_manifest)
    _require_no_symlink_components(protected_dir)
    reference_manifest = rec.read_json(protected_manifest)
    require(isinstance(reference_manifest, dict) and reference_manifest, "protected reference manifest is empty")
    paths = {protected_manifest} | {protected_dir / name for name in reference_manifest}
    paths.update(Path(path).absolute() for path in recipe_paths)
    require(paths, "external evidence set is empty")
    for path in paths:
        _require_no_symlink_components(path)
        require(path.is_file() and not path.is_symlink() and path.resolve() == path, f"external evidence file missing or symlinked: {path}")
        original["original_hashes"][path] = rec.sha256_file(path)
        original["required_paths"].add(path)
    original["external_evidence_paths"] = paths
    original["expected_recipe_batches"] = set(expected_recipe_batches) if expected_recipe_batches is not None else {batch for batch, entry in original["entries"].items() if entry["lane"] != "v2_salvage"}
    from data.v3.recipe import sha256_json
    original["expected_external_evidence"] = {
        "protected_manifest": str(protected_manifest),
        "protected_manifest_sha256": rec.sha256_file(protected_manifest),
        "protected_dir": str(protected_dir),
        "reference_paths": sorted(str(protected_dir / name) for name in reference_manifest),
        "recipe_paths": sorted(
            (
                {"path": str(path), "canonical_sha256": sha256_json(rec.read_json(path))}
                for path in paths
                if path != protected_manifest and path.parent != protected_dir
            ),
            key=lambda item: item["path"],
        ),
    }


def build_quarantine_candidate(
    snapshot: Path,
    registry_root: Path,
    totals_path: Path,
    *,
    recipe_dir: Path,
    output: Path,
    protected_manifest: Path | None = None,
    protected_dir: Path | None = None,
    created_at: str | None = None,
    temporary_parent: Path | None = None,
) -> dict[str, Any]:
    output = output.absolute()
    _require_no_symlink_components(output)
    output = output.resolve()
    require(not output.exists(), f"refusing to overwrite quarantine output: {output}")
    original = _read_original(snapshot, registry_root, totals_path)
    recipe_dir = recipe_dir.absolute()
    _require_no_symlink_components(recipe_dir)
    recipe_dir = recipe_dir.resolve()
    protected_manifest = (protected_manifest or original["root"] / "protected_hashes.json").absolute()
    protected_dir = (protected_dir or original["root"] / "protected_refs").absolute()
    _require_no_symlink_components(protected_manifest)
    _require_no_symlink_components(protected_dir)
    protected_manifest = protected_manifest.resolve()
    protected_dir = protected_dir.resolve()
    protected_roots = (original["snapshot"], original["root"], original["totals_path"].parent)
    for protected in protected_roots:
        require(output != protected and protected not in output.parents and output not in protected.parents, f"quarantine output overlaps original artifact root: {protected}")
    require(output.parent != original["snapshot"] and original["snapshot"] not in output.parent.parents, "quarantine output parent overlaps original snapshot")
    require(output.parent != original["root"] and original["root"] not in output.parent.parents, "quarantine output parent overlaps original registry root")
    report, quarantined_ids = _component_quarantine(original)
    require(quarantined_ids, "no V2 rows supplied for quarantine; use ordinary reconciliation instead")
    parent = (temporary_parent or output.parent).absolute()
    _require_no_symlink_components(parent)
    parent = parent.resolve()
    require(parent != output and output not in parent.parents, "temporary parent must not be inside output")
    if temporary_parent is not None:
        require(parent not in output.parents, "temporary parent must not contain output")
    for protected in (original["snapshot"], original["root"], original["totals_path"].parent):
        require(parent != protected and protected not in parent.parents and parent not in protected.parents, f"temporary parent overlaps original artifact root: {protected}")
    output.parent.mkdir(parents=True, exist_ok=True)
    parent.mkdir(parents=True, exist_ok=True)
    staging = parent / f".{output.name}.quarantine-staging-{os.getpid()}"
    derivative = staging / ".derivative"
    for protected in (original["snapshot"], original["root"]):
        require(derivative != protected and protected not in derivative.parents and derivative not in protected.parents, f"derivative path overlaps original artifact root: {protected}")
    require(not staging.exists() and not derivative.exists(), "quarantine temporary path already exists")
    staging.mkdir()
    try:
        filtered = _filtered_view(original, quarantined_ids, staging)
        # _filtered_view creates <parent>/filtered-input.  Rename that directory
        # to the root-relative .derivative before loading the nested candidate.
        filtered_input = filtered["view"]
        published_derivative = staging / ".derivative"
        filtered_input.rename(published_derivative)
        filtered["view"] = published_derivative
        filtered["snapshot"] = published_derivative / "snapshot"
        filtered["registry_root"] = published_derivative / "registry"
        filtered["totals_path"] = published_derivative / "totals.json"
        provenance_path = filtered["snapshot"] / "provenance.jsonl"
        provenance_rows = rec.read_jsonl(provenance_path)
        for row in provenance_rows:
            for key in ("registry_manifest_path", "source_rows_path"):
                value = Path(row[key])
                require(filtered_input in value.parents, f"derivative provenance path escape: {value}")
                row[key] = str(published_derivative / value.relative_to(filtered_input))
        provenance_path.write_bytes(rec.jsonl_bytes(provenance_rows))
        manifest_path = filtered["snapshot"] / "manifest.json"
        manifest = rec.read_json(manifest_path)
        manifest["provenance_file"]["sha256"] = rec.sha256_file(provenance_path)
        manifest_path.write_bytes(rec.json_bytes(manifest))
        manifest_sha = rec.sha256_file(manifest_path)
        sums_path = filtered["snapshot"] / "SHA256SUMS.json"
        sums = rec.read_json(sums_path)
        sums["manifest_sha256"] = manifest_sha
        sums["files"]["manifest.json"] = manifest_sha
        sums["files"]["provenance.jsonl"] = rec.sha256_file(provenance_path)
        sums_path.write_bytes(rec.json_bytes(sums))
        filtered["manifest_sha256"] = manifest_sha
        bundle = rec.load_input(
            filtered["snapshot"], filtered["registry_root"], filtered["totals_path"],
            expected_snapshot_sha256=filtered["manifest_sha256"], expected_totals_sha256=filtered["totals_sha256"],
            expected_batch_count=filtered["batch_count"], expected_total=len(filtered["retained_ids"]),
            recipe_dir=recipe_dir, protected_manifest=protected_manifest, protected_dir=protected_dir,
        )
        public_components = rec.build_components(bundle.rows)
        mixed = [component for component in public_components if len({row.registry_split for row in component.rows}) > 1]
        retained_total = len(filtered["retained_ids"])
        if retained_total >= 1074:
            targets = {"model_selection": 542, "eval": 532}
        else:
            # Small fixtures use proportional soft targets with nonempty roles;
            # real retained input keeps the owner-specified 542/532 targets.
            targets = {
                "model_selection": max(1, round(retained_total * 542 / 20840)),
                "eval": max(1, round(retained_total * 532 / 20840)),
            }
            require(sum(targets.values()) < retained_total, "scaled quarantine targets leave no train rows")
        reconciliation_work = parent / f".{output.name}.reconciliation-work-{os.getpid()}"
        require(not reconciliation_work.exists(), "quarantine reconciliation work path already exists")
        reconciliation_work.mkdir()
        try:
            result = rec.write_reconciliation(
                bundle, reconciliation_work / "candidate", targets=targets, created_at=created_at,
                expected_component_count=len(public_components), expected_mixed_components=len(mixed),
                expected_mixed_rows=sum(component.size for component in mixed),
            )
            (reconciliation_work / "candidate").rename(staging / "candidate")
        finally:
            shutil.rmtree(reconciliation_work, ignore_errors=True)
        require(sum(result["actual_counts"].values()) == len(filtered["retained_ids"]), "candidate retained count mismatch")
        verification_inputs = _stage_verification_inputs(
            staging, bundle, recipe_dir, protected_manifest, protected_dir,
        )
        original_recipe_paths = []
        retained_batches = {batch for batch, entry in original["entries"].items() if entry["lane"] != "v2_salvage"}
        for batch, recorded in bundle.recipe_paths_by_batch.items():
            path = Path(recorded)
            local_recipe = bundle.registry_root / bundle.entries[batch]["directory"] / "recipe.json"
            if path == local_recipe:
                path = original["root"] / bundle.entries[batch]["directory"] / "recipe.json"
            original_recipe_paths.append(path)
        capture_external_evidence(
            original, recipe_paths=original_recipe_paths,
            protected_manifest=protected_manifest, protected_dir=protected_dir,
            expected_recipe_batches=retained_batches,
        )
        _rebind_verification_inputs(staging, verification_inputs)
        candidate_manifest = rec.read_json(staging / "candidate/manifest.json")
        _write_json(staging / "quarantine.json", report)
        quarantine_sha = rec.sha256_file(staging / "quarantine.json")
        manifest = {
            "schema": SCHEMA,
            "status": "QUARANTINED_CANDIDATE_GATES_PENDING",
            "created_at": created_at or rec.utc_now(),
            "reason": REASON,
            "original_snapshot_manifest_sha256": original["manifest_sha256"],
            "original_totals_sha256": original["totals_sha256"],
            "filtered_snapshot_manifest_sha256": filtered["manifest_sha256"],
            "filtered_totals_sha256": filtered["totals_sha256"],
            "filtered_source_sha256": filtered["source_hashes"],
            "auxiliary_original_evidence": _auxiliary_manifest(original),
            "expected_external_evidence": original["expected_external_evidence"],
            "expected_recipe_batches": sorted(original["expected_recipe_batches"]),
            "derivative_root": ".derivative",
            "path_map": _path_map(),
            "recipe_dir": ".derivative/recipes",
            "protected_manifest": ".derivative/protected/protected_hashes.json",
            "protected_dir": ".derivative/protected/ref",
            "quarantine_file": {"file": "quarantine.json", "sha256": quarantine_sha, "rows": report["quarantined_row_count"], "components": report["quarantined_component_count"]},
            "candidate": {"directory": "candidate", "manifest_sha256": rec.sha256_file(staging / "candidate/manifest.json"), "reconciliation_id": result["reconciliation_id"]},
            "role_counts": result["actual_counts"],
            "retained_row_count": len(filtered["retained_ids"]),
            "quarantined_row_count": len(quarantined_ids),
            "implementation_sha256": {
                **rec.implementation_hashes(),
                "data/v3/registry_quarantine.py": rec.sha256_file(Path(__file__).resolve()),
            },
            "native_launch_allowed": False,
            "independent_heldout_exported": False,
            "wave3_certified": False,
            "native_launch_clearance": "NOT_GRANTED",
            "heldout_contamination_status": "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED",
            "external_gates": "PENDING_NOT_CERTIFIED",
            "blockers": list(MANDATORY_BLOCKERS),
        }
        require(candidate_manifest["native_launch_allowed"] is False, "nested candidate launch flag mismatch")
        _rebind_published_paths(staging, output)
        manifest["candidate"]["manifest_sha256"] = rec.sha256_file(staging / "candidate/manifest.json")
        manifest["candidate"]["reconciliation_id"] = rec.read_json(staging / "candidate/reconciliation.json")["reconciliation_id"]
        manifest["filtered_snapshot_manifest_sha256"] = rec.sha256_file(staging / ".derivative/snapshot/manifest.json")
        _write_json(staging / "manifest.json", manifest)
        _require_publication_clean(staging)
        _publish_root(staging, output)
        try:
            verification = verify_quarantine_candidate(output, original=original, quarantined_ids=quarantined_ids)
            manifest_sha256 = rec.sha256_file(output / "manifest.json")
            final_reconciliation = rec.read_json(output / "candidate/reconciliation.json")
            final_candidate_manifest = rec.read_json(output / "candidate/manifest.json")
            candidate_result = dict(result)
            candidate_result.update({
                "output": str(output / "candidate"),
                "reconciliation_id": final_reconciliation["reconciliation_id"],
                "manifest_sha256": rec.sha256_file(output / "candidate/manifest.json"),
                "reconciliation_sha256": rec.sha256_file(output / "candidate/reconciliation.json"),
                "assignment_canonical_sha256": final_reconciliation["assignment_canonical_sha256"],
                "role_files": final_candidate_manifest["role_files"],
                "provenance_sha256": final_candidate_manifest["provenance_file"]["sha256"],
                "actual_counts": final_reconciliation["actual_counts"],
                "target_deltas": final_reconciliation["target_deltas"],
                "target_status": final_reconciliation["target_status"],
                "acceptance": final_reconciliation["acceptance"],
                "optimizer": final_reconciliation["optimizer"],
                "native_launch_allowed": False,
            })
            return {
                "output": str(output),
                "manifest_sha256": manifest_sha256,
                "quarantine_sha256": rec.sha256_file(output / "quarantine.json"),
                "candidate": candidate_result,
                "verification": verification,
            }
        except Exception as error:
            raise rec.PublicationCommitError(output, error, "COMMITTED_VERIFICATION_FAILED_DO_NOT_USE") from error
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _derivative_batch_directory(derivative: Path, batch: str) -> str:
    totals = rec.read_json(derivative / "totals.json")
    entries = [entry for key in ("generic_batches", "public_batches", "salvage_batches") for entry in totals.get(key, []) if entry.get("batch") == batch]
    require(len(entries) == 1 and isinstance(entries[0].get("directory"), str), f"derivative batch directory missing: {batch}")
    directory = entries[0]["directory"]
    require(Path(directory).name == directory and directory not in (".", ".."), f"unsafe derivative batch directory: {batch}")
    return directory


def _require_utc_timestamp(value: Any, label: str) -> None:
    require(isinstance(value, str) and value.endswith("Z"), f"{label} is not a UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise rec.ReconciliationError(f"{label} is not a valid timestamp") from error
    require(parsed.utcoffset() is not None and parsed.utcoffset().total_seconds() == 0, f"{label} is not UTC")


def _relative_files(root: Path) -> set[str]:
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}


def _relative_directories(root: Path) -> set[str]:
    return {str(path.relative_to(root)) for path in root.rglob("*") if path.is_dir()}


def _require_exact_layout(root: Path, derivative: Path, candidate: Path, manifest: Mapping[str, Any], reconciliation: Mapping[str, Any], candidate_manifest: Mapping[str, Any]) -> None:
    derivative_totals = rec.read_json(derivative / "totals.json")
    entries = [entry for key in ("generic_batches", "public_batches", "salvage_batches") for entry in derivative_totals.get(key, [])]
    expected_root_files = {
        "manifest.json", "SHA256SUMS.json", "quarantine.json",
        *(f"candidate/{name}" for name in (
            "manifest.json", "SHA256SUMS.json", "reconciliation.json", "assignment.json",
            "components.jsonl", "provenance.jsonl", *(f"{role}.jsonl" for role in ROLES),
            *(("near-union-evidence.json", "near-union-assignment-verification.json") if "near_union_evidence" in manifest else ()),
        )),
        *(f"candidate/{entry['child_path']}" for entry in reconciliation["registries"]),
        ".derivative/totals.json",
        ".derivative/protected/protected_hashes.json",
        ".derivative/snapshot/manifest.json", ".derivative/snapshot/SHA256SUMS.json", ".derivative/snapshot/provenance.jsonl",
        *(f".derivative/snapshot/{role}.jsonl" for role in ROLES),
    }
    reference_manifest = rec.read_json(derivative / "protected/protected_hashes.json")
    expected_root_files.update(f".derivative/protected/ref/{name}" for name in reference_manifest)
    expected_root_files.update(str(Path(entry["recipe_path"]).relative_to(root)) for entry in reconciliation["registries"])
    for entry in entries:
        directory = entry["directory"]
        expected_root_files.update(
            f".derivative/registry/{directory}/{name}"
            for name in REGISTRY_REQUIRED_FILES if (derivative / "registry" / directory / name).is_file()
        )
        if directory.endswith("-registry-admitted"):
            expected_root_files.add(f".derivative/registry/{entry['batch']}-merged/rows.jsonl")
        else:
            expected_root_files.add(f".derivative/registry/{directory}/rows.jsonl")
    actual_root_files = _relative_files(root)
    require(actual_root_files == expected_root_files, f"quarantine root recursive file inventory mismatch: missing={sorted(expected_root_files - actual_root_files)}, unexpected={sorted(actual_root_files - expected_root_files)}")
    expected_root_directories = {".derivative", ".derivative/snapshot", ".derivative/registry", ".derivative/protected", ".derivative/protected/ref", ".derivative/recipes", "candidate", "candidate/registries"}
    expected_root_directories.update(str(Path(path).parent) for path in expected_root_files if "/" in path)
    expected_root_directories.update(str(Path(path).parent) for path in list(expected_root_directories) if "/" in path)
    # Include every ancestor of every expected file, not only one level.
    expected_root_directories = {".derivative", ".derivative/snapshot", ".derivative/registry", ".derivative/protected", ".derivative/protected/ref", ".derivative/recipes", "candidate", "candidate/registries"}
    for name in expected_root_files:
        parent = Path(name).parent
        while str(parent) != ".":
            expected_root_directories.add(str(parent))
            parent = parent.parent
    actual_root_directories = _relative_directories(root)
    require(actual_root_directories == expected_root_directories, f"quarantine root recursive directory inventory mismatch: missing={sorted(expected_root_directories - actual_root_directories)}, unexpected={sorted(actual_root_directories - expected_root_directories)}")
    snapshot_sums = rec.read_json(derivative / "snapshot/SHA256SUMS.json")
    require(set(snapshot_sums.get("files", {})) == {"manifest.json", "provenance.jsonl", *(f"{role}.jsonl" for role in ROLES)}, "derivative snapshot file set mismatch")
    require(candidate_manifest.get("registries") == reconciliation.get("registries"), "candidate/reconciliation registry inventory mismatch")


def verify_quarantine_candidate(root: Path, *, original: Mapping[str, Any] | None = None, quarantined_ids: set[str] | None = None) -> dict[str, Any]:
    root = root.absolute()
    _require_no_symlink_components(root)
    _require_directory_without_symlinks(root)
    root = root.resolve()
    manifest = rec.read_json(root / "manifest.json")
    _require_root_fields(manifest)
    require(set(manifest.get("candidate", {})) == {"directory", "manifest_sha256", "reconciliation_id"}, "quarantine root candidate schema mismatch")
    require(set(manifest.get("quarantine_file", {})) == {"file", "sha256", "rows", "components"}, "quarantine file metadata schema mismatch")
    require(manifest.get("schema") == SCHEMA and manifest.get("status") == "QUARANTINED_CANDIDATE_GATES_PENDING", "quarantine root schema/status mismatch")
    require(manifest.get("reason") == REASON, "quarantine root reason mismatch")
    require(manifest.get("quarantine_file", {}).get("file") == "quarantine.json", "quarantine filename mismatch")
    require(manifest.get("candidate", {}).get("directory") == "candidate", "quarantine candidate directory mismatch")
    require(manifest.get("native_launch_allowed") is False and manifest.get("independent_heldout_exported") is False and manifest.get("wave3_certified") is False, "quarantine safety flags mismatch")
    require(manifest.get("native_launch_clearance") == "NOT_GRANTED" and manifest.get("heldout_contamination_status") == "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED", "quarantine clearance mismatch")
    require(manifest.get("external_gates") == "PENDING_NOT_CERTIFIED", "quarantine external gate status mismatch")
    expected_implementation = {
        **rec.implementation_hashes(),
        "data/v3/registry_quarantine.py": rec.sha256_file(Path(__file__).resolve()),
    }
    require(rec._json_type_equal(manifest.get("implementation_sha256"), expected_implementation), "quarantine implementation hash mismatch")
    require(manifest.get("blockers") == MANDATORY_BLOCKERS, "quarantine mandatory blockers mismatch")
    _require_utc_timestamp(manifest.get("created_at"), "quarantine root created_at")
    require(set(manifest.get("role_counts", {})) == set(ROLES), "quarantine root role count fields mismatch")
    require(all(type(value) is int and value >= 0 for value in manifest["role_counts"].values()), "quarantine root role count values invalid")
    require(sum(manifest["role_counts"].values()) == manifest["retained_row_count"], "quarantine root role count total mismatch")
    sums = rec.read_json(root / "SHA256SUMS.json")
    require(sums.get("schema") == SUMS_SCHEMA and sums.get("manifest_sha256") == rec.sha256_file(root / "manifest.json"), "quarantine sums manifest mismatch")
    actual_files = {str(path.relative_to(root)): rec.sha256_file(path) for path in root.rglob("*") if path.is_file() and str(path.relative_to(root)) != "SHA256SUMS.json"}
    require(sums.get("files") == actual_files, "quarantine root file hashes mismatch")
    report = rec.read_json(root / "quarantine.json")
    report_fields = {
        "schema", "status", "reason", "reason_detail", "original_snapshot_manifest_sha256",
        "original_totals_sha256", "original_provenance_sha256", "component_rule",
        "all_component_count", "quarantined_component_count", "quarantined_row_count",
        "retained_row_count", "cross_lane_component_count", "components", "rows",
        "registry_evidence", "native_launch_allowed", "independent_heldout_exported", "external_gates",
    }
    require(set(report) == report_fields, "quarantine report schema fields mismatch")
    require(report.get("schema") == SCHEMA and report.get("status") == "QUARANTINED_CANDIDATE_GATES_PENDING", "quarantine report status mismatch")
    require(report.get("native_launch_allowed") is False and report.get("independent_heldout_exported") is False, "quarantine report safety mismatch")
    require(report.get("external_gates") == "PENDING_NOT_CERTIFIED" and report.get("reason") == REASON, "quarantine report gate/reason mismatch")
    require(report.get("component_rule") == rec.COMPONENT_RULE_VERSION and report.get("cross_lane_component_count") == 0, "quarantine component policy mismatch")
    require(rec.sha256_file(root / "quarantine.json") == manifest["quarantine_file"]["sha256"], "quarantine report binding mismatch")
    ids = {row["id"] for row in report["rows"]}
    require(ids, "quarantine evidence must be nonempty")
    require(len(ids) == len(report["rows"]) == manifest["quarantined_row_count"] == report["quarantined_row_count"] == manifest["quarantine_file"]["rows"], "quarantine row count mismatch")
    require(manifest["retained_row_count"] == report["retained_row_count"] >= 0, "quarantine retained count mismatch")
    report_row_ids = set()
    row_fields = {
        "id", "batch", "lane", "source", "task", "old_role", "registry_split",
        "registry_cluster_id", "content_sha256", "content_key", "source_jsonl_line_sha256",
        "registry_file_sha256", "registry_manifest_sha256", "reason",
    }
    for row in report["rows"]:
        require(set(row) == row_fields, f"quarantine row schema fields mismatch: {row.get('id')}")
        require(isinstance(row.get("id"), str) and row["id"] and row["id"] not in report_row_ids, "duplicate/invalid quarantine row ID")
        report_row_ids.add(row["id"])
        require(row.get("reason") == REASON and row.get("lane") == "v2_salvage", f"quarantine row reason/lane mismatch: {row.get('id')}")
        require(row.get("old_role") in ROLES and row.get("registry_split") in ("train", "eval"), f"quarantine row role/split mismatch: {row['id']}")
        require(row.get("task") in ("choice", "noul", "score"), f"quarantine row task mismatch: {row['id']}")
        for key in ("batch", "source", "registry_cluster_id"):
            require(isinstance(row.get(key), str) and bool(row[key]), f"quarantine row identity invalid: {row['id']}/{key}")
        registry_evidence = report.get("registry_evidence", {}).get(row["batch"])
        require(isinstance(registry_evidence, dict), f"quarantine row registry evidence missing: {row['id']}")
        require(row.get("registry_file_sha256") == registry_evidence.get("file_sha256"), f"quarantine row registry file binding mismatch: {row['id']}")
        require(row.get("registry_manifest_sha256") == registry_evidence.get("manifest_sha256"), f"quarantine row registry content binding mismatch: {row['id']}")
        for key in ("content_sha256", "content_key", "source_jsonl_line_sha256", "registry_file_sha256", "registry_manifest_sha256"):
            value = row.get(key)
            require(isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef"), f"quarantine row hash invalid: {row['id']}/{key}")
    component_ids = {component["component_id"] for component in report["components"]}
    require(component_ids, "quarantine component evidence must be nonempty")
    require(len(component_ids) == len(report["components"]) == manifest["quarantine_file"]["components"] == report["quarantined_component_count"], "quarantine component count mismatch")
    covered_ids = set()
    component_fields = {"component_id", "rule", "member_ids", "rows", "lanes", "disposition"}
    for component in report["components"]:
        require(set(component) == component_fields, f"quarantine component schema fields mismatch: {component.get('component_id')}")
        component_id = component.get("component_id")
        require(isinstance(component_id, str) and component_id.startswith("rc1:") and len(component_id) == 68, f"invalid quarantine component ID: {component_id}")
        require(component.get("rule") == rec.COMPONENT_RULE_VERSION, f"quarantine component rule mismatch: {component_id}")
        require(component.get("disposition") == "QUARANTINED_EXCLUDED_FROM_ALL_ROLES", f"quarantine disposition mismatch: {component_id}")
        require(component.get("lanes") == ["v2_salvage"], f"quarantine component lane mismatch: {component_id}")
        members = component.get("member_ids")
        require(isinstance(members, list) and members and members == sorted(members) and len(members) == len(set(members)), f"quarantine component members invalid: {component_id}")
        require(component.get("rows") == len(members), f"quarantine component row count mismatch: {component_id}")
        expected_id = "rc1:" + rec.sha256_bytes(rec.canonical_bytes({"rule": rec.COMPONENT_RULE_VERSION, "member_ids": members}))
        require(component_id == expected_id, f"quarantine component identity mismatch: {component_id}")
        require(not (covered_ids & set(members)), f"quarantine component member overlap: {component_id}")
        covered_ids.update(members)
    require(covered_ids == ids, "quarantine components do not cover all rows exactly")
    require(report["all_component_count"] >= report["quarantined_component_count"] > 0, "quarantine all-component count mismatch")
    require(report["all_component_count"] >= report["quarantined_row_count"], "quarantine component/row count relation mismatch")
    require(report["retained_row_count"] + report["quarantined_row_count"] > report["retained_row_count"], "quarantine total count relation mismatch")
    require(manifest["original_snapshot_manifest_sha256"] == report["original_snapshot_manifest_sha256"], "root/report original snapshot binding mismatch")
    require(manifest["original_totals_sha256"] == report["original_totals_sha256"], "root/report original totals binding mismatch")
    for key in ("original_snapshot_manifest_sha256", "original_totals_sha256", "original_provenance_sha256"):
        value = report.get(key)
        require(isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef"), f"quarantine original evidence hash invalid: {key}")
    require(isinstance(report.get("reason_detail"), str) and report["reason_detail"], "quarantine reason detail missing")
    candidate = root / "candidate"
    derivative_value = manifest.get("derivative_root", "")
    require(derivative_value == ".derivative", "quarantine derivative root must be root-relative")
    derivative = root / derivative_value
    require(derivative.is_dir(), "quarantine derivative root missing for semantic verification")
    require(manifest.get("path_map") == _path_map(), "quarantine relative path map mismatch")
    require(manifest.get("recipe_dir") == ".derivative/recipes", "quarantine recipe path is not self-contained")
    require(manifest.get("protected_manifest") == ".derivative/protected/protected_hashes.json", "quarantine protected manifest path is not self-contained")
    require(manifest.get("protected_dir") == ".derivative/protected/ref", "quarantine protected directory is not self-contained")
    reconciliation = rec.read_json(root / "candidate/reconciliation.json")
    _require_reconciliation_fields(reconciliation, manifest)
    require("wave3_certified" not in reconciliation and "external_gates" not in reconciliation and "native_launch_clearance" not in reconciliation, "unsupported reconciliation safety metadata")
    _require_utc_timestamp(reconciliation.get("created_at"), "nested reconciliation created_at")
    require(reconciliation["created_at"] == manifest["created_at"], "root/reconciliation created_at mismatch")
    recorded_derivative = Path(reconciliation["source_snapshot"]["path"]).parent.parent
    require(
        recorded_derivative == derivative,
        "relocated quarantine candidates are not supported; rebuild at the new path",
    )
    nested_paths = [reconciliation.get("source_snapshot", {}).get("path"), reconciliation.get("canonical_totals_path")]
    nested_paths += [entry.get("parent_path") for entry in reconciliation.get("registries", [])]
    for value in nested_paths:
        require(isinstance(value, str) and Path(value).is_absolute(), "nested candidate path is not absolute")
        path = Path(value).absolute()
        require(not path.is_symlink() and path.is_file(), f"nested candidate path is dangling or symlinked: {value}")
        require(path.resolve() == path, f"nested candidate path contains a symlink: {value}")
        require(derivative in path.parents or path == derivative, f"nested candidate path escapes derivative: {value}")
    for entry in reconciliation.get("registries", []):
        value = entry.get("recipe_path")
        require(isinstance(value, str) and Path(value).is_absolute(), "nested recipe path is not absolute")
        path = Path(value).absolute()
        recipe_root = derivative / "recipes"
        registry_root = derivative / "registry"
        require(not path.is_symlink() and path.is_file() and path.resolve() == path, f"nested recipe path is invalid: {value}")
        require(recipe_root in path.parents or registry_root in path.parents, f"nested recipe path escapes derivative: {value}")
        if registry_root in path.parents:
            expected = registry_root / _derivative_batch_directory(derivative, entry["batch"]) / "recipe.json"
            require(path == expected, f"nested registry-local recipe path mismatch: {value}")
    reference = reconciliation.get("reference_evidence", {})
    require(reference.get("manifest_path") == str(derivative / "protected/protected_hashes.json"), "nested protected manifest is not self-contained")
    require(reference.get("reference_dir") == str(derivative / "protected/ref"), "nested protected directory is not self-contained")
    if quarantined_ids is not None:
        require(ids == quarantined_ids, "quarantine ID set changed")
    if original is not None:
        require("external_evidence_paths" in original, "original mapping lacks captured external evidence; full preservation verification is not available")
        require(original["external_evidence_paths"], "original mapping has empty external evidence capture")
        require(
            set(original["external_evidence_paths"]) <= set(original["original_hashes"])
            and set(original["external_evidence_paths"]) <= original["required_paths"],
            "original mapping external evidence classification is incomplete",
        )
        expected_evidence = manifest.get("expected_external_evidence", {})
        require(
            set(expected_evidence) == {"protected_manifest", "protected_manifest_sha256", "protected_dir", "reference_paths", "recipe_paths"},
            "expected external evidence schema mismatch",
        )
        protected_path = Path(expected_evidence["protected_manifest"])
        protected_dir = Path(expected_evidence["protected_dir"])
        for path in {protected_path, *(Path(path) for path in expected_evidence["reference_paths"]), *(Path(item["path"]) for item in expected_evidence["recipe_paths"])}:
            _require_no_symlink_components(path)
            require(path.is_file() and not path.is_symlink() and path.resolve() == path, f"expected external evidence file missing or symlinked: {path}")
        reference_paths = {Path(path) for path in expected_evidence["reference_paths"]}
        recipe_paths = {Path(item["path"]) for item in expected_evidence["recipe_paths"]}
        expected_paths = {protected_path} | reference_paths | recipe_paths
        require(set(original["external_evidence_paths"]) == expected_paths, "original mapping external evidence set is incomplete or has unexpected paths")
        require(original["expected_external_evidence"] == expected_evidence, "original mapping expected external evidence metadata mismatch")
        require(rec.sha256_file(protected_path) == expected_evidence["protected_manifest_sha256"] == original["original_hashes"][protected_path], "original protected manifest identity mismatch")
        original_reference_manifest = rec.read_json(protected_path)
        require(isinstance(original_reference_manifest, dict) and original_reference_manifest, "original protected manifest empty")
        require(reference_paths == {protected_dir / name for name in original_reference_manifest}, "original protected reference set mismatch")
        require(all(path.parent == protected_dir for path in reference_paths), "original protected reference directory mismatch")
        from data.v3.recipe import sha256_json
        expected_recipe_hashes = {item["path"]: item["canonical_sha256"] for item in expected_evidence["recipe_paths"]}
        require(len(expected_recipe_hashes) == len(expected_evidence["recipe_paths"]), "duplicate original recipe evidence path")
        required_recipe_hashes = {}
        expected_recipe_batches = set(manifest.get("expected_recipe_batches", []))
        require(expected_recipe_batches == set(original["expected_recipe_batches"]), "expected recipe batch set mismatch")
        require(expected_recipe_batches == {entry["batch"] for entry in reconciliation["registries"]}, "expected recipe batches differ from derivative registries")
        for batch, entry in original["entries"].items():
            if batch not in expected_recipe_batches:
                continue
            parent = rec.read_json(original["root"] / entry["directory"] / "m3-split.json")
            local_recipe = original["root"] / entry["directory"] / "recipe.json"
            if local_recipe.is_file():
                require(str(local_recipe) in expected_recipe_hashes, f"original local recipe not captured: {batch}")
                required_recipe_hashes[str(local_recipe)] = parent["recipe_sha256"]
            else:
                matching = [path for path, digest in expected_recipe_hashes.items() if digest == parent["recipe_sha256"]]
                require(matching, f"original pinned recipe not captured: {batch}")
                for path in matching:
                    required_recipe_hashes[path] = parent["recipe_sha256"]
        require(set(required_recipe_hashes) == set(expected_recipe_hashes), "original recipe evidence set mismatch")
        for path, digest in expected_recipe_hashes.items():
            require(sha256_json(rec.read_json(Path(path))) == digest == required_recipe_hashes[path], f"original recipe canonical hash mismatch: {path}")
            require(rec.sha256_file(Path(path)) == original["original_hashes"][Path(path)], f"original recipe file hash mismatch: {path}")
        _require_no_symlink_components(original["snapshot"])
        _require_no_symlink_components(original["root"])
        _require_no_symlink_components(original["totals_path"])
        _require_directory_without_symlinks(original["snapshot"])
        actual_declared_paths: set[Path] = set()
        actual_required_paths: set[Path] = set()
        actual_original_directories: set[Path] = set()
        actual_auxiliary_directories: set[Path] = set()
        _inventory_snapshot(
            original["snapshot"], {"manifest.json", "provenance.jsonl", "SHA256SUMS.json", *(f"{role}.jsonl" for role in ROLES)},
            actual_declared_paths, actual_required_paths, actual_original_directories, actual_auxiliary_directories,
        )
        actual_declared_paths.add(original["totals_path"])
        actual_required_paths.add(original["totals_path"])
        for batch, entry in original["entries"].items():
            directory = _contained_batch_directory(original["root"], entry)
            _inventory_original_directory(
                directory, batch, mandatory=REGISTRY_MANDATORY_FILES, optional={"recipe.json", "rows.jsonl"},
                declared_paths=actual_declared_paths, required_paths=actual_required_paths,
                original_directories=actual_original_directories, auxiliary_directories=actual_auxiliary_directories,
            )
            source_path = _contained_source_path(original["root"], entry)
            if source_path.parent != directory:
                _inventory_original_directory(
                    source_path.parent, batch, mandatory={"rows.jsonl"}, optional=set(),
                    declared_paths=actual_declared_paths, required_paths=actual_required_paths,
                    original_directories=actual_original_directories, auxiliary_directories=actual_auxiliary_directories,
                )
            else:
                actual_declared_paths.add(source_path)
                actual_required_paths.add(source_path)
        actual_declared_paths.update(original.get("external_evidence_paths", ()))
        actual_required_paths.update(original.get("external_evidence_paths", ()))
        require(actual_declared_paths == set(original["original_hashes"]), "declared original file inventory changed")
        require(actual_required_paths == original["required_paths"], "required original file classification changed")
        require(actual_original_directories == original["original_directories"], "original directory inventory changed")
        require(actual_auxiliary_directories == original["auxiliary_directories"], "auxiliary original directory inventory changed")
        for path in original.get("external_evidence_paths", ()):
            _require_no_symlink_components(path)
            require(path.is_file() and not path.is_symlink() and path.resolve() == path, f"external evidence file missing or symlinked during verification: {path}")
        for path in original["original_hashes"]:
            _require_no_symlink_components(path)
            require(path.is_file() and not path.is_symlink() and path.resolve() == path, f"declared original file missing or symlinked during verification: {path}")
        expected_report, expected_ids = _component_quarantine(original)
        require(ids == expected_ids, "quarantine IDs differ from recomputed original components")
        expected_components = {component["component_id"]: component for component in expected_report["components"]}
        require(component_ids == set(expected_components), "quarantine component IDs differ from recomputed original")
        for component in report["components"]:
            expected = expected_components[component["component_id"]]
            require(component.get("member_ids") == expected["member_ids"] and component.get("rule") == rec.COMPONENT_RULE_VERSION, f"quarantine component binding mismatch: {component['component_id']}")
            require(component.get("disposition") == "QUARANTINED_EXCLUDED_FROM_ALL_ROLES", f"quarantine disposition mismatch: {component['component_id']}")
        expected_rows = {row["id"]: row for row in expected_report["rows"]}
        for row in report["rows"]:
            require(rec._json_type_equal(row, expected_rows[row["id"]]), f"quarantine row evidence mismatch: {row['id']}")
        for key in ("reason", "reason_detail", "original_snapshot_manifest_sha256", "original_totals_sha256", "original_provenance_sha256", "component_rule", "all_component_count", "quarantined_component_count", "quarantined_row_count", "retained_row_count", "cross_lane_component_count", "registry_evidence", "native_launch_allowed", "independent_heldout_exported", "external_gates"):
            require(rec._json_type_equal(report.get(key), expected_report.get(key)), f"quarantine report field mismatch: {key}")
        for component in report["components"]:
            expected = expected_components[component["component_id"]]
            require(rec._json_type_equal(component, expected), f"quarantine complete component mismatch: {component['component_id']}")
        require(manifest["original_snapshot_manifest_sha256"] == original["manifest_sha256"] == rec.sha256_file(original["snapshot"] / "manifest.json"), "original snapshot changed")
        require(manifest["original_totals_sha256"] == original["totals_sha256"] == rec.sha256_file(original["totals_path"]), "original totals changed")
        require(report["original_provenance_sha256"] == original["provenance_sha256"] == rec.sha256_file(original["snapshot"] / "provenance.jsonl"), "original provenance changed")
        current_hashes = {path: rec.sha256_file(path) for path in original["original_hashes"]}
        require(current_hashes == original["original_hashes"], "original artifact bytes changed")
        current_original = dict(original)
        current_original["original_hashes"] = {path: rec.sha256_file(path) for path in sorted(actual_declared_paths)}
        current_original["required_paths"] = actual_required_paths
        current_original["auxiliary_files"] = actual_declared_paths - actual_required_paths
        current_original["original_directories"] = actual_original_directories
        current_original["auxiliary_directories"] = actual_auxiliary_directories
        require(
            rec._json_type_equal(manifest.get("auxiliary_original_evidence"), _auxiliary_manifest(current_original)),
            "auxiliary original evidence manifest mismatch",
        )
        for path in original["auxiliary_files"]:
            require(path not in original["required_paths"], f"auxiliary file misclassified as required: {path}")
        require(rec.sha256_file(original["totals_path"]) == original["totals_sha256"], "original totals file changed")
    require(set(manifest.get("filtered_source_sha256", {})) == {entry["batch"] for entry in reconciliation["registries"]}, "filtered source hash batch set mismatch")
    derivative_totals = rec.read_json(derivative / "totals.json")
    derivative_entries = {
        entry["batch"]: entry
        for key in ("generic_batches", "public_batches", "salvage_batches")
        for entry in derivative_totals.get(key, [])
    }
    require(not any(entry.get("lane") == "v2_salvage" for entry in derivative_entries.values()), "V2 batch retained in derivative totals")
    expected_registry_directories = set()
    for batch, entry in derivative_entries.items():
        _validate_batch_entry(entry)
        expected_registry_directories.add(entry["directory"])
        if entry["directory"].endswith("-registry-admitted"):
            expected_registry_directories.add(f"{batch}-merged")
    actual_registry_entries = list((derivative / "registry").iterdir())
    require(all(path.is_dir() and not path.is_symlink() for path in actual_registry_entries), "unexpected derivative registry root payload")
    actual_registry_directories = {path.name for path in actual_registry_entries}
    require(actual_registry_directories == expected_registry_directories, f"derivative registry inventory mismatch: expected {sorted(expected_registry_directories)}, actual {sorted(actual_registry_directories)}")
    for batch, entry in derivative_entries.items():
        _validate_batch_entry(entry)
        directory = _contained_batch_directory(derivative / "registry", entry)
        expected_files = set(REGISTRY_MANDATORY_FILES)
        if (directory / "recipe.json").is_file():
            expected_files.add("recipe.json")
        if directory.name.endswith("-admitted") and not directory.name.endswith("-registry-admitted"):
            expected_files.add("rows.jsonl")
        _validate_derivative_directory(directory, batch, expected_files)
        registry = rec.read_json(directory / "m3-split.json")
        accepted_ids = {row["row_id"] for row in registry["rows"] if row.get("state") == "accepted"}
        require(len(accepted_ids) == len(registry["rows"]), f"nonaccepted derivative registry rows: {batch}")
        source_path = _contained_source_path(derivative / "registry", entry)
        if source_path.parent != directory:
            _validate_derivative_directory(source_path.parent, batch, {"rows.jsonl"})
        source_rows = [rec._json_loads(line) for line in source_path.read_bytes().splitlines() if line.strip()]
        source_ids = {row.get("id") for row in source_rows}
        require(source_ids == accepted_ids and len(source_rows) == len(accepted_ids), f"derivative source/accepted ID sets differ: {batch}")
        require(not (source_ids & ids), f"quarantined ID in derivative raw source: {batch}")
        require(rec.sha256_file(source_path) == manifest["filtered_source_sha256"][batch], f"derivative source hash binding mismatch: {batch}")
        for row in rec.read_jsonl(derivative / "snapshot/provenance.jsonl"):
            if row.get("batch") == batch:
                require(row.get("source_rows_sha256") == rec.sha256_file(source_path), f"derivative provenance source hash mismatch: {batch}/{row.get('id')}")
    candidate_manifest = rec.read_json(candidate / "manifest.json")
    _require_exact_layout(root, derivative, candidate, manifest, reconciliation, candidate_manifest)
    _require_near_union_artifacts(root, manifest, candidate, reconciliation, candidate_manifest)
    _require_utc_timestamp(candidate_manifest.get("created_at"), "nested candidate created_at")
    require(candidate_manifest["created_at"] == manifest["created_at"] == reconciliation["created_at"], "root/candidate/reconciliation created_at mismatch")
    reference_manifest = rec.read_json(derivative / "protected/protected_hashes.json")
    require(isinstance(reference_manifest, dict) and reference_manifest, "derivative protected manifest empty")
    expected_protected_files = {"protected_hashes.json", *(f"ref/{name}" for name in reference_manifest)}
    actual_protected_files = {
        str(path.relative_to(derivative / "protected"))
        for path in (derivative / "protected").rglob("*") if path.is_file()
    }
    require(actual_protected_files == expected_protected_files, "derivative protected-reference inventory mismatch")
    require(all(path.is_file() or path == derivative / "protected/ref" for path in (derivative / "protected").rglob("*")), "unexpected protected-reference directory entry")
    pinned_recipe_paths = {
        Path(entry["recipe_path"]) for entry in reconciliation["registries"]
        if (derivative / "recipes") in Path(entry["recipe_path"]).parents
    }
    expected_recipe_files = {str(path.relative_to(derivative)) for path in pinned_recipe_paths}
    actual_recipe_files = set()
    for path in (derivative / "recipes").rglob("*"):
        require(path.is_file(), f"unexpected nested recipe directory payload: {path}")
        actual_recipe_files.add(str(path.relative_to(derivative)))
    require(actual_recipe_files == expected_recipe_files, "derivative pinned recipe inventory mismatch")
    expected_registry_recipes = {
        str(Path(entry["recipe_path"]).relative_to(derivative)) for entry in reconciliation["registries"]
        if (derivative / "registry") in Path(entry["recipe_path"]).parents
    }
    actual_registry_recipes = {
        str(path.relative_to(derivative))
        for path in (derivative / "registry").rglob("recipe.json")
    }
    require(actual_registry_recipes == expected_registry_recipes, "derivative registry-local recipe inventory mismatch")
    derivative_bundle = rec.load_input(
        derivative / "snapshot", derivative / "registry", derivative / "totals.json",
        expected_snapshot_sha256=manifest["filtered_snapshot_manifest_sha256"],
        expected_totals_sha256=manifest["filtered_totals_sha256"],
        expected_batch_count=sum(len(rec.read_json(derivative / "totals.json").get(key, [])) for key in ("generic_batches", "public_batches", "salvage_batches")),
        expected_total=manifest["retained_row_count"],
        recipe_dir=derivative / "recipes",
        protected_manifest=derivative / "protected/protected_hashes.json",
        protected_dir=derivative / "protected/ref",
    )
    if "near_union_evidence" in manifest:
        near_union_components = _near_union_components_from_candidate(candidate, derivative_bundle.rows)
        require(len(near_union_components) == NEAR_UNION_COMPONENTS, "near-union component count mismatch")
        with _near_union_component_relation(near_union_components):
            rec._verify_semantic_artifact(candidate, bundle=derivative_bundle)
    else:
        rec._verify_semantic_artifact(candidate, bundle=derivative_bundle)
    candidate_sums = rec.read_json(candidate / "SHA256SUMS.json")
    require(candidate_sums.get("schema") == rec.SUMS_SCHEMA, "nested candidate sums schema mismatch")
    require(candidate_sums.get("manifest_sha256") == rec.sha256_file(candidate / "manifest.json"), "nested candidate sums manifest mismatch")
    candidate_files = {
        str(path.relative_to(candidate)): rec.sha256_file(path)
        for path in candidate.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS.json"
    }
    require(candidate_sums.get("files") == candidate_files, "nested candidate sums file hashes mismatch")
    require(rec.sha256_file(candidate / "manifest.json") == manifest["candidate"]["manifest_sha256"], "nested candidate manifest binding mismatch")
    require(manifest["candidate"]["directory"] == "candidate", "nested candidate directory binding mismatch")
    require(candidate_manifest.get("native_launch_allowed") is False and candidate_manifest.get("independent_heldout_exported") is False, "nested candidate safety mismatch")
    require(candidate_manifest.get("native_launch_allowed") is manifest["native_launch_allowed"] is False, "root/nested native launch flag contradiction")
    require(candidate_manifest.get("independent_heldout_exported") is manifest["independent_heldout_exported"] is False, "root/nested heldout export flag contradiction")
    require(candidate_manifest.get("wave3_certified") is manifest["wave3_certified"] is False, "root/nested Wave3 certification flag contradiction")
    require(candidate_manifest.get("native_launch_clearance") == manifest["native_launch_clearance"] == "NOT_GRANTED", "root/nested launch clearance contradiction")
    require(candidate_manifest.get("heldout_contamination_status") == manifest["heldout_contamination_status"] == "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED", "root/nested heldout status contradiction")
    require(candidate_manifest.get("external_gates", manifest["external_gates"]) == manifest["external_gates"] == "PENDING_NOT_CERTIFIED", "root/nested external gate status contradiction")
    require(reconciliation.get("native_launch_allowed") is manifest["native_launch_allowed"] is False, "root/reconciliation launch flag contradiction")
    require(reconciliation.get("independent_heldout_exported") is manifest["independent_heldout_exported"] is False, "root/reconciliation heldout export flag contradiction")
    require(candidate_manifest.get("wave3_certified") is False and candidate_manifest.get("native_launch_clearance") == "NOT_GRANTED", "nested candidate clearance mismatch")
    require(candidate_manifest.get("heldout_contamination_status") == "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED", "nested candidate heldout status mismatch")
    require(reconciliation.get("native_launch_allowed") is False and reconciliation.get("independent_heldout_exported") is False, "nested reconciliation safety mismatch")
    require(reconciliation.get("heldout_contamination_status") == "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED", "nested reconciliation heldout status mismatch")
    require(reconciliation.get("reconciliation_id") == manifest["candidate"]["reconciliation_id"], "nested reconciliation ID binding mismatch")
    exported = {}
    for role in ROLES:
        rows = rec.read_jsonl(candidate / f"{role}.jsonl")
        rec._require_count(candidate_manifest["role_files"][role]["rows"], len(rows), f"candidate role count: {role}")
        require(candidate_manifest["role_files"][role]["sha256"] == rec.sha256_file(candidate / f"{role}.jsonl"), f"candidate role hash: {role}")
        require(len(rows) == manifest["role_counts"][role], f"root/candidate role count mismatch: {role}")
        for row in rows:
            require(row["id"] not in ids, f"quarantined row exported: {row['id']}")
            require(row["id"] not in exported, f"duplicate candidate row: {row['id']}")
            if original is not None:
                source_row = next(item for item in original["rows"] if item.id == row["id"])
                expected = _json(source_row.typed)
                expected["split"] = rec.REGISTRY_SPLIT[role]
                require(rec.jsonl_bytes([row]) == rec.jsonl_bytes([expected]), f"candidate TypedQuestion bytes changed: {row['id']}")
                rec._validate_typed(row, source_row.registry, allow_legacy_absent_label_kind=True)
            exported[row["id"]] = role
    require(len(exported) == manifest["retained_row_count"], "candidate retained total mismatch")
    require(not (set(exported) & ids), "quarantined IDs present in candidate")
    provenance = rec.read_jsonl(candidate / "provenance.jsonl")
    require({row["id"] for row in provenance} == set(exported), "candidate provenance IDs differ")
    if original is not None:
        original_provenance = {row["id"]: row for row in original["provenance_rows"]}
        for row in provenance:
            before = original_provenance[row["id"]]
            for key in ("prior_role", "prior_registry_split", "prior_registry_cluster_id"):
                expected_key = {"prior_role": "role", "prior_registry_split": "registry_split", "prior_registry_cluster_id": "registry_cluster_id"}[key]
                require(row.get(key) == before.get(expected_key), f"candidate prior provenance mismatch: {row['id']}/{key}")
            require(row.get("role") == exported[row["id"]] and row.get("registry_split") == rec.REGISTRY_SPLIT[exported[row["id"]]], f"candidate role provenance mismatch: {row['id']}")
            require(row.get("reconciliation_id") == manifest["candidate"]["reconciliation_id"], f"candidate provenance reconciliation mismatch: {row['id']}")
    require(not ({row["id"] for row in provenance} & ids), "quarantined IDs present in provenance")
    child_accepted = set()
    for path in (candidate / "registries").rglob("m3-split.json"):
        registry = rec.read_json(path)
        all_child_ids = {row["row_id"] for row in registry["rows"]}
        require(not (all_child_ids & ids), f"quarantined ID present in child registry: {path}")
        accepted = {row["row_id"] for row in registry["rows"] if row.get("state") == "accepted"}
        require(not (child_accepted & accepted), f"duplicate accepted ID across child registries: {path}")
        child_accepted.update(accepted)
    require(child_accepted == set(exported), "child accepted IDs differ from exported IDs")
    return {
        "schema": SCHEMA,
        "status": "STRUCTURAL_PASS_EXTERNAL_GATES_PENDING" if original is not None else "LIMITED_STATIC_PASS_ORIGINAL_RECOMPUTATION_REQUIRED",
        "original_evidence_status": "RECOMPUTED_AND_UNCHANGED" if original is not None else "NOT_RECOMPUTED_STANDALONE_VERIFICATION",
        "root_manifest_sha256": rec.sha256_file(root / "manifest.json"),
        "quarantined_rows": len(ids),
        "quarantined_components": len(component_ids),
        "retained_rows": len(exported),
        "native_launch_allowed": False,
        "independent_heldout_certified": False,
        "external_gates": "PENDING_NOT_CERTIFIED",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--registry-root", type=Path, required=True)
    parser.add_argument("--totals", type=Path, required=True)
    parser.add_argument("--recipe-dir", type=Path, required=True)
    parser.add_argument("--protected-manifest", type=Path)
    parser.add_argument("--protected-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--temporary-parent", type=Path)
    parser.add_argument("--created-at")
    args = parser.parse_args(argv)
    try:
        result = build_quarantine_candidate(
            args.snapshot, args.registry_root, args.totals, recipe_dir=args.recipe_dir,
            protected_manifest=args.protected_manifest, protected_dir=args.protected_dir,
            output=args.output, temporary_parent=args.temporary_parent, created_at=args.created_at,
        )
        print(json.dumps(result, sort_keys=True), flush=True)
    except (rec.ReconciliationError, OSError, ValueError, TypeError, KeyError) as error:
        print(json.dumps({"quarantine_error": str(error), "output": str(args.output)}, sort_keys=True), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
