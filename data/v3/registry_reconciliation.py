"""Versioned, fail-closed registry and snapshot reconciliation.

The source registries and frozen snapshot are read-only.  A new output directory
contains child registries, whole-component assignments, and a *candidate*
snapshot whose external/reference/heldout gates remain explicitly pending.

Registry splits remain ``train``/``eval``.  Operational ``model_selection`` and
``eval`` roles both retain physical ``split='eval'``; logical roles live only in
hash-bound provenance.  Existing ``assign_split`` immutability is not weakened:
this separate, explicitly versioned operation creates child manifests instead.

No external heldout rows are accepted as input or exported.  Structural
 isolation is recomputed, but structural PASS is not heldout certification or
training authorization.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import shutil
import unicodedata
from collections import Counter
from dataclasses import dataclass
from types import MappingProxyType
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data.format import ABSTENTION_REASONS, TypedQuestion
from data.intake.leakage import ReferenceIndex
from data.intake.normalize import content_key, norm_sha256
from data.labels import label_kind as canonical_label_kind
from data.provenance import TIERS as PROVENANCE_TIERS
from data.v3 import registry as registry_api
from data.v3.recipe import MIGRATION_SCREENS, migration_gate, sha256_json, source_tasks, validate_catalog, validate_recipe
from model.evaluation.order_sensitivity import option_count
from model.training.group_split import normalise_state as native_normalise_state

SCHEMA = "krino.v3.registry_reconciliation/v1"
SNAPSHOT_SCHEMA = "krino.v3.reconciled_snapshot/v1"
SUMS_SCHEMA = "krino.v3.reconciled_snapshot_sums/v1"
COMPONENT_RULE_VERSION = "krino.v3.whole_component/v1"
ROLES = ("train", "model_selection", "eval")
REGISTRY_SPLIT = {"train": "train", "model_selection": "eval", "eval": "eval"}
DEFAULT_TARGETS = {"model_selection": 542, "eval": 532}
DEFAULT_SNAPSHOT_SHA256 = "578d2119eceeb315e64393532871bf76d1661ff4b4ec5bc428562ff10a2eac34"
DEFAULT_TOTALS_SHA256 = "49f31059e36ff6dd3fb9cbd0bd0d04748fd789e9b3ca6ad2ceeee76db9175f9d"
SAME_CORPUS_PREFIXES = ("00-clean-calibration-", "01-plans-", "02-plans-", "03-plans-", "04-plans-", "05-plans-", "06-plans-")
REFERENCE_SCOPES = ("all", "independent")
TYPED_FIELDS = (
    "id", "state", "question", "label", "source", "split", "group",
    "teacher_probs", "teacher_name", "answerable", "reason", "provenance", "label_kind",
)
DIMENSIONS = ("task", "lane", "source", "task_k", "lane_task", "lane_task_k")
HEX = frozenset("0123456789abcdef")


def _expected_lane_metadata() -> dict[str, Any]:
    return {
        "public_seed": {"release": "not_cleared"},
        "v2_salvage": {
            "v2_status": "FAIL (unchanged)",
            "public_release": "not_cleared",
            "public_seed_registry_import": False,
            "scope": "internal research only; no public-release clearance inherited",
        },
    }


class ReconciliationError(RuntimeError):
    """An input, assignment, or output violates the reconciliation contract."""


class PublicationCommitError(ReconciliationError):
    """The commit marker is visible and post-commit durability is unconfirmed."""

    def __init__(
        self,
        destination: Path,
        cause: Exception,
        commit_status: str = "COMMITTED_DURABILITY_UNCONFIRMED",
    ):
        self.destination = destination
        self.commit_status = commit_status
        super().__init__(
            f"{self.commit_status}: marker artifacts remain under {destination}; "
            "retain for operator review and do not reuse or launch from this artifact"
        )
        self.__cause__ = cause


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReconciliationError(message)


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ReconciliationError(f"non-finite JSON number is forbidden: {value}")


def _parse_json_float(value: str) -> float:
    parsed = float(value)
    require(math.isfinite(parsed), f"non-finite JSON number is forbidden: {value}")
    return parsed


def _json_loads(data: str | bytes) -> Any:
    return json.loads(
        data,
        object_pairs_hook=_object_without_duplicate_keys,
        parse_constant=_reject_json_constant,
        parse_float=_parse_json_float,
    )


def _require_count(value: Any, expected: int, label: str) -> None:
    require(type(value) is int and value == expected, f"{label}: expected {expected}, got {value!r}")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(_json_value(value), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def json_bytes(value: Any) -> bytes:
    return (json.dumps(_json_value(value), indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    # Key insertion order is significant for Choice criteria and native input.
    return b"".join(
        (json.dumps(_json_value(row), ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        for row in rows
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = _json_loads(path.read_bytes())
    require(isinstance(value, dict), f"JSON object required: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [_json_loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    require(all(isinstance(row, dict) for row in rows), f"JSONL objects required: {path}")
    return rows


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _copy_new_file(source: Path, destination: Path) -> None:
    """Copy with exclusive creation and durable file contents."""
    created = False
    try:
        with source.open("rb") as reader, destination.open("xb") as writer:
            created = True
            shutil.copyfileobj(reader, writer, length=1 << 20)
            writer.flush()
            os.fsync(writer.fileno())
        require(sha256_file(source) == sha256_file(destination), f"published copy hash mismatch: {destination}")
    except Exception as error:
        if created:
            try:
                destination.unlink()
            except OSError:
                pass
        # Preserve ownership metadata even when cleanup itself fails so the
        # publisher can retry removal without touching pre-existing files.
        setattr(error, "_krino_copy_created", created)
        raise


def _verify_recipe(recipe: Mapping[str, Any], label: str) -> None:
    """Validate canonical invariants before hash resolution or gate evaluation."""
    errors = validate_recipe(recipe)
    require(not errors, f"invalid recipe for {label}: {errors}")
    salvage = recipe["quarantined_corpora"].get("row_level_salvage")
    if salvage is not None:
        screens = salvage.get("requires_screens")
        require(
            isinstance(screens, list) and tuple(screens) == MIGRATION_SCREENS,
            f"recipe migration screens must be exactly {list(MIGRATION_SCREENS)} for {label}",
        )


def _verify_catalog(catalog: Mapping[str, Any], recipe: Mapping[str, Any], label: str) -> None:
    errors = validate_catalog(catalog, recipe)
    require(not errors, f"invalid catalog for {label}: {errors}")


def _verify_public_import_flag(
    registry: Mapping[str, Any], row_id: str, provenance: Mapping[str, Any] | None = None,
) -> None:
    # Real pinned registry rows omit this field.  Only an absent field or the
    # literal boolean False is permitted; Python's bool/int equivalence is not.
    value = registry.get("public_seed_registry_import", False)
    require(
        "public_seed_registry_import" not in registry or value is False,
        f"registry public import flag must be absent or literal False for {row_id}",
    )
    if provenance is not None and provenance.get("lane") == "v2_salvage":
        require(
            provenance.get("public_seed_registry_import") is False,
            f"provenance public import flag must be literal False for {row_id}",
        )


def _verify_registry_manifest_strict(manifest: Mapping[str, Any], label: str) -> None:
    """Apply registry verification plus JSON-type-strict derived counts."""
    errors = registry_api.verify_manifest(manifest)
    require(not errors, f"{label} registry invalid: {errors}")
    rows = manifest.get("rows")
    require(isinstance(rows, list), f"{label} registry rows must be a list")
    _require_count(manifest.get("row_count"), len(rows), f"{label} registry row_count")
    # verify_manifest uses the same projection but Python equality conflates
    # bool/int and int/float.  Recompare it without that coercion.
    expected_counts = registry_api._counts(rows)
    require(_json_type_equal(manifest.get("counts"), expected_counts), f"{label} registry counts type/value mismatch")


def _expected_blockers(bundle: "InputBundle") -> list[str]:
    return [
        "Reference, generic protected, train-only, rendered-profile, and external independent-heldout gates must be rerun and bound to this exact artifact.",
        "A new native adapter/exporter pin is required for the versioned snapshot schema and multirow components.",
        "Soft-target deltas and composition changes require owner review; no training launch is granted.",
        "Frozen-versus-source Choice criteria order differences are preserved and disclosed; native order compatibility review is required.",
        *(["Legacy program_gold/execution provenance aliases are preserved and disclosed; native hard-label compatibility review is required."] if bundle.provenance_compatibility["legacy_alias_rows"] else []),
        *(["Legacy V2 salvage evidence is outside this reconciliation contract; current reviewed admission is required before any V2-containing artifact can be produced."] if any(entry["lane"] == "v2_salvage" for entry in bundle.entries.values()) else []),
    ]


def _verify_semantic_artifact(root: Path, *, bundle: "InputBundle | None" = None) -> None:
    """Recompute cross-file bindings from the artifact and its pinned inputs."""
    root = root.resolve()
    if bundle is not None:
        bundle.verify_unchanged()
    manifest = read_json(root / "manifest.json")
    reconciliation = read_json(root / "reconciliation.json")
    assignment = read_json(root / "assignment.json")
    components = read_jsonl(root / "components.jsonl")
    require(manifest.get("schema") == SNAPSHOT_SCHEMA, "semantic manifest schema mismatch")
    require(bundle is not None, "semantic reconciled artifact verification requires the verified input bundle")
    require(reconciliation.get("schema") == SCHEMA, "semantic reconciliation schema mismatch")
    require(manifest.get("status") == "RECONCILED_CANDIDATE_GATES_PENDING", "semantic candidate status mismatch")
    require(reconciliation.get("status") == "STRUCTURAL_PASS_GATES_PENDING", "semantic reconciliation status mismatch")
    require(manifest.get("data_integrity_status") == "PENDING_FULL_VERIFICATION", "semantic integrity status mismatch")
    require(manifest.get("native_launch_allowed") is False and reconciliation.get("native_launch_allowed") is False, "semantic native launch flag mismatch")
    require(manifest.get("independent_heldout_exported") is False and reconciliation.get("independent_heldout_exported") is False, "semantic heldout export flag mismatch")
    require(manifest.get("wave3_certified") is False, "semantic wave3 certification flag mismatch")
    require(manifest.get("native_launch_clearance") == "NOT_GRANTED", "semantic native launch clearance mismatch")
    require(manifest.get("native_validation_required") is True, "semantic native validation requirement mismatch")
    require(manifest.get("training_recipe", {}).get("status") == "TBD_NATIVE_OWNER", "semantic training recipe status mismatch")
    require(manifest.get("training_recipe", {}).get("trainer_started_by_exporter") is False, "semantic training recipe exporter flag mismatch")
    require(manifest.get("heldout_contamination_status") == "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED" == reconciliation.get("heldout_contamination_status"), "semantic heldout certification status mismatch")
    for key in ("isolation_status", "train_only_profile_status"):
        require(manifest.get(key) == "RERUN_REQUIRED_FOR_NEW_REGISTRY_VERSION", f"semantic pending gate status mismatch: {key}")
    for key in ("reference_isolation", "generic_protected_gate_replay"):
        require(manifest.get(key, {}).get("status") == "RERUN_REQUIRED_FOR_NEW_REGISTRY_VERSION", f"semantic pending gate status mismatch: {key}")
    require(manifest.get("rendered_profile", {}).get("status") == "TBD_UNBOUND", "semantic rendered profile status mismatch")
    require(isinstance(assignment, dict), "semantic assignment must be an object")
    expected_components = None
    expected_component_by_id = None
    bundle_row_by_id = None
    if bundle is not None:
        expected_components = build_components(bundle.rows)
        expected_component_by_id = {component.id: component for component in expected_components}
        bundle_row_by_id = {row.id: row for row in bundle.rows}
        recomputed_acceptance = validate_assignment(bundle.rows, expected_components, assignment)
        require(recomputed_acceptance["status"] == "PASS", f"semantic recomputed isolation failed: {recomputed_acceptance['errors']}")
        require(_json_type_equal(recomputed_acceptance, reconciliation.get("acceptance")), "semantic acceptance differs from recomputed isolation")
    reconciliation_id = reconciliation.get("reconciliation_id")
    require(isinstance(reconciliation_id, str) and reconciliation_id, "semantic reconciliation ID missing")
    require(manifest.get("snapshot_id") == f"v3-reconciled-{reconciliation_id}", "semantic snapshot/reconciliation ID mismatch")
    for key in (
        "component_rule", "optimizer", "label_kind_compatibility",
        "criteria_order_report", "lane_metadata", "targets", "target_deltas", "target_status",
        "admission_replay", "reference_evidence", "provenance_compatibility",
    ):
        require(_json_type_equal(manifest.get(key), reconciliation.get(key)), f"semantic shared binding mismatch: {key}")
    require(_json_type_equal(manifest.get("strata"), reconciliation.get("composition")), "semantic composition binding mismatch")
    require(_json_type_equal(manifest.get("state_char_length"), reconciliation.get("state_char_length")), "semantic state-length binding mismatch")
    require(_json_type_equal(manifest.get("identity_isolation"), reconciliation.get("acceptance")), "semantic acceptance binding mismatch")
    require(_json_type_equal(manifest.get("registries"), reconciliation.get("registries")), "semantic registry entries differ between manifests")
    require(_json_type_equal(manifest.get("lane_metadata"), _expected_lane_metadata()), "semantic public/V2 release metadata mismatch")
    require(_json_type_equal(reconciliation.get("lane_metadata"), _expected_lane_metadata()), "semantic reconciliation release metadata mismatch")
    require(_json_type_equal(manifest.get("blockers"), _expected_blockers(bundle)), "semantic mandatory blockers mismatch")
    require(_json_type_equal(reconciliation.get("blockers"), _expected_blockers(bundle)), "semantic reconciliation mandatory blockers mismatch")
    if bundle is not None:
        expected_provenance = provenance_compatibility_report(bundle.rows)
        require(_json_type_equal(manifest.get("provenance_compatibility"), expected_provenance), "semantic provenance compatibility mismatch")
        require(_json_type_equal(reconciliation.get("provenance_compatibility"), expected_provenance), "semantic reconciliation provenance compatibility mismatch")

    source = reconciliation.get("source_snapshot", {})
    supersedes = manifest.get("supersedes", {})
    source_path = Path(source.get("path", ""))
    require(source_path.is_absolute() and source_path.is_file(), "semantic source snapshot path missing")
    source_sha = sha256_file(source_path)
    require(source_sha == source.get("manifest_sha256") == reconciliation.get("source_snapshot_sha256") == supersedes.get("manifest_sha256"), "semantic source snapshot hash mismatch")
    require(source.get("path") == supersedes.get("manifest_path"), "semantic source snapshot path binding mismatch")
    totals_path = Path(reconciliation.get("canonical_totals_path", ""))
    require(totals_path.is_absolute() and totals_path.is_file(), "semantic canonical totals path missing")
    require(sha256_file(totals_path) == reconciliation.get("canonical_totals_sha256"), "semantic canonical totals hash mismatch")

    reconciliation_entry = manifest.get("reconciliation_file", {})
    require(reconciliation_entry.get("file") == "reconciliation.json", "semantic reconciliation filename mismatch")
    require(reconciliation_entry.get("sha256") == sha256_file(root / "reconciliation.json"), "semantic reconciliation hash mismatch")
    assignment_entry = manifest.get("assignment_file", {})
    reconciliation_assignment = reconciliation.get("assignment_file", {})
    require(assignment_entry.get("file") == "assignment.json" == reconciliation_assignment.get("file"), "semantic assignment filename mismatch")
    assignment_sha = sha256_bytes(_assignment_canonical(assignment))
    assignment_file_sha = sha256_file(root / "assignment.json")
    require(assignment_entry.get("canonical_sha256") == assignment_sha == reconciliation_assignment.get("canonical_sha256") == reconciliation.get("assignment_canonical_sha256"), "semantic assignment canonical hash mismatch")
    require(assignment_entry.get("file_sha256") == assignment_file_sha == reconciliation_assignment.get("file_sha256"), "semantic assignment file hash mismatch")
    components_entry = manifest.get("components_file", {})
    reconciliation_components = reconciliation.get("components_file", {})
    require(components_entry.get("file") == "components.jsonl" == reconciliation_components.get("file"), "semantic components filename mismatch")
    _require_count(components_entry.get("rows"), len(components), "semantic manifest component rows")
    _require_count(reconciliation_components.get("rows"), len(components), "semantic reconciliation component rows")
    components_sha = sha256_file(root / "components.jsonl")
    require(components_entry.get("sha256") == components_sha == reconciliation_components.get("sha256"), "semantic components hash mismatch")

    component_ids = set()
    member_component = {}
    for component in components:
        component_id = component.get("component_id")
        ids = component.get("member_ids")
        require(isinstance(component_id, str) and component_id not in component_ids, f"semantic duplicate/invalid component: {component_id}")
        component_ids.add(component_id)
        require(isinstance(ids, list) and all(isinstance(row_id, str) for row_id in ids), f"semantic invalid component members: {component_id}")
        require(ids == sorted(ids) and len(ids) == len(set(ids)), f"semantic unsorted/duplicate component members: {component_id}")
        _require_count(component.get("rows"), len(ids), f"semantic component rows for {component_id}")
        expected_id = "rc1:" + sha256_bytes(canonical_bytes({"rule": COMPONENT_RULE_VERSION, "member_ids": ids}))
        require(component_id == expected_id, f"semantic component identity mismatch: {component_id}")
        require(component.get("rule") == COMPONENT_RULE_VERSION, f"semantic component rule mismatch: {component_id}")
        if expected_component_by_id is not None:
            require(component_id in expected_component_by_id, f"semantic component absent from recomputed relations: {component_id}")
            expected_component = expected_component_by_id[component_id]
            require(ids == list(expected_component.member_ids), f"semantic component members differ from recomputed relations: {component_id}")
            require(_json_type_equal(component.get("old_registry_splits"), dict(sorted(Counter(row.registry_split for row in expected_component.rows).items()))), f"semantic old registry splits mismatch: {component_id}")
            require(_json_type_equal(component.get("old_roles"), dict(sorted(expected_component.old_roles.items()))), f"semantic old roles mismatch: {component_id}")
            expected_strata = {dimension: _plain_counts(expected_component.strata[dimension]) for dimension in DIMENSIONS}
            require(_json_type_equal(component.get("strata"), expected_strata), f"semantic component strata mismatch: {component_id}")
        role = component.get("assigned_role")
        require(role in ROLES and assignment.get(component_id) == role, f"semantic component assignment mismatch: {component_id}")
        require(component.get("assigned_registry_split") == REGISTRY_SPLIT[role], f"semantic component split mismatch: {component_id}")
        for row_id in ids:
            require(row_id not in member_component, f"semantic duplicate component member: {row_id}")
            member_component[row_id] = component_id
    require(set(assignment) == component_ids, "semantic assignment/component ID sets differ")
    require(set(assignment.values()) <= set(ROLES), "semantic assignment contains invalid roles")
    if expected_component_by_id is not None:
        require(component_ids == set(expected_component_by_id), "semantic component set differs from recomputed relations")

    actual_counts = reconciliation.get("actual_counts", {})
    require(isinstance(actual_counts, dict) and set(actual_counts) == set(ROLES), "semantic actual counts invalid")
    require(all(type(actual_counts[role]) is int and actual_counts[role] >= 0 for role in ROLES), "semantic actual count values invalid")
    total = sum(actual_counts.values())
    counts = manifest.get("counts", {})
    _require_count(counts.get("total"), total, "semantic total count")
    for role in ROLES:
        _require_count(counts.get(role), actual_counts[role], f"semantic role count for {role}")
    _require_count(counts.get("registry_train"), actual_counts["train"], "semantic registry-train count")
    _require_count(counts.get("registry_eval"), actual_counts["model_selection"] + actual_counts["eval"], "semantic registry-eval count")
    targets = manifest.get("targets", {})
    require(isinstance(targets, dict) and set(targets) == set(ROLES), "semantic targets invalid")
    require(all(type(targets[role]) is int and targets[role] >= 0 for role in ROLES), "semantic target values invalid")
    _require_count(targets.get("train"), total - targets["model_selection"] - targets["eval"], "semantic train target")
    target_deltas = manifest.get("target_deltas", {})
    require(isinstance(target_deltas, dict) and set(target_deltas) == set(ROLES), "semantic target deltas invalid")
    for role in ROLES:
        _require_count(target_deltas.get(role), actual_counts[role] - targets[role], f"semantic target delta for {role}")
    expected_target_status = "EXACT" if all(target_deltas[role] == 0 for role in ROLES) else "APPROXIMATE"
    require(manifest.get("target_status") == expected_target_status, "semantic target status mismatch")
    acceptance = reconciliation.get("acceptance", {})
    require(acceptance.get("status") == "PASS", "semantic structural acceptance is not PASS")
    require(_json_type_equal(acceptance.get("role_counts"), actual_counts), "semantic acceptance role counts mismatch")
    require(acceptance.get("independent_holdout_certified") is False and acceptance.get("native_launch_allowed") is False, "semantic acceptance safety flags mismatch")
    _require_count(acceptance.get("component_count"), len(components), "semantic acceptance component count")

    exported = {}
    role_by_id = {}
    role_files = manifest.get("role_files", {})
    require(isinstance(role_files, dict) and set(role_files) == set(ROLES), "semantic role file set mismatch")
    for role in ROLES:
        entry = role_files[role]
        path = root / f"{role}.jsonl"
        rows = read_jsonl(path)
        require(entry.get("file") == path.name, f"semantic role filename mismatch: {role}")
        _require_count(entry.get("rows"), len(rows), f"semantic role rows for {role}")
        _require_count(len(rows), actual_counts[role], f"semantic role/actual count for {role}")
        require(entry.get("sha256") == sha256_file(path), f"semantic role hash mismatch: {role}")
        for typed in rows:
            row_id = typed.get("id")
            require(isinstance(row_id, str) and row_id not in exported, f"semantic duplicate/invalid exported ID: {row_id}")
            require(row_id in member_component, f"semantic exported row absent from components: {row_id}")
            require(assignment[member_component[row_id]] == role, f"semantic exported assignment mismatch: {row_id}")
            require(typed.get("split") == REGISTRY_SPLIT[role], f"semantic exported split mismatch: {row_id}")
            if bundle_row_by_id is not None:
                source_row = bundle_row_by_id[row_id]
                expected = _json_value(source_row.typed)
                expected["split"] = REGISTRY_SPLIT[role]
                require(jsonl_bytes([typed]) == jsonl_bytes([expected]), f"semantic exported TypedQuestion bytes differ from frozen source: {row_id}")
                _validate_typed(typed, source_row.registry, allow_legacy_absent_label_kind=bundle.allow_legacy_absent_label_kind)
            exported[row_id] = typed
            role_by_id[row_id] = role
    require(set(exported) == set(member_component), "semantic exported/component ID sets differ")

    if bundle is not None:
        expected_composition = composition_report(bundle.rows, role_by_id)
        expected_state_lengths = state_length_report(bundle.rows, role_by_id)
        require(_json_type_equal(manifest.get("strata"), expected_composition), "semantic composition differs from recomputed rows")
        require(_json_type_equal(reconciliation.get("composition"), expected_composition), "semantic reconciliation composition differs from recomputed rows")
        require(_json_type_equal(manifest.get("state_char_length"), expected_state_lengths), "semantic state lengths differ from recomputed rows")
        require(_json_type_equal(reconciliation.get("state_char_length"), expected_state_lengths), "semantic reconciliation state lengths differ from recomputed rows")

    entries = reconciliation.get("registries")
    require(isinstance(entries, list), "semantic registry entries are not a list")
    semantic_entry_by_batch = {}
    for entry in entries:
        batch = entry.get("batch")
        require(isinstance(batch, str) and batch and batch not in semantic_entry_by_batch, f"semantic duplicate/invalid registry batch: {batch}")
        semantic_entry_by_batch[batch] = entry

    provenance_entry = manifest.get("provenance_file", {})
    provenance_path = root / "provenance.jsonl"
    provenance_rows = read_jsonl(provenance_path)
    require(provenance_entry.get("file") == provenance_path.name, "semantic provenance filename mismatch")
    _require_count(provenance_entry.get("rows"), len(provenance_rows), "semantic provenance rows")
    require(provenance_entry.get("sha256") == sha256_file(provenance_path), "semantic provenance hash mismatch")
    provenance_by_id = {}
    for provenance in provenance_rows:
        row_id = provenance.get("id")
        require(isinstance(row_id, str) and row_id in exported and row_id not in provenance_by_id, f"semantic invalid/duplicate provenance ID: {row_id}")
        provenance_by_id[row_id] = provenance
        role = role_by_id[row_id]
        typed = exported[row_id]
        require(provenance.get("role") == role, f"semantic provenance role mismatch: {row_id}")
        require(provenance.get("registry_split") == REGISTRY_SPLIT[role], f"semantic provenance split mismatch: {row_id}")
        require(provenance.get("registry_cluster_id") == member_component[row_id], f"semantic provenance cluster mismatch: {row_id}")
        require(provenance.get("reconciliation_id") == reconciliation_id, f"semantic provenance reconciliation mismatch: {row_id}")
        require(provenance.get("reconciliation_schema") == SCHEMA and provenance.get("component_rule") == COMPONENT_RULE_VERSION, f"semantic provenance schema/rule mismatch: {row_id}")
        require(provenance.get("recomputed_norm_sha256") == norm_sha256(typed), f"semantic provenance norm mismatch: {row_id}")
        require(provenance.get("recomputed_content_key") == content_key(typed), f"semantic provenance content mismatch: {row_id}")
        require(provenance.get("source") == typed.get("source") and provenance.get("task") == typed.get("question", {}).get("type"), f"semantic provenance source/task mismatch: {row_id}")
        _require_count(provenance.get("k"), int(option_count(typed["question"], typed.get("teacher_probs"))), f"semantic provenance K for {row_id}")
        _require_count(provenance.get("state_char_length"), len(typed["state"]), f"semantic provenance state length for {row_id}")
        if bundle_row_by_id is not None:
            source_row = bundle_row_by_id[row_id]
            entry = semantic_entry_by_batch[source_row.batch]
            expected_component = expected_component_by_id[member_component[row_id]]
            expected_provenance = _reconciled_provenance(
                source_row, role, expected_component,
                {"manifest_sha256": entry.get("child_manifest_sha256")}, Path(entry.get("child_path", "")),
                entry.get("child_file_sha256"), reconciliation_id,
            )
            require(jsonl_bytes([provenance]) == jsonl_bytes([expected_provenance]), f"semantic provenance bytes differ from verified source: {row_id}")
        if provenance.get("lane") == "v2_salvage":
            require(provenance.get("public_seed_registry_import") is False, f"semantic V2 provenance import mismatch: {row_id}")
    require(set(provenance_by_id) == set(exported), "semantic provenance/export ID sets differ")
    _require_count(counts.get("public_seed_total"), sum(row.get("lane") == "public_seed" for row in provenance_rows), "semantic public-seed count")
    _require_count(counts.get("v2_salvage_total"), sum(row.get("lane") == "v2_salvage" for row in provenance_rows), "semantic V2 count")
    require(manifest.get("lane_metadata", {}).get("v2_salvage", {}).get("public_seed_registry_import") is False, "semantic lane metadata import flag mismatch")

    entry_by_batch = {}
    children = []
    global_roles = {}
    child_accepted_ids = set()
    for entry in entries:
        batch = entry.get("batch")
        require(isinstance(batch, str) and batch and batch not in entry_by_batch, f"semantic duplicate/invalid registry batch: {batch}")
        entry_by_batch[batch] = entry
        require(entry.get("lane") in ("public_seed", "v2_salvage"), f"semantic registry lane mismatch: {batch}")
        relative = entry.get("child_path")
        require(isinstance(relative, str) and relative and not Path(relative).is_absolute(), f"semantic unsafe child path: {batch}")
        child_path = (root / relative).resolve()
        try:
            child_path.relative_to(root)
        except ValueError as error:
            raise ReconciliationError(f"semantic child path escapes artifact: {batch}") from error
        parent_path = Path(entry.get("parent_path", ""))
        recipe_path = Path(entry.get("recipe_path", ""))
        require(parent_path.is_absolute() and parent_path.is_file(), f"semantic parent path missing: {batch}")
        require(recipe_path.is_absolute() and recipe_path.is_file(), f"semantic recipe path missing: {batch}")
        parent = read_json(parent_path)
        child = read_json(child_path)
        if bundle is not None:
            require(batch in bundle.parents and _json_type_equal(parent, bundle.parents[batch]), f"semantic parent differs from verified input: {batch}")
        _verify_registry_manifest_strict(parent, f"semantic parent {batch}")
        _verify_registry_manifest_strict(child, f"semantic child {batch}")
        parent_file_sha = sha256_file(parent_path)
        require(parent_file_sha == entry.get("parent_file_sha256") == child.get("parent_file_sha256"), f"semantic parent file hash mismatch: {batch}")
        require(parent.get("manifest_sha256") == entry.get("parent_manifest_sha256") == child.get("parent_sha256"), f"semantic parent link mismatch: {batch}")
        require(sha256_file(child_path) == entry.get("child_file_sha256"), f"semantic child file hash mismatch: {batch}")
        require(child.get("manifest_sha256") == entry.get("child_manifest_sha256"), f"semantic child content hash mismatch: {batch}")
        require(child.get("batch_id") == batch, f"semantic child batch mismatch: {batch}")
        require(child.get("reconciliation", {}).get("reconciliation_id") == reconciliation_id, f"semantic child reconciliation mismatch: {batch}")
        require(child.get("reconciliation", {}).get("source_snapshot_sha256") == reconciliation.get("source_snapshot_sha256"), f"semantic child snapshot mismatch: {batch}")
        _require_count(entry.get("changes"), len(child.get("changes", [])), f"semantic child change count for {batch}")
        require(_json_type_equal(entry.get("nonaccepted_exclusion"), _nonaccepted_report(child)), f"semantic nonaccepted report mismatch: {batch}")

        recipe = read_json(recipe_path)
        _verify_recipe(recipe, batch)
        require(sha256_json(recipe) == entry.get("recipe_sha256") == parent.get("recipe_sha256") == child.get("recipe_sha256"), f"semantic recipe evidence mismatch: {batch}")
        catalog = read_json(parent_path.parent / "catalog.json")
        _verify_catalog(catalog, recipe, batch)
        require(sha256_json(catalog) == parent.get("catalog_sha256") == child.get("catalog_sha256"), f"semantic catalog evidence mismatch: {batch}")
        local_roles = {}
        for source_entry in catalog["sources"]:
            source_id = source_entry["source_id"]
            role = source_entry.get("role", "train")
            local_roles[source_id] = role
            require(source_id not in global_roles or global_roles[source_id] == role, f"semantic global source role conflict: {source_id}")
            global_roles[source_id] = role
        local_catalog = {"sources": [{"source_id": key, "role": value} for key, value in sorted(local_roles.items())]}
        if bundle is not None:
            require(_json_type_equal(child.get("screening"), _reconciled_screening(bundle, batch, parent)), f"semantic child screening mismatch: {batch}")
            _evidence, index = _reference_for_lane(bundle, entry["lane"])
            protected = index.protected_hashes()
            errors = registry_api.ci_gate(
                _json_value(bundle.recipes_by_batch[batch]),
                {"sources": [_json_value(source) for source in bundle.sources_by_batch[batch].values()]},
                [child], protected,
            )
            require(not errors, f"semantic child CI replay failure: {batch}: {errors[:10]}")
        else:
            require(registry_api.check_split([child], local_catalog, protected_hashes=()) == [], f"semantic local child split failure: {batch}")

        parent_rows = {row["row_id"]: row for row in parent["rows"]}
        child_rows = {row["row_id"]: row for row in child["rows"]}
        require(set(parent_rows) == set(child_rows), f"semantic child/parent row ID sets differ: {batch}")
        for row_id, old in parent_rows.items():
            new = child_rows[row_id]
            _verify_public_import_flag(old, row_id)
            _verify_public_import_flag(new, row_id)
            if old.get("state") != "accepted":
                require(_json_type_equal(new, old), f"semantic nonaccepted row changed: {batch}/{row_id}")
                continue
            require(row_id in exported and row_id not in child_accepted_ids, f"semantic accepted child row export mismatch: {batch}/{row_id}")
            child_accepted_ids.add(row_id)
            role = role_by_id[row_id]
            require(new.get("cluster_id") == member_component[row_id], f"semantic child cluster mismatch: {batch}/{row_id}")
            require(new.get("split") == REGISTRY_SPLIT[role], f"semantic child split mismatch: {batch}/{row_id}")
            require(_json_type_equal(
                {key: value for key, value in new.items() if key not in ("cluster_id", "split")},
                {key: value for key, value in old.items() if key not in ("cluster_id", "split")},
            ), f"semantic child row metadata changed: {batch}/{row_id}")
            provenance = provenance_by_id[row_id]
            require(provenance.get("batch") == batch and provenance.get("lane") == entry["lane"], f"semantic provenance batch/lane mismatch: {row_id}")
            require(provenance.get("registry_manifest_path") == relative, f"semantic provenance child path mismatch: {row_id}")
            require(provenance.get("registry_manifest_sha256") == entry.get("child_file_sha256"), f"semantic provenance child hash mismatch: {row_id}")
            require(provenance.get("registry_manifest_content_sha256") == child.get("manifest_sha256"), f"semantic provenance child content mismatch: {row_id}")
            require(_json_type_equal(provenance.get("source_row_id"), new.get("source_row_id")), f"semantic provenance source row mismatch: {row_id}")
            require(provenance.get("registry_content_sha256") == new.get("content_sha256") == norm_sha256(exported[row_id]), f"semantic provenance registry content mismatch: {row_id}")
            require(new.get("source_id") in local_roles, f"semantic child source authorization missing: {batch}/{row_id}")
            if bundle is not None:
                _evidence, index = _reference_for_lane(bundle, entry["lane"])
                require(new.get("content_sha256") not in index.full, f"semantic protected norm accepted: {row_id}")
                require(content_key(exported[row_id]) not in index.content, f"semantic protected content accepted: {row_id}")
            require(provenance.get("source_role") == local_roles[new["source_id"]], f"semantic provenance source role mismatch: {row_id}")
            require(
                local_roles[new["source_id"]] == "train",
                f"semantic eval_only row requires protected_eval and is outside this reconciliation contract: {row_id}",
            )
            if entry["lane"] == "v2_salvage":
                require(new.get("public_release") == provenance.get("public_release") == "not_cleared", f"semantic V2 release mismatch: {row_id}")
                require(provenance.get("v2_status") == "FAIL (unchanged)", f"semantic V2 status mismatch: {row_id}")
                require(provenance.get("public_seed_registry_import") is False, f"semantic V2 import mismatch: {row_id}")
                for field in ("internal_research_authorization", "research_use_tier", "upstream_dataset", "derivation_recipe"):
                    require(isinstance(new.get(field), str) and new.get(field) and provenance.get(field) == new.get(field), f"semantic V2 {field} mismatch: {row_id}")
                require(_json_type_equal(new.get("migration"), provenance.get("migration")), f"semantic V2 migration mismatch: {row_id}")
        children.append(child)
    require(child_accepted_ids == set(exported), "semantic child/export accepted ID sets differ")
    require(entry_by_batch == semantic_entry_by_batch, "semantic registry entry iteration mismatch")
    require({row.get("batch") for row in provenance_rows} == set(entry_by_batch), "semantic provenance/registry batch sets differ")
    require(reconciliation.get("parent_file_sha256") == {batch: entry.get("parent_file_sha256") for batch, entry in entry_by_batch.items()}, "semantic parent file hash map mismatch")
    global_catalog = {"sources": [{"source_id": key, "role": value} for key, value in sorted(global_roles.items())]}
    protected = bundle.reference_indexes["all"].protected_hashes() if bundle is not None else ()
    require(registry_api.check_split(children, global_catalog, protected_hashes=protected) == [], "semantic global child split failure")
    core_keys = (
        "schema", "component_rule", "source_snapshot_sha256", "canonical_totals_sha256",
        "registry_hash_contract", "label_kind_compatibility", "criteria_order_report",
        "parent_split_gate", "admission_replay", "reference_evidence",
        "composition", "state_char_length", "lane_metadata", "provenance_compatibility",
        "blockers", "implementation_sha256", "parent_file_sha256",
        "assignment_canonical_sha256", "targets",
    )
    core = {key: reconciliation[key] for key in core_keys}
    require(sha256_bytes(canonical_bytes(core)) == reconciliation_id, "semantic reconciliation ID hash mismatch")


def _verify_copied_artifact(source: Path, destination: Path, *, include_marker: bool = True, bundle: "InputBundle | None" = None) -> None:
    source_files = {
        str(path.relative_to(source)): sha256_file(path)
        for path in source.rglob("*")
        if path.is_file() and (include_marker or path.name != "SHA256SUMS.json")
    }
    destination_files = {
        str(path.relative_to(destination)): sha256_file(path)
        for path in destination.rglob("*")
        if path.is_file() and (include_marker or path.name != "SHA256SUMS.json")
    }
    require(destination_files == source_files, "published file set or hashes differ from staged artifact")
    for name in destination_files:
        path = destination / name
        if path.suffix == ".json":
            read_json(path)
        elif path.suffix == ".jsonl":
            read_jsonl(path)
    if not include_marker:
        if (destination / "manifest.json").is_file():
            marker = read_json(source / "SHA256SUMS.json")
            if marker.get("schema") == SUMS_SCHEMA:
                _verify_semantic_artifact(destination, bundle=bundle)
        return
    marker_path = destination / "SHA256SUMS.json"
    marker = read_json(marker_path)
    require(marker.get("schema") == SUMS_SCHEMA, "published commit marker schema mismatch")
    require(marker.get("manifest_sha256") == destination_files.get("manifest.json"), "published commit marker manifest hash mismatch")
    recorded = marker.get("files")
    require(isinstance(recorded, dict), "published commit marker files missing")
    payload = {name: digest for name, digest in destination_files.items() if name != "SHA256SUMS.json"}
    require(recorded == payload, "published commit marker payload hashes mismatch")
    _verify_semantic_artifact(destination, bundle=bundle)


def _verify_marker_payload(marker_path: Path, destination: Path) -> None:
    """Validate the staged commit marker against copied payload before visibility."""
    marker = read_json(marker_path)
    require(marker.get("schema") == SUMS_SCHEMA, "publication commit marker schema mismatch")
    payload = {
        str(path.relative_to(destination)): sha256_file(path)
        for path in destination.rglob("*") if path.is_file()
    }
    require(marker.get("manifest_sha256") == payload.get("manifest.json"), "publication commit marker manifest hash mismatch")
    require(marker.get("files") == payload, "publication commit marker payload hashes mismatch")


def _is_commit_marker(path: Path) -> bool:
    return path.name == "SHA256SUMS.json" or path.name.startswith(".SHA256SUMS.json.pending-")


def _publish_noreplace(source: Path, destination: Path, *, bundle: "InputBundle | None" = None) -> None:
    """Publish payloads first and expose only a complete commit marker.

    The marker is copied and fsynced under a pending name, then hard-linked to
    its final name.  The link is atomic and refuses to replace an existing
    marker, so concurrent readers never observe partial commit-marker bytes.
    """
    destination.mkdir()
    moved: list[Path] = []
    created_directories: list[Path] = []
    commit_visible = False
    try:
        paths = sorted(
            (path for path in source.rglob("*") if path.is_file()),
            key=lambda path: (path.name == "SHA256SUMS.json", str(path.relative_to(source))),
        )
        require(paths and paths[-1].name == "SHA256SUMS.json", "publication commit marker is missing")
        for path in paths:
            relative = path.relative_to(source)
            is_commit_marker = path.name == "SHA256SUMS.json"
            target = destination / relative
            if is_commit_marker:
                _verify_copied_artifact(source, destination, include_marker=False, bundle=bundle)
                _verify_marker_payload(path, destination)
                for directory in [destination, *(item for item in destination.rglob("*") if item.is_dir())]:
                    _fsync_directory(directory)
                target = destination / f".SHA256SUMS.json.pending-{os.getpid()}"
                require(not target.exists(), f"publication pending marker already exists: {target}")
            else:
                missing_parents = []
                parent = target.parent
                while parent != destination and not parent.exists():
                    missing_parents.append(parent)
                    parent = parent.parent
                for directory in reversed(missing_parents):
                    directory.mkdir()
                    created_directories.append(directory)
            try:
                _copy_new_file(path, target)
            except Exception as error:
                if getattr(error, "_krino_copy_created", False):
                    moved.append(target)
                raise
            moved.append(target)
            if is_commit_marker:
                pending = target
                final_marker = destination / "SHA256SUMS.json"
                _fsync_directory(destination)
                # Hard-link creation is atomic and no-replace on the filesystems
                # used here; the pending file already contains complete bytes.
                try:
                    os.link(pending, final_marker)
                except Exception as error:
                    if os.path.lexists(final_marker):
                        commit_visible = True
                        moved.append(final_marker)
                        raise PublicationCommitError(
                            destination, error, "COMMIT_OUTCOME_UNKNOWN_LINK_RESULT",
                        ) from error
                    raise
                commit_visible = True
                moved.append(final_marker)
                pending.unlink()
                _fsync_directory(destination)
                _fsync_directory(destination.parent)
        # Source cleanup is best-effort only after commit; busy NFS hidden files
        # cannot invalidate an already complete output.
        shutil.rmtree(source, ignore_errors=True)
    except Exception as error:
        if isinstance(error, PublicationCommitError):
            raise
        if commit_visible:
            raise PublicationCommitError(destination, error) from error
        markers = [path for path in moved if _is_commit_marker(path)]
        payloads = [path for path in moved if not _is_commit_marker(path)]
        for path in [*markers, *reversed(payloads), *markers]:
            try:
                path.unlink()
            except OSError:
                pass
        for directory in reversed(created_directories):
            try:
                directory.rmdir()
            except OSError:
                pass
            try:
                _fsync_directory(directory.parent)
            except OSError:
                pass
        try:
            destination.rmdir()
        except OSError:
            pass
        for directory in (destination, destination.parent):
            try:
                _fsync_directory(directory)
            except OSError:
                pass
        if any(os.path.lexists(path) for path in markers):
            raise PublicationCommitError(
                destination, error, "COMMIT_OUTCOME_UNKNOWN_MARKER_CLEANUP_FAILED",
            ) from error
        raise


def write_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def nfkc_state(state: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", state).casefold().split())


def _sha(value: Any, label: str) -> str:
    require(isinstance(value, str) and len(value) == 64 and set(value) <= HEX, f"{label} must be lowercase SHA-256")
    return value


def _relative_directory(root: Path, value: Any, label: str) -> Path:
    require(isinstance(value, str) and value and not Path(value).is_absolute(), f"{label} must be a relative directory")
    path = (root / value).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ReconciliationError(f"{label} escapes registry root") from error
    return path


def _dimension_values(row: "Row") -> dict[str, tuple[Any, ...]]:
    return {
        "task": (row.task,),
        "lane": (row.lane,),
        "source": (row.source_name,),
        "task_k": (row.task, row.k),
        "lane_task": (row.lane, row.task),
        "lane_task_k": (row.lane, row.task, row.k),
    }


def _counter_key(value: tuple[Any, ...]) -> str:
    return canonical_bytes(value).decode("utf-8")


def _plain_counts(counter: Mapping[tuple[Any, ...], int]) -> dict[str, int]:
    return {_counter_key(key): int(value) for key, value in sorted(counter.items(), key=lambda item: _counter_key(item[0])) if value}


def _deep_freeze(value: Any) -> Any:
    """Recursively make verified JSON payloads immutable by convention."""
    if isinstance(value, dict):
        return MappingProxyType({key: _deep_freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_deep_freeze(item) for item in value)
    return value


def _json_value(value: Any) -> Any:
    """Thaw frozen payload containers without changing values or key order."""
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _json_type_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without bool/int or container-implementation conflation."""
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not isinstance(left, Mapping) or not isinstance(right, Mapping):
            return False
        return (
            len(left) == len(right)
            and set(left) == set(right)
            and all(_json_type_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
            return False
        return len(left) == len(right) and all(_json_type_equal(a, b) for a, b in zip(left, right))
    if type(left) is not type(right):
        return False
    return left == right


def _stored_hash_contract(source: Mapping[str, Any], recomputed_norm: str, recomputed_content: str) -> str:
    stored_content = source.get("content_sha256")
    stored_norm = source.get("norm_sha256")
    if stored_content is None:
        contract = "not_recorded"
    elif stored_content == recomputed_norm:
        contract = "stored_equals_norm"
    elif stored_content == recomputed_content:
        contract = "legacy_decision_content_key"
    else:
        contract = "unreconciled_stored_content"
    if stored_norm is not None and stored_norm != recomputed_norm:
        contract += "+stored_norm_mismatch"
    return contract


def _verify_row_binding(row: "Row") -> None:
    """Recompute all derived and retained row state from immutable payloads."""
    typed = _json_value(row.typed)
    if not typed:
        return  # Minimal direct-API fixtures may omit payloads; load_input never does.
    require(typed.get("id") == row.id, f"row ID binding mismatch: {row.id}")
    require(typed.get("state") == row.state, f"row state binding mismatch: {row.id}")
    require(_json_type_equal(typed.get("group"), row.group), f"row group binding mismatch: {row.id}")
    require(typed.get("question", {}).get("type") == row.task, f"row task binding mismatch: {row.id}")
    require(typed.get("source") == row.source_name, f"row source binding mismatch: {row.id}")
    require(typed.get("split") == row.registry_split, f"row split binding mismatch: {row.id}")
    require(norm_sha256(typed) == row.content_sha256, f"row norm binding mismatch: {row.id}")
    require(content_key(typed) == row.content_key, f"row content binding mismatch: {row.id}")
    expected_k = int(option_count(_json_value(typed["question"]), _json_value(typed.get("teacher_probs"))))
    _require_count(row.k, expected_k, f"row K for {row.id}")
    registry = _json_value(row.registry)
    if registry:
        validated_k = _validate_typed(
            typed, registry,
            allow_legacy_absent_label_kind=row.allow_legacy_absent_label_kind,
        )
        _require_count(validated_k, expected_k, f"validated K for {row.id}")
        require(registry.get("row_id") == row.id, f"row registry ID binding mismatch: {row.id}")
        require(registry.get("source_id") == row.source_name, f"row registry source binding mismatch: {row.id}")
        require(registry.get("task_type") == row.task, f"row registry task binding mismatch: {row.id}")
        require(registry.get("split") == row.registry_split, f"row registry split binding mismatch: {row.id}")
        require(registry.get("cluster_id") == row.prior_cluster_id, f"row registry cluster binding mismatch: {row.id}")
        require(registry.get("content_sha256") == row.content_sha256, f"row registry content binding mismatch: {row.id}")
    provenance = _json_value(row.provenance)
    if provenance:
        require(provenance.get("id") == row.id, f"row provenance ID binding mismatch: {row.id}")
        require(provenance.get("task") == row.task, f"row provenance task binding mismatch: {row.id}")
        require(provenance.get("source") == row.source_name, f"row provenance source binding mismatch: {row.id}")
        require(provenance.get("lane") == row.lane and provenance.get("batch") == row.batch, f"row provenance lane/batch binding mismatch: {row.id}")
        require(provenance.get("role") == row.old_role, f"row provenance role binding mismatch: {row.id}")
        require(provenance.get("registry_split") == row.registry_split, f"row provenance split binding mismatch: {row.id}")
        require(provenance.get("registry_cluster_id") == row.prior_cluster_id, f"row provenance cluster binding mismatch: {row.id}")
        require(provenance.get("registry_content_sha256") == row.content_sha256, f"row provenance registry content binding mismatch: {row.id}")
        require(provenance.get("recomputed_norm_sha256") == row.content_sha256, f"row provenance norm binding mismatch: {row.id}")
        require(provenance.get("recomputed_content_key") == row.content_key, f"row provenance content binding mismatch: {row.id}")
        _require_count(provenance.get("k"), expected_k, f"provenance K for {row.id}")
        _require_count(provenance.get("state_char_length"), len(row.state), f"provenance state length for {row.id}")
        if registry:
            require(_json_type_equal(provenance.get("source_row_id"), registry.get("source_row_id")), f"row provenance source_row_id binding mismatch: {row.id}")
        source = _json_value(row.source)
        if source:
            contract = _stored_hash_contract(source, row.content_sha256, row.content_key)
            require(not contract.startswith("unreconciled") and "mismatch" not in contract, f"row stored hash contract mismatch: {row.id}")
            require(provenance.get("stored_hash_contract") == contract, f"row provenance stored contract binding mismatch: {row.id}")
            require(_json_type_equal(provenance.get("stored_source_content_sha256"), source.get("content_sha256")), f"row provenance stored content binding mismatch: {row.id}")
            require(_json_type_equal(provenance.get("stored_source_norm_sha256"), source.get("norm_sha256")), f"row provenance stored norm binding mismatch: {row.id}")
    require(row.source_context is not None and row.recipe_context is not None, f"missing migration gate context: {row.id}")
    recipe_context = _json_value(row.recipe_context)
    _verify_recipe(recipe_context, f"row {row.id}")
    _verify_public_import_flag(
        registry, row.id, provenance if row.lane == "v2_salvage" else None,
    )
    reason = migration_gate(registry, _json_value(row.source_context), recipe_context)
    require(reason is None, f"canonical migration gate failed for {row.id}: {reason}")
    if row.lane == "v2_salvage":
        require(provenance.get("v2_status") == "FAIL (unchanged)", f"V2 status binding mismatch: {row.id}")
        require(provenance.get("public_release") == "not_cleared", f"V2 release binding mismatch: {row.id}")
        require(registry.get("public_release") == "not_cleared", f"V2 registry release binding mismatch: {row.id}")
        for field in ("internal_research_authorization", "research_use_tier", "upstream_dataset", "derivation_recipe"):
            require(isinstance(registry.get(field), str) and bool(registry.get(field)), f"missing V2 registry {field}: {row.id}")
            require(isinstance(provenance.get(field), str) and bool(provenance.get(field)), f"missing V2 provenance {field}: {row.id}")
            require(provenance.get(field) == registry.get(field), f"V2 {field} binding mismatch: {row.id}")
        require(isinstance(registry.get("migration"), dict) and bool(registry["migration"]), f"missing V2 registry migration: {row.id}")
        require(isinstance(provenance.get("migration"), dict) and bool(provenance["migration"]), f"missing V2 provenance migration: {row.id}")
        require(_json_type_equal(provenance.get("migration"), registry.get("migration")), f"V2 migration binding mismatch: {row.id}")


def _protected_hash_digest(hashes: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()


def _load_reference_scopes(
    registry_root: Path,
    fingerprint,
    protected_manifest: Path | None = None,
    protected_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, ReferenceIndex]]:
    """Derive protected sets from hash-pinned files, never empty bypasses."""
    manifest_path = (protected_manifest or registry_root / "protected_hashes.json").resolve()
    reference_dir = (protected_dir or registry_root / "protected_refs").resolve()
    manifest_sha = fingerprint(manifest_path)
    manifest = read_json(manifest_path)
    require(isinstance(manifest, dict) and manifest, "protected reference manifest is empty")
    indexes = {scope: ReferenceIndex(adjudications=[]) for scope in REFERENCE_SCOPES}
    metadata = {
        "schema": "krino.v3.reconciliation_reference_evidence/v1",
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "reference_dir": str(reference_dir),
        "scopes": {},
    }
    for name, expected in sorted(manifest.items()):
        require(Path(name).name == name and isinstance(expected, str) and len(expected) == 64 and set(expected) <= HEX, f"invalid protected reference manifest entry: {name}")
        path = reference_dir / name
        actual = fingerprint(path, expected)
        scopes = ("all",) if name.startswith(SAME_CORPUS_PREFIXES) else REFERENCE_SCOPES
        for scope in scopes:
            rows = indexes[scope].add_file(path, origin=name)
            metadata["scopes"].setdefault(scope, {"files": []})["files"].append({"name": name, "sha256": actual, "rows": rows})
    for scope, index in indexes.items():
        require(index.files and index.recs, f"protected reference scope is empty: {scope}")
        hashes = tuple(index.protected_hashes())
        require(hashes, f"protected hash scope is empty: {scope}")
        metadata["scopes"][scope].update({
            "rows": len(index.recs),
            "content_key_count": len(index.content),
            "content_items_sha256": sha256_json(sorted(index.content.items())),
            "records_sha256": sha256_json(index.recs),
            "hashes": list(hashes),
            "hash_count": len(hashes),
            "hash_set_sha256": sha256_json(list(hashes)),
            "joined_sha256": _protected_hash_digest(hashes),
        })
    return metadata, indexes


def _scope_for_lane(lane: str) -> str:
    return "independent" if lane == "v2_salvage" else "all"


def _reference_for_lane(bundle: "InputBundle", lane: str) -> tuple[dict[str, Any], ReferenceIndex]:
    scope = _scope_for_lane(lane)
    return bundle.reference_evidence["scopes"][scope], bundle.reference_indexes[scope]


def _replay_parent_ci(bundle: "InputBundle") -> dict[str, Any]:
    """Replay canonical admission gates with derived, nonempty protected sets."""
    reports = []
    seen_hashes: dict[str, str] = {}
    seen_content_keys: dict[str, str] = {}
    for batch in sorted(bundle.parents):
        parent = bundle.parents[batch]
        lane = bundle.entries[batch]["lane"]
        evidence, index = _reference_for_lane(bundle, lane)
        protected = index.protected_hashes()
        catalog = {"sources": [_json_value(source) for source in bundle.sources_by_batch[batch].values()]}
        recipe = _json_value(bundle.recipes_by_batch[batch])
        errors = registry_api.ci_gate(recipe, catalog, [_json_value(parent)], protected)
        require(not errors, f"parent registry CI replay failed for {batch}: {errors[:10]}")
        screening = parent.get("screening") or {}
        count_matches = screening.get("protected_hash_count") == evidence["hash_count"]
        digest_matches = screening.get("protected_hashes_sha256") == evidence["joined_sha256"]
        disposition = "VERIFIED" if count_matches and digest_matches else "SUPERSEDED_BY_DERIVED_REFERENCE_EVIDENCE"
        if lane != "v2_salvage":
            require(count_matches and digest_matches, f"parent protected screening evidence mismatch for {batch}")
        else:
            raise ReconciliationError(
                f"legacy V2 protected screening is outside the current reconciliation contract for {batch}; "
                "current reviewed admission and newline-delimited reference evidence are required"
            )
        bundle_row_by_id = {row.id: row for row in bundle.rows}
        for registry_row in parent["rows"]:
            if registry_row.get("state") != "accepted":
                continue
            row_id = registry_row["row_id"]
            digest = registry_row["content_sha256"]
            require(digest not in index.full, f"protected norm hash accepted in parent registry: {row_id}")
            source_row = bundle_row_by_id[row_id]
            require(source_row.content_key not in index.content, f"protected decision content accepted in parent registry: {row_id}")
            require(digest not in seen_hashes, f"exact duplicate accepted across registries: {seen_hashes.get(digest)} and {row_id}")
            seen_hashes[digest] = row_id
            content_digest = source_row.content_key
            require(content_digest not in seen_content_keys, f"exact decision content duplicated across registries: {seen_content_keys.get(content_digest)} and {row_id}")
            seen_content_keys[content_digest] = row_id
        reports.append({
            "batch": batch,
            "lane": lane,
            "scope": _scope_for_lane(lane),
            "status": "PASS",
            "protected_hash_count": evidence["hash_count"],
            "protected_hash_set_sha256": evidence["hash_set_sha256"],
            "parent_screening_disposition": disposition,
            "parent_screening_protected_hash_count": screening.get("protected_hash_count"),
            "parent_screening_protected_hashes_sha256": screening.get("protected_hashes_sha256"),
        })
    catalog = _json_value(bundle.catalog)
    errors = registry_api.check_split(_json_value(list(bundle.parents.values())), catalog, protected_hashes=())
    require(not errors, f"global parent split replay failed: {errors[:10]}")
    return {
        "schema": "krino.v3.registry_ci_replay/v1",
        "status": "PASS_STRUCTURAL_EXTERNAL_GATES_PENDING",
        "batches": reports,
        "accepted_unique_norm_hashes": len(seen_hashes),
        "accepted_unique_content_keys": len(seen_content_keys),
        "external_reference_near_train_only_and_independent_holdout": "PENDING_NOT_CERTIFIED",
    }


@dataclass(frozen=True)
class Row:
    id: str
    state: str
    group: str | None
    task: str
    k: int
    lane: str
    source_name: str
    batch: str
    old_role: str
    registry_split: str
    prior_cluster_id: str
    content_sha256: str
    content_key: str
    typed: dict[str, Any]
    source: dict[str, Any]
    registry: dict[str, Any]
    provenance: dict[str, Any]
    source_role: str = "train"
    allow_legacy_absent_label_kind: bool = True
    source_context: Mapping[str, Any] | None = None
    recipe_context: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for field in ("typed", "source", "registry", "provenance", "source_context", "recipe_context"):
            object.__setattr__(self, field, _deep_freeze(getattr(self, field)))


@dataclass(frozen=True)
class Component:
    id: str
    rows: tuple[Row, ...]
    strata: Mapping[str, Counter]
    old_roles: Counter

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(self, "strata", _deep_freeze(self.strata))
        object.__setattr__(self, "old_roles", Counter(self.old_roles))

    @property
    def size(self) -> int:
        return len(self.rows)

    @property
    def member_ids(self) -> tuple[str, ...]:
        return tuple(sorted(row.id for row in self.rows))


@dataclass(frozen=True)
class InputBundle:
    snapshot_dir: Path
    registry_root: Path
    totals_path: Path
    snapshot_manifest: dict[str, Any]
    snapshot_sha256: str
    totals_sha256: str
    totals: dict[str, Any]
    rows: Sequence[Row]
    parents: dict[str, dict[str, Any]]
    entries: dict[str, dict[str, Any]]
    fingerprints: dict[str, str]
    catalog: dict[str, Any]
    implementation_sha256: dict[str, str]
    allow_legacy_absent_label_kind: bool
    catalog_roles_by_batch: dict[str, dict[str, str]]
    criteria_order_report: dict[str, Any]
    sources_by_batch: dict[str, dict[str, dict[str, Any]]]
    recipes_by_batch: dict[str, dict[str, Any]]
    recipe_paths_by_batch: dict[str, str]
    reference_evidence: dict[str, Any]
    reference_indexes: Mapping[str, ReferenceIndex]
    admission_replay: dict[str, Any]
    provenance_compatibility: dict[str, Any]

    def __post_init__(self) -> None:
        for field in (
            "snapshot_manifest", "totals", "rows", "parents", "entries",
            "fingerprints", "catalog", "implementation_sha256",
            "catalog_roles_by_batch", "criteria_order_report",
            "sources_by_batch", "recipes_by_batch", "recipe_paths_by_batch",
            "reference_evidence", "admission_replay", "provenance_compatibility",
        ):
            object.__setattr__(self, field, _deep_freeze(getattr(self, field)))
        self._verify_batch_contexts()
        for row in self.rows:
            require(row.typed and row.source and row.registry and row.provenance, f"incomplete verified row payload: {row.id}")
            self._verify_write_time_context(row)
            _verify_row_binding(row)
        if self.admission_replay:
            require(_json_type_equal(self.admission_replay, _replay_parent_ci(self)), "admission replay binding mismatch at bundle construction")

    def _verify_write_time_context(self, row: Row) -> None:
        registry = _json_value(row.registry)
        source_id = registry.get("source_id")
        require(row.batch in self.parents and row.batch in self.recipes_by_batch, f"write-time batch context missing: {row.id}")
        require(source_id in self.sources_by_batch.get(row.batch, {}), f"write-time source context missing: {row.id}")
        source_context = self.sources_by_batch[row.batch][source_id]
        require(_json_type_equal(row.source_context, source_context), f"write-time source context mismatch: {row.id}")
        require(row.task in source_tasks(source_context), f"write-time catalog task mismatch: {row.id}")
        self._verify_provenance_tier(row, source_context)
        require(_json_type_equal(row.recipe_context, self.recipes_by_batch[row.batch]), f"write-time recipe context mismatch: {row.id}")
        recipe = _json_value(row.recipe_context)
        require(sha256_json(recipe) == self.parents[row.batch].get("recipe_sha256"), f"write-time recipe hash mismatch: {row.id}")

    def _verify_batch_contexts(self) -> None:
        for batch, recipe in self.recipes_by_batch.items():
            recipe = _json_value(recipe)
            _verify_recipe(recipe, f"write-time batch {batch}")
            require(sha256_json(recipe) == self.parents[batch].get("recipe_sha256"), f"write-time batch recipe hash mismatch: {batch}")
            catalog = {"sources": [_json_value(source) for source in self.sources_by_batch[batch].values()]}
            _verify_catalog(catalog, recipe, f"write-time batch {batch}")

    @staticmethod
    def _verify_provenance_tier(row: "Row", source_context: Mapping[str, Any]) -> None:
        actual = row.typed.get("provenance")
        expected = source_context.get("provenance_tier")
        legacy_program_gold = actual == "program_gold" and expected == "execution" and row.registry.get("provenance_tier") == "execution"
        require(actual == expected or legacy_program_gold, f"row/catalog provenance tier mismatch for {row.id}: {actual!r} versus {expected!r}")
        require(row.registry.get("provenance_tier") == expected, f"registry/catalog provenance tier mismatch for {row.id}: {row.registry.get('provenance_tier')!r} versus {expected!r}")


    def verify_unchanged(self) -> None:
        require(implementation_hashes() == self.implementation_sha256, "implementation code changed during reconciliation")
        self._verify_batch_contexts()
        require(_json_type_equal(self.admission_replay, _replay_parent_ci(self)), "admission replay changed or was not revalidated")
        for scope, index in self.reference_indexes.items():
            evidence = self.reference_evidence["scopes"][scope]
            require(tuple(index.protected_hashes()) == tuple(evidence["hashes"]), f"reference index binding mismatch: {scope}")
            require(len(index.recs) == evidence["rows"], f"reference row binding mismatch: {scope}")
            require(len(index.content) == evidence["content_key_count"], f"reference content binding mismatch: {scope}")
            require(sha256_json(sorted(index.content.items())) == evidence["content_items_sha256"], f"reference content identity mismatch: {scope}")
            require(sha256_json(index.recs) == evidence["records_sha256"], f"reference record identity mismatch: {scope}")
            require(len(index.full) == evidence["hash_count"], f"reference norm binding mismatch: {scope}")
            actual_files = [{"name": Path(item["path"]).name, "sha256": item["sha256"], "rows": item["rows"]} for item in index.files]
            require(_json_type_equal(actual_files, evidence["files"]), f"reference file binding mismatch: {scope}")
        for row in self.rows:
            self._verify_write_time_context(row)
            _verify_row_binding(row)
            registry = _json_value(row.registry)
            local_roles = self.catalog_roles_by_batch.get(row.batch, {})
            require(registry.get("source_id") in local_roles, f"write-time batch catalog authorization missing: {row.id}")
            require(row.source_role == local_roles[registry["source_id"]], f"write-time source role mismatch: {row.id}")
        for name, expected in self.fingerprints.items():
            path = Path(name)
            require(path.is_file() and sha256_file(path) == expected, f"source artifact changed during reconciliation: {name}")


def _relation_values(row: Row) -> tuple[tuple[str, str], ...]:
    values = [
        ("nfkc_state", nfkc_state(row.state)),
        ("native_state", native_normalise_state(row.state)),
        ("source_group", "" if row.group is None else str(row.group)),
        ("prior_cluster", row.prior_cluster_id),
        ("content_key", row.content_key),
        ("norm_sha256", row.content_sha256),
    ]
    return tuple((name, value) for name, value in values if value)


def build_components(
    rows: Sequence[Row],
    *,
    allowed_registry_splits: tuple[str, ...] = ("train", "eval"),
    allowed_old_roles: tuple[str, ...] = ROLES,
) -> list[Component]:
    """Union all supported isolation relations with stable content-derived IDs."""
    require(rows, "no accepted rows supplied")
    ids = [row.id for row in rows]
    require(len(ids) == len(set(ids)), "duplicate accepted row IDs")
    for row in rows:
        require(row.old_role in allowed_old_roles, f"invalid old role for {row.id}: {row.old_role}")
        require(row.registry_split in allowed_registry_splits, f"unsupported registry split for {row.id}: {row.registry_split}")
        require(isinstance(row.state, str) and row.state, f"empty state for {row.id}")
        require(row.group is None or type(row.group) is str, f"row group must be string or null for {row.id}")
        require(
            isinstance(row.prior_cluster_id, str)
            and bool(row.prior_cluster_id)
            and row.prior_cluster_id == row.prior_cluster_id.strip(),
            f"invalid prior cluster ID for {row.id}",
        )
        _sha(row.content_sha256, f"{row.id} content_sha256")
        _sha(row.content_key, f"{row.id} content_key")
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    seen: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        for relation in _relation_values(row):
            if relation in seen:
                union(index, seen[relation])
            else:
                seen[relation] = index
    grouped: dict[int, list[Row]] = {}
    for index, row in enumerate(rows):
        grouped.setdefault(find(index), []).append(row)
    components = []
    for members in grouped.values():
        ordered = tuple(sorted(members, key=lambda row: row.id))
        member_ids = [row.id for row in ordered]
        digest = sha256_bytes(canonical_bytes({"rule": COMPONENT_RULE_VERSION, "member_ids": member_ids}))
        component_id = f"rc1:{digest}"
        strata = {dimension: Counter() for dimension in DIMENSIONS}
        old_roles: Counter = Counter()
        for row in ordered:
            old_roles[row.old_role] += 1
            for dimension, value in _dimension_values(row).items():
                strata[dimension][value] += 1
        components.append(Component(component_id, ordered, strata, old_roles))
    components.sort(key=lambda component: component.id)
    require(len({component.id for component in components}) == len(components), "component ID collision")
    return components


def _ordered_for_role(
    components: Iterable[Component],
    role: str,
    order_seed: str | None = None,
) -> list[Component]:
    if order_seed is not None:
        return sorted(
            components,
            key=lambda component: (
                sha256_bytes(f"{order_seed}|{component.id}".encode()),
                component.id,
            ),
        )
    return sorted(
        components,
        key=lambda component: (
            -component.old_roles[role],
            -component.old_roles[role] / component.size,
            component.id,
        ),
    )


def _subset_sum_value_candidates(
    components: Sequence[Component],
    target: int,
    *,
    preferred_role: str,
    max_bits: int,
    order_seed: str | None,
    max_values: int,
) -> list[tuple[int, list[Component]]]:
    """Reconstruct several achievable subset values from one bitset DP."""
    require(type(max_values) is int and max_values > 0, "max_values must be positive")
    require(type(target) is int and target >= 0, "subset-sum target must be a nonnegative integer")
    require(type(max_bits) is int and max_bits > 0, "max_bits must be a positive integer")
    ordered = _ordered_for_role(components, preferred_role, order_seed)
    if not ordered:
        return [(0, [])]
    largest = max(component.size for component in ordered)
    limit = min(sum(component.size for component in ordered), max(0, target) + largest)
    require(limit <= max_bits, f"subset-sum resource bound exceeded: {limit} > {max_bits}")
    mask = (1 << (limit + 1)) - 1
    bits = 1
    snapshots = [bits]
    eligible = []
    for component in ordered:
        if component.size > limit:
            continue
        eligible.append(component)
        bits |= bits << component.size
        bits &= mask
        snapshots.append(bits)
    achievable = [value for value in range(limit + 1) if (bits >> value) & 1]
    achievable.sort(key=lambda value: (abs(value - target), value))
    results = []
    for best in achievable[:max_values]:
        selected = []
        current = best
        for index in range(len(eligible), 0, -1):
            component = eligible[index - 1]
            if (snapshots[index - 1] >> current) & 1:
                continue
            require(current >= component.size, "subset-sum reconstruction underflow")
            require((snapshots[index - 1] >> (current - component.size)) & 1, "subset-sum reconstruction failed")
            selected.append(component)
            current -= component.size
        require(current == 0, "subset-sum reconstruction residual")
        results.append((best, selected))
    require(results, "subset-sum has no achievable value")
    return results


def subset_sum_closest(
    components: Sequence[Component],
    target: int,
    *,
    preferred_role: str,
    max_bits: int = 65536,
    order_seed: str | None = None,
) -> list[Component]:
    """Return one deterministic subset closest to a soft target.

    The bound includes the largest component, permitting overshoot.  Equal
    deviations prefer the smaller value; the joint optimizer backtracks over
    additional achievable values when a role would otherwise be empty.
    """
    return _subset_sum_value_candidates(
        components, target, preferred_role=preferred_role, max_bits=max_bits,
        order_seed=order_seed, max_values=1,
    )[0][1]


def _empty_strata() -> dict[str, Counter]:
    return {dimension: Counter() for dimension in DIMENSIONS}


def _add_strata(destination: dict[str, Counter], component: Component, multiplier: int = 1) -> None:
    for dimension in DIMENSIONS:
        for key, value in component.strata[dimension].items():
            destination[dimension][key] += multiplier * value


def _composition_deviation(actual: Mapping[str, Mapping[str, Counter]], reference: Mapping[str, Mapping[str, Counter]]) -> int:
    deviation = 0
    for role in ROLES:
        for dimension in DIMENSIONS:
            left = actual[role][dimension]
            right = reference[role][dimension]
            deviation += sum(abs(left[key] - right[key]) for key in set(left) | set(right))
    return deviation


def optimize_assignment(
    components: Sequence[Component],
    *,
    targets: Mapping[str, int] = DEFAULT_TARGETS,
    max_subset_values: int = 16,
    max_order_trials: int = 8,
    max_bits: int = 65536,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Deterministic bounded whole-component optimization toward soft targets.

    Each stage uses an exact one-dimensional bitset subset-sum DP.  The joint
    search backtracks over a bounded number of achievable eval/model_selection
    values and deterministic orderings so a locally closest subset cannot hide
    a valid nonempty three-role assignment.  Joint global optimality is not
    claimed; structural purity and exact ID conservation are always mandatory.
    """
    require(components, "no components to assign")
    require(set(targets) == {"model_selection", "eval"}, "targets must contain model_selection and eval")
    for role, value in targets.items():
        require(type(value) is int and value >= 0, f"invalid target for {role}")
    require(type(max_subset_values) is int and max_subset_values > 0, "max_subset_values must be positive")
    require(type(max_order_trials) is int and max_order_trials > 0, "max_order_trials must be positive")
    total = sum(component.size for component in components)
    require(total >= 3, "at least three rows are required for three nonempty roles")
    full_targets = {"train": total - targets["model_selection"] - targets["eval"], **targets}
    require(full_targets["train"] >= 0, "model_selection/eval targets exceed total rows")
    reference = {role: _empty_strata() for role in ROLES}
    for component in components:
        for row in component.rows:
            for dimension, value in _dimension_values(row).items():
                reference[row.old_role][dimension][value] += 1
    require(
        all(row.source_role == "train" for component in components for row in component.rows),
        "accepted eval_only rows require protected_eval and are outside this reconciliation contract",
    )
    best_score = None
    best_assignment = None
    candidates = 0
    subset_pools = 0
    for trial in range(max_order_trials):
        eval_seed = None if trial == 0 else f"krino-v3-registry-reconciliation-v1|{trial}|eval"
        ms_seed = None if trial == 0 else f"krino-v3-registry-reconciliation-v1|{trial}|model_selection"
        eval_candidates = _subset_sum_value_candidates(
            components, targets["eval"], preferred_role="eval", max_bits=max_bits,
            order_seed=eval_seed, max_values=max_subset_values,
        )
        subset_pools += 1
        for _eval_value, eval_selected in eval_candidates:
            if not eval_selected:
                continue
            eval_ids = {component.id for component in eval_selected}
            remaining_ms = [component for component in components if component.id not in eval_ids]
            ms_candidates = _subset_sum_value_candidates(
                remaining_ms, targets["model_selection"], preferred_role="model_selection",
                max_bits=max_bits, order_seed=ms_seed, max_values=max_subset_values,
            )
            subset_pools += 1
            for _ms_value, ms_selected in ms_candidates:
                if not ms_selected:
                    continue
                candidate_assignment = {component.id: "train" for component in components}
                for component in eval_selected:
                    candidate_assignment[component.id] = "eval"
                for component in ms_selected:
                    candidate_assignment[component.id] = "model_selection"
                actual_counts = Counter({role: 0 for role in ROLES})
                for component in components:
                    actual_counts[candidate_assignment[component.id]] += component.size
                if any(actual_counts[role] <= 0 for role in ROLES):
                    continue
                candidates += 1
                count_deviation = sum(abs(actual_counts[role] - full_targets[role]) for role in ROLES)
                if best_score is not None and count_deviation > best_score[0]:
                    continue
                actual_strata = {role: _empty_strata() for role in ROLES}
                for component in components:
                    _add_strata(actual_strata[candidate_assignment[component.id]], component)
                composition_deviation = _composition_deviation(actual_strata, reference)
                moved_rows = sum(
                    component.size - component.old_roles[candidate_assignment[component.id]]
                    for component in components
                )
                assignment_digest = sha256_bytes(canonical_bytes(dict(sorted(candidate_assignment.items()))))
                score = (count_deviation, composition_deviation, moved_rows, assignment_digest)
                if best_score is None or score < best_score:
                    best_score = score
                    best_assignment = candidate_assignment
    require(best_assignment is not None and best_score is not None, "no nonempty whole-component assignment found within bounded search")
    report = {
        "algorithm": "bounded multi-start subset-value backtracking with exact one-dimensional bitset DP per stage",
        "joint_optimality_claimed": False,
        "targets": full_targets,
        "target_semantics": "soft targets; overshoot and shortfall allowed and reported; components never split",
        "max_subset_values_per_stage": max_subset_values,
        "max_order_trials": max_order_trials,
        "subset_pools_evaluated": subset_pools,
        "nonempty_candidates_evaluated": candidates,
        "subset_sum_max_bits": max_bits,
        "objective_order": ["count_deviation", "composition_deviation", "moved_rows", "assignment_digest"],
        "composition_dimensions": list(DIMENSIONS),
        "best_score": {
            "count_deviation": best_score[0],
            "composition_deviation": best_score[1],
            "moved_rows": best_score[2],
            "assignment_digest": best_score[3],
        },
    }
    return best_assignment, report


def validate_assignment(rows: Sequence[Row], components: Sequence[Component], assignment: Mapping[str, str]) -> dict[str, Any]:
    row_by_id = {row.id: row for row in rows}
    component_by_row = {row.id: component for component in components for row in component.rows}
    require(set(row_by_id) == set(component_by_row), "row/component ID sets differ")
    require(set(assignment) == {component.id for component in components}, "assignment does not cover exactly all components")
    require(set(assignment.values()) <= set(ROLES), "invalid operational role in assignment")
    role_by_row = {row_id: assignment[component.id] for row_id, component in component_by_row.items()}
    require(set(role_by_row) == set(row_by_id), "assignment does not cover exactly all rows")
    tables = {name: {} for name in ("nfkc_state", "native_state", "source_group", "prior_cluster", "new_cluster", "content_key", "norm_sha256", "id")}
    counts = Counter({role: 0 for role in ROLES})
    for row in rows:
        role = role_by_row[row.id]
        counts[role] += 1
        values = {
            "nfkc_state": nfkc_state(row.state),
            "native_state": native_normalise_state(row.state),
            "source_group": "" if row.group is None else str(row.group),
            "prior_cluster": row.prior_cluster_id,
            "new_cluster": component_by_row[row.id].id,
            "content_key": row.content_key,
            "norm_sha256": row.content_sha256,
            "id": row.id,
        }
        for name, value in values.items():
            if value:
                tables[name].setdefault(value, set()).add(role)
    crossings = {
        name: sum(len(roles) > 1 for roles in table.values())
        for name, table in tables.items()
    }
    errors = [f"{name} crossings: {count}" for name, count in crossings.items() if count]
    eval_only_train = sum(
        row.source_role == "eval_only" and role_by_row[row.id] == "train"
        for row in rows
    )
    if eval_only_train:
        errors.append(f"eval_only rows assigned to train: {eval_only_train}")
    eval_only_unsupported = sum(row.source_role == "eval_only" for row in rows)
    if eval_only_unsupported:
        errors.append(
            f"eval_only rows require protected_eval and are outside this reconciliation contract: {eval_only_unsupported}"
        )
    mixed_old = [component for component in components if len({row.registry_split for row in component.rows}) > 1]
    return {
        "status": "PASS" if not errors and all(counts[role] > 0 for role in ROLES) else "FAIL",
        "errors": errors + (["one or more operational roles are empty"] if any(counts[role] == 0 for role in ROLES) else []),
        "role_counts": {role: counts[role] for role in ROLES},
        "component_count": len(components),
        "crossings": crossings,
        "mixed_old_registry_components": len(mixed_old),
        "mixed_old_registry_rows": sum(component.size for component in mixed_old),
        "eval_only_train_rows": eval_only_train,
        "eval_only_unsupported_rows": eval_only_unsupported,
        "scope": "structural whole-component isolation only; external reference/near/heldout gates not run",
        "registry_role_mapping": dict(REGISTRY_SPLIT),
        "independent_holdout_certified": False,
        "native_launch_allowed": False,
    }


def _distribution(values: Sequence[int]) -> dict[str, Any]:
    require(values, "cannot summarize an empty role")
    ordered = sorted(values)
    histogram = Counter(ordered)

    def percentile(fraction: float) -> int:
        return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 6),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "sum": sum(ordered),
        "percentile_method": "nearest_rank",
        "histogram": {str(key): histogram[key] for key in sorted(histogram)},
    }


def state_length_report(rows: Sequence[Row], role_by_row: Mapping[str, str]) -> dict[str, Any]:
    return {
        "unit": "Python unicode code points in TypedQuestion.state; not rendered tokens",
        "overall": _distribution([len(row.state) for row in rows]),
        "by_role": {
            role: _distribution([len(row.state) for row in rows if role_by_row[row.id] == role])
            for role in ROLES
        },
    }


def composition_report(rows: Sequence[Row], role_by_row: Mapping[str, str]) -> dict[str, Any]:
    actual = {role: _empty_strata() for role in ROLES}
    reference = {role: _empty_strata() for role in ROLES}
    for row in rows:
        for dimension, value in _dimension_values(row).items():
            actual[role_by_row[row.id]][dimension][value] += 1
            reference[row.old_role][dimension][value] += 1
    result = {}
    for role in ROLES:
        result[role] = {
            "actual": {dimension: _plain_counts(actual[role][dimension]) for dimension in DIMENSIONS},
            "reference": {dimension: _plain_counts(reference[role][dimension]) for dimension in DIMENSIONS},
            "absolute_delta": {
                dimension: sum(
                    abs(actual[role][dimension][key] - reference[role][dimension][key])
                    for key in set(actual[role][dimension]) | set(reference[role][dimension])
                )
                for dimension in DIMENSIONS
            },
        }
    return result


def _validate_typed(
    row: Mapping[str, Any],
    registry_row: Mapping[str, Any],
    *,
    allow_legacy_absent_label_kind: bool = True,
) -> int:
    row = _json_value(row)
    registry_row = _json_value(registry_row)
    require(not set(row) - set(TYPED_FIELDS), f"non-TypedQuestion fields for {row.get('id')}")
    TypedQuestion(**row)
    row_id = row.get("id")
    require(type(row_id) is str and bool(row_id), f"invalid TypedQuestion ID: {row_id!r}")
    require(type(row.get("state")) is str and bool(row.get("state")), f"invalid state for {row_id}")
    require(type(row.get("source")) is str and bool(row.get("source")), f"invalid source for {row_id}")
    require(type(row.get("split")) is str and bool(row.get("split")), f"invalid split for {row_id}")
    require(row.get("group") is None or type(row.get("group")) is str, f"group must be string or null for {row_id}")
    provenance_tier = row.get("provenance")
    # The pinned checkpoint uses legacy program_gold on 14,731 rows.  Keep that
    # explicit value, but reject unknown tiers that could bypass teacher masking.
    require(provenance_tier is None or provenance_tier in (*PROVENANCE_TIERS, "program_gold"), f"unknown provenance tier for {row_id}: {provenance_tier!r}")
    answerable = row.get("answerable")
    require(answerable is None or type(answerable) is bool, f"answerable must be boolean or null for {row_id}")
    reason = row.get("reason")
    require(reason is None or type(reason) is str, f"reason must be string or null for {row_id}")
    if answerable is False:
        require(reason in ABSTENTION_REASONS, f"answerable=false requires a canonical abstention reason for {row_id}")
    else:
        require(reason is None, f"reason requires answerable=false for {row_id}")
    teacher_name = row.get("teacher_name")
    require(teacher_name is None or (type(teacher_name) is str and bool(teacher_name)), f"invalid teacher_name for {row_id}")
    teacher_probs = row.get("teacher_probs")
    if teacher_probs is not None:
        require(type(teacher_probs) is dict and bool(teacher_probs), f"invalid teacher_probs for {row_id}")
        namespaced = all(type(value) is dict for value in teacher_probs.values())
        flat = all(type(value) is not dict for value in teacher_probs.values())
        require(namespaced or flat, f"mixed teacher_probs namespaces for {row_id}")
        if namespaced:
            require(all(type(name) is str and bool(name) for name in teacher_probs), f"invalid teacher namespace for {row_id}")
            if teacher_name is not None:
                require(teacher_name in teacher_probs, f"teacher_name absent from teacher_probs for {row_id}")
            distributions = teacher_probs.values()
        else:
            distributions = (teacher_probs,)
        for distribution in distributions:
            require(bool(distribution), f"empty teacher distribution for {row_id}")
            require(all(type(key) is str and bool(key) for key in distribution), f"invalid teacher option key for {row_id}")
            require(all(type(value) in (int, float) and not isinstance(value, bool) and math.isfinite(value) and value >= 0 for value in distribution.values()), f"invalid teacher probability for {row_id}")
            require(sum(distribution.values()) > 0, f"zero teacher probability mass for {row_id}")
    question = row.get("question")
    require(isinstance(question, dict), f"invalid question for {row.get('id')}")
    task = question.get("type")
    require(task == registry_row.get("task_type"), f"task mismatch for {row.get('id')}")
    label = row.get("label")
    criteria = question.get("criteria")
    if task == "choice":
        require(isinstance(criteria, dict) and len(criteria) >= 2, f"invalid Choice criteria for {row.get('id')}")
        require(isinstance(label, str), f"invalid Choice label for {row.get('id')}")
    elif task == "score":
        require(isinstance(criteria, list) and len(criteria) >= 2, f"invalid Score criteria for {row.get('id')}")
        require(type(label) in (int, float), f"invalid Score label for {row.get('id')}")
        upper = len(criteria) - 1
        if type(label) is int:
            # Avoid float coercion overflow for arbitrary-size JSON integers.
            require(0 <= label <= upper, f"invalid Score label for {row.get('id')}")
        else:
            require(math.isfinite(label) and 0 <= label <= upper, f"invalid Score label for {row.get('id')}")
    elif task == "noul":
        require(type(label) is bool, f"invalid Noul label for {row.get('id')}")
    else:
        raise ReconciliationError(f"unsupported task for {row.get('id')}: {task}")
    if teacher_probs is not None:
        if task == "choice":
            expected_keys = {str(key) for key in criteria}
        elif task == "score":
            expected_keys = {str(index) for index in range(len(criteria))}
        else:
            expected_keys = {"false", "true"}
        expected_count = int(option_count(question, teacher_probs))
        for distribution in distributions:
            require(len(distribution) == expected_count and set(distribution) == expected_keys, f"teacher options do not match {task} for {row_id}")
    try:
        expected_kind = canonical_label_kind(row)
    except (ValueError, TypeError, OverflowError) as error:
        raise ReconciliationError(f"invalid canonical label for {row.get('id')}: {error}") from error
    stored_kind = row.get("label_kind")
    if task == "noul":
        require(stored_kind is None, f"Noul label_kind must be absent/null for {row.get('id')}")
    elif "label_kind" in row and stored_kind is None:
        raise ReconciliationError(f"explicit null label_kind is not legacy absence for {row.get('id')}")
    elif stored_kind is None:
        # The pinned checkpoint contains legacy absent option/level metadata.
        # Preserve it without inference; ambiguous absent kinds are not allowed.
        require(
            allow_legacy_absent_label_kind and expected_kind in ("option", "level"),
            f"absent label_kind is ambiguous for {row.get('id')}: expected {expected_kind}",
        )
    else:
        require(type(stored_kind) is str and stored_kind == expected_kind, f"label_kind mismatch for {row.get('id')}: stored {stored_kind!r}, expected {expected_kind!r}")
    return int(option_count(_json_value(question), _json_value(row.get("teacher_probs"))))


def provenance_compatibility_report(rows: Sequence[Row]) -> dict[str, Any]:
    counts = Counter(
        (row.typed.get("provenance"), row.source_context.get("provenance_tier"), row.registry.get("provenance_tier"))
        for row in rows
    )
    aliases = sum(
        value for (actual, expected, registry), value in counts.items()
        if actual != expected
    )
    contradictions = sum(
        value for (_actual, expected, registry), value in counts.items()
        if expected != registry
    )
    require(contradictions == 0, f"registry/catalog provenance tier contradictions: {contradictions}")
    return {
        "status": "LEGACY_PROVENANCE_ALIAS_NATIVE_COMPATIBILITY_PENDING" if aliases else "ROW_CATALOG_PROVENANCE_TIERS_VERIFIED",
        "policy": "row and catalog tiers must match; only explicit program_gold rows with execution catalog and registry tiers are preserved as a legacy alias without relabeling",
        "legacy_alias_rows": aliases,
        "native_launch_allowed": False,
        "counts": [
            {"row_tier": actual, "catalog_tier": expected, "registry_tier": registry, "rows": value}
            for (actual, expected, registry), value in sorted(counts.items(), key=lambda item: tuple(str(value) for value in item[0]))
        ],
    }


def label_kind_report(rows: Sequence[Row]) -> dict[str, Any]:
    counts = Counter()
    for row in rows:
        typed = row.typed
        present = "label_kind" in typed
        stored = typed.get("label_kind")
        expected = canonical_label_kind(_json_value(typed))
        state = "present" if present and stored is not None else "null" if present else "absent"
        counts[(row.task, str(expected), state)] += 1
    absent_choice_score = sum(
        value for (task, _expected, state), value in counts.items()
        if task in ("choice", "score") and state in ("absent", "null")
    )
    return {
        "status": "LEGACY_ABSENT_PRESERVED_NATIVE_COMPATIBILITY_PENDING" if absent_choice_score else "CANONICAL_LABEL_KIND_VERIFIED",
        "policy": "present label_kind must equal canonical semantics; pinned legacy absent option/level is preserved without inference; absent withheld_gold/fractional is rejected",
        "legacy_absent_choice_score_rows": absent_choice_score,
        "counts": [
            {"task": task, "canonical_kind": expected, "stored_state": state, "rows": value}
            for (task, expected, state), value in sorted(counts.items())
        ],
        "native_launch_allowed": False,
    }


def _require_same_file(
    recorded: Any,
    actual: Path,
    label: str,
    cache: dict[tuple[str, str], bool],
) -> None:
    require(isinstance(recorded, str) and recorded and Path(recorded).is_absolute(), f"{label} must be an absolute path")
    key = (recorded, str(actual))
    if key not in cache:
        try:
            cache[key] = Path(recorded).resolve() == actual.resolve() or os.path.samefile(recorded, actual)
        except OSError:
            cache[key] = False
    require(cache[key], f"{label} does not identify the verified file: {recorded} != {actual}")


def _criteria_order_report(differences: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "status": "FROZEN_ORDER_PRESERVED_SOURCE_ORDER_DIFFERS_NATIVE_REVIEW_REQUIRED" if differences else "FROZEN_AND_SOURCE_CRITERIA_ORDER_MATCH",
        "different_rows": len(differences),
        "policy": "Output preserves frozen recursive key order. The pinned exporter used sort_keys=True; source-order restoration and source-order identity are not claimed.",
        "examples": list(differences[:20]),
        "native_launch_allowed": False,
    }


def _source_path(root: Path, entry: Mapping[str, Any]) -> Path:
    directory = _relative_directory(root, entry.get("directory"), "batch directory")
    if str(entry["directory"]).endswith("-registry-admitted"):
        return root / f"{entry['batch']}-merged" / "rows.jsonl"
    return directory / "rows.jsonl"


def load_input(
    snapshot_dir: Path,
    registry_root: Path,
    totals_path: Path,
    *,
    expected_snapshot_sha256: str = DEFAULT_SNAPSHOT_SHA256,
    expected_totals_sha256: str = DEFAULT_TOTALS_SHA256,
    expected_batch_count: int | None = None,
    expected_total: int | None = None,
    allow_legacy_absent_label_kind: bool = True,
    recipe_dir: Path | None = None,
    protected_manifest: Path | None = None,
    protected_dir: Path | None = None,
) -> InputBundle:
    """Verify and join frozen snapshot, canonical totals, registries, and sources."""
    snapshot_dir = snapshot_dir.resolve()
    registry_root = registry_root.resolve()
    totals_path = totals_path.resolve()
    implementation_sha256 = implementation_hashes()
    fingerprints: dict[str, str] = {}
    recipes_by_hash: dict[str, dict[str, Any]] = {}
    recipe_paths_by_hash: dict[str, str] = {}

    def fingerprint(path: Path, expected: str | None = None) -> str:
        require(path.is_file(), f"missing input artifact: {path}")
        actual = sha256_file(path)
        if expected is not None:
            require(actual == expected, f"input hash mismatch: {path}")
        fingerprints[str(path)] = actual
        return actual

    if recipe_dir is not None:
        recipe_dir = recipe_dir.resolve()
        require(recipe_dir.is_dir(), f"recipe directory missing: {recipe_dir}")
        for recipe_path in sorted(recipe_dir.glob("*.json")):
            if recipe_path.name == "recipe.schema.json":
                continue  # JSON Schema for recipe authors, not a recipe candidate.
            recipe = read_json(recipe_path)
            _verify_recipe(recipe, str(recipe_path))
            digest = sha256_json(recipe)
            require(digest not in recipes_by_hash, f"duplicate recipe canonical hash: {digest}")
            recipes_by_hash[digest] = recipe
            recipe_paths_by_hash[digest] = str(recipe_path)
            fingerprint(recipe_path)

    manifest_path = snapshot_dir / "manifest.json"
    snapshot_sha = fingerprint(manifest_path, expected_snapshot_sha256)
    manifest = read_json(manifest_path)
    require(manifest.get("schema") == "krino.v3.immutable_snapshot/v1", "source snapshot schema mismatch")
    sums_path = snapshot_dir / "SHA256SUMS.json"
    sums = read_json(sums_path)
    fingerprint(sums_path)
    require(sums.get("schema") == "krino.v3.snapshot_sums/v1", "source snapshot sums schema mismatch")
    require(sums.get("manifest_sha256") == snapshot_sha, "source SHA256SUMS manifest hash mismatch")
    require(sums.get("files", {}).get("manifest.json") == snapshot_sha, "source SHA256SUMS manifest file hash mismatch")
    expected_files = {"manifest.json", "provenance.jsonl", *(f"{role}.jsonl" for role in ROLES)}
    require(set(sums.get("files", {})) == expected_files, "source SHA256SUMS file set mismatch")
    role_rows = {}
    for role in ROLES:
        path = snapshot_dir / f"{role}.jsonl"
        actual = fingerprint(path)
        require(sums["files"][path.name] == actual, f"source sums hash mismatch: {path.name}")
        entry = manifest.get("role_files", {}).get(role, {})
        require(entry.get("file") == path.name, f"source manifest role filename mismatch: {role}")
        require(entry.get("sha256") == actual, f"source manifest role hash mismatch: {role}")
        role_rows[role] = read_jsonl(path)
        _require_count(entry.get("rows"), len(role_rows[role]), f"source manifest role count for {role}")
        require(sums["files"][path.name] == actual, f"source role hash mismatch: {role}")
    provenance_path = snapshot_dir / "provenance.jsonl"
    provenance_sha = fingerprint(provenance_path)
    require(sums["files"][provenance_path.name] == provenance_sha, "source provenance sums hash mismatch")
    provenance_rows = read_jsonl(provenance_path)
    provenance_by_id = {row.get("id"): row for row in provenance_rows}
    require(len(provenance_by_id) == len(provenance_rows), "duplicate source provenance IDs")
    provenance_entry = manifest.get("provenance_file", {})
    require(provenance_entry.get("file") == provenance_path.name, "source provenance filename mismatch")
    _require_count(provenance_entry.get("rows"), len(provenance_rows), "source provenance row count")
    require(provenance_entry.get("sha256") == provenance_sha, "source provenance manifest hash mismatch")
    totals_sha = fingerprint(totals_path, expected_totals_sha256)
    totals = read_json(totals_path)
    require(manifest.get("canonical_totals_sha256") == totals_sha, "snapshot canonical totals hash mismatch")
    entries = {}
    for key, lane in (("generic_batches", "public_seed"), ("public_batches", "public_seed"), ("salvage_batches", "v2_salvage")):
        for entry in totals.get(key, []):
            batch = entry.get("batch")
            require(isinstance(batch, str) and batch and batch not in entries, f"duplicate/invalid batch in totals: {batch}")
            require(Path(batch).name == batch and batch not in (".", "..") and "\x00" not in batch, f"unsafe batch path component: {batch}")
            entries[batch] = {**entry, "lane": lane}
    if expected_batch_count is not None:
        require(len(entries) == expected_batch_count, f"expected {expected_batch_count} batches, found {len(entries)}")
    legacy_v2_batches = sorted(batch for batch, entry in entries.items() if entry["lane"] == "v2_salvage")
    require(
        not legacy_v2_batches,
        "legacy V2 salvage evidence is outside this reconciliation contract; "
        f"current reviewed admission, original-row binding, and screen evidence are required for: {legacy_v2_batches}",
    )
    reference_evidence, reference_indexes = _load_reference_scopes(
        registry_root, fingerprint, protected_manifest, protected_dir,
    )

    snapshot_batch_rows = manifest.get("batches", [])
    snapshot_batches = {entry.get("batch"): entry for entry in snapshot_batch_rows}
    require(len(snapshot_batches) == len(snapshot_batch_rows), "duplicate batch in source snapshot")
    require(set(snapshot_batches) == set(entries), "snapshot/totals batch sets differ")
    frozen_by_id = {}
    old_role_by_id = {}
    for role, rows in role_rows.items():
        for typed in rows:
            row_id = typed.get("id")
            require(isinstance(row_id, str) and row_id and row_id not in frozen_by_id, f"duplicate/invalid frozen row ID: {row_id}")
            frozen_by_id[row_id] = typed
            old_role_by_id[row_id] = role
    require(set(frozen_by_id) == set(provenance_by_id), "frozen role/provenance ID sets differ")
    manifest_counts = manifest.get("counts", {})
    _require_count(manifest_counts.get("total"), len(frozen_by_id), "source manifest total")
    for role in ROLES:
        _require_count(manifest_counts.get(role), len(role_rows[role]), f"source manifest count for {role}")
    _require_count(manifest_counts.get("registry_train"), sum(row.get("split") == "train" for row in frozen_by_id.values()), "source registry-train count")
    _require_count(manifest_counts.get("registry_eval"), sum(row.get("split") == "eval" for row in frozen_by_id.values()), "source registry-eval count")
    if expected_total is not None:
        require(len(frozen_by_id) == expected_total, f"expected {expected_total} rows, found {len(frozen_by_id)}")
    rows: list[Row] = []
    parents: dict[str, dict[str, Any]] = {}
    catalog_roles: dict[str, str] = {}
    catalog_roles_by_batch: dict[str, dict[str, str]] = {}
    sources_by_batch: dict[str, dict[str, dict[str, Any]]] = {}
    recipes_by_batch: dict[str, dict[str, Any]] = {}
    recipe_paths_by_batch: dict[str, str] = {}
    criteria_order_differences: list[dict[str, Any]] = []
    path_identity_cache: dict[tuple[str, str], bool] = {}
    accepted_ids = set()
    for batch in sorted(entries):
        entry = entries[batch]
        snapshot_batch = snapshot_batches[batch]
        require(snapshot_batch.get("lane") == entry["lane"], f"lane mismatch for {batch}")
        directory = _relative_directory(registry_root, entry.get("directory"), f"{batch} directory")
        registry_path = directory / "m3-split.json"
        registry_file_sha = fingerprint(registry_path, entry.get("manifest_file_sha256"))
        require(snapshot_batch.get("registry_manifest_sha256") == registry_file_sha, f"snapshot registry file hash mismatch for {batch}")
        parent = read_json(registry_path)
        _verify_registry_manifest_strict(parent, f"parent {batch}")
        require(parent.get("kind") == "v3_batch_manifest" and parent.get("batch_id") == batch, f"registry identity mismatch for {batch}")
        chain = []
        for name in ("m0-candidate.json", "m1-screened.json", "m2-accepted.json", "m3-split.json"):
            chain_path = directory / name
            fingerprint(chain_path)
            item = read_json(chain_path)
            _verify_registry_manifest_strict(item, f"{batch}/{name}")
            require(item.get("kind") == "v3_batch_manifest" and item.get("batch_id") == batch, f"registry chain identity mismatch for {batch}/{name}")
            require(item.get("recipe_sha256") == parent.get("recipe_sha256") and item.get("catalog_sha256") == parent.get("catalog_sha256"), f"registry chain recipe/catalog mismatch for {batch}/{name}")
            if chain:
                require(item.get("parent_sha256") == chain[-1].get("manifest_sha256"), f"registry chain parent link mismatch for {batch}/{name}")
            else:
                require(item.get("parent_sha256") is None, f"registry candidate parent must be null for {batch}")
                require(item.get("screening") is None, f"registry candidate screening must be unset for {batch}")
            chain.append(item)
        require(_json_type_equal(chain[-1], parent), f"registry final chain payload mismatch for {batch}")
        require(chain[1].get("screening") and chain[1]["screening"].get("exact_dedup") is True, f"registry screened exact-dedup evidence missing for {batch}")
        require(_json_type_equal(chain[1].get("screening"), chain[2].get("screening")) and _json_type_equal(chain[1].get("screening"), parent.get("screening")), f"registry screening chain mismatch for {batch}")
        recipe_sha256 = parent.get("recipe_sha256")
        local_recipe_path = directory / "recipe.json"
        if local_recipe_path.is_file():
            recipe = read_json(local_recipe_path)
            _verify_recipe(recipe, str(local_recipe_path))
            fingerprint(local_recipe_path)
            require(sha256_json(recipe) == recipe_sha256, f"recipe hash mismatch for {batch}")
            recipes_by_batch[batch] = recipe
            recipe_paths_by_batch[batch] = str(local_recipe_path)
        else:
            require(recipe_sha256 in recipes_by_hash, f"pinned recipe not supplied for {batch}: {recipe_sha256}")
            recipes_by_batch[batch] = recipes_by_hash[recipe_sha256]
            recipe_paths_by_batch[batch] = recipe_paths_by_hash[recipe_sha256]
        catalog_path = directory / "catalog.json"
        catalog = read_json(catalog_path)
        _verify_catalog(catalog, recipes_by_batch[batch], batch)
        fingerprint(catalog_path)
        require(sha256_json(catalog) == parent.get("catalog_sha256"), f"catalog hash mismatch for {batch}")
        local_catalog_roles: dict[str, str] = {}
        for source in catalog["sources"]:
            source_id = source.get("source_id")
            role = source.get("role", "train")
            require(isinstance(source_id, str) and source_id and role in ("train", "eval_only"), f"invalid catalog source for {batch}")
            require(source_id not in local_catalog_roles, f"duplicate catalog source for {batch}: {source_id}")
            local_catalog_roles[source_id] = role
            if source_id in catalog_roles:
                require(catalog_roles[source_id] == role, f"conflicting source role across catalogs: {source_id}")
            catalog_roles[source_id] = role
        catalog_roles_by_batch[batch] = local_catalog_roles
        sources_by_batch[batch] = {source["source_id"]: source for source in catalog["sources"]}
        for source in catalog["sources"]:
            lineage = {str(value) for value in (*source.get("derived_from", []), *source.get("corpus_lineage", []))}
            v2_catalog = source.get("migration") is True or "canonical_v2" in lineage
            require(v2_catalog == (entry["lane"] == "v2_salvage"), f"catalog/V2 lane mismatch for {batch}/{source.get('source_id')}")
        require(parent.get("manifest_sha256") == entry.get("manifest_sha256"), f"registry content hash mismatch for {batch}")
        require(snapshot_batch.get("registry_manifest_content_sha256") == parent.get("manifest_sha256"), f"snapshot registry content hash mismatch for {batch}")
        parents[batch] = parent
        report_path = directory / "admission-verification.json"
        report_sha = fingerprint(report_path, entry.get("report_file_sha256"))
        require(snapshot_batch.get("admission_report_sha256") == report_sha, f"snapshot admission report hash mismatch for {batch}")
        report = read_json(report_path)
        require(report.get("verification") == "PASS" and report.get("batch_id") == batch, f"admission report not PASS for {batch}")
        require(report.get("final_manifest_file_sha256") == registry_file_sha, f"admission registry file binding mismatch for {batch}")
        require(report.get("final_manifest_sha256") == parent.get("manifest_sha256"), f"admission registry content binding mismatch for {batch}")
        for key, item in (("candidate_manifest_sha256", chain[0]), ("screened_manifest_sha256", chain[1]), ("accepted_manifest_sha256", chain[2])):
            if key in report:
                require(report[key] == item.get("manifest_sha256"), f"admission {key} mismatch for {batch}")
        for key in ("ci_gate", "check_split"):
            if key in report:
                require(report[key] == "PASS", f"admission {key} is not PASS for {batch}")
        source_path = _source_path(registry_root, entry)
        source_sha = fingerprint(source_path)
        require(snapshot_batch.get("source_rows_sha256") == source_sha, f"source rows hash mismatch for {batch}")
        source_rows = read_jsonl(source_path)
        source_by_id = {row.get("id"): row for row in source_rows}
        require(len(source_by_id) == len(source_rows), f"duplicate source row IDs for {batch}")
        accepted = [row for row in parent["rows"] if row.get("state") == "accepted"]
        require(accepted, f"zero-accepted batch is not reconcilable: {batch}")
        _require_count(entry.get("accepted"), len(accepted), f"totals accepted count for {batch}")
        _require_count(report.get("registry_accepted"), len(accepted), f"report accepted count for {batch}")
        _require_count(snapshot_batch.get("accepted"), len(accepted), f"snapshot accepted count for {batch}")
        require(_json_type_equal(Counter(row["task_type"] for row in accepted), Counter(entry.get("by_task", {}))), f"accepted task counts mismatch for {batch}")
        require(_json_type_equal(Counter(row.get("split") for row in accepted), Counter(entry.get("by_split", {}))), f"accepted split counts mismatch for {batch}")
        require(_json_type_equal(Counter(row["task_type"] for row in accepted), Counter(report.get("accepted_by_type", {}))), f"report task counts mismatch for {batch}")
        require(_json_type_equal(Counter(row.get("split") for row in accepted), Counter(report.get("accepted_by_split", {}))), f"report split counts mismatch for {batch}")
        for registry_row in parent["rows"]:
            row_id = registry_row["row_id"]
            _verify_public_import_flag(registry_row, row_id)
            if registry_row.get("state") == "accepted":
                require(row_id not in accepted_ids, f"duplicate accepted registry ID: {row_id}")
                accepted_ids.add(row_id)
        for registry_row in accepted:
            source_id = str(registry_row.get("source_id"))
            require(source_id in local_catalog_roles, f"accepted source missing from batch catalog: {batch}/{source_id}")
            require(
                local_catalog_roles[source_id] == "train",
                f"accepted eval_only source requires protected_eval and is outside this reconciliation contract: {batch}/{row_id}",
            )
            cluster_id = registry_row.get("cluster_id")
            require(isinstance(cluster_id, str) and bool(cluster_id) and cluster_id == cluster_id.strip(), f"invalid accepted cluster ID: {batch}/{registry_row['row_id']}")
            row_id = registry_row["row_id"]
            require(row_id in frozen_by_id and row_id in provenance_by_id, f"accepted row absent from frozen snapshot: {batch}/{row_id}")
            require(row_id in source_by_id, f"accepted row absent from source: {batch}/{row_id}")
            source = source_by_id[row_id]
            frozen = frozen_by_id[row_id]
            provenance = provenance_by_id[row_id]
            require(source.get("source") == registry_row.get("source_id"), f"source/registry source identity mismatch for {row_id}")
            source_context = sources_by_batch[batch][source_id]
            require(registry_row["task_type"] in source_tasks(source_context), f"catalog task restriction mismatch for {row_id}")
            actual_tier = frozen.get("provenance")
            expected_tier = source_context.get("provenance_tier")
            legacy_program_gold = actual_tier == "program_gold" and expected_tier == "execution" and registry_row.get("provenance_tier") == "execution"
            require(actual_tier == expected_tier or legacy_program_gold, f"row/catalog provenance tier mismatch for {row_id}: {actual_tier!r} versus {expected_tier!r}")
            require(registry_row.get("provenance_tier") == expected_tier, f"registry/catalog provenance tier mismatch for {row_id}: {registry_row.get('provenance_tier')!r} versus {expected_tier!r}")
            source_split = source.get("split")
            require(source_split in (None, "", "unassigned", "train", "eval"), f"unsupported source split for {row_id}: {source_split!r}")
            require(not (source_split == "eval" and registry_row.get("split") == "train"), f"eval source row reassigned to train for {row_id}")
            require(REGISTRY_SPLIT[old_role_by_id[row_id]] == registry_row.get("split"), f"frozen role/physical split mismatch for {row_id}")
            require(provenance.get("batch") == batch and provenance.get("lane") == entry["lane"], f"provenance batch/lane mismatch for {row_id}")
            require(provenance.get("role") == old_role_by_id[row_id], f"provenance old role mismatch for {row_id}")
            require(provenance.get("registry_split") == registry_row.get("split") == frozen.get("split"), f"registry split mismatch for {row_id}")
            require(registry_row.get("split") in ("train", "eval"), f"unsupported accepted split for {row_id}")
            require(provenance.get("registry_cluster_id") == registry_row.get("cluster_id"), f"registry cluster mismatch for {row_id}")
            require(provenance.get("registry_manifest_sha256") == registry_file_sha, f"provenance registry file hash mismatch for {row_id}")
            require(provenance.get("source_rows_sha256") == source_sha, f"provenance source hash mismatch for {row_id}")
            typed = {key: source[key] for key in TYPED_FIELDS if key in source}
            typed["id"] = row_id
            typed["source"] = str(registry_row.get("source_id") or source.get("source") or "")
            typed["split"] = str(registry_row["split"])
            require(_json_type_equal(typed, frozen), f"frozen TypedQuestion differs from verified source projection for {row_id}")
            k = _validate_typed(typed, registry_row, allow_legacy_absent_label_kind=allow_legacy_absent_label_kind)
            _require_count(provenance.get("k"), k, f"K for {row_id}")
            recomputed_norm = norm_sha256(_json_value(source))
            recomputed_content = content_key(_json_value(source))
            if recomputed_norm != registry_row.get("content_sha256"):
                if recomputed_content == registry_row.get("content_sha256"):
                    raise ReconciliationError(f"legacy content_key registry hash is outside the pinned norm_sha256 reconciliation contract: {row_id}")
                raise ReconciliationError(f"source norm hash mismatch for {row_id}")
            require(norm_sha256(_json_value(typed)) == recomputed_norm, f"TypedQuestion norm hash changed for {row_id}")
            require(content_key(_json_value(typed)) == recomputed_content, f"TypedQuestion content key changed for {row_id}")
            require(provenance.get("recomputed_norm_sha256") == recomputed_norm, f"provenance norm hash mismatch for {row_id}")
            require(provenance.get("recomputed_content_key") == recomputed_content, f"provenance content key mismatch for {row_id}")
            require(provenance.get("registry_content_sha256") == recomputed_norm, f"provenance registry content hash mismatch for {row_id}")
            require(provenance.get("task") == registry_row.get("task_type") == typed["question"].get("type"), f"provenance task mismatch for {row_id}")
            require(provenance.get("source") == typed.get("source") == registry_row.get("source_id"), f"provenance source mismatch for {row_id}")
            require(_json_type_equal(provenance.get("source_row_id"), registry_row.get("source_row_id")), f"provenance source_row_id mismatch for {row_id}")
            require(type(provenance.get("state_char_length")) is int and provenance.get("state_char_length") == len(typed["state"]), f"provenance state length mismatch for {row_id}")
            _require_same_file(provenance.get("registry_manifest_path"), registry_path, f"provenance registry path for {row_id}", path_identity_cache)
            _require_same_file(provenance.get("source_rows_path"), source_path, f"provenance source path for {row_id}", path_identity_cache)
            stored_content = source.get("content_sha256")
            stored_norm = source.get("norm_sha256")
            stored_contract = _stored_hash_contract(source, recomputed_norm, recomputed_content)
            require(_json_type_equal(provenance.get("stored_source_content_sha256"), stored_content), f"provenance stored content hash mismatch for {row_id}")
            require(_json_type_equal(provenance.get("stored_source_norm_sha256"), stored_norm), f"provenance stored norm hash mismatch for {row_id}")
            require(provenance.get("stored_hash_contract") == stored_contract, f"provenance stored hash contract mismatch for {row_id}")
            require(not stored_contract.startswith("unreconciled") and "mismatch" not in stored_contract, f"unreconciled stored hash contract for {row_id}: {stored_contract}")
            reason = migration_gate(registry_row, sources_by_batch[batch][source_id], recipes_by_batch[batch])
            require(reason is None, f"canonical migration gate failed for {row_id}: {reason}")
            if entry["lane"] == "v2_salvage":
                require(provenance.get("v2_status") == "FAIL (unchanged)", f"V2 status mismatch for {row_id}")
                require(provenance.get("public_release") == "not_cleared" and registry_row.get("public_release") == "not_cleared", f"V2 public release mismatch for {row_id}")
                for field in ("internal_research_authorization", "research_use_tier", "upstream_dataset", "derivation_recipe"):
                    require(isinstance(registry_row.get(field), str) and bool(registry_row.get(field)), f"missing V2 registry {field} for {row_id}")
                    require(isinstance(provenance.get(field), str) and bool(provenance.get(field)), f"missing V2 provenance {field} for {row_id}")
                    require(provenance.get(field) == registry_row.get(field), f"provenance {field} mismatch for {row_id}")
                require(isinstance(registry_row.get("migration"), dict) and bool(registry_row["migration"]), f"missing V2 registry migration for {row_id}")
                require(isinstance(provenance.get("migration"), dict) and bool(provenance["migration"]), f"missing V2 provenance migration for {row_id}")
                require(_json_type_equal(provenance.get("migration"), registry_row.get("migration")), f"provenance migration mismatch for {row_id}")
            if typed["question"].get("type") == "choice":
                source_keys = list(typed["question"]["criteria"])
                frozen_keys = list(frozen["question"]["criteria"])
                if source_keys != frozen_keys:
                    criteria_order_differences.append({
                        "id": row_id,
                        "source_keys_sha256": sha256_bytes(canonical_bytes(source_keys)),
                        "frozen_keys_sha256": sha256_bytes(canonical_bytes(frozen_keys)),
                    })
            # Dict equality above ignores order.  Retain the actual frozen
            # object so nested Choice criteria and every other key order survive.
            typed = copy.deepcopy(frozen)
            rows.append(Row(
                id=row_id,
                state=typed["state"],
                group=typed.get("group"),
                task=registry_row["task_type"],
                k=k,
                lane=entry["lane"],
                source_name=typed["source"],
                batch=batch,
                old_role=old_role_by_id[row_id],
                registry_split=registry_row["split"],
                prior_cluster_id=cluster_id,
                content_sha256=recomputed_norm,
                content_key=recomputed_content,
                typed=_deep_freeze(typed),
                source=_deep_freeze(source),
                registry=_deep_freeze(registry_row),
                provenance=_deep_freeze(provenance),
                source_role=local_catalog_roles[source_id],
                allow_legacy_absent_label_kind=allow_legacy_absent_label_kind,
                source_context=sources_by_batch[batch][source_id],
                recipe_context=recipes_by_batch.get(batch),
            ))
    require(accepted_ids == set(frozen_by_id), "accepted registry IDs do not exactly equal frozen snapshot IDs")
    require(len(rows) == len(frozen_by_id), "joined row count mismatch")
    split_catalog = {"sources": [{"source_id": source_id, "role": role} for source_id, role in sorted(catalog_roles.items())]}
    bundle = InputBundle(
        snapshot_dir=snapshot_dir,
        registry_root=registry_root,
        totals_path=totals_path,
        snapshot_manifest=manifest,
        snapshot_sha256=snapshot_sha,
        totals_sha256=totals_sha,
        totals=totals,
        catalog=split_catalog,
        rows=rows,
        parents=parents,
        entries=entries,
        fingerprints=fingerprints,
        implementation_sha256=implementation_sha256,
        allow_legacy_absent_label_kind=allow_legacy_absent_label_kind,
        catalog_roles_by_batch=catalog_roles_by_batch,
        criteria_order_report=_criteria_order_report(criteria_order_differences),
        sources_by_batch=sources_by_batch,
        recipes_by_batch=recipes_by_batch,
        recipe_paths_by_batch=recipe_paths_by_batch,
        reference_evidence=reference_evidence,
        reference_indexes=reference_indexes,
        admission_replay={},
        provenance_compatibility=provenance_compatibility_report(rows),
    )
    admission_replay = _replay_parent_ci(bundle)
    object.__setattr__(bundle, "admission_replay", _deep_freeze(admission_replay))
    return bundle


def heldout_component_overlaps(rows: Sequence[Row], heldout_rows: Sequence[Row]) -> dict[str, Any]:
    """Recompute component-level heldout overlap; near/reference gates remain required."""
    snapshot_ids = {row.id for row in rows}
    heldout_ids = {row.id for row in heldout_rows}
    require(not snapshot_ids & heldout_ids, "heldout row IDs occur in snapshot input")
    require(all(row.registry_split == "test" for row in heldout_rows), "external heldout rows must retain split=test")
    require(all(row.old_role == "independent_holdout" for row in heldout_rows), "external heldout rows must have independent_holdout provenance role")
    combined = list(rows) + list(heldout_rows)
    components = build_components(
        combined,
        allowed_registry_splits=("train", "eval", "test"),
        allowed_old_roles=(*ROLES, "independent_holdout"),
    )
    overlaps = []
    for component in components:
        origins = {"heldout" if row.old_role == "independent_holdout" else "snapshot" for row in component.rows}
        if len(origins) > 1:
            overlaps.append({
                "component_id": component.id,
                "snapshot_ids": sorted(row.id for row in component.rows if row.id in snapshot_ids),
                "heldout_ids": sorted(row.id for row in component.rows if row.id in heldout_ids),
            })
    return {
        "status": "FAIL" if overlaps else "COMPONENT_OVERLAP_ZERO_NEAR_GATES_REQUIRED",
        "overlaps": overlaps,
        "component_rule": COMPONENT_RULE_VERSION,
        "independent_holdout_certified": False,
        "native_launch_allowed": False,
        "remaining_gates": "Existing exact/near-duplicate/character-5-gram/8-gram reference gates and separate hash-bound certificate are still required.",
    }


def _assignment_canonical(assignment: Mapping[str, str]) -> bytes:
    return canonical_bytes(dict(sorted(assignment.items())))


def implementation_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[2]
    names = (
        "data/v3/registry_reconciliation.py",
        "data/v3/registry.py",
        "data/v3/recipe.py",
        "data/intake/normalize.py",
        "data/intake/leakage.py",
        "data/intake/quality.py",
        "data/format.py",
        "data/labels.py",
        "data/provenance.py",
        "model/src/feature_flags.py",
        "model/training/group_split.py",
        "model/evaluation/order_sensitivity.py",
    )
    return {name: sha256_file(root / name) for name in names}


def _nonaccepted_report(manifest: Mapping[str, Any]) -> dict[str, Any]:
    rows = [row for row in manifest["rows"] if row.get("state") != "accepted"]
    return {
        "rows": len(rows),
        "by_state": dict(sorted(Counter(row["state"] for row in rows).items())),
        "by_reason": dict(sorted(Counter(str(row.get("reason", "")) for row in rows).items())),
        "canonical_sha256": sha256_bytes(canonical_bytes(rows)),
    }


def _reference_report(bundle: "InputBundle") -> dict[str, Any]:
    report = _json_value(bundle.reference_evidence)
    for scope in report["scopes"].values():
        scope.pop("hashes", None)
    return report


def _reconciled_screening(bundle: "InputBundle", batch: str, parent: Mapping[str, Any]) -> dict[str, Any]:
    lane = bundle.entries[batch]["lane"]
    evidence, _index = _reference_for_lane(bundle, lane)
    replay = next(item for item in bundle.admission_replay["batches"] if item["batch"] == batch)
    return {
        "status": "STRUCTURAL_CI_REPLAY_PASS_EXTERNAL_GATES_PENDING",
        "exact_dedup": True,
        "cluster_method": COMPONENT_RULE_VERSION,
        "protected_hash_count": evidence["hash_count"],
        "protected_hashes_sha256": evidence["joined_sha256"],
        "protected_hash_set_sha256": evidence["hash_set_sha256"],
        "protected_reference_manifest_sha256": bundle.reference_evidence["manifest_sha256"],
        "protected_reference_scope": _scope_for_lane(lane),
        "unprotected": False,
        "parent_screening_sha256": sha256_json(_json_value(parent.get("screening"))),
        "parent_screening": _json_value(parent.get("screening")),
        "parent_screening_disposition": replay["parent_screening_disposition"],
    }


def _child_manifest(parent: Mapping[str, Any], batch: str, rows: Sequence[Row], components: Sequence[Component], assignment: Mapping[str, str], reconciliation_id: str, parent_file_sha: str, source_snapshot_sha: str, screening: Mapping[str, Any]) -> dict[str, Any]:
    component_by_row = {row.id: component for component in components for row in component.rows if row.batch == batch}
    row_by_id = {row.id: row for row in rows if row.batch == batch}
    parent = _json_value(parent)
    child = _json_value(parent)
    child["parent_sha256"] = parent["manifest_sha256"]
    child["parent_file_sha256"] = parent_file_sha
    child["changes"] = []
    child["screening"] = _json_value(screening)
    child["reconciliation"] = {
        "schema": SCHEMA,
        "reconciliation_id": reconciliation_id,
        "component_rule": COMPONENT_RULE_VERSION,
        "source_snapshot_sha256": source_snapshot_sha,
    }
    for registry_row in child["rows"]:
        row_id = registry_row["row_id"]
        if registry_row.get("state") != "accepted":
            continue
        require(row_id in row_by_id and row_id in component_by_row, f"accepted row missing from join: {batch}/{row_id}")
        require(
            row_by_id[row_id].source_role == "train",
            f"accepted eval_only row requires protected_eval and is outside this reconciliation contract: {batch}/{row_id}",
        )
        component = component_by_row[row_id]
        role = assignment[component.id]
        new_split = REGISTRY_SPLIT[role]
        old_cluster = registry_row.get("cluster_id")
        old_split = registry_row.get("split")
        if old_cluster != component.id or old_split != new_split:
            child["changes"].append({
                "row_id": row_id,
                "from_cluster_id": old_cluster,
                "to_cluster_id": component.id,
                "from_split": old_split,
                "to_split": new_split,
                "reason": "authorized_whole_component_registry_reconciliation",
            })
        registry_row["cluster_id"] = component.id
        registry_row["split"] = new_split
    child["changes"].sort(key=lambda change: change["row_id"])
    sealed = registry_api.seal(_json_value(child))
    _verify_registry_manifest_strict(sealed, f"child {batch}")
    parent_nonaccepted = {row["row_id"]: row for row in parent["rows"] if row.get("state") != "accepted"}
    child_nonaccepted = {row["row_id"]: row for row in sealed["rows"] if row.get("state") != "accepted"}
    require(_json_type_equal(child_nonaccepted, parent_nonaccepted), f"non-accepted rows changed for {batch}")
    return sealed


def _reconciled_provenance(
    row: Row,
    role: str,
    component: Component,
    child: Mapping[str, Any],
    relative: Path,
    child_file_sha256: str,
    reconciliation_id: str,
) -> dict[str, Any]:
    provenance = _json_value(row.provenance)
    provenance.update({
        "role": role,
        "registry_split": REGISTRY_SPLIT[role],
        "registry_cluster_id": component.id,
        "registry_manifest_path": str(relative),
        "registry_manifest_sha256": child_file_sha256,
        "registry_manifest_content_sha256": child["manifest_sha256"],
        "prior_role": row.old_role,
        "prior_registry_split": row.registry_split,
        "prior_registry_cluster_id": row.prior_cluster_id,
        "reconciliation_id": reconciliation_id,
        "reconciliation_schema": SCHEMA,
        "component_rule": COMPONENT_RULE_VERSION,
        "source_role": row.source_role,
    })
    return provenance


def _write_reconciliation_unlocked(
    bundle: InputBundle,
    output: Path,
    *,
    targets: Mapping[str, int] = DEFAULT_TARGETS,
    created_at: str | None = None,
    max_subset_values: int = 16,
    max_order_trials: int = 8,
    expected_component_count: int | None = None,
    expected_mixed_components: int | None = None,
    expected_mixed_rows: int | None = None,
) -> dict[str, Any]:
    """Write a new candidate artifact atomically; never modify source artifacts."""
    output = output.resolve()
    require(not output.exists(), f"refusing to overwrite existing output: {output}")
    require(output != bundle.snapshot_dir and bundle.snapshot_dir not in output.parents, "output cannot be inside the frozen snapshot")
    require(
        output != bundle.registry_root
        and bundle.registry_root not in output.parents
        and output not in bundle.registry_root.parents,
        "output must be separate from the source registry root",
    )
    bundle.verify_unchanged()
    components = build_components(bundle.rows)
    mixed = [component for component in components if len({row.registry_split for row in component.rows}) > 1]
    if expected_component_count is not None:
        require(len(components) == expected_component_count, f"expected {expected_component_count} components, found {len(components)}")
    if expected_mixed_components is not None:
        require(len(mixed) == expected_mixed_components, f"expected {expected_mixed_components} mixed components, found {len(mixed)}")
    if expected_mixed_rows is not None:
        require(sum(component.size for component in mixed) == expected_mixed_rows, "mixed-component row count differs")
    assignment, optimizer = optimize_assignment(
        components,
        targets=targets,
        max_subset_values=max_subset_values,
        max_order_trials=max_order_trials,
    )
    acceptance = validate_assignment(bundle.rows, components, assignment)
    require(acceptance["status"] == "PASS", f"structural assignment validation failed: {acceptance['errors']}")
    label_compatibility = label_kind_report(bundle.rows)
    artifact_created_at = created_at or utc_now()
    assignment_bytes = _assignment_canonical(assignment)
    assignment_sha = sha256_bytes(assignment_bytes)
    component_by_row = {row.id: component for component in components for row in component.rows}
    row_by_id = {row.id: row for row in bundle.rows}
    role_by_row = {row.id: assignment[component_by_row[row.id].id] for row in bundle.rows}
    total = len(bundle.rows)
    composition = composition_report(bundle.rows, role_by_row)
    state_lengths = state_length_report(bundle.rows, role_by_row)
    full_targets = {"train": total - targets["model_selection"] - targets["eval"], **targets}
    actual_counts = {role: sum(role == assigned for assigned in role_by_row.values()) for role in ROLES}
    target_deltas = {role: actual_counts[role] - full_targets[role] for role in ROLES}
    target_status = "EXACT" if all(value == 0 for value in target_deltas.values()) else "APPROXIMATE"
    core = {
        "schema": SCHEMA,
        "component_rule": COMPONENT_RULE_VERSION,
        "source_snapshot_sha256": bundle.snapshot_sha256,
        "canonical_totals_sha256": bundle.totals_sha256,
        "registry_hash_contract": "label_inclusive_norm_sha256/v1",
        "label_kind_compatibility": label_compatibility,
        "criteria_order_report": bundle.criteria_order_report,
        "parent_split_gate": "PASS_CLUSTER_CONTENT_AND_EVAL_ONLY__PROTECTED_REFERENCES_RERUN_REQUIRED",
        "admission_replay": bundle.admission_replay,
        "reference_evidence": _reference_report(bundle),
        "composition": composition,
        "state_char_length": state_lengths,
        "lane_metadata": _expected_lane_metadata(),
        "provenance_compatibility": bundle.provenance_compatibility,
        "blockers": _expected_blockers(bundle),
        "implementation_sha256": bundle.implementation_sha256,
        "parent_file_sha256": {batch: bundle.fingerprints[str((bundle.registry_root / bundle.entries[batch]["directory"] / "m3-split.json").resolve())] for batch in sorted(bundle.entries)},
        "assignment_canonical_sha256": assignment_sha,
        "targets": full_targets,
    }
    reconciliation_id = sha256_bytes(canonical_bytes(core))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.parent / f".{output.name}.tmp-{os.getpid()}"
    require(not temporary.exists(), f"temporary output already exists: {temporary}")
    temporary.mkdir()
    try:
        child_entries = []
        child_by_batch = {}
        for index, batch in enumerate(sorted(bundle.entries)):
            parent_path = (bundle.registry_root / bundle.entries[batch]["directory"] / "m3-split.json").resolve()
            parent_file_sha = sha256_file(parent_path)
            batch_rows = [row for row in bundle.rows if row.batch == batch]
            child = _child_manifest(
                bundle.parents[batch], batch, batch_rows, components, assignment,
                reconciliation_id, parent_file_sha, bundle.snapshot_sha256,
                _reconciled_screening(bundle, batch, bundle.parents[batch]),
            )
            relative = Path("registries") / f"{index:02d}-{sha256_bytes(batch.encode())[:12]}" / "m3-split.json"
            path = temporary / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            registry_api.write_manifest(_json_value(child), path)
            child_file_sha = sha256_file(path)
            require(child_file_sha == sha256_bytes(json_bytes(child)), "child readback hash failure")
            child_by_batch[batch] = (child, relative)
            child_entries.append({
                "batch": batch,
                "lane": bundle.entries[batch]["lane"],
                "parent_path": str(parent_path),
                "parent_file_sha256": parent_file_sha,
                "parent_manifest_sha256": bundle.parents[batch]["manifest_sha256"],
                "recipe_path": bundle.recipe_paths_by_batch[batch],
                "recipe_sha256": bundle.parents[batch]["recipe_sha256"],
                "child_path": str(relative),
                "child_file_sha256": child_file_sha,
                "child_manifest_sha256": child["manifest_sha256"],
                "changes": len(child["changes"]),
                "nonaccepted_exclusion": _nonaccepted_report(child),
            })
        child_file_sha_by_batch = {entry["batch"]: entry["child_file_sha256"] for entry in child_entries}
        for batch, (child, _relative) in child_by_batch.items():
            _evidence, index = _reference_for_lane(bundle, bundle.entries[batch]["lane"])
            protected = index.protected_hashes()
            local_errors = registry_api.ci_gate(
                _json_value(bundle.recipes_by_batch[batch]),
                {"sources": [_json_value(source) for source in bundle.sources_by_batch[batch].values()]},
                [_json_value(child)], protected,
            )
            require(not local_errors, f"child registry CI replay failed for {batch}: {local_errors[:10]}")
        child_split_errors = registry_api.check_split(
            [_json_value(child) for child, _relative in child_by_batch.values()],
            _json_value(bundle.catalog),
            protected_hashes=bundle.reference_indexes["all"].protected_hashes(),
        )
        require(not child_split_errors, f"child registry split gate failed: {child_split_errors[:10]}")
        component_rows = []
        for component in components:
            role = assignment[component.id]
            component_rows.append({
                "component_id": component.id,
                "rule": COMPONENT_RULE_VERSION,
                "member_ids": list(component.member_ids),
                "rows": component.size,
                "old_registry_splits": dict(sorted(Counter(row.registry_split for row in component.rows).items())),
                "old_roles": dict(sorted(component.old_roles.items())),
                "assigned_role": role,
                "assigned_registry_split": REGISTRY_SPLIT[role],
                "strata": {dimension: _plain_counts(component.strata[dimension]) for dimension in DIMENSIONS},
            })
        write_new(temporary / "components.jsonl", jsonl_bytes(component_rows))
        write_new(temporary / "assignment.json", json_bytes(dict(sorted(assignment.items()))))
        lane_metadata = _json_value(core["lane_metadata"])
        reconciliation = {
            **core,
            "reconciliation_id": reconciliation_id,
            "status": "STRUCTURAL_PASS_GATES_PENDING",
            "created_at": artifact_created_at,
            "source_snapshot": {
                "path": str(bundle.snapshot_dir / "manifest.json"),
                "manifest_sha256": bundle.snapshot_sha256,
                "superseded_without_modification": True,
            },
            "canonical_totals_path": str(bundle.totals_path),
            "components_file": {"file": "components.jsonl", "sha256": sha256_file(temporary / "components.jsonl"), "rows": len(component_rows)},
            "assignment_file": {"file": "assignment.json", "canonical_sha256": assignment_sha, "file_sha256": sha256_file(temporary / "assignment.json")},
            "registries": child_entries,
            "acceptance": acceptance,
            "optimizer": optimizer,
            "actual_counts": actual_counts,
            "target_deltas": target_deltas,
            "target_status": target_status,
            "composition": composition,
            "state_char_length": state_lengths,
            "lane_metadata": lane_metadata,
            "label_kind_compatibility": label_compatibility,
            "criteria_order_report": bundle.criteria_order_report,
            "independent_heldout_exported": False,
            "heldout_contamination_status": "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED",
            "native_launch_allowed": False,
        }
        write_new(temporary / "reconciliation.json", json_bytes(reconciliation))
        reconciliation_sha = sha256_file(temporary / "reconciliation.json")
        role_hashes = {}
        role_counts = {}
        for role in ROLES:
            exported = []
            for row in sorted((row for row in bundle.rows if role_by_row[row.id] == role), key=lambda row: row.id):
                typed = _json_value(row.typed)
                typed["split"] = REGISTRY_SPLIT[role]
                exported.append(typed)
            data = jsonl_bytes(exported)
            write_new(temporary / f"{role}.jsonl", data)
            role_hashes[role] = sha256_bytes(data)
            role_counts[role] = len(exported)
            require(role_counts[role] == actual_counts[role], f"role count mismatch for {role}")
            for typed in exported:
                _validate_typed(typed, row_by_id[typed["id"]].registry, allow_legacy_absent_label_kind=bundle.allow_legacy_absent_label_kind)
        provenance_output = []
        for row in sorted(bundle.rows, key=lambda row: row.id):
            component = component_by_row[row.id]
            role = role_by_row[row.id]
            child, relative = child_by_batch[row.batch]
            provenance_output.append(_reconciled_provenance(
                row, role, component, child, relative,
                child_file_sha_by_batch[row.batch], reconciliation_id,
            ))
        provenance_data = jsonl_bytes(provenance_output)
        write_new(temporary / "provenance.jsonl", provenance_data)
        provenance_sha = sha256_bytes(provenance_data)
        snapshot_manifest = {
            "schema": SNAPSHOT_SCHEMA,
            "snapshot_id": f"v3-reconciled-{reconciliation_id}",
            "status": "RECONCILED_CANDIDATE_GATES_PENDING",
            "created_at": artifact_created_at,
            "data_integrity_status": "PENDING_FULL_VERIFICATION",
            "isolation_status": "RERUN_REQUIRED_FOR_NEW_REGISTRY_VERSION",
            "train_only_profile_status": "RERUN_REQUIRED_FOR_NEW_REGISTRY_VERSION",
            "reference_isolation": {"status": "RERUN_REQUIRED_FOR_NEW_REGISTRY_VERSION"},
            "generic_protected_gate_replay": {"status": "RERUN_REQUIRED_FOR_NEW_REGISTRY_VERSION"},
            "identity_isolation": acceptance,
            "counts": {
                "total": total,
                **actual_counts,
                "registry_train": actual_counts["train"],
                "registry_eval": actual_counts["model_selection"] + actual_counts["eval"],
                "public_seed_total": sum(row.lane == "public_seed" for row in bundle.rows),
                "v2_salvage_total": sum(row.lane == "v2_salvage" for row in bundle.rows),
            },
            "targets": full_targets,
            "target_deltas": target_deltas,
            "target_status": target_status,
            "role_definitions": {
                "train": "operational train; physical split=train",
                "model_selection": "operational selection; physical split=eval; not independent heldout",
                "eval": "operational final eval; physical split=eval; not independent heldout",
            },
            "role_files": {
                role: {"file": f"{role}.jsonl", "rows": role_counts[role], "sha256": role_hashes[role]}
                for role in ROLES
            },
            "provenance_file": {"file": "provenance.jsonl", "rows": len(provenance_output), "sha256": provenance_sha},
            "reconciliation_file": {"file": "reconciliation.json", "sha256": reconciliation_sha},
            "assignment_file": {"file": "assignment.json", "canonical_sha256": assignment_sha, "file_sha256": sha256_file(temporary / "assignment.json")},
            "components_file": {"file": "components.jsonl", "rows": len(components), "sha256": sha256_file(temporary / "components.jsonl")},
            "registries": child_entries,
            "component_rule": COMPONENT_RULE_VERSION,
            "optimizer": optimizer,
            "strata": composition,
            "state_char_length": state_lengths,
            "k_definition": "model.evaluation.order_sensitivity.option_count recomputed during verified input join",
            "label_kind_compatibility": label_compatibility,
            "criteria_order_report": bundle.criteria_order_report,
            "rendered_profile": {
                "status": "TBD_UNBOUND",
                "tokenizer": None,
                "revision": None,
                "render_template": None,
                "reason": "Exact native tokenizer/revision/renderer is not bound; no rendered-token distribution or Base preflight is claimed.",
            },
            "lane_metadata": lane_metadata,
            "provenance_compatibility": bundle.provenance_compatibility,
            "admission_replay": bundle.admission_replay,
            "reference_evidence": _reference_report(bundle),
            "supersedes": {
                "snapshot_id": bundle.snapshot_manifest.get("snapshot_id"),
                "manifest_path": str(bundle.snapshot_dir / "manifest.json"),
                "manifest_sha256": bundle.snapshot_sha256,
                "reason": "Versioned whole-component registry reconciliation; original bytes preserved.",
            },
            "independent_heldout_exported": False,
            "heldout_contamination_status": "NOT_CERTIFIED_EXTERNAL_AUDIT_REQUIRED",
            "wave3_certified": False,
            "native_validation_required": True,
            "native_launch_allowed": False,
            "native_launch_clearance": "NOT_GRANTED",
            "training_recipe": {"status": "TBD_NATIVE_OWNER", "trainer_started_by_exporter": False},
            "blockers": _json_value(core["blockers"]),
        }
        write_new(temporary / "manifest.json", json_bytes(snapshot_manifest))
        manifest_sha = sha256_file(temporary / "manifest.json")
        files = {
            str(path.relative_to(temporary)): sha256_file(path)
            for path in sorted(temporary.rglob("*")) if path.is_file()
        }
        write_new(temporary / "SHA256SUMS.json", json_bytes({
            "schema": SUMS_SCHEMA,
            "manifest_sha256": manifest_sha,
            "files": files,
        }))
        # Read back every payload and re-hash every source before atomic publish.
        for path in sorted(temporary.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS.json":
                require(sha256_file(path) == files[str(path.relative_to(temporary))], f"output readback failed: {path}")
        readback_roles = {}
        readback_ids = set()
        for role in ROLES:
            exported = read_jsonl(temporary / f"{role}.jsonl")
            require(len(exported) == role_counts[role], f"role readback count failed: {role}")
            for typed in exported:
                row_id = typed.get("id")
                require(isinstance(row_id, str) and row_id in row_by_id, f"unknown readback row ID: {row_id}")
                require(row_id not in readback_ids, f"duplicate readback row ID: {row_id}")
                readback_ids.add(row_id)
                readback_roles[row_id] = role
                require(role_by_row[row_id] == role, f"readback role mismatch: {row_id}")
                require(typed.get("split") == REGISTRY_SPLIT[role], f"readback physical split mismatch: {row_id}")
                source_row = row_by_id[row_id]
                expected = _json_value(source_row.typed)
                expected["split"] = REGISTRY_SPLIT[role]
                require(_json_type_equal(typed, expected), f"readback TypedQuestion values changed: {row_id}")
                require(jsonl_bytes([typed]) == jsonl_bytes([expected]), f"readback TypedQuestion key order changed: {row_id}")
                require(norm_sha256(_json_value(typed)) == source_row.content_sha256, f"readback norm hash mismatch: {row_id}")
                require(content_key(_json_value(typed)) == source_row.content_key, f"readback content key mismatch: {row_id}")
                _validate_typed(typed, source_row.registry, allow_legacy_absent_label_kind=bundle.allow_legacy_absent_label_kind)
        require(readback_ids == set(row_by_id), "readback role ID set differs from input")
        readback_provenance = read_jsonl(temporary / "provenance.jsonl")
        require(len(readback_provenance) == total, "provenance readback count failed")
        provenance_ids = set()
        for provenance in readback_provenance:
            row_id = provenance.get("id")
            require(row_id in readback_roles and row_id not in provenance_ids, f"invalid/duplicate readback provenance ID: {row_id}")
            provenance_ids.add(row_id)
            source_row = row_by_id[row_id]
            role = readback_roles[row_id]
            component = component_by_row[row_id]
            child, relative = child_by_batch[source_row.batch]
            expected_provenance = _reconciled_provenance(
                source_row, role, component, child, relative,
                child_file_sha_by_batch[source_row.batch], reconciliation_id,
            )
            require(_json_type_equal(_json_value(provenance), _json_value(expected_provenance)), f"readback provenance values changed: {row_id}")
            require(jsonl_bytes([provenance]) == jsonl_bytes([expected_provenance]), f"readback provenance key order changed: {row_id}")
            require(provenance.get("recomputed_norm_sha256") == norm_sha256(_json_value(source_row.typed)), f"readback provenance norm mismatch: {row_id}")
            require(provenance.get("recomputed_content_key") == content_key(_json_value(source_row.typed)), f"readback provenance content mismatch: {row_id}")
            require(provenance.get("reconciliation_id") == reconciliation_id, f"readback reconciliation ID mismatch: {row_id}")
        require(provenance_ids == readback_ids, "readback provenance ID set differs from roles")
        result = {
            "output": str(output),
            "reconciliation_id": reconciliation_id,
            "manifest_sha256": manifest_sha,
            "reconciliation_sha256": reconciliation_sha,
            "assignment_canonical_sha256": assignment_sha,
            "role_files": snapshot_manifest["role_files"],
            "provenance_sha256": provenance_sha,
            "actual_counts": actual_counts,
            "target_deltas": target_deltas,
            "target_status": target_status,
            "acceptance": acceptance,
            "optimizer": optimizer,
            "native_launch_allowed": False,
        }
        bundle.verify_unchanged()
        require(not output.exists(), f"output appeared before publication: {output}")
        _publish_noreplace(temporary, output, bundle=bundle)
        return result
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise



def write_reconciliation(
    bundle: InputBundle,
    output: Path,
    *,
    targets: Mapping[str, int] = DEFAULT_TARGETS,
    created_at: str | None = None,
    max_subset_values: int = 16,
    max_order_trials: int = 8,
    expected_component_count: int | None = None,
    expected_mixed_components: int | None = None,
    expected_mixed_rows: int | None = None,
) -> dict[str, Any]:
    """Serialize cooperating writers and publish only to a new directory."""
    output = output.resolve()
    require(not output.exists(), f"refusing to overwrite existing output: {output}")
    require(output != bundle.snapshot_dir and bundle.snapshot_dir not in output.parents, "output cannot be inside the frozen snapshot")
    require(
        output != bundle.registry_root
        and bundle.registry_root not in output.parents
        and output not in bundle.registry_root.parents,
        "output must be separate from the source registry root",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.parent / f".{output.name}.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not output.exists(), f"output appeared during locking: {output}")
        return _write_reconciliation_unlocked(
            bundle,
            output,
            targets=targets,
            created_at=created_at,
            max_subset_values=max_subset_values,
            max_order_trials=max_order_trials,
            expected_component_count=expected_component_count,
            expected_mixed_components=expected_mixed_components,
            expected_mixed_rows=expected_mixed_rows,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--registry-root", type=Path, required=True)
    parser.add_argument("--totals", type=Path, required=True)
    parser.add_argument("--recipe-dir", type=Path, required=True)
    parser.add_argument("--protected-manifest", type=Path, help="Hash-pinned protected reference manifest; defaults to REGISTRY_ROOT/protected_hashes.json")
    parser.add_argument("--protected-dir", type=Path, help="Protected reference directory; defaults to REGISTRY_ROOT/protected_refs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-snapshot-sha256", default=DEFAULT_SNAPSHOT_SHA256)
    parser.add_argument("--expected-totals-sha256", default=DEFAULT_TOTALS_SHA256)
    parser.add_argument("--expected-batches", type=int, default=24)
    parser.add_argument("--expected-total", type=int, default=20840)
    parser.add_argument("--expected-components", type=int)
    parser.add_argument("--expected-mixed-components", type=int)
    parser.add_argument("--expected-mixed-rows", type=int)
    parser.add_argument("--target-model-selection", type=int, default=542)
    parser.add_argument("--target-eval", type=int, default=532)
    parser.add_argument("--max-subset-values", type=int, default=16)
    parser.add_argument("--max-order-trials", type=int, default=8)
    parser.add_argument("--strict-label-kind", action="store_true", help="Reject legacy absent Choice/Score label_kind instead of preserving it as pending compatibility")
    parser.add_argument("--created-at")
    args = parser.parse_args(argv)
    try:
        bundle = load_input(
            args.snapshot,
            args.registry_root,
            args.totals,
            expected_snapshot_sha256=args.expected_snapshot_sha256,
            expected_totals_sha256=args.expected_totals_sha256,
            expected_batch_count=args.expected_batches,
            expected_total=args.expected_total,
            allow_legacy_absent_label_kind=not args.strict_label_kind,
            recipe_dir=args.recipe_dir,
            protected_manifest=args.protected_manifest,
            protected_dir=args.protected_dir,
        )
        result = write_reconciliation(
            bundle,
            args.output,
            targets={"model_selection": args.target_model_selection, "eval": args.target_eval},
            created_at=args.created_at,
            max_subset_values=args.max_subset_values,
            max_order_trials=args.max_order_trials,
            expected_component_count=args.expected_components,
            expected_mixed_components=args.expected_mixed_components,
            expected_mixed_rows=args.expected_mixed_rows,
        )
        print(json.dumps(result, sort_keys=True), flush=True)
    except (ReconciliationError, OSError, ValueError, TypeError, OverflowError, KeyError) as error:
        print(json.dumps({"reconciliation_error": str(error), "output": str(args.output)}, sort_keys=True), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
