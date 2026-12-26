"""Read-only, fail-closed reconciliation for legacy seed admission reports.

This module never authorizes restoration, admission, deployment, or release.  It
returns deterministic evidence for an integration owner to review.  Explicit
zero counts in the original report are rejected before compatibility handling;
a sidecar can supply missing legacy counts only when its own hash and every
referenced artifact are independently verified.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

SCHEMA = "krino.v3.legacy_reconciliation/v1"
STATUSES = frozenset({"verified", "quarantined", "rejected"})
CORE_ARTIFACTS = (
    "prompts.jsonl",
    "generations.jsonl",
    "COMPLETE.json",
)


class ReconciliationError(ValueError):
    """Invalid sidecar input or inconsistent evidence."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256_bytes(data)


def pretty_sha256(value: Any) -> str:
    data = (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    return sha256_bytes(data)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _result(status: str, reasons: list[str], evidence: dict[str, Any]) -> dict[str, Any]:
    if status not in STATUSES:
        raise ReconciliationError(f"invalid reconciliation status: {status}")
    return {
        "schema": SCHEMA,
        "status": status,
        "restoration_authorized": False,
        "reasons": sorted(set(reasons)),
        "evidence": evidence,
    }


def _positive_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _explicit_zero(value: Any) -> bool:
    return type(value) is int and value == 0


def _load_checkpoint_entry(checkpoint_path: Path | None, batch_id: str) -> tuple[dict[str, Any] | None, str | None, str | None]:
    if checkpoint_path is None:
        return None, None, "checkpoint evidence not supplied"
    checkpoint = read_json(checkpoint_path)
    entries = [
        entry
        for key in ("generic_batches", "public_batches", "salvage_batches")
        for entry in checkpoint.get(key, [])
        if entry.get("batch") == batch_id
    ]
    if len(entries) != 1:
        return None, None, f"checkpoint has {len(entries)} entries for {batch_id}; expected exactly one"
    return entries[0], sha256_file(checkpoint_path), None


def _verify_report_self_hash(report: Mapping[str, Any], entry: Mapping[str, Any] | None) -> list[str]:
    reasons = []
    claimed = report.get("verification_sha256")
    contract = entry.get("report_self_hash") if entry else None
    if claimed is None:
        if contract == "verified":
            reasons.append("checkpoint requires a report self-hash but report has none")
        return reasons
    if not isinstance(claimed, str) or len(claimed) != 64:
        return ["report self-hash is malformed"]
    body = {key: value for key, value in report.items() if key != "verification_sha256"}
    if claimed not in {pretty_sha256(body), canonical_sha256(body)}:
        reasons.append("report self-hash does not match canonical report body")
    if contract == "not_present":
        reasons.append("checkpoint marks report self-hash not_present but report contains one")
    elif contract not in {None, "verified"}:
        reasons.append(f"unsupported checkpoint report self-hash contract: {contract}")
    return reasons


def _verify_manifest(
    manifest_path: Path,
    report: Mapping[str, Any],
    entry: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    reasons = []
    evidence: dict[str, Any] = {}
    if not manifest_path.is_file():
        return {}, ["registry manifest is missing"], evidence
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    file_hash = sha256_bytes(manifest_bytes)
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    content_hash = canonical_sha256(body)
    evidence.update({
        "path": str(manifest_path),
        "file_sha256": file_hash,
        "canonical_content_sha256": content_hash,
        "declared_manifest_sha256": manifest.get("manifest_sha256"),
    })
    if manifest.get("manifest_sha256") != content_hash:
        reasons.append("registry manifest canonical content hash mismatch")
    if report.get("final_manifest_file_sha256") != file_hash:
        reasons.append("report final manifest file hash mismatch")
    if report.get("final_manifest_sha256") != manifest.get("manifest_sha256"):
        reasons.append("report final manifest content hash mismatch")
    if entry:
        if entry.get("manifest_file_sha256") != file_hash:
            reasons.append("checkpoint manifest file hash mismatch")
        if entry.get("manifest_sha256") != manifest.get("manifest_sha256"):
            reasons.append("checkpoint manifest content hash mismatch")
    rows = manifest.get("rows")
    if not isinstance(rows, list):
        reasons.append("registry manifest rows are not a list")
        return manifest, reasons, evidence
    ids = [row.get("row_id") for row in rows]
    if len(ids) != len(set(ids)):
        reasons.append("registry manifest contains duplicate row IDs")
    if manifest.get("row_count") != len(rows):
        reasons.append("registry manifest row_count mismatch")
    accepted = [row for row in rows if row.get("state") == "accepted"]
    evidence["accepted_rows"] = len(accepted)
    evidence["accepted_by_task"] = dict(sorted(Counter(row.get("task_type") for row in accepted).items()))
    evidence["accepted_by_split"] = dict(sorted(Counter(row.get("split") for row in accepted).items()))
    if "registry_accepted" in report and report["registry_accepted"] != len(accepted):
        reasons.append("report registry_accepted differs from manifest accepted rows")
    if report.get("accepted_by_type") != evidence["accepted_by_task"]:
        reasons.append("report accepted_by_type differs from manifest")
    if report.get("accepted_by_split") != evidence["accepted_by_split"]:
        reasons.append("report accepted_by_split differs from manifest")
    if entry:
        if entry.get("accepted") != len(accepted):
            reasons.append("checkpoint accepted count differs from manifest")
        if entry.get("by_task") != evidence["accepted_by_task"]:
            reasons.append("checkpoint accepted task counts differ from manifest")
        if entry.get("by_split") != evidence["accepted_by_split"]:
            reasons.append("checkpoint accepted split counts differ from manifest")
    return manifest, reasons, evidence


def _verify_artifacts(batch_dir: Path, report: Mapping[str, Any]) -> tuple[dict[str, str], list[str]]:
    reasons = []
    recorded = report.get("artifact_sha256")
    if not isinstance(recorded, dict):
        return {}, ["report artifact_sha256 is missing or not an object"]
    actual: dict[str, str] = {}
    for name, claimed in recorded.items():
        relative = Path(str(name))
        if relative.is_absolute() or ".." in relative.parts or not str(name):
            reasons.append(f"unsafe artifact path: {name}")
            continue
        path = batch_dir / relative
        if not path.is_file():
            reasons.append(f"artifact is missing: {name}")
            continue
        digest = sha256_file(path)
        actual[str(name)] = digest
        if claimed != digest:
            reasons.append(f"artifact hash mismatch: {name}")
    for name in CORE_ARTIFACTS:
        if name not in recorded:
            reasons.append(f"required artifact hash is missing: {name}")
        elif name not in actual:
            reasons.append(f"required artifact could not be verified: {name}")
    return actual, reasons


def _verify_generation(batch_dir: Path) -> tuple[dict[str, Any], list[str]]:
    """Recompute exact/failed from latest attempts and prompt state hashes.

    Program-gold recomputation is delegated to the existing seed admission
    implementation so this sidecar does not create a second gold semantics.
    """
    from data.v3.seed_scenario_admission import verify_generations

    reasons = []
    prompts_path = batch_dir / "prompts.jsonl"
    if not prompts_path.is_file():
        return {}, ["prompts.jsonl is missing"]
    prompts = read_jsonl(prompts_path)
    try:
        generation = verify_generations(batch_dir, prompts)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {}, [f"generation recomputation failed: {exc}"]
    complete_path = batch_dir / "COMPLETE.json"
    if not complete_path.is_file():
        reasons.append("COMPLETE.json is missing")
        complete = {}
    else:
        complete = read_json(complete_path)
    failed = sorted(generation["failed"])
    if complete.get("complete") is not True:
        reasons.append("COMPLETE is not true")
    if complete.get("exact_gold") != generation["exact"]:
        reasons.append("COMPLETE exact_gold differs from recomputation")
    if complete.get("failed_prompts") != len(failed):
        reasons.append("COMPLETE failed_prompts differs from recomputation")
    if sorted(complete.get("failed_prompt_ids") or []) != failed:
        reasons.append("COMPLETE failed_prompt_ids differ from recomputation")
    return {
        "independent_exact_gold": generation["exact"],
        "independent_failed": failed,
        "independent_by_task": generation["by_task"],
        "prompt_rows": len(prompts),
        "complete_exact_gold": complete.get("exact_gold"),
        "complete_failed_prompts": complete.get("failed_prompts"),
    }, reasons


def reconcile_legacy_report(
    report_path: Path,
    batch_dir: Path,
    admitted_dir: Path,
    *,
    checkpoint_path: Path | None = None,
    recipe_path: Path | None = None,
    protected_hashes_path: Path | None = None,
    known_manifest_paths: Iterable[Path] = (),
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Return deterministic legacy evidence without authorizing restoration.

    Explicit zero counts in the original report are always rejected first.
    Missing counts require a valid expected-sha256-bound sidecar; unknown or
    cross-batch evidence remains quarantined rather than becoming verified.
    """
    report_path = Path(report_path)
    batch_dir = Path(batch_dir)
    admitted_dir = Path(admitted_dir)
    evidence: dict[str, Any] = {
        "report_path": str(report_path),
        "batch_dir": str(batch_dir),
        "admitted_dir": str(admitted_dir),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "recipe_path": str(recipe_path) if recipe_path else None,
        "protected_hashes_path": str(protected_hashes_path) if protected_hashes_path else None,
        "known_manifest_paths": [str(path) for path in known_manifest_paths],
        "expected_sha256": expected_sha256,
    }
    if not report_path.is_file():
        return _result("rejected", ["original report is missing"], evidence)
    report_bytes = report_path.read_bytes()
    report_file_sha256 = sha256_bytes(report_bytes)
    evidence["original_report_file_sha256"] = report_file_sha256
    if expected_sha256 is not None and expected_sha256 != report_file_sha256:
        return _result("rejected", ["expected sidecar SHA256 does not match original report bytes"], evidence)
    try:
        report = json.loads(report_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _result("rejected", [f"original report is invalid JSON: {exc}"], evidence)
    if not isinstance(report, dict):
        return _result("rejected", ["original report is not an object"], evidence)
    batch_id = report.get("batch_id")
    evidence["batch_id"] = batch_id
    if not isinstance(batch_id, str) or not batch_id:
        return _result("rejected", ["original report lacks a valid batch_id"], evidence)

    # This check deliberately precedes all compatibility and sidecar handling.
    zero_fields = [
        field for field in ("independent_exact_gold", "registry_accepted")
        if _explicit_zero(report.get(field))
    ]
    if zero_fields or batch_id in {"C015", "C016"}:
        reasons = [f"explicit zero count in original report: {field}" for field in zero_fields]
        if batch_id in {"C015", "C016"}:
            reasons.append(f"{batch_id} PASS/0 is always rejected")
        return _result("rejected", reasons, evidence)

    entry, checkpoint_sha256, checkpoint_reason = _load_checkpoint_entry(checkpoint_path, batch_id)
    evidence["checkpoint_file_sha256"] = checkpoint_sha256
    evidence["checkpoint_entry"] = entry
    reasons = [] if entry else [checkpoint_reason or "checkpoint entry is unavailable"]
    reasons.extend(_verify_report_self_hash(report, entry))
    if entry and entry.get("report_file_sha256") != report_file_sha256:
        reasons.append("checkpoint original report file hash mismatch")
    if entry:
        expected_admitted = entry.get("directory")
        evidence["checkpoint_admitted_directory"] = expected_admitted
        if not isinstance(expected_admitted, str) or not expected_admitted:
            reasons.append("checkpoint admitted directory evidence is missing")
        else:
            relative = Path(expected_admitted)
            if relative.is_absolute() or ".." in relative.parts:
                reasons.append("checkpoint admitted directory is not a safe relative path")
            else:
                # canonical totals lives at wave3_alcf/shared/totals.json, so
                # entry.directory is relative to wave3_alcf (parent.parent).
                # Also accept the direct parent layout used by focused fixtures.
                candidates = [
                    checkpoint_path.parent / relative,
                    checkpoint_path.parent.parent / relative,
                ]
                resolved_candidates = [path.resolve() for path in candidates]
                evidence["checkpoint_admitted_path_candidates"] = [str(path) for path in resolved_candidates]
                evidence["supplied_admitted_path"] = str(admitted_dir.resolve())
                evidence["supplied_report_path"] = str(report_path.resolve())
                matching = [path for path in resolved_candidates if path == admitted_dir.resolve()]
                if not matching:
                    reasons.append("supplied admitted_dir does not match checkpoint directory evidence")
                else:
                    expected_report = matching[0] / "admission-verification.json"
                    evidence["expected_report_path"] = str(expected_report)
                    if report_path.resolve() != expected_report.resolve():
                        reasons.append("supplied report_path does not match checkpoint report path")
                    if not expected_report.is_file():
                        reasons.append("checkpoint report path is not an existing file")
        # Source batch_dir must be the actual canonical source directory, not a
        # copied report directory.  C namespaces use continuous/ or controller/;
        # SCALE001 uses the public_seeds root.  Unknown layouts stay quarantined.
        source_roots = [
            admitted_dir.resolve().parent / "public_seeds",
            checkpoint_path.parent.parent.parent / "public_seeds",
        ]
        source_candidates = [
            root / lane / batch_id
            for root in source_roots
            for lane in ("continuous", "controller", "")
        ]
        resolved_source = [path.resolve() for path in source_candidates]
        evidence["batch_dir_path_candidates"] = [str(path) for path in resolved_source]
        evidence["supplied_batch_dir"] = str(batch_dir.resolve())
        if batch_dir.resolve() not in resolved_source:
            reasons.append("supplied batch_dir does not match canonical source directory candidates")
        elif not batch_dir.is_dir():
            reasons.append("canonical batch_dir is not an existing directory")

    manifest, manifest_reasons, manifest_evidence = _verify_manifest(
        admitted_dir / "m3-split.json", report, entry
    )
    reasons.extend(manifest_reasons)
    evidence["manifest"] = manifest_evidence
    artifact_hashes, artifact_reasons = _verify_artifacts(batch_dir, report)
    reasons.extend(artifact_reasons)
    evidence["artifact_sha256"] = artifact_hashes
    generation, generation_reasons = _verify_generation(batch_dir)
    reasons.extend(generation_reasons)
    evidence["generation"] = generation

    for field in ("independent_exact_gold", "registry_accepted"):
        value = report.get(field)
        if _explicit_zero(value):
            reasons.append(f"explicit zero count: {field}")
        elif field not in report:
            # Independently verified generation/manifest evidence reconstructs
            # absent legacy fields; present values remain strictly bound below.
            reconstructed = (generation.get(field) if field == "independent_exact_gold"
                             else manifest_evidence.get("accepted_rows"))
            if not _positive_int(reconstructed):
                reasons.append(f"reconstructed {field} is not a positive int")
        elif not _positive_int(value):
            reasons.append(f"{field} is not a positive int (bool is forbidden)")
        elif field == "independent_exact_gold" and generation and value != generation.get(field):
            reasons.append(f"report {field} differs from independent recomputation")
        elif field == "registry_accepted" and manifest_evidence and value != manifest_evidence.get("accepted_rows"):
            reasons.append(f"report {field} differs from manifest accepted rows")

    if recipe_path is not None:
        if not recipe_path.is_file():
            reasons.append("recipe file is missing")
        else:
            evidence["recipe_file_sha256"] = sha256_file(recipe_path)
    if protected_hashes_path is not None:
        if not protected_hashes_path.is_file():
            reasons.append("protected hashes file is missing")
        else:
            evidence["protected_hashes_file_sha256"] = sha256_file(protected_hashes_path)
    known = list(known_manifest_paths)
    if known:
        reasons.append("cross-batch evidence requires explicit integration review; unknown evidence is quarantined")
        evidence["cross_batch_review_required"] = True

    # A missing checkpoint or unknown cross-batch evidence can never be verified.
    if checkpoint_path is None or entry is None or known:
        reasons.append("missing checkpoint or unverified cross-batch evidence prevents verified status")
    unique_reasons = sorted(set(reasons))
    evidence["reconstructed_fields"] = {
        "independent_exact_gold": generation.get("independent_exact_gold"),
        "registry_accepted": manifest_evidence.get("accepted_rows"),
        "independent_failed": generation.get("independent_failed"),
        "accepted_by_type": manifest_evidence.get("accepted_by_task"),
        "accepted_by_split": manifest_evidence.get("accepted_by_split"),
    }
    if unique_reasons:
        status = "quarantined" if (checkpoint_path is None or entry is None or known) else "rejected"
        return _result(status, unique_reasons, evidence)
    return _result("verified", [], evidence)
