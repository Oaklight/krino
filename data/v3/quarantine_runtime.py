"""Hash-bound historical quarantine transitions; never authorizes production restore.

The normal path is unchanged. A caller must pin a runtime registry by SHA-256.
That registry embeds the exact candidate, separate approval, and migration receipt;
original artifacts and covered mutable-state entries are verified on every load.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import fcntl
import hashlib
import json
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Mapping

CANDIDATE_SCHEMA = "krino.v3.restoration_quarantine/v1"
APPROVAL_SCHEMA = "krino.v3.restoration_approval/v1"
RECEIPT_SCHEMA = "krino.v3.restoration_migration_receipt/v1"
REGISTRY_SCHEMA = "krino.v3.quarantine_runtime_registry/v1"
HEX256 = re.compile(r"[0-9a-f]{64}")
COVERED_BATCH_IDS = frozenset({"C015", "C016", "C017"})


class QuarantineError(ValueError):
    """Evidence, approval, state, or path binding is invalid."""


class MigrationCommittedCleanupError(QuarantineError):
    """All outputs committed, but temporary cleanup or final verification failed."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def pretty_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()


def canonical_sha256(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def pretty_sha256(value: Any) -> str:
    return sha256_bytes(pretty_bytes(value))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _same_file(left: Path, right: Path) -> bool:
    _regular_file(left)
    _regular_file(right)
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except OSError as exc:
        raise QuarantineError(f"path alias cannot be resolved: {left} != {right}") from exc


def _regular_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise QuarantineError(f"required regular file is missing or is a symlink: {path}")
    return path


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not HEX256.fullmatch(value):
        raise QuarantineError(f"invalid SHA-256 for {label}")
    return value


def _document(path: Path, schema: str, expected_sha256: str) -> tuple[dict[str, Any], str]:
    _regular_file(path)
    raw = path.read_bytes()
    actual = sha256_bytes(raw)
    if actual != _digest(expected_sha256, str(path)):
        raise QuarantineError(f"document hash mismatch: {path}")
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema") != schema:
        raise QuarantineError(f"unsupported document schema: {path}")
    if pretty_sha256(value) != actual:
        raise QuarantineError(f"document must use canonical pretty JSON bytes: {path}")
    claimed = value.get("content_sha256")
    body = {key: item for key, item in value.items() if key != "content_sha256"}
    if claimed != canonical_sha256(body):
        raise QuarantineError(f"document content hash mismatch: {path}")
    return value, actual


def _tree(root: Path) -> dict[str, str]:
    _regular_directory(root)
    result: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise QuarantineError(f"symlink in immutable evidence is forbidden: {path}")
        if path.is_file():
            if len(result) >= 10000:
                raise QuarantineError(f"too many evidence files: {root}")
            result[str(relative)] = sha256_file(path)
    return result


def _regular_directory(path: Path) -> Path:
    if path.is_symlink() or not path.is_dir():
        raise QuarantineError(f"required regular directory is missing or is a symlink: {path}")
    return path


def _verify_zero_exact(batch: str, batch_dir: Path, evidence: Mapping[str, Any]) -> None:
    from data.v3.seeds.verify import verify_generations
    from data.v3.seed_scenario_admission import verify_generations as verify_admission

    if batch_dir.name != batch:
        raise QuarantineError(f"source directory/batch identity mismatch: {batch_dir} != {batch}")
    build = read_json(_regular_file(batch_dir / "build_report.json"))
    if build.get("round") != batch or build.get("namespace") != batch:
        raise QuarantineError(f"build report/batch identity mismatch: {batch}")
    prompts = read_jsonl(batch_dir / "prompts.jsonl")
    rows = read_jsonl(batch_dir / "generations.jsonl")
    prompt_ids = {str(row["prompt_id"]) for row in prompts}
    if not prompt_ids or len(prompt_ids) != len(prompts):
        raise QuarantineError(f"prompt IDs are missing or duplicated: {batch_dir}")
    first = verify_generations(prompts, rows)
    second = verify_admission(batch_dir, prompts)
    if first["exact_ids"] or second["exact"] != 0:
        raise QuarantineError(f"covered batch is not independently zero exact: {batch_dir}")
    if first["failed_ids"] != prompt_ids or set(second["failed"]) != prompt_ids:
        raise QuarantineError(f"not every covered prompt is independently failed: {batch_dir}")
    latest = first["latest"]
    statuses: dict[str, int] = {}
    for row in latest.values():
        status = str(row.get("status"))
        statuses[status] = statuses.get(status, 0) + 1
    expected = {
        "prompt_rows": len(prompts), "generation_rows": len(rows),
        "latest_attempt_status_counts": dict(sorted(statuses.items())),
        "producer_verifier_exact": 0, "admission_verifier_exact": 0,
        "independent_failed": len(prompt_ids),
    }
    prompt_hash = hashlib.sha256("\n".join(sorted(prompt_ids)).encode()).hexdigest()
    if build.get("prompt_ids_sha256") != prompt_hash:
        raise QuarantineError(f"build report prompt-set hash mismatch: {batch}")
    expected["prompt_ids_sha256"] = prompt_hash
    complete_path = batch_dir / "COMPLETE.json"
    if complete_path.is_file():
        complete = read_json(complete_path)
        if (complete.get("complete") is not True or complete.get("prompt_total") != len(prompts)
                or complete.get("exact_gold") != 0 or complete.get("failed_prompts") != len(prompt_ids)
                or not isinstance(complete.get("failed_prompt_ids"), list)
                or set(complete["failed_prompt_ids"]) != prompt_ids
                or len(complete["failed_prompt_ids"]) != len(prompt_ids)):
            raise QuarantineError(f"COMPLETE contradicts independent zero-exact evidence: {batch}")
    generation_report_path = batch_dir / "generation_report.json"
    if generation_report_path.is_file():
        generation_report = read_json(generation_report_path)
        attempts = {}
        for row in rows:
            prompt_id = str(row.get("prompt_id") or "")
            attempts[prompt_id] = attempts.get(prompt_id, 0) + 1
        max_attempts = generation_report.get("max_attempts")
        attempted_ids = {str(row.get("prompt_id") or "") for row in latest.values()}
        for field, expected_count in (("prompt_total", len(prompts)), ("exact_gold", 0),
                                      ("attempted_prompts", len(attempted_ids))):
            value = generation_report.get(field)
            if type(value) is not int or value != expected_count:
                raise QuarantineError(f"generation report invalid {field}: {batch}")
        if "pending_after_run" in generation_report:
            if type(max_attempts) is not int or max_attempts <= 0:
                raise QuarantineError(f"generation report pending count is not independently reconstructable: {batch}")
            expected_pending = sum(1 for prompt_id in prompt_ids if attempts.get(prompt_id, 0) < max_attempts)
            pending_value = generation_report["pending_after_run"]
            if type(pending_value) is not int or pending_value != expected_pending:
                raise QuarantineError(f"generation report pending count contradicts independent evidence: {batch}")
        expected_tasks = {}
        expected_sources = {}
        prompt_by_id = {str(row["prompt_id"]): row for row in prompts}
        for prompt_id in attempted_ids:
            prompt = prompt_by_id[prompt_id]
            task = prompt["task"]
            source = str(prompt.get("source_name") or "unknown")
            expected_tasks[task] = expected_tasks.get(task, 0) + 1
            expected_sources[source] = expected_sources.get(source, 0) + 1
        by_task = generation_report.get("by_task") or {}
        by_source = generation_report.get("by_source") or {}
        if (not isinstance(by_task, dict) or not isinstance(by_source, dict)
                or any(not isinstance(value, dict) or set(value) != {"n", "exact"}
                       or type(value["n"]) is not int or type(value["exact"]) is not int
                       for value in (*by_task.values(), *by_source.values()))
                or {task: value["n"] for task, value in by_task.items()} != expected_tasks
                or any(value["exact"] != 0 for value in by_task.values())
                or {source: value["n"] for source, value in by_source.items()} != expected_sources
                or any(value["exact"] != 0 for value in by_source.values())):
            raise QuarantineError(f"generation report task/source counts contradict independent evidence: {batch}")
        failed_ids = generation_report.get("failed_prompt_ids")
        if failed_ids is not None and (not isinstance(failed_ids, list) or set(failed_ids) != prompt_ids):
            raise QuarantineError(f"generation report failed IDs contradict independent evidence: {batch}")
    for key, value in expected.items():
        if key == "prompt_ids_sha256":
            continue
        actual = evidence.get(key)
        # Canonical JSON bytes distinguish exact types (bool/float vs int).
        if actual != value or canonical_bytes(actual) != canonical_bytes(value):
            raise QuarantineError(f"zero-exact evidence mismatch for {batch_dir}: {key}")
    if evidence.get("prompt_ids_sha256") not in (None, prompt_hash):
        raise QuarantineError(f"candidate prompt-set hash mismatch: {batch}")


def _verify_zero_report_bindings(batch: str, batch_dir: Path, report_path: Path, report: Mapping[str, Any], manifest_path: Path | None = None) -> None:
    from data.v3 import registry as registry_module
    from data.v3.seed_scenario_admission import CORE_REPORT_ARTIFACTS, verify_artifacts

    current = verify_artifacts(batch_dir)
    recorded = report.get("artifact_sha256")
    if not isinstance(recorded, dict) or any(name not in recorded for name in CORE_REPORT_ARTIFACTS):
        raise QuarantineError(f"covered report lacks core artifact bindings: {batch}")
    for name, claimed in recorded.items():
        if current.get(name) != claimed:
            raise QuarantineError(f"covered report artifact binding mismatch: {batch}:{name}")
    manifest_path = manifest_path or report_path.parent / "m3-split.json"
    manifest = read_json(_regular_file(manifest_path))
    errors = registry_module.verify_manifest(manifest)
    if errors:
        raise QuarantineError(f"covered registry manifest is invalid: {batch}:{errors}")
    if manifest.get("batch_id") != batch:
        raise QuarantineError(f"registry manifest/batch identity mismatch: {batch}")
    prompt_ids = {str(row["prompt_id"]) for row in read_jsonl(batch_dir / "prompts.jsonl")}
    manifest_ids = [row.get("row_id") for row in manifest["rows"]]
    if (any(not isinstance(value, str) for value in manifest_ids)
            or len(manifest_ids) != len(set(manifest_ids)) or not set(manifest_ids) <= prompt_ids):
        raise QuarantineError(f"registry manifest rows do not match covered source prompts: {batch}")
    if any(row.get("state") not in {"rejected", "quarantined"} for row in manifest["rows"]):
        raise QuarantineError(f"covered final registry contains accepted or unresolved rows: {batch}")
    if manifest["rows"]:
        from data.v3.seed_scenario_admission import recompute_gold, to_typed_question
        from data.intake.normalize import norm_sha256
        prompt_by_id = {str(row["prompt_id"]): row for row in read_jsonl(batch_dir / "prompts.jsonl")}
        for row in manifest["rows"]:
            prompt = prompt_by_id[row["row_id"]]
            typed = to_typed_question(prompt, recompute_gold(prompt)).to_dict()
            typed["id"] = row["row_id"]
            typed["task_type"] = prompt["task"]
            expected_content = norm_sha256(typed)
            if (row.get("content_sha256") != expected_content
                    or row.get("task_type") != prompt["task"]
                    or row.get("source_id") != f"seed:{prompt.get('source_name') or 'unknown'}"):
                raise QuarantineError(f"registry manifest row content/task/source mismatch: {batch}:{row['row_id']}")
    accepted = [row for row in manifest["rows"] if row.get("state") == "accepted"]
    if accepted or report.get("registry_accepted") != 0:
        raise QuarantineError(f"covered registry contains accepted rows: {batch}")
    if (report.get("final_manifest_sha256") != manifest.get("manifest_sha256")
            or report.get("final_manifest_file_sha256") != sha256_file(manifest_path)):
        raise QuarantineError(f"covered report/registry hash binding mismatch: {batch}")
    if report.get("accepted_by_type") not in ({}, None) or report.get("accepted_by_split") not in ({}, None):
        raise QuarantineError(f"covered zero report has nonzero accepted strata: {batch}")
    independent_failed = report.get("independent_failed")
    if (not isinstance(independent_failed, list)
            or any(not isinstance(value, str) for value in independent_failed)
            or len(independent_failed) != len(set(independent_failed))
            or set(independent_failed) != prompt_ids):
        raise QuarantineError(f"covered report independent_failed IDs mismatch: {batch}")
    claimed_self = report.get("verification_sha256")
    if claimed_self is not None:
        body = {key: value for key, value in report.items() if key != "verification_sha256"}
        if claimed_self != pretty_sha256(body):
            raise QuarantineError(f"covered report self-hash mismatch: {batch}")


def _verify_candidate_state_write_safety(
    entries: Any, producer_state: Path, worker_state: Path, admission_root: Path,
) -> None:
    """Reject state/lock paths in evidence before reading mutable evidence trees."""
    if not isinstance(entries, list):
        raise QuarantineError("candidate batches must be a list")
    evidence_roots: list[Path] = []
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("batch_id"), str):
            raise QuarantineError("invalid candidate batch entry")
        batch = entry["batch_id"]
        evidence = entry.get("evidence")
        if not isinstance(evidence, dict):
            raise QuarantineError(f"candidate evidence is missing for {batch}")
        batch_value = evidence.get("batch_dir")
        if not isinstance(batch_value, str) or not Path(batch_value).is_absolute():
            raise QuarantineError(f"candidate batch directory must be absolute: {batch}")
        evidence_roots.append(Path(batch_value).resolve())
        report_value = evidence.get("report_path")
        if report_value is not None:
            if not isinstance(report_value, str) or not Path(report_value).is_absolute():
                raise QuarantineError(f"invalid original report path for {batch}")
            evidence_roots.append(Path(report_value).resolve().parent)
        evidence_roots.append((admission_root / f"{batch}-admitted").resolve())
    write_paths = (
        producer_state, worker_state, producer_state.parent / "producer.lock",
        admission_root / "persistent-admission-worker.lock",
        admission_root / "persistent-admission-stage.lock",
    )
    for path in write_paths:
        resolved = path.resolve()
        if any(resolved == root or root in resolved.parents for root in evidence_roots):
            raise QuarantineError(f"mutable state or migration lock is inside immutable evidence tree: {path}")


def verify_candidate_data(candidate: Mapping[str, Any]) -> None:
    if (candidate.get("schema") != CANDIDATE_SCHEMA or candidate.get("status") != "quarantined"
            or candidate.get("restoration_authorized") is not False
            or candidate.get("production_restore_authorized") is not False
            or type(candidate.get("apply_authorized")) is not bool):
        raise QuarantineError("invalid quarantine candidate status or authorization flags")
    claimed = candidate.get("content_sha256")
    body = {key: value for key, value in candidate.items() if key != "content_sha256"}
    if claimed != canonical_sha256(body):
        raise QuarantineError("candidate content hash mismatch")
    entries = candidate.get("batches")
    if not isinstance(entries, list) or not entries:
        raise QuarantineError("candidate has no covered batches")
    worker_state_value = candidate.get("worker_state")
    if not isinstance(worker_state_value, dict) or not isinstance(worker_state_value.get("path"), str):
        raise QuarantineError("candidate worker state path is required to pin the admission root")
    worker_state_path = Path(worker_state_value["path"])
    if not worker_state_path.is_absolute():
        raise QuarantineError("candidate worker state path must be absolute")
    worker_root_value = worker_state_value.get("worker_root")
    if not isinstance(worker_root_value, str) or not worker_root_value:
        raise QuarantineError("candidate worker_root is required")
    admission_root = Path(worker_root_value)
    if not admission_root.is_absolute():
        raise QuarantineError("candidate worker_root must be absolute")
    producer_state_value = candidate.get("producer_state")
    if not isinstance(producer_state_value, dict) or not isinstance(producer_state_value.get("path"), str):
        raise QuarantineError("candidate producer state path is required to pin the source root")
    producer_state_path = Path(producer_state_value["path"])
    if not producer_state_path.is_absolute():
        raise QuarantineError("candidate producer state path must be absolute")
    lane_roots_value = producer_state_value.get("lane_roots")
    if not isinstance(lane_roots_value, dict) or set(lane_roots_value) != {"continuous", "controller"}:
        raise QuarantineError("candidate producer lane_roots must pin continuous and controller")
    lane_roots = {}
    for lane, value in lane_roots_value.items():
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise QuarantineError(f"candidate producer {lane} root must be absolute")
        root_path = Path(value)
        if root_path.is_symlink() or not root_path.is_dir():
            raise QuarantineError(f"candidate producer {lane} root must be a real non-symlink directory")
        lane_roots[lane] = root_path
    if lane_roots["continuous"].resolve() == lane_roots["controller"].resolve():
        raise QuarantineError("candidate producer continuous and controller roots must be distinct")
    producer_state_file = Path(producer_state_value["path"])
    _verify_candidate_state_write_safety(
        entries, producer_state_file, worker_state_path, admission_root,
    )
    if (producer_state_file.name != "producer-state.json"
            or producer_state_file.parent.resolve() not in {root.resolve() for root in lane_roots.values()}):
        raise QuarantineError("producer state must be exactly producer-state.json in a pinned lane root")
    if producer_state_file.is_symlink():
        raise QuarantineError("producer state path must not be a symlink")
    seen: set[str] = set()
    if {entry.get("batch_id") for entry in entries if isinstance(entry, dict)} - COVERED_BATCH_IDS:
        raise QuarantineError("only reviewed C015/C016/C017 batches are eligible for quarantine")
    for entry in entries:
        if not isinstance(entry, dict):
            raise QuarantineError("candidate batch entry must be an object")
        batch = entry.get("batch_id")
        if (not isinstance(batch, str) or batch not in COVERED_BATCH_IDS
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", batch) or batch in seen):
            raise QuarantineError(f"invalid, duplicate, or unreviewed candidate batch ID: {batch!r}")
        seen.add(batch)
        if entry.get("reason") != "zero_exact_generation":
            raise QuarantineError(f"unsupported quarantine reason for {batch}")
        evidence = entry.get("evidence")
        if not isinstance(evidence, dict):
            raise QuarantineError(f"candidate evidence is missing for {batch}")
        batch_dir = Path(str(evidence.get("batch_dir") or ""))
        if not batch_dir.is_absolute():
            raise QuarantineError(f"candidate batch directory must be absolute: {batch}")
        expected_sources = [root / batch for root in lane_roots.values()]
        if batch_dir.resolve() not in [path.resolve() for path in expected_sources]:
            raise QuarantineError(f"source directory is not a pinned producer lane: {batch}")
        # Do not mutate the candidate during verification: its embedded bytes
        # must remain identical to the hash-pinned original document.
        # A controller state file may cover immutable batches from either pinned
        # lane; the batch path and complete state transition remain bound below.
        if _tree(batch_dir) != evidence.get("batch_artifacts_sha256"):
            raise QuarantineError(f"original batch artifact tree mismatch: {batch}")
        _verify_zero_exact(batch, batch_dir, evidence)
        report_value = evidence.get("report_path")
        complete = batch_dir / "COMPLETE.json"
        canonical_report = admission_root / f"{batch}-admitted" / "admission-verification.json"
        if report_value is None:
            if complete.exists():
                raise QuarantineError(f"zero COMPLETE without an explicitly reviewed report: {batch}")
            if canonical_report.exists() or canonical_report.is_symlink():
                raise QuarantineError(f"no-report candidate conflicts with canonical admission report: {batch}")
            if (batch_dir / "admission_manifest.json").exists() or (batch_dir / "admission" / "manifest.json").exists():
                raise QuarantineError(f"no-report candidate conflicts with local admission manifest: {batch}")
        else:
            report_path = Path(str(report_value))
            if not report_path.is_absolute() or report_path.name != "admission-verification.json":
                raise QuarantineError(f"invalid original report path for {batch}")
            _regular_file(report_path)
            canonical_report = admission_root / f"{batch}-admitted" / "admission-verification.json"
            _regular_file(canonical_report)
            if not _same_file(report_path, canonical_report):
                raise QuarantineError(f"report copy/path substitution is forbidden: {batch}")
            canonical_tree = evidence.get("canonical_report_dir_artifacts_sha256")
            if canonical_tree is None:
                canonical_tree = evidence.get("report_dir_artifacts_sha256")
            if _tree(canonical_report.parent) != canonical_tree:
                raise QuarantineError(f"canonical report directory tree mismatch for alias: {batch}")
            if sha256_file(report_path) != _digest(evidence.get("report_sha256"), "report"):
                raise QuarantineError(f"original report hash mismatch: {batch}")
            if sha256_file(canonical_report) != evidence.get("report_sha256"):
                raise QuarantineError(f"canonical original report hash mismatch: {batch}")
            if _tree(report_path.parent) != evidence.get("report_dir_artifacts_sha256"):
                raise QuarantineError(f"original report directory tree mismatch: {batch}")
            if report_path.resolve() == canonical_report.resolve() and report_path.parent.name != f"{batch}-admitted":
                raise QuarantineError(f"covered report directory identity mismatch: {batch}")
            report = read_json(report_path)
            if report.get("schema") != "krino.v3.seed_scenario_admission/v1":
                raise QuarantineError(f"covered original report schema is unsupported: {batch}")
            if (report.get("batch_id") != batch or report.get("verification") != "PASS"
                    or type(report.get("registry_accepted")) is not int
                    or type(report.get("independent_exact_gold")) is not int
                    or report["registry_accepted"] != 0 or report["independent_exact_gold"] != 0):
                raise QuarantineError(f"covered original report is not explicit PASS/0: {batch}")
            if not complete.is_file():
                raise QuarantineError(f"covered PASS/0 report lacks its original COMPLETE: {batch}")
            manifest_value = evidence.get("registry_manifest_path")
            canonical_manifest = canonical_report.parent / "m3-split.json"
            manifest_path = Path(str(manifest_value)) if manifest_value else canonical_manifest
            if not manifest_path.is_absolute():
                raise QuarantineError(f"registry manifest path must be absolute: {batch}")
            if not _same_file(manifest_path, canonical_manifest):
                raise QuarantineError(f"registry manifest is not canonical report-directory evidence: {batch}")
            _verify_zero_report_bindings(batch, batch_dir, report_path, report, canonical_manifest)
        producer_before = entry["producer_transition"].get("before") or {}
        producer_after = entry["producer_transition"].get("after") or {}
        # Covered-row transforms are explicit allowlists, not denylists. Every
        # other historical field, including unknown future audit fields, is kept.
        producer_mutable = {
            "status", "terminal", "admitted", "quarantined", "pid", "failure_category",
            "invalidated_admission_fields", "invalidated_admission",
            "quarantine_candidate_sha256", "quarantine_approval_sha256",
        }
        if Path(str(producer_before.get("dir") or "")).resolve() != batch_dir.resolve():
            raise QuarantineError(f"candidate producer/source directory mismatch: {batch}")
        for key in ("round", "namespace", "dir"):
            if producer_after.get(key) != producer_before.get(key):
                raise QuarantineError(f"covered producer identity field changed: {batch}:{key}")
        if producer_before.get("round") != batch or producer_before.get("namespace") != batch:
            raise QuarantineError(f"covered producer row/batch identity mismatch: {batch}")
        worker_before_row = entry["worker_transition"].get("before") or {}
        worker_after_row = entry["worker_transition"].get("after") or {}
        worker_mutable = {
            "status", "error", "registry_accepted", "independent_exact_gold", "exact_gold",
            "independent_failed", "failed_prompts", "by_task", "accepted_by_type", "accepted_by_split",
            "final_manifest_sha256", "quarantine_candidate_sha256", "quarantine_approval_sha256",
        }
        for row in (worker_before_row, worker_after_row):
            if row and row.get("batch") != batch:
                raise QuarantineError(f"covered worker row/map identity mismatch: {batch}")
        if worker_after_row:
            expected_report = evidence.get("report_path")
            actual_report = worker_after_row.get("report")
            if expected_report is None:
                if actual_report is not None:
                    raise QuarantineError(f"covered no-report worker after-state names a report: {batch}")
            elif actual_report is None or not _same_file(Path(str(actual_report)), Path(str(expected_report))):
                raise QuarantineError(f"covered worker after-state report binding mismatch: {batch}")
            for field in ("registry_accepted", "independent_exact_gold", "exact_gold"):
                if field in worker_after_row and (
                        type(worker_after_row[field]) is not int or worker_after_row[field] != 0):
                    raise QuarantineError(f"covered worker after-state has contradictory {field}: {batch}")
                if field in worker_after_row and field not in worker_before_row and worker_after_row[field] != 0:
                    raise QuarantineError(f"covered worker after-state adds unbound {field}: {batch}")
            prompt_total = len(read_jsonl(batch_dir / "prompts.jsonl"))
            generation_rows = len(read_jsonl(batch_dir / "generations.jsonl"))
            for field, expected_count in (("prompt_total", prompt_total), ("generation_rows", generation_rows)):
                if field in worker_after_row and (
                        type(worker_after_row[field]) is not int or worker_after_row[field] != expected_count):
                    raise QuarantineError(f"covered worker factual count mismatch: {batch}:{field}")
            if "failed_prompts" in worker_after_row and (
                    type(worker_after_row["failed_prompts"]) is not int
                    or worker_after_row["failed_prompts"] != evidence.get("independent_failed")):
                raise QuarantineError(f"covered worker failed count mismatch: {batch}")
            if worker_after_row.get("by_task") not in (None, {}) or worker_after_row.get("accepted_by_type") not in (None, {}):
                raise QuarantineError(f"covered worker after-state has nonzero task accounting: {batch}")
            if worker_after_row.get("accepted_by_split") not in (None, {}):
                raise QuarantineError(f"covered worker after-state has nonzero split accounting: {batch}")
            expected_failed = evidence.get("independent_failed")
            if type(expected_failed) is int:
                failed_value = worker_after_row.get("independent_failed")
                if failed_value is not None and (type(failed_value) is not int or failed_value != expected_failed):
                    raise QuarantineError(f"covered worker after-state failed count mismatch: {batch}")
            else:
                failed_ids = set(worker_after_row.get("independent_failed") or [])
                prompt_ids = {str(row["prompt_id"]) for row in read_jsonl(batch_dir / "prompts.jsonl")}
                if failed_ids != prompt_ids:
                    raise QuarantineError(f"covered worker after-state failed IDs mismatch: {batch}")
            if "final_manifest_sha256" in worker_after_row:
                manifest_path = Path(str(evidence.get("registry_manifest_path") or (Path(str(expected_report)).parent / "m3-split.json")))
                if worker_after_row["final_manifest_sha256"] != read_json(manifest_path).get("manifest_sha256"):
                    raise QuarantineError(f"covered worker after-state manifest hash mismatch: {batch}")
        for key in set(worker_before_row) | set(worker_after_row):
            if key not in worker_mutable and (key not in worker_after_row or worker_after_row[key] != worker_before_row.get(key)):
                raise QuarantineError(f"covered worker historical field removed or changed: {batch}:{key}")
        if set(worker_after_row) - set(worker_before_row) - worker_mutable:
            raise QuarantineError(f"covered worker adds unreviewed historical fields: {batch}")
        if producer_after:
            build = read_json(batch_dir / "build_report.json")
            if producer_after.get("prompt_ids_sha256") != build.get("prompt_ids_sha256"):
                raise QuarantineError(f"covered producer after-state prompt hash mismatch: {batch}")
            invalidated_fields = producer_after.get("invalidated_admission_fields")
            if invalidated_fields is not None:
                if (not isinstance(invalidated_fields, list)
                        or any(not isinstance(key, str) or key not in producer_before for key in invalidated_fields)
                        or len(invalidated_fields) != len(set(invalidated_fields))):
                    raise QuarantineError(f"covered producer invalidated admission fields are invalid: {batch}")
            for field in ("exact_gold", "registry_accepted", "independent_exact_gold"):
                if field in producer_after and (
                        type(producer_after[field]) is not int or producer_after[field] != 0):
                    raise QuarantineError(f"covered producer after-state has contradictory {field}: {batch}")
            by_task = producer_after.get("by_task")
            if by_task is not None:
                if not isinstance(by_task, dict) or any(type(value) is not int for value in by_task.values()):
                    raise QuarantineError(f"covered producer after-state by_task must be an integer mapping: {batch}")
                if any(by_task.values()):
                    raise QuarantineError(f"covered producer after-state has nonzero task accounting: {batch}")
            for field in ("failed_prompts", "admission_verification_sha256", "registry_manifest_sha256",
                          "admission_manifest_sha256", "admission_manifest_content_sha256", "admitted_at"):
                if field in producer_after and producer_after[field] != producer_before.get(field):
                    raise QuarantineError(f"covered producer after-state changes historical {field}: {batch}")
            expected_report_value = evidence.get("report_path")
            expected_report_path = Path(str(expected_report_value)) if expected_report_value else None
            if "admission_verification_sha256" in producer_after:
                claimed_hash = producer_after["admission_verification_sha256"]
                if expected_report_path is None:
                    if claimed_hash is not None:
                        raise QuarantineError(f"covered no-report producer has admission report hash: {batch}")
                elif claimed_hash != sha256_file(_regular_file(expected_report_path)):
                    raise QuarantineError(f"covered producer admission report hash is not original evidence: {batch}")
            canonical_manifest_value = evidence.get("registry_manifest_path")
            canonical_manifest_path = (Path(str(canonical_manifest_value)) if canonical_manifest_value
                                       else (expected_report_path.parent / "m3-split.json" if expected_report_path else None))
            if "registry_manifest_sha256" in producer_after:
                claimed_hash = producer_after["registry_manifest_sha256"]
                if canonical_manifest_path is None:
                    if claimed_hash is not None:
                        raise QuarantineError(f"covered no-manifest producer has registry manifest hash: {batch}")
                else:
                    canonical_manifest = read_json(_regular_file(canonical_manifest_path))
                    if claimed_hash != canonical_manifest.get("manifest_sha256"):
                        raise QuarantineError(f"covered producer registry manifest hash is not original evidence: {batch}")
            local_manifest_path = batch_dir / "admission" / "manifest.json"
            if "admission_manifest_sha256" in producer_after:
                claimed_hash = producer_after["admission_manifest_sha256"]
                if claimed_hash is not None and (not local_manifest_path.is_file() or claimed_hash != sha256_file(local_manifest_path)):
                    raise QuarantineError(f"covered producer local manifest hash is not original evidence: {batch}")
            if "admission_manifest_content_sha256" in producer_after:
                claimed_hash = producer_after["admission_manifest_content_sha256"]
                if claimed_hash is not None:
                    local_manifest = read_json(_regular_file(local_manifest_path))
                    if claimed_hash not in {local_manifest.get("content_sha256"), local_manifest.get("manifest_sha256")}:
                        raise QuarantineError(f"covered producer local manifest content hash is not original evidence: {batch}")
            if "failed_prompts" in producer_after and (
                    type(producer_after["failed_prompts"]) is not int
                    or producer_after["failed_prompts"] != evidence.get("independent_failed")):
                raise QuarantineError(f"covered producer after-state failed count mismatch: {batch}")
            actual_report = producer_after.get("admission_report_path")
            expected_report = evidence.get("report_path")
            if expected_report is None:
                if actual_report is not None:
                    raise QuarantineError(f"covered no-report producer after-state names a report: {batch}")
            elif actual_report is None or not _same_file(Path(str(actual_report)), Path(str(expected_report))):
                raise QuarantineError(f"covered producer after-state report binding mismatch: {batch}")
        for key in set(producer_before) | set(producer_after):
            if key not in producer_mutable and (key not in producer_after or producer_after[key] != producer_before.get(key)):
                raise QuarantineError(f"covered producer historical field removed or changed: {batch}:{key}")
        if set(producer_after) - set(producer_before) - producer_mutable:
            raise QuarantineError(f"covered producer adds unreviewed historical fields: {batch}")
        for lane in ("producer_transition", "worker_transition"):
            transition = entry.get(lane)
            if not isinstance(transition, dict) or not isinstance(transition.get("after"), dict):
                raise QuarantineError(f"candidate {lane} is missing for {batch}")
        worker_before = entry["worker_transition"].get("before") or {}
        historical_report = worker_before.get("report")
        current_report = evidence.get("report_path")
        if historical_report and current_report and Path(str(historical_report)) != Path(str(current_report)):
            historical_path = Path(str(historical_report))
            current_path = Path(str(current_report))
            try:
                if not _same_file(historical_path, current_path) or sha256_file(historical_path) != sha256_file(current_path):
                    raise QuarantineError(f"historical worker report alias mismatch: {batch}")
            except OSError as exc:
                raise QuarantineError(f"historical worker report alias is unavailable: {batch}") from exc
    for key in ("producer_state", "worker_state"):
        state = candidate.get(key)
        if not isinstance(state, dict) or not isinstance(state.get("before"), dict) or not isinstance(state.get("after"), dict):
            raise QuarantineError(f"candidate {key} before/after state is missing")
        _digest(state.get("before_sha256"), key)
        if state.get("after_content_sha256") != canonical_sha256(state["after"]):
            raise QuarantineError(f"candidate {key} after-state hash mismatch")
        if not isinstance(state.get("path"), str) or not Path(state["path"]).is_absolute():
            raise QuarantineError(f"candidate {key} path must be absolute")
    _verify_candidate_transitions(candidate)


def _verify_candidate_transitions(candidate: Mapping[str, Any]) -> None:
    entries = {entry["batch_id"]: entry for entry in candidate["batches"]}
    for prefix, transition_key in (("producer", "producer_transition"), ("worker", "worker_transition")):
        before = candidate[f"{prefix}_state"]["before"]
        after = candidate[f"{prefix}_state"]["after"]
        if prefix == "producer":
            before_map = {row.get("round"): row for row in before.get("batches", [])}
            after_map = {row.get("round"): row for row in after.get("batches", [])}
            if len(before_map) != len(before.get("batches", [])) or len(after_map) != len(after.get("batches", [])):
                raise QuarantineError("duplicate producer batch identity in candidate")
            if (type(before.get("next_seq")) is not int or type(after.get("next_seq")) is not int
                    or before["next_seq"] < 1 or after["next_seq"] != before["next_seq"]):
                raise QuarantineError("candidate must preserve a positive integer producer sequence")
        else:
            before_map = before.get("batches")
            after_map = after.get("batches")
            if not isinstance(before_map, dict) or not isinstance(after_map, dict):
                raise QuarantineError("invalid worker batch map in candidate")
        for batch, entry in entries.items():
            transition = entry[transition_key]
            if before_map.get(batch) != transition.get("before") or after_map.get(batch) != transition.get("after"):
                raise QuarantineError(f"candidate {prefix} transition does not match state snapshots: {batch}")
        for batch in before_map.keys() | after_map.keys():
            if batch not in entries and before_map.get(batch) != after_map.get(batch):
                raise QuarantineError(f"candidate changes an uncovered {prefix} batch: {batch}")
        ignored = {"pid", "started", "last_error", "stale_runtime"} if prefix == "worker" else set()
        for key in before.keys() | after.keys():
            if key in ignored or key == "batches" or (prefix == "producer" and key == "next_seq"):
                continue
            if before.get(key) != after.get(key):
                raise QuarantineError(f"candidate changes unreviewed top-level {prefix} field: {key}")
        if prefix == "worker":
            before_runtime = {key: before.get(key) for key in ignored if key in before}
            after_runtime = {key: after.get(key) for key in ignored if key in after}
            if before_runtime.get("stale_runtime") != after_runtime.get("stale_runtime") and "stale_runtime" in before_runtime:
                raise QuarantineError("candidate must preserve existing stale_runtime history")
            expected_archive = dict(before_runtime.get("stale_runtime") or {})
            if "pid" in before_runtime or "last_error" in before_runtime:
                expected_archive.update({
                    "pid": before_runtime.get("pid"), "started": before_runtime.get("started"),
                    "last_error": before_runtime.get("last_error"), "archived": True,
                })
            if expected_archive and after_runtime.get("stale_runtime") != expected_archive:
                raise QuarantineError("candidate worker stale runtime archive is not the reviewed lossless transform")
            if "pid" in after_runtime and after_runtime["pid"] is not None:
                raise QuarantineError("candidate worker after-state must not claim a live PID")
            if "last_error" in after_runtime:
                raise QuarantineError("candidate worker after-state must archive last_error")
        if prefix == "worker":
            after_row = after_map[next(iter(entries))]
            if after_row.get("status") != "quarantined":
                raise QuarantineError("candidate worker transition must end in quarantined status")
            for batch in entries:
                if after_map[batch].get("status") != "quarantined":
                    raise QuarantineError(f"candidate worker transition must quarantine {batch}")


def verify_candidate_file(path: Path, expected_sha256: str) -> tuple[dict[str, Any], str]:
    candidate, digest = _document(path, CANDIDATE_SCHEMA, expected_sha256)
    verify_candidate_data(candidate)
    return candidate, digest


def _verify_code_heads(code_heads: Mapping[str, Any]) -> None:
    if not isinstance(code_heads, Mapping) or set(code_heads) != {"producer", "worker"}:
        raise QuarantineError("code heads must name exact producer and worker commits")
    for role, value in code_heads.items():
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
            raise QuarantineError(f"invalid {role} code head")


def _verify_approval_data(approval: Mapping[str, Any], candidate_sha256: str, purpose: str) -> None:
    if (approval.get("schema") != APPROVAL_SCHEMA
            or approval.get("production_restore_authorized") is not False
            or approval.get("restoration_authorized") is not False):
        raise QuarantineError("invalid quarantine approval schema or restoration authorization")
    if (not isinstance(approval.get("worker_root"), str) or not approval["worker_root"]
            or not Path(approval["worker_root"]).is_absolute()):
        raise QuarantineError("approval worker_root must be an absolute path")
    if not isinstance(approval.get("producer_lane_roots"), dict) or set(approval["producer_lane_roots"]) != {"continuous", "controller"}:
        raise QuarantineError("approval producer_lane_roots must pin continuous and controller")
    for lane, value in approval["producer_lane_roots"].items():
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise QuarantineError(f"approval producer {lane} root must be absolute")
        if Path(value).is_symlink() or not Path(value).is_dir():
            raise QuarantineError(f"approval producer {lane} root must be a real non-symlink directory")
    if Path(approval["producer_lane_roots"]["continuous"]).resolve() == Path(approval["producer_lane_roots"]["controller"]).resolve():
        raise QuarantineError("approval producer continuous and controller roots must be distinct")
    body = {key: value for key, value in approval.items() if key != "content_sha256"}
    if approval.get("content_sha256") != canonical_sha256(body):
        raise QuarantineError("approval content hash mismatch")
    if approval.get("candidate_sha256") != candidate_sha256:
        raise QuarantineError("approval is not bound to the exact candidate")
    if approval.get("migration_authorized") is not True or approval.get("runtime_quarantine_authorized") is not True:
        raise QuarantineError("approval must authorize both reviewed migration and runtime quarantine")
    _verify_code_heads(approval.get("code_heads"))


def _controller_processes() -> list[str]:
    from data.v3.seed_scenario_admission import _stage_process_kind

    completed = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True)
    active = []
    own = str(os.getpid())
    controller_modules = {
        "data.v3.seeds.run", "data.v3.seeds.producer", "data.v3.persistent_admission_worker",
    }
    for line in completed.stdout.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2 or not fields[0].isdigit() or fields[0] == own:
            continue
        arguments = fields[1].split()
        if not arguments or not Path(arguments[0]).name.startswith("python"):
            continue
        # Parse interpreter options once; classify actual entry points, including
        # bare relative scripts, rather than searching arbitrary command text.
        index = 1
        module = None
        entry = None
        while index < len(arguments) and arguments[index].startswith("-"):
            option = arguments[index]
            if option == "-m":
                if index + 1 < len(arguments):
                    module = arguments[index + 1]
                break
            if option == "-c":
                break
            index += 2 if option in {"-W", "-X", "--check-hash-based-pycs", "--enable", "--disable"} else 1
        else:
            if index < len(arguments):
                entry = arguments[index]
        if module in controller_modules:
            active.append(line.strip())
            continue
        if module in {"data.v3.gen_stage", "data.generator_bakeoff.scale_cli"}:
            if _stage_process_kind([arguments[0], "-m", module, *arguments[arguments.index(module) + 1:]]) == "stage":
                active.append(line.strip())
            continue
        if entry and Path(entry).name in {"producer.py", "persistent_admission_worker.py"}:
            active.append(line.strip())
            continue
        if _stage_process_kind(arguments) is not None:
            active.append(line.strip())
    return active


def _assert_no_controllers(active_processes: Callable[[], list[str]] | None) -> None:
    active = (active_processes or _controller_processes)()
    if active:
        raise QuarantineError(f"controller/admission processes are active; migration forbidden: {active[:3]}")


@contextmanager
def _locked(path: Path):
    handle = path.open("a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise QuarantineError(f"migration lock is already held: {path}") from exc
    try:
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def _write_new(path: Path, data: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise QuarantineError(f"refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    if sha256_file(path) != sha256_bytes(data):
        raise QuarantineError(f"new file hash verification failed: {path}")


def _temporary(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return temporary


def _covered_maps(state: Mapping[str, Any], producer: bool) -> dict[str, dict[str, Any]]:
    batches = state.get("batches")
    if producer:
        if not isinstance(batches, list):
            raise QuarantineError("producer batches must be a list")
        result = {row.get("round"): row for row in batches if isinstance(row, dict)}
        if len(result) != len(batches):
            raise QuarantineError("producer batch identities are missing or duplicated")
        return result
    if not isinstance(batches, dict):
        raise QuarantineError("worker batches must be an object")
    return batches


def _migration_after(candidate: Mapping[str, Any], candidate_sha: str, approval_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    producer = copy.deepcopy(candidate["producer_state"]["after"])
    worker = copy.deepcopy(candidate["worker_state"]["after"])
    entries = {entry["batch_id"]: entry for entry in candidate["batches"]}
    producer_map = _covered_maps(producer, True)
    before_producer = _covered_maps(candidate["producer_state"]["before"], True)
    for batch, entry in entries.items():
        row = producer_map[batch]
        invalidated = row.get("invalidated_admission_fields") or []
        if invalidated:
            row["invalidated_admission"] = {
                key: copy.deepcopy(before_producer[batch].get(key)) for key in invalidated
            }
        row.update({
            "status": "failed", "terminal": True, "admitted": False, "quarantined": True,
            "pid": None, "failure_category": "zero_exact_generation",
            "quarantine_candidate_sha256": candidate_sha,
            "quarantine_approval_sha256": approval_sha,
        })
        worker_row = _covered_maps(worker, False)[batch]
        expected_worker = entry["worker_transition"]["after"]
        if worker_row != expected_worker:
            raise QuarantineError(f"migration worker transition differs from reviewed candidate: {batch}")
        worker_row.update({
            "quarantine_candidate_sha256": candidate_sha,
            "quarantine_approval_sha256": approval_sha,
        })
        if worker_row.get("status") != "quarantined":
            raise QuarantineError(f"migration worker status mismatch: {batch}")
        expected = entry["producer_transition"]["after"]
        required = {"status", "terminal", "admitted", "quarantined", "pid", "failure_category"}
        if not required <= set(expected):
            raise QuarantineError(f"approved producer transition lacks required fields for {batch}: {required - set(expected)}")
        for key in required:
            if row.get(key) != expected[key]:
                raise QuarantineError(f"migration producer transition mismatch for {batch}: {key}")
    before_worker = candidate["worker_state"]["before"]
    after_worker = candidate["worker_state"]["after"]
    if "stale_runtime" in before_worker and before_worker["stale_runtime"] != after_worker.get("stale_runtime"):
        raise QuarantineError("migration would overwrite existing stale_runtime history")
    expected_archive = dict(before_worker.get("stale_runtime") or {})
    if "pid" in before_worker or "last_error" in before_worker:
        expected_archive.update({
            "pid": before_worker.get("pid"), "started": before_worker.get("started"),
            "last_error": before_worker.get("last_error"), "archived": True,
        })
    if expected_archive and after_worker.get("stale_runtime") != expected_archive:
        raise QuarantineError("migration worker archive differs from reviewed lossless transform")
    if not expected_archive and "stale_runtime" in after_worker:
        raise QuarantineError("migration invented unreviewed stale_runtime history")
    if after_worker.get("pid") is not None or "last_error" in after_worker:
        raise QuarantineError("migration worker after-state retains live/current error metadata")
    if worker != after_worker:
        # Only the two explicit per-batch approval bindings may be added.
        stripped = copy.deepcopy(worker)
        for row in _covered_maps(stripped, False).values():
            row.pop("quarantine_candidate_sha256", None)
            row.pop("quarantine_approval_sha256", None)
        expected_stripped = copy.deepcopy(after_worker)
        for row in _covered_maps(expected_stripped, False).values():
            row.pop("quarantine_candidate_sha256", None)
            row.pop("quarantine_approval_sha256", None)
        if stripped != expected_stripped:
            raise QuarantineError("migration worker state differs from reviewed after-state")
    return producer, worker


def migrate(
    candidate_path: Path, approval_path: Path, producer_state_path: Path, worker_state_path: Path,
    receipt_path: Path, registry_path: Path, *, expected_candidate_sha256: str,
    expected_approval_sha256: str, expected_producer_state_sha256: str,
    expected_worker_state_sha256: str, code_heads: Mapping[str, str],
    active_processes: Callable[[], list[str]] | None = None, created: str | None = None,
    worker_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply an explicitly approved transition with backups and rollback on failure."""
    candidate, candidate_sha = verify_candidate_file(candidate_path, expected_candidate_sha256)
    if candidate["apply_authorized"] is not True:
        raise QuarantineError("candidate apply_authorized=false; migration refused")
    approval, approval_sha = _document(approval_path, APPROVAL_SCHEMA, expected_approval_sha256)
    _verify_approval_data(approval, candidate_sha, "migration")
    _verify_code_heads(code_heads)
    if approval["code_heads"] != dict(code_heads):
        raise QuarantineError("approval code heads differ from migration code heads")
    worker_root = worker_root.resolve()
    if Path(approval["worker_root"]).resolve() != worker_root:
        raise QuarantineError("approval worker root differs from migration worker root")
    if Path(candidate["worker_state"]["worker_root"]).resolve() != worker_root:
        raise QuarantineError("candidate worker root differs from migration worker root")
    if approval["producer_lane_roots"] != candidate["producer_state"]["lane_roots"]:
        raise QuarantineError("approval producer lane roots differ from candidate")
    _assert_no_controllers(active_processes)
    outputs = (receipt_path, registry_path)
    if len({path.resolve() for path in outputs}) != 2 or any(path.exists() or path.is_symlink() for path in outputs):
        raise QuarantineError("receipt/registry outputs must be distinct and not already exist")
    protected = {candidate_path.resolve(), approval_path.resolve(), producer_state_path.resolve(), worker_state_path.resolve()}
    if any(path.resolve() in protected for path in outputs):
        raise QuarantineError("receipt/registry cannot overwrite an input")
    evidence_roots = [Path(entry["evidence"]["batch_dir"]).resolve() for entry in candidate["batches"]]
    evidence_roots += [Path(entry["evidence"]["report_path"]).resolve().parent
                       for entry in candidate["batches"] if entry["evidence"].get("report_path")]
    admission_root = Path(candidate["worker_state"]["worker_root"]).resolve()
    evidence_roots += [admission_root / f"{entry['batch_id']}-admitted" for entry in candidate["batches"]]
    pinned_producer_state = Path(candidate["producer_state"]["path"])
    producer_lock = pinned_producer_state.parent / "producer.lock"
    if producer_lock.parent.resolve() != producer_state_path.parent.resolve():
        raise QuarantineError("producer lock root differs from pinned state path")
    actual_worker_root = worker_root
    worker_lock = actual_worker_root / "persistent-admission-worker.lock"
    stage_lock_path = actual_worker_root / "persistent-admission-stage.lock"
    write_paths = [*outputs, producer_state_path, worker_state_path, producer_lock, worker_lock, stage_lock_path]
    for output in write_paths:
        resolved = output.resolve()
        if any(resolved == root or root in resolved.parents for root in evidence_roots):
            raise QuarantineError(f"migration write is inside immutable evidence tree: {output}")
    for state_path in (producer_state_path, worker_state_path):
        if any(state_path.resolve() == root or root in state_path.resolve().parents for root in evidence_roots):
            raise QuarantineError(f"mutable state is inside immutable evidence tree: {state_path}")
    for path, expected in ((producer_state_path, expected_producer_state_sha256),
                           (worker_state_path, expected_worker_state_sha256)):
        _regular_file(path)
        if sha256_file(path) != _digest(expected, str(path)):
            raise QuarantineError(f"mutable state changed before migration: {path}")
    if sha256_file(producer_state_path) != candidate["producer_state"]["before_sha256"]:
        raise QuarantineError("producer state does not match candidate before hash")
    if sha256_file(worker_state_path) != candidate["worker_state"]["before_sha256"]:
        raise QuarantineError("worker state does not match candidate before hash")
    if read_json(producer_state_path) != candidate["producer_state"]["before"]:
        raise QuarantineError("producer state object does not match candidate")
    if read_json(worker_state_path) != candidate["worker_state"]["before"]:
        raise QuarantineError("worker state object does not match candidate")
    if Path(candidate["producer_state"]["path"]).resolve() != producer_state_path.resolve():
        raise QuarantineError("producer state path substitution")
    if Path(candidate["worker_state"]["path"]).resolve() != worker_state_path.resolve():
        raise QuarantineError("worker state path substitution")
    producer_after, worker_after = _migration_after(candidate, candidate_sha, approval_sha)
    timestamp = created or datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    stamp = re.sub(r"[^0-9A-Za-z]", "", timestamp)
    producer_backup = producer_state_path.with_name(
        f"{producer_state_path.name}.pre-migration-{stamp}-{os.getpid()}.json")
    worker_backup = worker_state_path.with_name(
        f"{worker_state_path.name}.pre-migration-{stamp}-{os.getpid()}.json")
    reserved_paths = {producer_lock.resolve(), worker_lock.resolve(), stage_lock_path.resolve(),
                      producer_backup.resolve(), worker_backup.resolve()}
    if any(output.resolve() in reserved_paths for output in outputs):
        raise QuarantineError("receipt/registry output collides with a migration lock or exact backup")
    with _locked(producer_lock), _locked(worker_lock), _locked(stage_lock_path):
        # These are the actual producer/worker/stage locks used by controllers.
        _assert_no_controllers(active_processes)
        if sha256_file(producer_state_path) != expected_producer_state_sha256 or sha256_file(worker_state_path) != expected_worker_state_sha256:
            raise QuarantineError("mutable state changed while acquiring migration locks")
        # Evidence can change while waiting for locks; revalidate everything now.
        verify_candidate_file(candidate_path, expected_candidate_sha256)
        for output in outputs:
            if output.exists() or output.is_symlink():
                raise QuarantineError(f"refusing to overwrite existing output: {output}")
        producer_bytes = pretty_bytes(producer_after)
        worker_bytes = pretty_bytes(worker_after)
        receipt: dict[str, Any] = {
            "schema": RECEIPT_SCHEMA, "created": timestamp,
            "candidate_path": str(candidate_path), "candidate_sha256": candidate_sha,
            "approval_path": str(approval_path), "approval_sha256": approval_sha,
            "code_heads": dict(code_heads), "production_restore_authorized": False,
            "restoration_authorized": False, "worker_root": str(actual_worker_root),
            "producer_lane_roots": dict(candidate["producer_state"]["lane_roots"]),
            "producer_state": {
                "path": str(producer_state_path), "before_sha256": expected_producer_state_sha256,
                "after_sha256": sha256_bytes(producer_bytes), "after": producer_after,
                "backup_path": str(producer_backup), "backup_sha256": expected_producer_state_sha256,
            },
            "worker_state": {
                "path": str(worker_state_path), "before_sha256": expected_worker_state_sha256,
                "after_sha256": sha256_bytes(worker_bytes), "after": worker_after,
                "backup_path": str(worker_backup), "backup_sha256": expected_worker_state_sha256,
            },
        }
        receipt["content_sha256"] = canonical_sha256({k: v for k, v in receipt.items() if k != "content_sha256"})
        receipt_bytes = pretty_bytes(receipt)
        receipt_sha = sha256_bytes(receipt_bytes)
        entries = {entry["batch_id"]: entry for entry in candidate["batches"]}
        registry: dict[str, Any] = {
            "schema": REGISTRY_SCHEMA, "created": timestamp,
            "candidate": candidate, "candidate_sha256": candidate_sha,
            "approval": approval, "approval_sha256": approval_sha,
            "receipt": receipt, "receipt_sha256": receipt_sha,
            "producer_state_path": str(producer_state_path), "worker_state_path": str(worker_state_path),
            "producer_next_seq": producer_after["next_seq"],
            "producer_batches": {batch: _covered_maps(producer_after, True)[batch] for batch in entries},
            "worker_batches": {batch: _covered_maps(worker_after, False)[batch] for batch in entries},
            "report_paths": {batch: entry["evidence"].get("report_path") for batch, entry in entries.items()},
            "batch_dirs": {batch: entry["evidence"]["batch_dir"] for batch, entry in entries.items()},
            "code_heads": dict(code_heads), "production_restore_authorized": False,
            "restoration_authorized": False, "worker_root": str(actual_worker_root),
            "producer_lane_roots": dict(candidate["producer_state"]["lane_roots"]),
        }
        registry["content_sha256"] = canonical_sha256({k: v for k, v in registry.items() if k != "content_sha256"})
        registry_bytes = pretty_bytes(registry)
        temporaries: list[Path] = []
        committed: list[Path] = []
        try:
            _write_new(producer_backup, producer_state_path.read_bytes())
            _write_new(worker_backup, worker_state_path.read_bytes())
            if sha256_file(producer_backup) != expected_producer_state_sha256 or sha256_file(worker_backup) != expected_worker_state_sha256:
                raise QuarantineError("backup hash mismatch")
            for destination, data in ((producer_state_path, producer_bytes), (worker_state_path, worker_bytes),
                                      (receipt_path, receipt_bytes), (registry_path, registry_bytes)):
                temporaries.append(_temporary(destination, data))
            expected_current = {
                producer_state_path: expected_producer_state_sha256,
                worker_state_path: expected_worker_state_sha256,
            }
            planned_after = {
                producer_state_path: sha256_bytes(producer_bytes),
                worker_state_path: sha256_bytes(worker_bytes),
            }
            for destination, temporary in zip(
                (producer_state_path, worker_state_path, receipt_path, registry_path), temporaries):
                verify_candidate_file(candidate_path, expected_candidate_sha256)
                current_approval, current_approval_sha = _document(approval_path, APPROVAL_SCHEMA, expected_approval_sha256)
                _verify_approval_data(current_approval, candidate_sha, "migration")
                if current_approval_sha != approval_sha or current_approval != approval:
                    raise QuarantineError("approval changed during migration commit")
                for state_path, before_sha in expected_current.items():
                    current_sha = sha256_file(state_path)
                    already_committed = state_path in committed
                    expected_sha = planned_after[state_path] if already_committed else before_sha
                    if current_sha != expected_sha:
                        raise QuarantineError("mutable state changed or reverted during migration commit")
                if destination in outputs and (destination.exists() or destination.is_symlink()):
                    raise QuarantineError(f"refusing to overwrite existing output: {destination}")
                os.replace(temporary, destination)
                committed.append(destination)
            try:
                verify_candidate_file(candidate_path, expected_candidate_sha256)
                final_approval, final_approval_sha = _document(approval_path, APPROVAL_SCHEMA, expected_approval_sha256)
                _verify_approval_data(final_approval, candidate_sha, "migration")
                if final_approval_sha != approval_sha or final_approval != approval:
                    raise QuarantineError("approval changed after final migration replacement")
                if sha256_file(producer_state_path) != planned_after[producer_state_path] or sha256_file(worker_state_path) != planned_after[worker_state_path]:
                    raise QuarantineError("mutable state changed after final migration replacement")
                if sha256_file(receipt_path) != receipt_sha or sha256_file(registry_path) != sha256_bytes(registry_bytes):
                    raise QuarantineError("migration output changed after final replacement")
            except Exception as final_error:
                raise MigrationCommittedCleanupError(f"migration committed but final verification failed: {final_error}") from final_error
        except MigrationCommittedCleanupError:
            # All four outputs are committed; never roll back or delete audit state.
            raise
        except Exception as original_error:
            rollback_errors = []
            for destination, backup in ((producer_state_path, producer_backup), (worker_state_path, worker_backup)):
                if destination in committed and backup.is_file():
                    try:
                        rollback = _temporary(destination, backup.read_bytes())
                        os.replace(rollback, destination)
                    except Exception as rollback_error:
                        rollback_errors.append(f"{destination}: {rollback_error}")
            for destination in (receipt_path, registry_path):
                if destination in committed:
                    try:
                        destination.unlink(missing_ok=True)
                    except Exception as cleanup_error:
                        rollback_errors.append(f"{destination}: {cleanup_error}")
            if rollback_errors:
                raise QuarantineError(
                    f"migration failed ({original_error}); rollback also failed: {'; '.join(rollback_errors)}"
                ) from original_error
            raise
        finally:
            cleanup_errors = []
            for temporary in temporaries:
                try:
                    temporary.unlink(missing_ok=True)
                except Exception as cleanup_error:
                    cleanup_errors.append(f"{temporary}: {cleanup_error}")
            if cleanup_errors and len(committed) == 4:
                raise MigrationCommittedCleanupError(
                    f"migration committed but temporary cleanup failed: {'; '.join(cleanup_errors)}"
                )
            if cleanup_errors:
                raise QuarantineError(
                    f"migration cleanup failed: {'; '.join(cleanup_errors)}"
                )
    return receipt, registry


def load_runtime_registry(
    path: Path, expected_sha256: str, *, producer_state: Mapping[str, Any] | None = None,
    worker_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a pinned registry and current covered entries without any writes."""
    _regular_file(path)
    raw = path.read_bytes()
    registry_sha = sha256_bytes(raw)
    if registry_sha != _digest(expected_sha256, str(path)):
        raise QuarantineError("runtime registry hash mismatch")
    registry = json.loads(raw)
    if not isinstance(registry, dict) or registry.get("schema") != REGISTRY_SCHEMA:
        raise QuarantineError("unsupported runtime registry schema")
    body = {key: value for key, value in registry.items() if key != "content_sha256"}
    if registry.get("content_sha256") != canonical_sha256(body):
        raise QuarantineError("runtime registry content hash mismatch")
    if (registry.get("production_restore_authorized") is not False
            or registry.get("restoration_authorized") is not False):
        raise QuarantineError("runtime registry must not authorize restoration")
    candidate = registry.get("candidate")
    approval = registry.get("approval")
    receipt = registry.get("receipt")
    if not isinstance(candidate, dict) or not isinstance(approval, dict) or not isinstance(receipt, dict):
        raise QuarantineError("runtime registry lacks embedded candidate/approval/receipt")
    candidate_sha = _digest(registry.get("candidate_sha256"), "candidate")
    approval_sha = _digest(registry.get("approval_sha256"), "approval")
    receipt_sha = _digest(registry.get("receipt_sha256"), "receipt")
    if pretty_sha256(candidate) != candidate_sha or pretty_sha256(approval) != approval_sha or pretty_sha256(receipt) != receipt_sha:
        raise QuarantineError("embedded document byte hash mismatch")
    verify_candidate_data(candidate)
    if candidate.get("apply_authorized") is not True:
        raise QuarantineError("runtime registry contains an unapproved candidate")
    _verify_approval_data(approval, candidate_sha, "runtime")
    if approval.get("migration_authorized") is not True:
        raise QuarantineError("runtime approval lacks migration authorization")
    if (receipt.get("schema") != RECEIPT_SCHEMA
            or receipt.get("production_restore_authorized") is not False
            or receipt.get("restoration_authorized") is not False):
        raise QuarantineError("invalid migration receipt")
    receipt_body = {key: value for key, value in receipt.items() if key != "content_sha256"}
    if receipt.get("content_sha256") != canonical_sha256(receipt_body):
        raise QuarantineError("migration receipt content hash mismatch")
    if receipt.get("candidate_sha256") != candidate_sha or receipt.get("approval_sha256") != approval_sha:
        raise QuarantineError("receipt candidate/approval binding mismatch")
    entries = {entry["batch_id"]: entry for entry in candidate["batches"]}
    for key in ("producer_batches", "worker_batches", "report_paths", "batch_dirs"):
        if not isinstance(registry.get(key), dict) or set(registry[key]) != set(entries):
            raise QuarantineError(f"runtime registry {key} covered batch set mismatch")
    _verify_code_heads(registry.get("code_heads"))
    if (registry["code_heads"] != receipt.get("code_heads")
            or registry["code_heads"] != approval.get("code_heads")):
        raise QuarantineError("registry/receipt/approval code-head binding mismatch")
    worker_root_value = registry.get("worker_root")
    if not isinstance(worker_root_value, str) or not worker_root_value:
        raise QuarantineError("runtime registry lacks pinned worker root")
    worker_root = Path(worker_root_value).resolve()
    if (not isinstance(receipt.get("worker_root"), str)
            or Path(receipt["worker_root"]).resolve() != worker_root
            or Path(approval["worker_root"]).resolve() != worker_root
            or Path(candidate["worker_state"]["worker_root"]).resolve() != worker_root):
        raise QuarantineError("registry/receipt/approval/candidate worker-root binding mismatch")
    if (registry.get("producer_lane_roots") != candidate["producer_state"]["lane_roots"]
            or receipt.get("producer_lane_roots") != candidate["producer_state"]["lane_roots"]
            or approval.get("producer_lane_roots") != candidate["producer_state"]["lane_roots"]):
        raise QuarantineError("registry/receipt/approval/candidate producer-lane-root binding mismatch")
    if receipt.get("candidate_path") is None or receipt.get("approval_path") is None:
        raise QuarantineError("receipt lacks original document path evidence")
    producer_path = Path(str(registry.get("producer_state_path") or ""))
    worker_path = Path(str(registry.get("worker_state_path") or ""))
    if producer_path.resolve() != Path(receipt["producer_state"]["path"]).resolve() or worker_path.resolve() != Path(receipt["worker_state"]["path"]).resolve():
        raise QuarantineError("runtime state path substitution")
    if producer_path.resolve() != Path(candidate["producer_state"]["path"]).resolve() or worker_path.resolve() != Path(candidate["worker_state"]["path"]).resolve():
        raise QuarantineError("candidate/runtime state path mismatch")
    for prefix, current in (("producer", producer_state), ("worker", worker_state)):
        state_path = producer_path if prefix == "producer" else worker_path
        evidence = receipt[f"{prefix}_state"]
        backup = Path(str(evidence.get("backup_path") or ""))
        _regular_file(backup)
        candidate_before_sha = candidate[f"{prefix}_state"]["before_sha256"]
        if (backup.parent.resolve() != state_path.parent.resolve()
                or evidence.get("before_sha256") != candidate_before_sha
                or evidence.get("backup_sha256") != candidate_before_sha
                or sha256_file(backup) != candidate_before_sha
                or read_json(backup) != candidate[f"{prefix}_state"]["before"]):
            raise QuarantineError(f"{prefix} migration backup binding mismatch")
        candidate_after = _migration_after(candidate, candidate_sha, approval_sha)[0 if prefix == "producer" else 1]
        if evidence.get("after") != candidate_after:
            raise QuarantineError(f"{prefix} receipt after-state differs from approved deterministic transition")
        if evidence.get("after_sha256") != pretty_sha256(candidate_after):
            raise QuarantineError(f"{prefix} receipt after-state hash mismatch")
        if current is None:
            current = read_json(_regular_file(state_path))
        current_map = _covered_maps(current, prefix == "producer")
        after_map = _covered_maps(evidence["after"], prefix == "producer")
        for batch in entries:
            expected = registry[f"{prefix}_batches"][batch]
            if after_map.get(batch) != expected or current_map.get(batch) != expected:
                raise QuarantineError(f"current {prefix} quarantine transition mismatch: {batch}")
            for key in ("quarantine_candidate_sha256", "quarantine_approval_sha256"):
                if expected.get(key) != (candidate_sha if key.endswith("candidate_sha256") else approval_sha):
                    raise QuarantineError(f"covered {prefix} entry lacks exact approval binding: {batch}")
        if prefix == "producer":
            approved_floor = _migration_after(candidate, candidate_sha, approval_sha)[0]["next_seq"]
            if (registry.get("producer_next_seq") != approved_floor
                    or receipt["producer_state"]["after"]["next_seq"] != approved_floor
                    or current.get("next_seq") < approved_floor):
                raise QuarantineError("producer sequence moved backwards after quarantine")
    for batch, entry in entries.items():
        if registry.get("report_paths", {}).get(batch) != entry["evidence"].get("report_path"):
            raise QuarantineError(f"runtime report path binding mismatch: {batch}")
        if registry.get("batch_dirs", {}).get(batch) != entry["evidence"]["batch_dir"]:
            raise QuarantineError(f"runtime batch directory binding mismatch: {batch}")
    return {
        "batch_ids": frozenset(entries), "producer_batches": registry["producer_batches"],
        "worker_batches": registry["worker_batches"], "report_paths": registry["report_paths"],
        "batch_dirs": registry["batch_dirs"], "registry_sha256": registry_sha,
        "producer_state_path": str(producer_path), "worker_state_path": str(worker_path),
        "worker_root": str(worker_root),
        "producer_lane_roots": dict(candidate["producer_state"]["lane_roots"]),
        "production_restore_authorized": False,
        "restoration_authorized": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="read-only verification; makes no changes")
    verify.add_argument("--registry", type=Path, required=True)
    verify.add_argument("--registry-sha256", required=True)
    migrate_parser = sub.add_parser("migrate", help="apply separately approved migration with backups")
    for name in ("candidate", "approval", "producer-state", "worker-state", "receipt", "registry"):
        migrate_parser.add_argument("--" + name, type=Path, required=True)
    for name in ("candidate-sha256", "approval-sha256", "producer-state-sha256", "worker-state-sha256"):
        migrate_parser.add_argument("--" + name, required=True)
    migrate_parser.add_argument("--worker-root", type=Path, required=True)
    migrate_parser.add_argument("--producer-head", required=True)
    migrate_parser.add_argument("--worker-head", required=True)
    args = parser.parse_args(argv)
    if args.command == "verify":
        view = load_runtime_registry(args.registry, args.registry_sha256)
        print(json.dumps({"status": "verified_historical_quarantine", "batches": sorted(view["batch_ids"]),
                          "production_restore_authorized": False}, sort_keys=True))
        return 0
    receipt, registry = migrate(
        args.candidate, args.approval, args.producer_state, args.worker_state,
        args.receipt, args.registry, expected_candidate_sha256=args.candidate_sha256,
        expected_approval_sha256=args.approval_sha256,
        expected_producer_state_sha256=args.producer_state_sha256,
        expected_worker_state_sha256=args.worker_state_sha256,
        code_heads={"producer": args.producer_head, "worker": args.worker_head},
        worker_root=args.worker_root)
    print(json.dumps({"status": "migration_committed", "receipt_sha256": registry["receipt_sha256"],
                      "registry_sha256": sha256_file(args.registry),
                      "production_restore_authorized": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
