"""Idempotent consumer for completed immutable generation batches.

The worker never generates prompts. It merges completed shards with the official
ledger merge, finalizes with cumulative dedup corpora, runs the independent
final verifier, and performs registry admission. Existing artifacts are verified
and reused; partial outputs fail closed instead of being overwritten.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Mapping

from data.v3.seed_scenario_admission import (
    _decision_counts, _positive_count, _reject_explicit_zero, _stage_process_kind,
    verify_existing_admission,
)


STATE_SCHEMA = "krino.v3.persistent_admission_worker/v1"
PINNED_SOURCE_COMMIT = "1305e70d3549cf4f5307dadf56409f8a4ff099f3"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _verify_worker_state_binding(binding: Any, state_path: Path) -> None:
    error = f"existing worker state backup binding is invalid; refusing startup: {state_path}"
    if not isinstance(binding, dict):
        raise ValueError(error)
    digest = binding.get("sha256")
    backup_digest = binding.get("backup_sha256")
    backup_value = binding.get("backup_path")
    if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or digest != backup_digest or not isinstance(backup_value, str) or not backup_value):
        raise ValueError(error)
    backup = Path(backup_value)
    if (backup.is_symlink() or not backup.is_file()
            or backup.parent.resolve() != state_path.parent.resolve()
            or not backup.name.startswith(state_path.name + ".pre-restart-")):
        raise ValueError(error)
    if sha256_file(backup) != digest:
        raise ValueError(error)


def prepare_worker_state(state_path: Path, *, pid: int, started: str) -> tuple[dict[str, Any], bytes | None]:
    """Build a lossless restart update without creating backups or writing state."""
    previous_bytes = state_path.read_bytes() if state_path.exists() else None
    previous = json.loads(previous_bytes) if previous_bytes is not None else None
    if previous_bytes is not None:
        if (not isinstance(previous, dict) or previous.get("schema") != STATE_SCHEMA
                or not isinstance(previous.get("batches"), dict)
                or any(not isinstance(batch, str) or not isinstance(value, dict)
                       or not isinstance(value.get("status"), str)
                       for batch, value in previous["batches"].items())):
            raise ValueError(f"existing worker state is invalid; refusing startup: {state_path}")
    state = json.loads(json.dumps(previous)) if previous is not None else {"batches": {}}
    historical_errors = state.setdefault("historical_errors", [])
    state_history = state.setdefault("state_history", [])
    if not isinstance(historical_errors, list) or not isinstance(state_history, list):
        raise ValueError(f"existing worker history is invalid; refusing startup: {state_path}")
    previous_binding = None
    archived_error = None
    if previous is not None:
        # Validate the complete existing chain before creating any new file.
        for binding in state_history:
            _verify_worker_state_binding(binding, state_path)
        if "previous_state" in state:
            previous_binding = state["previous_state"]
            _verify_worker_state_binding(previous_binding, state_path)
        if "last_error" in state:
            archived_error = {
                "error": state.pop("last_error"),
                "pid": state.get("pid"), "started": state.get("started"), "archived_at": started,
            }
    if previous_bytes is not None:
        if previous_binding is not None:
            state.pop("previous_state")
            state_history.append(previous_binding)
        if archived_error is not None:
            historical_errors.append(archived_error)
        state["previous_state"] = {
            "sha256": hashlib.sha256(previous_bytes).hexdigest(),
            "backup_path": None, "backup_sha256": hashlib.sha256(previous_bytes).hexdigest(),
            "pid": previous.get("pid"), "started": previous.get("started"), "archived_at": started,
        }
    state.update({"schema": STATE_SCHEMA, "pid": pid, "started": started})
    return state, previous_bytes


def initialize_worker_state(state_path: Path, *, pid: int, started: str) -> tuple[dict[str, Any], Path | None]:
    """Legacy unguarded initializer for callers without a quarantine registry."""
    state, previous_bytes = prepare_worker_state(state_path, pid=pid, started=started)
    backup_path = _commit_prepared_worker_state(state_path, state, previous_bytes)
    return state, backup_path


def _commit_prepared_worker_state(state_path: Path, state: dict[str, Any], previous_bytes: bytes | None) -> Path | None:
    backup_path = None
    if previous_bytes is not None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, backup_name = tempfile.mkstemp(
            dir=state_path.parent, prefix=state_path.name + ".pre-restart-", suffix=".json")
        backup_path = Path(backup_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(previous_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            if sha256_file(backup_path) != hashlib.sha256(previous_bytes).hexdigest():
                raise OSError(f"worker state backup hash mismatch: {backup_path}")
        except Exception:
            backup_path.unlink(missing_ok=True)
            raise
        state["previous_state"]["backup_path"] = str(backup_path)
        state["previous_state"]["backup_sha256"] = sha256_file(backup_path)
    atomic_json(state_path, state)
    return backup_path


def strict_complete(marker: Mapping[str, Any]) -> bool:
    return marker.get("complete") is True


def validate_final_verification(path: Path, merged: Path) -> Mapping[str, Any]:
    report = read_json(path)
    if report.get("verification") != "PASS":
        raise ValueError(f"final verification is not PASS: {path}")
    artifacts = report.get("artifact_sha256") or {}
    for name in ("prompts.jsonl", "calls.jsonl", "generation_admission_evidence.json", "rows.jsonl", "rejected.jsonl", "manifest.json"):
        current = merged / name
        if not current.is_file() or artifacts.get(name) != sha256_file(current):
            raise ValueError(f"final verification artifact mismatch: {path}:{name}")
    return report


def _validate_generic_decision_evidence(
        report: Mapping[str, Any], report_path: Path, batch_id: str,
        merged: Path, final_verification: Path) -> dict[str, Any]:
    """Bind generic report counts to current source and registry evidence."""
    final = read_json(final_verification)
    if final.get("verification") != "PASS":
        raise ValueError(f"generic final verification is not PASS for {batch_id}")
    if report.get("inputs", {}).get("final_verification_sha256") != sha256_file(final_verification):
        raise ValueError(f"generic final verification binding mismatch for {batch_id}")
    validate_final_verification(final_verification, merged)
    source_manifest = read_json(merged / "manifest.json")
    selected = source_manifest.get("selected")
    if not _positive_count(selected):
        raise ValueError(f"generic selected count is missing or not positive for {batch_id}")
    if final.get("artifact_sha256", {}).get("rows.jsonl") != sha256_file(merged / "rows.jsonl"):
        raise ValueError(f"generic final rows hash mismatch for {batch_id}")
    if source_manifest.get("rows_sha256") != sha256_file(merged / "rows.jsonl"):
        raise ValueError(f"generic source manifest rows hash mismatch for {batch_id}")
    source_rows = read_jsonl(merged / "rows.jsonl")
    if len(source_rows) != selected:
        raise ValueError(f"generic source rows/selected mismatch for {batch_id}: {len(source_rows)} != {selected}")
    registry_path = report_path.parent.resolve() / "m3-split.json"
    registry = read_json(registry_path)
    errors = __import__("data.v3.registry", fromlist=["verify_manifest"]).verify_manifest(registry)
    if errors:
        raise ValueError(f"generic registry manifest invalid for {batch_id}: {errors}")
    accepted_rows = [row for row in registry["rows"] if row.get("state") == "accepted"]
    accepted = len(accepted_rows)
    if accepted == 0:
        raise ValueError(f"generic registry has zero accepted rows for {batch_id}")
    if accepted != selected:
        raise ValueError(f"generic registry selected/accepted mismatch for {batch_id}: {accepted} != {selected}")
    if {row.get("id") for row in source_rows} != {row.get("row_id") for row in accepted_rows}:
        raise ValueError(f"generic source/registry row identity mismatch for {batch_id}")
    by_task = dict(__import__("collections").Counter(row["task_type"] for row in accepted_rows))
    by_split = dict(__import__("collections").Counter(row["split"] for row in accepted_rows))
    if report.get("registry_accepted") != accepted:
        raise ValueError(f"generic report accepted count mismatch for {batch_id}")
    if "independent_exact_gold" in report and report["independent_exact_gold"] != selected:
        raise ValueError(f"generic report independent_exact_gold mismatch for {batch_id}")
    if report.get("accepted_by_type") != by_task or report.get("accepted_by_split") != by_split:
        raise ValueError(f"generic report accepted strata mismatch for {batch_id}")
    if (report.get("final_manifest_sha256") != registry.get("manifest_sha256")
            or report.get("final_manifest_file_sha256") != sha256_file(registry_path)):
        raise ValueError(f"generic report/registry binding mismatch for {batch_id}")
    return {
        "selected": selected, "accepted": accepted, "by_task": by_task, "by_split": by_split,
        "registry": registry, "registry_path": registry_path,
    }


def _generic_reconciliation(report_path: Path, batch: str, merged: Path, final_verification: Path,
                            checkpoint_path: Path | None, expected_sha256: str | None) -> dict[str, Any]:
    """Verify generic legacy evidence without treating final registry_accepted=0 as exact gold."""
    from data.v3.legacy_reconciliation import canonical_sha256

    report = read_json(report_path)
    _reject_explicit_zero(report, report_path)
    for field in ("registry_accepted", "independent_exact_gold"):
        if field in report and not _positive_count(report[field]):
            raise ValueError(f"{field} must be an explicit positive integer at {report_path}")
    batch_id = f"wave3-{batch}"
    if report.get("batch_id") != batch_id:
        raise ValueError(f"generic report identity mismatch: {report_path}")
    if checkpoint_path is None:
        raise ValueError(f"generic legacy reconciliation requires canonical checkpoint: {report_path}")
    expected_sha256 = expected_sha256 or sha256_file(report_path)
    if expected_sha256 != sha256_file(report_path):
        raise ValueError(f"generic reconciliation report hash mismatch: {report_path}")
    checkpoint = read_json(checkpoint_path)
    entries = [entry for key in ("generic_batches", "public_batches", "salvage_batches")
               for entry in checkpoint.get(key, []) if entry.get("batch") == batch_id]
    if len(entries) != 1:
        raise ValueError(f"generic checkpoint entry missing or ambiguous for {batch_id}")
    entry = entries[0]
    if entry.get("report_file_sha256") != sha256_file(report_path):
        raise ValueError(f"generic checkpoint report hash mismatch for {batch_id}")
    admitted_dir = report_path.parent.resolve()
    candidates = [(checkpoint_path.parent / entry["directory"]).resolve(),
                  (checkpoint_path.parent.parent / entry["directory"]).resolve()]
    if admitted_dir not in [path for path in candidates if path.is_dir()]:
        raise ValueError(f"generic checkpoint admitted directory mismatch for {batch_id}: {candidates}")
    if report_path.resolve() != (admitted_dir / "admission-verification.json").resolve():
        raise ValueError(f"generic report path substitution for {batch_id}")
    verified = _validate_generic_decision_evidence(report, report_path, batch_id, merged, final_verification)
    accepted = verified["accepted"]
    by_task = verified["by_task"]
    by_split = verified["by_split"]
    registry = verified["registry"]
    registry_path = verified["registry_path"]
    if (entry.get("accepted") != accepted or entry.get("by_task") != by_task
            or entry.get("by_split") != by_split
            or entry.get("manifest_file_sha256") != sha256_file(registry_path)
            or entry.get("manifest_sha256") != registry.get("manifest_sha256")):
        raise ValueError(f"generic checkpoint registry evidence mismatch for {batch_id}")
    body = {key: value for key, value in registry.items() if key != "manifest_sha256"}
    if canonical_sha256(body) != registry.get("manifest_sha256"):
        raise ValueError(f"generic registry canonical hash mismatch for {batch_id}")
    return {"schema": "krino.v3.legacy_reconciliation/v1", "status": "verified",
            "restoration_authorized": False, "batch_id": batch_id,
            "independent_exact_gold": verified["selected"], "registry_accepted": accepted,
            "evidence": {"report_sha256": sha256_file(report_path),
                         "final_verification_sha256": sha256_file(final_verification),
                         "source_rows_sha256": sha256_file(merged / "rows.jsonl"),
                         "registry_manifest_file_sha256": sha256_file(registry_path),
                         "registry_manifest_content_sha256": registry.get("manifest_sha256"),
                         "checkpoint_path": str(checkpoint_path),
                         "checkpoint_sha256": sha256_file(checkpoint_path)}}


def validate_admission_report(path: Path, batch: str, merged: Path, final_verification: Path, *, expected_commit: str | None = None, require_modern_bindings: bool = False, root: Path | None = None,
                              reconciliation_path: Path | None = None, reconciliation_sha256: str | None = None) -> Mapping[str, Any]:
    report = read_json(path)
    if report.get("verification") != "PASS" or report.get("batch_id") != f"wave3-{batch}":
        raise ValueError(f"admission report is not a PASS for {batch}: {path}")
    _reject_explicit_zero(report, path)
    reconciliation_path, reconciliation_sha256, _ = _scoped_reconciliation_args(
        path, reconciliation_path, reconciliation_sha256, None,
    )
    if reconciliation_path is not None:
        _generic_reconciliation(path, batch, merged, final_verification, reconciliation_path, reconciliation_sha256)
    else:
        for field in ("registry_accepted", "independent_exact_gold"):
            if field in report and not _positive_count(report[field]):
                raise ValueError(f"{field} must be an explicit positive integer at {path}")
        if "independent_exact_gold" not in report:
            raise ValueError(f"independent_exact_gold requires positive proof or reconciliation at {path}")
        if not _positive_count(report.get("registry_accepted")):
            raise ValueError(f"registry_accepted must be an explicit positive integer at {path}")
        _validate_generic_decision_evidence(report, path, f"wave3-{batch}", merged, final_verification)
    inputs = report.get("inputs") or {}
    expected = {
        "source_rows_sha256": merged / "rows.jsonl",
        "source_manifest_sha256": merged / "manifest.json",
        "source_prompts_sha256": merged / "prompts.jsonl",
        "source_ledger_sha256": merged / "calls.jsonl",
        "final_verification_sha256": final_verification,
    }
    for key, current in expected.items():
        if not current.is_file() or inputs.get(key) != sha256_file(current):
            raise ValueError(f"admission input binding mismatch: {path}:{key}")
    if require_modern_bindings and root is not None:
        missing_modern = not inputs.get("source_commit") or not inputs.get("dedup_manifest_sha256") or not inputs.get("dedup_corpus_sha256")
        if missing_modern:
            legacy_path = root / f"wave3-{batch}-legacy-admission-binding.json"
            if not legacy_path.is_file():
                raise ValueError(f"admission report lacks modern bindings and no legacy reconciliation exists: {path}")
            legacy = read_json(legacy_path)
            if legacy.get("reconciled") is not True:
                raise ValueError(f"legacy admission binding is not reconciled: {legacy_path}")
            if legacy.get("rows_sha256") != sha256_file(merged / "rows.jsonl"):
                raise ValueError(f"legacy admission rows binding mismatch: {legacy_path}")
            dedup_path = root / f"wave3-{batch}-dedup-hashes.json"
            if not dedup_path.is_file() or legacy.get("dedup_manifest_sha256") != sha256_file(dedup_path):
                raise ValueError(f"legacy admission dedup manifest mismatch: {legacy_path}")
            corpus_dir = root / corpus_dir_name(batch)
            for name, digest in (legacy.get("dedup_corpus_sha256") or {}).items():
                current = corpus_dir / name
                if not current.is_file() or sha256_file(current) != digest:
                    raise ValueError(f"legacy admission dedup corpus mismatch: {legacy_path}:{name}")
            inputs = {**inputs, **legacy}
    if expected_commit is not None and inputs.get("source_commit") != expected_commit:
        raise ValueError(f"admission source commit mismatch: {path}")
    if require_modern_bindings:
        if not inputs.get("source_commit"):
            raise ValueError(f"admission report lacks source_commit binding: {path}")
        if not inputs.get("dedup_manifest_sha256") or not inputs.get("dedup_corpus_sha256"):
            raise ValueError(f"admission report lacks dedup bindings: {path}")
        if root is not None:
            dedup_path = root / f"wave3-{batch}-dedup-hashes.json"
            if not dedup_path.is_file() or inputs["dedup_manifest_sha256"] != sha256_file(dedup_path):
                raise ValueError(f"admission dedup manifest binding mismatch: {path}")
            corpus_dir = root / corpus_dir_name(batch)
            for name, digest in (inputs["dedup_corpus_sha256"] or {}).items():
                current = corpus_dir / name
                if not current.is_file() or sha256_file(current) != digest:
                    raise ValueError(f"admission dedup corpus binding mismatch: {path}:{name}")
    validate_final_verification(final_verification, merged)
    return report


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def active_stage_processes() -> list[str]:
    completed = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True)
    active = []
    own_pid = str(os.getpid())
    for line in completed.stdout.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2 or not fields[0].isdigit() or fields[0] == own_pid:
            continue
        if _stage_process_kind(fields[1].split()) == "stage":
            active.append(line.strip())
    return active


@contextmanager
def stage_lock(root: Path):
    path = root / "persistent-admission-stage.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another admission stage holds {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def run_command(command: list[str], *, cwd: Path, log_prefix: Path, root: Path) -> None:
    with stage_lock(root):
        active = active_stage_processes()
        if active:
            raise RuntimeError(f"another admission/finalization stage is active: {active[:3]}")
        log_prefix.parent.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
        log_prefix.with_suffix(".out").write_text(completed.stdout)
        log_prefix.with_suffix(".err").write_text(completed.stderr)
        log_prefix.with_suffix(".exit").write_text(str(completed.returncode) + "\n")
        if completed.returncode:
            raise RuntimeError(f"command failed ({completed.returncode}): {' '.join(command)}\n{completed.stderr[-4000:]}")


def corpus_dir_name(batch: str) -> str:
    return "dedup_corpora_wave3_" + batch.replace("-", "_")


def ensure_dedup_chain(root: Path, batch: str, previous_batch: str, previous_rows: Path, expected_rows_sha256: str) -> tuple[Path, Path, dict[str, str]]:
    """Create or verify the cumulative corpus chain for one batch."""
    if not previous_rows.is_file():
        raise FileNotFoundError(f"previous finalized rows are required: {previous_rows}")
    if sha256_file(previous_rows) != expected_rows_sha256:
        raise ValueError(f"predecessor rows do not match the admitted rows hash: {previous_rows}")
    previous_dedup_path = root / f"wave3-{previous_batch}-dedup-hashes.json"
    previous_corpus = root / corpus_dir_name(previous_batch)
    previous = read_json(previous_dedup_path)
    for name, digest in previous.items():
        path = previous_corpus / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"previous dedup corpus mismatch: {path}")
    rows_digest = sha256_file(previous_rows)
    dedup = dict(previous)
    rows_name = f"wave3-{previous_batch}-rows.jsonl"
    dedup[rows_name] = rows_digest
    corpus_dir = root / corpus_dir_name(batch)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for name, digest in previous.items():
        destination = corpus_dir / name
        source = previous_corpus / name
        if destination.exists() or destination.is_symlink():
            if sha256_file(destination) != digest:
                raise ValueError(f"existing dedup corpus mismatch: {destination}")
        else:
            os.symlink(source, destination)
    rows_destination = corpus_dir / rows_name
    if rows_destination.exists() or rows_destination.is_symlink():
        if sha256_file(rows_destination) != rows_digest:
            raise ValueError(f"existing previous-rows corpus mismatch: {rows_destination}")
    else:
        os.symlink(previous_rows, rows_destination)
    for name, digest in dedup.items():
        if sha256_file(corpus_dir / name) != digest:
            raise ValueError(f"dedup chain hash mismatch: {corpus_dir / name}")
    dedup_path = root / f"wave3-{batch}-dedup-hashes.json"
    if dedup_path.exists():
        if read_json(dedup_path) != dedup:
            raise ValueError(f"existing dedup manifest differs: {dedup_path}")
    else:
        atomic_json(dedup_path, dedup)
    return dedup_path, corpus_dir, dedup


def merge_verification(root: Path, batch: str, merged: Path) -> Path:
    path = root / f"wave3-{batch}-merge-verification.json"
    prompts = merged / "prompts.jsonl"
    calls = merged / "calls.jsonl"
    evidence_path = merged / "generation_admission_evidence.json"
    for required in (prompts, calls, evidence_path):
        if not required.is_file():
            raise FileNotFoundError(required)
    evidence = read_json(evidence_path)
    value = {
        "verification": "PASS",
        "batch": batch,
        "prompt_sha256": sha256_file(prompts),
        "ledger_sha256": sha256_file(calls),
        "evidence_sha256": sha256_file(evidence_path),
        "prompts": count_lines(prompts),
        "ledger_records": count_lines(calls),
        "merged_dir": str(merged),
    }
    if evidence.get("prompts_sha256") != value["prompt_sha256"]:
        raise ValueError(f"merged prompt hash mismatch: {merged}")
    if evidence.get("ledger_sha256") != value["ledger_sha256"]:
        raise ValueError(f"merged ledger hash mismatch: {merged}")
    if path.exists():
        existing = read_json(path)
        if existing.get("verification") != "PASS" or existing.get("batch") != batch:
            raise ValueError(f"existing merge verification is not a PASS for {batch}: {path}")
        for key in ("prompt_sha256", "ledger_sha256", "evidence_sha256", "prompts", "ledger_records"):
            if existing.get(key) != value[key]:
                raise ValueError(f"existing merge verification mismatch: {path}:{key}")
    else:
        atomic_json(path, value)
    return path


def validate_plan_shards(plan: Path) -> list[Path]:
    plan_json_path = plan / "plan.json"
    complete_path = plan / "COMPLETE.json"
    if not plan_json_path.is_file() or not complete_path.is_file():
        raise ValueError(f"plan metadata is required: {plan}")
    if not strict_complete(read_json(complete_path)):
        raise ValueError(f"batch is not complete: {plan}")
    plan_json = read_json(plan_json_path)
    expected = plan_json.get("shards")
    if not isinstance(expected, int) or expected <= 0:
        raise ValueError(f"plan has no valid shard count: {plan_json_path}")
    shards = sorted(path for path in plan.glob("shard-*") if path.is_dir())
    if len(shards) != expected:
        raise ValueError(f"expected {expected} shards, found {len(shards)}: {plan}")
    for shard in shards:
        marker = shard / "COMPLETE.json"
        if not marker.is_file() or not strict_complete(read_json(marker)):
            raise ValueError(f"shard is not complete: {shard}")
        files = read_json(marker).get("files") or {}
        for name in ("prompts.jsonl", "calls.jsonl", "generation_admission_evidence.json"):
            current = shard / name
            if not current.is_file() or files.get(name) != sha256_file(current):
                raise ValueError(f"shard completion hash mismatch: {shard}:{name}")
    return shards


def validate_premerged_evidence(merged: Path) -> None:
    evidence = read_json(merged / "generation_admission_evidence.json")
    provenance = evidence.get("retry_merge") or evidence.get("merge") or {}
    shards = provenance.get("shards") or []
    if not shards:
        raise ValueError(f"premerged evidence lacks shard provenance: {merged}")
    for entry in shards:
        directory = Path(entry.get("directory") or "")
        for key, name in (("prompts_sha256", "prompts.jsonl"), ("ledger_sha256", "calls.jsonl"), ("evidence_sha256", "generation_admission_evidence.json")):
            current = directory / name
            if not current.is_file() or entry.get(key) != sha256_file(current):
                raise ValueError(f"premerged shard provenance mismatch: {directory}:{name}")


def ensure_merged(root: Path, repo: Path, batch: str, plan: Path, merged: Path, policy: Path, gateway: Path) -> Path:
    required = [merged / name for name in ("prompts.jsonl", "calls.jsonl", "generation_admission_evidence.json")]
    if all(path.is_file() for path in required):
        if plan.resolve() == merged.resolve():
            validate_premerged_evidence(merged)
        else:
            validate_plan_shards(plan)
        return merge_verification(root, batch, merged)
    if merged.exists() and any(merged.iterdir()):
        raise ValueError(f"partial merge output refuses overwrite: {merged}")
    shards = validate_plan_shards(plan)
    command = [
        sys.executable,
        "-m",
        "data.generator_bakeoff.scale_cli",
        "merge",
        "--dirs",
        *[str(path) for path in shards],
        "--out",
        str(merged),
        "--admission-manifest",
        str(policy),
        "--gateway-evidence",
        str(gateway),
    ]
    run_command(command, cwd=repo, log_prefix=root / "logs" / f"wave3-{batch}-merge", root=root)
    return merge_verification(root, batch, merged)


def ensure_finalized(root: Path, repo: Path, batch: str, merged: Path, merge_report: Path, previous_batch: str, policy: Path, gateway: Path, refs: Path, protected_hashes: Path,
                     reconciliation_path: Path | None = None, reconciliation_sha256: str | None = None) -> Path:
    manifest = merged / "manifest.json"
    rows = merged / "rows.jsonl"
    rejected = merged / "rejected.jsonl"
    existing = [path.exists() for path in (manifest, rows, rejected)]
    if any(existing) and not all(existing):
        raise ValueError(f"partial finalize output refuses overwrite: {merged}")
    previous_merged = root / f"wave3-{previous_batch}-merged"
    previous_rows = previous_merged / "rows.jsonl"
    previous_manifest = previous_merged / "manifest.json"
    if not previous_manifest.is_file():
        raise FileNotFoundError(f"predecessor manifest is required: {previous_manifest}")
    previous_rows_hash = sha256_file(previous_rows)
    if read_json(previous_manifest).get("rows_sha256") != previous_rows_hash:
        raise ValueError(f"predecessor manifest rows hash mismatch: {previous_manifest}")
    previous_admission = root / f"wave3-{previous_batch}-registry-admitted/admission-verification.json"
    previous_final = root / f"wave3-{previous_batch}-final-verification.json"
    if not previous_admission.is_file() or not previous_final.is_file():
        raise ValueError(f"predecessor is not admitted: {previous_batch}")
    previous_commit = source_commit(root, previous_batch, root / f"wave3-{previous_batch}-plan")
    validate_admission_report(previous_admission, previous_batch, previous_merged, previous_final, expected_commit=previous_commit, require_modern_bindings=True, root=root, reconciliation_path=reconciliation_path, reconciliation_sha256=reconciliation_sha256)
    if manifest.is_file():
        finalized = read_json(manifest)
        if finalized.get("rows_sha256") != sha256_file(rows):
            raise ValueError(f"existing finalized rows hash mismatch: {merged}")
        final_verification = root / f"wave3-{batch}-final-verification.json"
        if final_verification.is_file():
            validate_final_verification(final_verification, merged)
        return manifest
    dedup_path, corpus_dir, dedup = ensure_dedup_chain(root, batch, previous_batch, previous_rows, previous_rows_hash)
    evidence = read_json(merged / "generation_admission_evidence.json")
    if sha256_file(merged / "prompts.jsonl") != evidence.get("prompts_sha256"):
        raise ValueError(f"prompt hash mismatch before finalize: {merged}")
    if sha256_file(merged / "calls.jsonl") != evidence.get("ledger_sha256"):
        raise ValueError(f"ledger hash mismatch before finalize: {merged}")
    report = read_json(merge_report)
    if report.get("verification") != "PASS":
        raise ValueError(f"merge verification is not PASS: {merge_report}")
    command = [
        sys.executable,
        "-m",
        "data.v3.gen_stage",
        "finalize",
        "--dir",
        str(merged),
        "--reference-dir",
        str(refs),
        "--quotas",
        "choice=9000,noul=6000,score=5000",
        "--admission-manifest",
        str(policy),
        "--reference-manifest",
        str(protected_hashes),
        "--dedup-manifest",
        str(dedup_path),
        "--require-distinct-solver",
        "--gateway-evidence",
        str(gateway),
        "--generation-evidence",
        str(merged / "generation_admission_evidence.json"),
    ]
    for name in sorted(dedup):
        command.extend(["--dedup-corpus", str(corpus_dir / name)])
    run_command(command, cwd=repo, log_prefix=root / "logs" / f"wave3-{batch}-finalize", root=root)
    if not manifest.is_file():
        raise RuntimeError(f"finalize did not write manifest: {manifest}")
    return manifest


def ensure_verified(root: Path, repo: Path, batch: str, merged: Path, merge_report: Path, dedup_path: Path, corpus_dir: Path, verify_script: Path) -> Path:
    output = root / f"wave3-{batch}-final-verification.json"
    if output.is_file():
        validate_final_verification(output, merged)
        return output
    reconciliation = root / f"wave3-{batch}-finalize-reconciliation.json"
    command = [
        sys.executable,
        str(verify_script),
        "--root",
        str(root),
        "--repo",
        str(repo),
        "--source-dir",
        str(merged),
        "--dedup-manifest",
        str(dedup_path),
        "--corpus-dir",
        str(corpus_dir),
        "--finalize-log-prefix",
        f"wave3-{batch}-finalize",
        "--output",
        str(output),
        "--merge-verification",
        str(merge_report),
    ]
    if reconciliation.is_file():
        command.extend(["--allow-unlogged-finalize", "--finalize-reconciliation", str(reconciliation)])
    run_command(command, cwd=repo, log_prefix=root / "logs" / f"wave3-{batch}-verify", root=root)
    validate_final_verification(output, merged)
    return output


def source_commit(root: Path, batch: str, plan: Path, default: str = PINNED_SOURCE_COMMIT) -> str:
    candidates = [plan / "plan.json", root / f"wave3-{batch}-plan-verification.json"]
    for path in candidates:
        if path.is_file():
            value = read_json(path).get("source_commit")
            if value:
                return str(value)
    if default:
        return default
    raise ValueError(f"source commit not found for {batch}")


def ensure_admitted(root: Path, repo: Path, batch: str, merged: Path, final_verification: Path, admission_script: Path, commit: str,
                    reconciliation_path: Path | None = None, reconciliation_sha256: str | None = None) -> Path:
    out = root / f"wave3-{batch}-registry-admitted"
    report = out / "admission-verification.json"
    final_verification = root / f"wave3-{batch}-final-verification.json"
    if report.is_file():
        validate_admission_report(report, batch, merged, final_verification, expected_commit=commit, require_modern_bindings=True, root=root, reconciliation_path=reconciliation_path, reconciliation_sha256=reconciliation_sha256)
        return report
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"partial admission output refuses overwrite: {out}")
    if out.exists():
        out.rmdir()
    command = [
        sys.executable,
        str(admission_script),
        "--root",
        str(root),
        "--repo",
        str(repo),
        "--batch-id",
        f"wave3-{batch}",
        "--source-dir",
        str(merged),
        "--out",
        str(out),
        "--final-verification",
        str(final_verification),
        "--source-commit",
        commit,
    ]
    run_command(command, cwd=repo, log_prefix=root / "logs" / f"wave3-{batch}-admission", root=root)
    # A newly created report has no legacy sidecar of its own; never inherit one.
    validate_admission_report(report, batch, merged, final_verification, expected_commit=commit, require_modern_bindings=True, root=root)
    return report


def process_batch(args: argparse.Namespace, batch: str, plan: Path, previous_batch: str) -> dict[str, Any]:
    root = args.root
    repo = args.repo
    merged = root / f"wave3-{batch}-merged"
    policy = root / "main-policy/alcf_owner_decision.json"
    gateway = root / "main-production/repo/results/v3_production/wave2/gateway_models.json"
    refs = root / "protected_refs"
    protected_hashes = root / "protected_hashes.json"
    admission_report = root / f"wave3-{batch}-registry-admitted/admission-verification.json"
    final_verification_path = root / f"wave3-{batch}-final-verification.json"
    if admission_report.is_file():
        commit = source_commit(root, batch, plan)
        validate_admission_report(admission_report, batch, merged, final_verification_path, expected_commit=commit, require_modern_bindings=True, root=root, reconciliation_path=getattr(args, "reconciliation", None), reconciliation_sha256=getattr(args, "reconciliation_sha256", None))
        return {"batch": batch, "status": "already_admitted", "report": str(admission_report)}
    merge_report = ensure_merged(root, repo, batch, plan, merged, policy, gateway)
    manifest = ensure_finalized(root, repo, batch, merged, merge_report, previous_batch, policy, gateway, refs, protected_hashes,
                                getattr(args, "reconciliation", None), getattr(args, "reconciliation_sha256", None))
    dedup_path = root / f"wave3-{batch}-dedup-hashes.json"
    corpus_dir = root / corpus_dir_name(batch)
    final_verification = ensure_verified(root, repo, batch, merged, merge_report, dedup_path, corpus_dir, args.verify_script)
    commit = source_commit(root, batch, plan)
    report = ensure_admitted(root, repo, batch, merged, final_verification, args.admission_script, commit)
    return {
        "batch": batch,
        "status": "admitted",
        "manifest": str(manifest),
        "final_verification": str(final_verification),
        "admission": str(report),
    }


def _is_excluded_artifact(path: Path) -> bool:
    directory = path if path.is_dir() else path.parent
    name = directory.name.lower()
    return "reservoir" in name or "superseded" in name


def _scoped_reconciliation_args(
    report_path: Path,
    reconciliation_path: Path | None,
    reconciliation_sha256: str | None,
    checkpoint_path: Path | None,
    *,
    required: bool | None = None,
) -> tuple[Path | None, str | None, Path | None]:
    """Bind one supplied sidecar hash to one report, never to every report.

    Healthy reports with explicit positive counts retain their normal full
    verification path. Incomplete reports fail closed unless this report's own
    bytes match the supplied hash. A supplied hash that matches no active report
    is rejected by the worker rather than silently applied to another batch.
    """
    if required is None:
        if not report_path.is_file():
            return None, None, checkpoint_path
        report = read_json(report_path)
        required = any(field not in report for field in ("registry_accepted", "independent_exact_gold"))
    if reconciliation_path is None and reconciliation_sha256 is None:
        return None, None, checkpoint_path
    if reconciliation_path is None:
        raise ValueError(f"reconciliation hash requires a sidecar path: {report_path}")
    if reconciliation_sha256 is not None and reconciliation_sha256 != sha256_file(report_path):
        if required:
            raise ValueError(f"reconciliation hash does not match report: {report_path}")
        return None, None, checkpoint_path
    return reconciliation_path, reconciliation_sha256, checkpoint_path


def _validate_reconciliation_target(args: argparse.Namespace) -> None:
    """Reject a supplied report hash that matches no active root report."""
    expected = getattr(args, "reconciliation_sha256", None)
    if expected is None:
        return
    if getattr(args, "reconciliation", None) is None:
        raise ValueError("--reconciliation-sha256 requires --reconciliation")
    for path in sorted(args.root.glob("*-admitted/admission-verification.json")):
        if _is_excluded_artifact(path) or "V2-SALVAGE" in str(path):
            continue
        if sha256_file(path) == expected:
            return
    raise ValueError(f"reconciliation hash does not match any active report: {expected}")


def _seed_decision(root: Path, batch: str, batch_dir: Path | None = None,
                   reconciliation_path: Path | None = None, reconciliation_sha256: str | None = None,
                   checkpoint_path: Path | None = None,
                   quarantine_view: Mapping[str, Any] | None = None, *,
                   defer_missing_counts: bool = False) -> tuple[str, Path] | None:
    """Return the effective root-level decision, with reservoir taking priority."""
    admitted_path = root / f"{batch}-admitted" / "admission-verification.json"
    reservoir_path = root / f"{batch}-reservoir" / "admission-verification.json"
    if reservoir_path.is_file():
        report = read_json(reservoir_path)
        if report.get("batch_id") != batch or report.get("verification") != "RESERVOIR" or report.get("registry_accepted") != 0:
            raise ValueError(f"invalid reservoir decision: {reservoir_path}")
        return "reservoir", reservoir_path
    if quarantine_view is not None and batch in quarantine_view["batch_ids"]:
        expected_report = quarantine_view["report_paths"].get(batch)
        expected_dir = Path(quarantine_view["batch_dirs"][batch]).resolve()
        if batch_dir is not None and batch_dir.resolve() != expected_dir:
            raise ValueError(f"covered quarantine source directory mismatch: {batch}")
        if expected_report is None:
            return "quarantined", expected_dir
        from data.v3.quarantine_runtime import _same_file
        if not _same_file(admitted_path, Path(expected_report)):
            raise ValueError(f"covered quarantine report path mismatch: {batch}")
        report = read_json(admitted_path)
        if (report.get("batch_id") != batch or report.get("verification") != "PASS"
                or report.get("registry_accepted") != 0 or report.get("independent_exact_gold") != 0):
            raise ValueError(f"covered quarantine report is not original PASS/0: {batch}")
        return "quarantined", admitted_path
    if admitted_path.is_file():
        report = read_json(admitted_path)
        if report.get("batch_id") != batch or report.get("verification") != "PASS":
            raise ValueError(f"existing seed admission is not a PASS for {batch}: {admitted_path}")
        _reject_explicit_zero(report, admitted_path)
        reconciliation_path, reconciliation_sha256, checkpoint_path = _scoped_reconciliation_args(
            admitted_path, reconciliation_path, reconciliation_sha256, checkpoint_path,
        )
        if batch_dir is not None:
            _decision_counts(report, admitted_path, batch_dir, admitted_path.parent,
                             reconciliation_path, reconciliation_sha256, checkpoint_path)
        else:
            # Only full startup may defer absent legacy counts to its final
            # verifier.  Standalone discovery remains strict; present invalid
            # values and explicit zero are never deferred.
            for field in ("registry_accepted", "independent_exact_gold"):
                if field in report and not _positive_count(report[field]):
                    raise ValueError(f"{field} requires positive proof or reconciliation at {admitted_path}")
                if field not in report and (not defer_missing_counts or reconciliation_path is None):
                    raise ValueError(f"{field} requires positive proof or reconciliation at {admitted_path}")
        return "admitted", admitted_path
    return None


def discover_known_seed_manifests(root: Path, reconciliation_path: Path | None = None,
                                  reconciliation_sha256: str | None = None,
                                  checkpoint_path: Path | None = None,
                                  quarantine_view: Mapping[str, Any] | None = None) -> list[Path]:
    """Select active public-seed manifests; salvage and held evidence stay separate."""
    return _discover_known_seed_manifests(
        root, reconciliation_path, reconciliation_sha256, checkpoint_path,
        quarantine_view,
    )


def _discover_known_seed_manifests(root: Path, reconciliation_path: Path | None = None,
                                   reconciliation_sha256: str | None = None,
                                   checkpoint_path: Path | None = None,
                                   quarantine_view: Mapping[str, Any] | None = None, *,
                                   defer_missing_counts: bool = False) -> list[Path]:
    """Implementation with an explicit, private startup-only deferral mode."""
    known = {
        path.resolve()
        for pattern in ("wave3-*-registry-admitted/m3-split.json", "*-admitted/m3-split.json")
        for path in root.glob(pattern)
        if "V2-SALVAGE" not in str(path)
        and not _is_excluded_artifact(path)
        and (path.parent / "admission-verification.json").is_file()
    }
    active = set()
    for path in sorted(known):
        report_path = path.parent / "admission-verification.json"
        report = read_json(report_path)
        batch = report.get("batch_id")
        if not isinstance(batch, str) or report.get("verification") != "PASS":
            raise ValueError(f"known manifest lacks a valid PASS report: {report_path}")
        if quarantine_view is not None and batch in quarantine_view["batch_ids"]:
            expected = quarantine_view["report_paths"].get(batch)
            from data.v3.quarantine_runtime import _same_file
            if expected is None or not _same_file(report_path, Path(expected)):
                raise ValueError(f"covered known-manifest report path mismatch: {batch}")
            if (report.get("registry_accepted") != 0 or report.get("independent_exact_gold") != 0
                    or path.parent.name != f"{batch}-admitted"):
                raise ValueError(f"covered known-manifest report is not original PASS/0: {batch}")
            continue
        if batch.startswith("wave3-"):
            # Generic reports use final-verification/source-manifest semantics,
            # not the seed-only root/{batch}-admitted lookup.
            _reject_explicit_zero(report, report_path)
            _scoped_reconciliation_args(
                report_path, reconciliation_path, reconciliation_sha256, checkpoint_path,
            )
            if path.parent.name not in {f"{batch}-admitted", f"{batch}-registry-admitted"}:
                raise ValueError(f"generic manifest batch/report mismatch: {path}:{report_path}")
            active.add(path)
            continue
        decision = _seed_decision(root, batch, reconciliation_path=reconciliation_path,
                                  reconciliation_sha256=reconciliation_sha256, checkpoint_path=checkpoint_path,
                                  quarantine_view=quarantine_view,
                                  defer_missing_counts=defer_missing_counts)
        if decision is not None and decision[0] == "reservoir":
            continue
        if path.parent.name == f"{batch}-admitted":
            active.add(path)
            continue
        raise ValueError(f"known manifest batch/report mismatch: {path}:{report_path}")
    return sorted(active)


def discover_seed_batches(roots: list[Path], state: Mapping[str, Any], prefixes: list[str] | None = None, *,
                          output_root: Path | None = None, reconciliation_path: Path | None = None,
                          reconciliation_sha256: str | None = None,
                          checkpoint_path: Path | None = None,
                          quarantine_view: Mapping[str, Any] | None = None) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    covered_dirs = ({Path(value).resolve() for value in quarantine_view["batch_dirs"].values()}
                    if quarantine_view is not None else set())
    for root in roots:
        if not root.is_dir():
            continue
        for complete in sorted(root.rglob("COMPLETE.json")):
            batch_dir = complete.parent
            if _is_excluded_artifact(batch_dir) or batch_dir.resolve() in covered_dirs:
                continue
            try:
                marker = read_json(complete)
            except Exception:
                continue
            if marker.get("complete") is not True:
                continue
            if not (batch_dir / "prompts.jsonl").is_file() or not (batch_dir / "generations.jsonl").is_file():
                continue
            name = str(read_json(batch_dir / "build_report.json").get("namespace") or batch_dir.name) if (batch_dir / "build_report.json").is_file() else batch_dir.name
            if prefixes and not any(name.startswith(prefix) for prefix in prefixes):
                continue
            decision_root = output_root.resolve() if output_root is not None else batch_dir.parent
            decision = _seed_decision(decision_root, name, batch_dir,
                                      reconciliation_path, reconciliation_sha256, checkpoint_path,
                                      quarantine_view)
            if decision is not None and decision[0] == "reservoir":
                continue
            found.append((name, batch_dir))
    unique: dict[str, Path] = {}
    for name, path in found:
        if name in unique and unique[name] != path:
            raise ValueError(f"duplicate seed batch namespace across roots: {name}")
        unique[name] = path
    return sorted(unique.items(), key=lambda item: (str(item[1]), item[0]))


def _seed_admission_command(
    args: argparse.Namespace,
    batch: str,
    batch_dir: Path,
    out: Path,
    known: list[Path],
    *,
    verify_existing: bool = False,
) -> list[str]:
    command = [
        sys.executable,
        str(args.seed_admission_script),
        "--batch-dir",
        str(batch_dir),
        "--repo",
        str(args.repo),
        "--recipe",
        str(args.seed_recipe),
        "--batch-id",
        batch,
        "--protected-dir",
        str(args.seed_protected_dir),
        "--protected-manifest",
        str(args.seed_protected_manifest),
        "--protected-hashes",
        str(args.seed_protected_hashes),
        "--out",
        str(out),
    ]
    if verify_existing:
        command.append("--verify-existing")
        report_path = out / "admission-verification.json"
        reconciliation, reconciliation_sha256, checkpoint = _scoped_reconciliation_args(
            report_path,
            getattr(args, "reconciliation", None),
            getattr(args, "reconciliation_sha256", None),
            getattr(args, "checkpoint", None),
        )
        if reconciliation is not None:
            command.extend(["--reconciliation", str(reconciliation)])
        if reconciliation_sha256 is not None:
            command.extend(["--reconciliation-sha256", str(reconciliation_sha256)])
        if checkpoint is not None:
            command.extend(["--checkpoint", str(checkpoint)])
    for manifest in known:
        command.extend(["--known-manifest", str(manifest)])
    return command


def process_seed_batch(args: argparse.Namespace, batch: str, batch_dir: Path, known: list[Path]) -> dict[str, Any]:
    if _is_excluded_artifact(batch_dir):
        raise ValueError(f"excluded seed artifact cannot be admitted: {batch_dir}")
    if not args.seed_admission_script:
        raise ValueError("--seed-admission-script is required for seed batches")
    required = (
        args.seed_recipe,
        args.seed_protected_dir,
        args.seed_protected_manifest,
        args.seed_protected_hashes,
    )
    if any(path is None for path in required):
        raise ValueError("seed recipe/protected arguments are required")
    decision = _seed_decision(
        args.root, batch, batch_dir,
        getattr(args, "reconciliation", None), getattr(args, "reconciliation_sha256", None),
        getattr(args, "checkpoint", None), getattr(args, "quarantine_view", None),
    )
    if decision is not None:
        status, report_path = decision
        if status == "reservoir":
            return {"batch": batch, "status": "reservoir_skipped", "report": str(report_path), "registry_accepted": 0}
        if status == "quarantined":
            view = getattr(args, "quarantine_view", None)
            current = getattr(args, "current_worker_state", None)
            if view is None or current is None or current.get("batches", {}).get(batch) != view["worker_batches"][batch]:
                raise ValueError(f"covered worker quarantine state mismatch: {batch}")
            return dict(view["worker_batches"][batch])
        command = _seed_admission_command(args, batch, batch_dir, report_path.parent, [], verify_existing=True)
        run_command(command, cwd=args.repo, log_prefix=args.root / "logs" / f"{batch}-seed-reverification", root=args.root)
        return {"batch": batch, "status": "already_admitted", "report": str(report_path)}
    out = args.root / f"{batch}-admitted"
    report_path = out / "admission-verification.json"
    command = _seed_admission_command(args, batch, batch_dir, out, known)
    run_command(command, cwd=args.repo, log_prefix=args.root / "logs" / f"{batch}-seed-admission", root=args.root)
    verify_command = _seed_admission_command(args, batch, batch_dir, out, [], verify_existing=True)
    run_command(verify_command, cwd=args.repo, log_prefix=args.root / "logs" / f"{batch}-seed-admission-binding", root=args.root)
    report = read_json(report_path)
    if report.get("verification") != "PASS" or report.get("batch_id") != batch:
        raise ValueError(f"seed admission failed: {report_path}")
    reconciliation, reconciliation_sha256, checkpoint = _scoped_reconciliation_args(
        report_path,
        getattr(args, "reconciliation", None),
        getattr(args, "reconciliation_sha256", None),
        getattr(args, "checkpoint", None),
    )
    _decision_counts(
        report, report_path, batch_dir, out,
        reconciliation, reconciliation_sha256, checkpoint,
    )
    return {
        "batch": batch,
        "status": "admitted",
        "report": str(report_path),
        "registry_accepted": report.get("registry_accepted"),
        "accepted_by_type": report.get("accepted_by_type"),
        "final_manifest_sha256": report.get("final_manifest_sha256"),
    }


def _require_seed_configuration(args: argparse.Namespace) -> None:
    required_files = (
        args.seed_admission_script, args.seed_recipe,
        args.seed_protected_manifest, args.seed_protected_hashes,
    )
    if any(path is None or not Path(path).is_file() for path in required_files):
        raise ValueError("active seed decisions require existing admission/recipe/protected files")
    if args.seed_protected_dir is None or not Path(args.seed_protected_dir).is_dir():
        raise ValueError("active seed decisions require an existing protected directory")


def _generic_startup_reports(root: Path) -> list[tuple[str, Path]]:
    reports = []
    for path in sorted(root.glob("wave3-*-admitted/admission-verification.json")):
        if _is_excluded_artifact(path) or "V2-SALVAGE" in str(path):
            continue
        report = read_json(path)
        _reject_explicit_zero(report, path)
        batch_id = report.get("batch_id")
        if (not isinstance(batch_id, str) or not batch_id.startswith("wave3-")
                or report.get("verification") != "PASS"
                or path.parent.name not in {f"{batch_id}-admitted", f"{batch_id}-registry-admitted"}):
            raise ValueError(f"active generic admission identity is invalid: {path}")
        reports.append((batch_id[len("wave3-"):], path))
    return reports


def _seed_source_for_report(args: argparse.Namespace, batch: str,
                            discovered: dict[str, Path]) -> Path:
    candidates = []
    if batch in discovered:
        candidates.append(discovered[batch])
    public = args.root.parent / "public_seeds"
    candidates.extend(public / lane / batch for lane in ("continuous", "controller", ""))
    candidates.extend(Path(root) / batch for root in args.seed_root)
    existing = {path.resolve() for path in candidates if path.is_dir()}
    if len(existing) != 1:
        raise ValueError(f"active seed report {batch} has {len(existing)} canonical source directories")
    return next(iter(existing))


def _root_seed_reports(args: argparse.Namespace, *,
                       defer_missing_counts: bool = False) -> tuple[dict[str, Path], set[str]]:
    """Enumerate root decisions even when source COMPLETE/manifest is absent."""
    reservoirs: set[str] = set()
    for path in sorted(args.root.glob("*-reservoir/admission-verification.json")):
        if "V2-SALVAGE" in str(path) or "superseded" in str(path).lower():
            continue
        report = read_json(path)
        batch = report.get("batch_id")
        if not isinstance(batch, str) or not batch or batch.startswith("wave3-"):
            raise ValueError(f"active reservoir identity is invalid: {path}")
        if path.parent.name != f"{batch}-reservoir":
            raise ValueError(f"reservoir directory identity mismatch: {path} claims {batch}")
        decision = _seed_decision(
            args.root, batch, None, args.reconciliation,
            args.reconciliation_sha256, args.checkpoint,
            getattr(args, "quarantine_view", None),
            defer_missing_counts=defer_missing_counts)
        if decision is None or decision[0] != "reservoir" or decision[1].resolve() != path.resolve():
            raise ValueError(f"active reservoir decision mismatch: {path}")
        reservoirs.add(batch)
    reports: dict[str, Path] = {}
    for path in sorted(args.root.glob("*-admitted/admission-verification.json")):
        if _is_excluded_artifact(path) or "V2-SALVAGE" in str(path):
            continue
        report = read_json(path)
        batch = report.get("batch_id")
        if not isinstance(batch, str) or not batch:
            raise ValueError(f"active seed report identity is invalid: {path}")
        view = getattr(args, "quarantine_view", None)
        if view is not None and batch in view["batch_ids"]:
            if path.parent.name != f"{batch}-admitted":
                raise ValueError(f"seed report directory identity mismatch: {path} claims {batch}")
            expected = view["report_paths"].get(batch)
            from data.v3.quarantine_runtime import _same_file
            if expected is None or not _same_file(path, Path(expected)):
                raise ValueError(f"covered root report path mismatch: {batch}")
            if report.get("registry_accepted") != 0 or report.get("independent_exact_gold") != 0:
                raise ValueError(f"covered root report is not original PASS/0: {batch}")
            continue
        if batch.startswith("wave3-"):
            if path.parent.name not in {f"{batch}-admitted", f"{batch}-registry-admitted"}:
                raise ValueError(f"generic report directory identity mismatch: {path}")
            continue  # generic reports are fully validated separately below
        if path.parent.name != f"{batch}-admitted":
            raise ValueError(f"seed report directory identity mismatch: {path} claims {batch}")
        decision = _seed_decision(
            args.root, batch, None, args.reconciliation,
            args.reconciliation_sha256, args.checkpoint,
            getattr(args, "quarantine_view", None),
            defer_missing_counts=defer_missing_counts)
        if batch in reservoirs:
            if decision is None or decision[0] != "reservoir":
                raise ValueError(f"reservoir precedence mismatch for {batch}: {path}")
            continue
        if decision is None or decision[0] != "admitted" or decision[1].resolve() != path.resolve():
            raise ValueError(f"active seed report decision mismatch: {path}")
        reports[batch] = path
    return reports, reservoirs


def validate_startup_decisions(args: argparse.Namespace, batches: list[tuple[str, Path]]) -> list[Path]:
    """Fully verify every existing active decision without writing artifacts/state."""
    _validate_reconciliation_target(args)
    quarantine_view = getattr(args, "quarantine_view", None)
    known = _discover_known_seed_manifests(
        args.root, args.reconciliation, args.reconciliation_sha256, args.checkpoint,
        quarantine_view, defer_missing_counts=True)
    seed_batches = discover_seed_batches(
        args.seed_root, {}, args.seed_namespace_prefix, output_root=args.root,
        reconciliation_path=args.reconciliation,
        reconciliation_sha256=args.reconciliation_sha256, checkpoint_path=args.checkpoint,
        quarantine_view=quarantine_view)
    discovered = dict(seed_batches)

    configured = dict(batches)
    for batch, report_path in _generic_startup_reports(args.root):
        manifest_path = report_path.parent / "m3-split.json"
        if not manifest_path.is_file():
            raise ValueError(f"active generic admission lacks registry manifest: {manifest_path}")
        registry = read_json(manifest_path)
        errors = __import__("data.v3.registry", fromlist=["verify_manifest"]).verify_manifest(registry)
        if errors:
            raise ValueError(f"active generic registry manifest is invalid: {manifest_path}:{errors}")
        plan = configured.get(batch, args.root / f"wave3-{batch}-plan")
        merged = args.root / f"wave3-{batch}-merged"
        final = args.root / f"wave3-{batch}-final-verification.json"
        commit = source_commit(args.root, batch, plan)
        validate_admission_report(
            report_path, batch, merged, final, expected_commit=commit,
            require_modern_bindings=True, root=args.root,
            reconciliation_path=args.reconciliation,
            reconciliation_sha256=args.reconciliation_sha256)

    active_seed_reports: dict[str, Path] = {}
    for manifest in known:
        report_path = manifest.parent / "admission-verification.json"
        report = read_json(report_path)
        batch = report.get("batch_id")
        if isinstance(batch, str) and not batch.startswith("wave3-"):
            active_seed_reports[batch] = report_path
    for batch, batch_dir in seed_batches:
        decision = _seed_decision(
            args.root, batch, batch_dir, args.reconciliation,
            args.reconciliation_sha256, args.checkpoint, quarantine_view)
        if decision is not None and decision[0] == "admitted":
            active_seed_reports[batch] = decision[1]
    root_reports, reservoirs = _root_seed_reports(args, defer_missing_counts=True)
    if quarantine_view is not None:
        for batch in quarantine_view["batch_ids"]:
            root_reports.pop(batch, None)
            active_seed_reports.pop(batch, None)
    active_seed_reports.update(root_reports)
    for batch in reservoirs:
        active_seed_reports.pop(batch, None)
    if seed_batches or active_seed_reports:
        _require_seed_configuration(args)
    for batch, report_path in sorted(active_seed_reports.items()):
        batch_dir = _seed_source_for_report(args, batch, discovered)
        reconciliation, reconciliation_sha256, checkpoint = _scoped_reconciliation_args(
            report_path, args.reconciliation, args.reconciliation_sha256, args.checkpoint,
        )
        verify_existing_admission(
            report_path, batch_dir, report_path.parent, batch, args.seed_recipe,
            reconciliation_path=reconciliation,
            reconciliation_sha256=reconciliation_sha256,
            checkpoint_path=checkpoint)
    return known


_MISSING = object()


def write_worker_state(args: argparse.Namespace, state_path: Path, state: dict[str, Any], batch_names: list[str]) -> None:
    """Validate covered disk entries and unrelated-change shape before writing."""
    import copy
    if args.quarantine_registry is None:
        atomic_json(state_path, state)
        return
    with stage_lock(args.root):
        from data.v3.quarantine_runtime import load_runtime_registry
        refreshed = copy.deepcopy(refresh_quarantine_from_disk(args, state_path, batch_names))
        view = args.quarantine_view
        if view is None:
            raise RuntimeError("quarantine registry view is missing before state write")
        refreshed_map = refreshed.get("batches") if isinstance(refreshed, dict) else None
        state_map = state.get("batches") if isinstance(state, dict) else None
        if not isinstance(refreshed_map, dict) or not isinstance(state_map, dict):
            raise RuntimeError("worker state batches must be objects before write")
        for batch in view["batch_ids"]:
            if refreshed_map.get(batch) != view["worker_batches"][batch] or state_map.get(batch) != view["worker_batches"][batch]:
                raise RuntimeError(f"covered worker state changed before write: {batch}")
        # Only additions or updates to unrelated batches are allowed. Covered
        # entries and top-level quarantine/history fields must remain bound.
        for key in set(refreshed) | set(state):
            if key == "batches":
                continue
            if key in {"pid", "started", "last_error"}:
                continue
            if refreshed.get(key) != state.get(key):
                raise RuntimeError(f"worker top-level state changed before write: {key}")
        def valid_result(value):
            return (isinstance(value, dict) and isinstance(value.get("status"), str)
                    and bool(value["status"].strip()))
        for batch in set(refreshed_map) | set(state_map):
            if batch in view["batch_ids"]:
                continue
            old = refreshed_map.get(batch, _MISSING)
            new = state_map.get(batch, _MISSING)
            if old is _MISSING and new is _MISSING:
                continue
            if old is _MISSING:
                # New unrelated results are allowed only with a valid result object.
                if not valid_result(new):
                    raise RuntimeError(f"invalid new unrelated worker result: {batch}")
                continue
            if new is _MISSING:
                raise RuntimeError(f"unrelated worker history deletion is forbidden: {batch}")
            if not valid_result(old) or not valid_result(new):
                raise RuntimeError(f"invalid unrelated worker history update: {batch}")
            if old != new:
                # Updates may change processing status and add result fields,
                # but may not erase or alter report/manifest/evidence history
                # from an existing entry. Missing historical fields are
                # carried forward into the persisted result.
                merged = dict(old)
                for field in set(old) | set(new):
                    if field == "status":
                        continue
                    if field in old and field in new:
                        if old[field] != new[field]:
                            raise RuntimeError(f"unrelated worker history field changed: {batch}:{field}")
                    elif field in new:
                        merged[field] = new[field]
                if "status" in new:
                    merged["status"] = new["status"]
                state_map[batch] = merged
        # Re-read covered state and revalidate the pinned registry/evidence after
        # acquiring the stage lock and immediately before the atomic replace.
        disk_again = read_json(state_path) if state_path.is_file() else None
        final_view = load_runtime_registry(
            args.quarantine_registry, args.quarantine_registry_sha256,
            worker_state=disk_again)
        if final_view["registry_sha256"] != view["registry_sha256"]:
            raise RuntimeError("quarantine registry changed before atomic write")
        for batch in view["batch_ids"]:
            if not isinstance(disk_again, dict) or disk_again.get("batches", {}).get(batch) != view["worker_batches"][batch]:
                raise RuntimeError(f"covered worker disk state changed before atomic write: {batch}")
        atomic_json(state_path, state)


def restart_worker_state(args: argparse.Namespace, state_path: Path, batch_names: list[str], *, pid: int, started: str,
                         stage_lock_held: bool = False) -> tuple[dict[str, Any], Path | None]:
    """Prepare, revalidate current disk, and atomically commit a guarded restart.

    The main worker holds the stage lock across validation and restart.  Direct
    callers retain the default locking behavior; passing stage_lock_held avoids
    reacquiring the same non-reentrant flock during that outer critical section.
    """
    if args.quarantine_registry is None:
        return initialize_worker_state(state_path, pid=pid, started=started)
    with nullcontext() if stage_lock_held else stage_lock(args.root):
        current = refresh_quarantine_from_disk(args, state_path, batch_names)
        state, previous_bytes = prepare_worker_state(state_path, pid=pid, started=started)
        view = args.quarantine_view
        if view is None or not isinstance(current, dict) or not isinstance(state, dict):
            raise RuntimeError("quarantine restart state is invalid before commit")
        # The prepared update may alter only runtime/history metadata, never a
        # covered result or unrelated historical batch.
        for batch in set(current.get("batches", {})) | set(state.get("batches", {})):
            if current.get("batches", {}).get(batch) != state.get("batches", {}).get(batch):
                raise RuntimeError(f"worker restart changed historical batch: {batch}")
        for key in set(current) | set(state):
            if key not in {"schema", "pid", "started", "last_error", "historical_errors", "state_history", "previous_state", "stale_runtime"}:
                if current.get(key) != state.get(key):
                    raise RuntimeError(f"worker restart changed unreviewed top-level state: {key}")
        # Re-read after all preparation; no backup is created from stale state.
        disk = read_json(state_path) if state_path.is_file() else None
        if disk != current:
            raise RuntimeError("worker state changed during restart preparation")
        final_view = load_runtime_registry_for_restart(args, disk)
        if final_view["registry_sha256"] != view["registry_sha256"]:
            raise RuntimeError("quarantine registry changed during worker restart")
        for batch in view["batch_ids"]:
            if disk.get("batches", {}).get(batch) != view["worker_batches"][batch] or state.get("batches", {}).get(batch) != view["worker_batches"][batch]:
                raise RuntimeError(f"covered worker restart state mismatch: {batch}")
        backup_path = _commit_prepared_worker_state(state_path, state, previous_bytes)
        # Verify exact committed bytes and covered entries before reporting startup.
        committed = read_json(state_path)
        if committed != state:
            raise RuntimeError("worker restart committed state differs from prepared state")
        load_runtime_registry_for_restart(args, committed)
        return state, backup_path


def load_runtime_registry_for_restart(args: argparse.Namespace, state: Any) -> dict[str, Any]:
    from data.v3.quarantine_runtime import load_runtime_registry

    return load_runtime_registry(
        args.quarantine_registry, args.quarantine_registry_sha256, worker_state=state)


def refresh_quarantine_from_disk(args: argparse.Namespace, state_path: Path, batch_names: list[str]) -> Any:
    """Load the pinned registry against current disk, never a stale snapshot."""
    if args.quarantine_registry is None:
        # Preserve the pre-quarantine in-memory behavior when no registry is used.
        return getattr(args, "current_worker_state", None)
    from data.v3.quarantine_runtime import load_runtime_registry
    disk_state = read_json(state_path) if state_path.is_file() else None
    view = load_runtime_registry(
        args.quarantine_registry, args.quarantine_registry_sha256,
        worker_state=disk_state)
    if state_path.resolve() != Path(view["worker_state_path"]).resolve():
        raise RuntimeError("--state does not match the pinned quarantine worker state path")
    if Path(view["worker_root"]).resolve() != args.root.resolve():
        raise RuntimeError("worker root does not match pinned quarantine registry")
    covered = sorted(set(batch_names) & set(view["batch_ids"]))
    if covered:
        raise RuntimeError(f"covered quarantine batches cannot be configured for processing: {covered}")
    args.quarantine_view = view
    args.current_worker_state = disk_state
    return disk_state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--batch", action="append", required=True, metavar="NAME=PLAN_DIR")
    parser.add_argument("--previous", action="append", default=[], metavar="NAME=PREVIOUS_BATCH")
    parser.add_argument("--verify-script", type=Path, required=True)
    parser.add_argument("--admission-script", type=Path, required=True)
    parser.add_argument("--seed-admission-script", type=Path)
    parser.add_argument("--seed-root", type=Path, action="append", default=[])
    parser.add_argument("--seed-namespace-prefix", action="append", default=[])
    parser.add_argument("--seed-recipe", type=Path)
    parser.add_argument("--seed-protected-dir", type=Path)
    parser.add_argument("--seed-protected-manifest", type=Path)
    parser.add_argument("--seed-protected-hashes", type=Path)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--reconciliation", type=Path)
    parser.add_argument("--reconciliation-sha256")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--quarantine-registry", type=Path)
    parser.add_argument("--quarantine-registry-sha256")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    args.repo = args.repo.resolve()
    batches = []
    for item in args.batch:
        name, separator, plan = item.partition("=")
        if not separator or not name or not plan:
            raise SystemExit(f"invalid --batch {item!r}")
        batches.append((name, Path(plan).resolve()))
    batch_names = [name for name, _ in batches]
    if len(batch_names) != len(set(batch_names)):
        duplicates = sorted({name for name in batch_names if batch_names.count(name) > 1})
        raise SystemExit(f"duplicate --batch names are forbidden: {duplicates}")
    previous_map = {}
    for item in args.previous:
        name, separator, previous = item.partition("=")
        if not separator or not name or not previous:
            raise SystemExit(f"invalid --previous {item!r}")
        if name in previous_map:
            raise SystemExit(f"duplicate --previous name is forbidden: {name}")
        if name not in batch_names:
            raise SystemExit(f"--previous name is not a configured --batch: {name}")
        previous_map[name] = previous
    predecessors: dict[str, str] = {}
    for index, (name, _) in enumerate(batches):
        previous = previous_map.get(name) or (batches[index - 1][0] if index else None)
        if previous is None:
            raise SystemExit(f"no predecessor configured for {name}; pass --previous {name}=NAME")
        if previous == name:
            raise SystemExit(f"batch {name} cannot be its own predecessor")
        predecessors[name] = previous
    # Explicit external predecessors are leaves. Every edge between configured
    # batches must form an acyclic graph before any processing or state write.
    for name in predecessors:
        path = []
        seen = set()
        current = name
        while current in predecessors:
            if current in seen:
                cycle = path[path.index(current):] + [current]
                raise SystemExit(f"predecessor cycle is forbidden: {' -> '.join(cycle)}")
            seen.add(current)
            path.append(current)
            current = predecessors[current]
    positions = {name: index for index, (name, _) in enumerate(batches)}
    for name, previous in predecessors.items():
        if previous in positions and positions[previous] >= positions[name]:
            raise SystemExit(
                f"configured predecessor {previous} must appear before {name} in --batch order")
    state_path = args.state or args.root / "persistent-admission-worker-state.json"
    if (args.quarantine_registry is None) != (args.quarantine_registry_sha256 is None):
        raise SystemExit("--quarantine-registry and --quarantine-registry-sha256 must be supplied together")
    args.quarantine_view = None
    if args.quarantine_registry is not None:
        # Root is read from the pinned registry only after its hash is verified
        # in refresh_quarantine; no optional state-parent fallback is allowed.
        if not args.root.is_absolute():
            raise SystemExit("--root must be absolute when quarantine registry is configured")
    reload_requested = {"value": False}

    def refresh_quarantine(current_state=None):
        return refresh_quarantine_from_disk(args, state_path, batch_names)

    def request_reload(_signum, _frame):
        reload_requested["value"] = True

    signal.signal(signal.SIGHUP, request_reload)
    lock_path = args.root / "persistent-admission-worker.lock"
    args.root.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"status": "another worker holds the lock", "lock": str(lock_path)}))
            return 2
        # Validate active decisions before creating a backup or changing state.
        with stage_lock(args.root):
            active = active_stage_processes()
            if active:
                raise RuntimeError(f"another admission/finalization stage is active: {active[:3]}")
            current_state = read_json(state_path) if state_path.is_file() else None
            refresh_quarantine(current_state)
            known_manifests = validate_startup_decisions(args, batches)
            started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state, backup_path = restart_worker_state(
                args, state_path, batch_names, pid=os.getpid(), started=started,
                stage_lock_held=True)
        args.current_worker_state = state
        print(json.dumps({"status": "worker_started", "pid": os.getpid(), "state": str(state_path),
                          "previous_state_backup": str(backup_path) if backup_path else None,
                          "previous_state_sha256": (state.get("previous_state") or {}).get("sha256")}), flush=True)
        while True:
            reload_path = args.root / "persistent-admission-worker-reload.json"
            if reload_requested["value"] or reload_path.is_file():
                reload_requested["value"] = False
                if reload_path.is_file():
                    reload = read_json(reload_path)
                    extra_roots = [Path(path).resolve() for path in reload.get("seed_roots") or []]
                    reload_args = argparse.Namespace(**vars(args))
                    reload_args.seed_root = sorted({*args.seed_root, *extra_roots}, key=str)
                    prefixes = reload.get("seed_namespace_prefix")
                    if prefixes is not None:
                        reload_args.seed_namespace_prefix = prefixes
                    with stage_lock(args.root):
                        active = active_stage_processes()
                        if active:
                            raise RuntimeError(f"another admission/finalization stage is active: {active[:3]}")
                        state = refresh_quarantine(state)
                        known_manifests = validate_startup_decisions(reload_args, batches)
                    args.seed_root = reload_args.seed_root
                    args.seed_namespace_prefix = reload_args.seed_namespace_prefix
                    reload_path.unlink()
                    print(json.dumps({"status": "worker_reloaded", "seed_roots": [str(path) for path in args.seed_root], "prefixes": args.seed_namespace_prefix}), flush=True)
            state = refresh_quarantine(state)
            for index, (batch, plan) in enumerate(batches):
                if (args.quarantine_view is not None and batch in args.quarantine_view["batch_ids"]):
                    raise RuntimeError(f"covered quarantine batch cannot be processed: {batch}")
                previous = previous_map.get(batch) or (batches[index - 1][0] if index else None)
                if previous is None:
                    raise SystemExit(f"no predecessor configured for {batch}; pass --previous {batch}=NAME")
                try:
                    result = process_batch(args, batch, plan, previous)
                except Exception as exc:  # fail closed and record the exact blocker
                    state["batches"][batch] = {"status": "failed", "error": str(exc)}
                    state["last_error"] = str(exc)
                    write_worker_state(args, state_path, state, batch_names)
                    print(json.dumps({"status": "batch_failed", "batch": batch, "error": str(exc)}), flush=True)
                    return 1
                state["batches"][batch] = result
                write_worker_state(args, state_path, state, batch_names)
                print(json.dumps({"status": "batch_done", **result}), flush=True)
                if "manifest" in result:
                    candidate = Path(result["admission"]).parent / "m3-split.json"
                    if not candidate.is_file():
                        raise ValueError(f"new generic admission lacks registry manifest: {candidate}")
                    known_manifests = sorted(set(known_manifests) | {candidate.resolve()})
            seed_batches = discover_seed_batches(
                args.seed_root, state, args.seed_namespace_prefix, output_root=args.root,
                reconciliation_path=args.reconciliation,
                reconciliation_sha256=args.reconciliation_sha256, checkpoint_path=args.checkpoint,
                quarantine_view=args.quarantine_view,
            )
            def seed_decision_precedes(item):
                batch, batch_dir = item
                return (_seed_decision(
                    args.root, batch, batch_dir, args.reconciliation,
                    args.reconciliation_sha256, args.checkpoint,
                    args.quarantine_view) is None, str(batch_dir), batch)
            seed_batches.sort(key=seed_decision_precedes)
            for batch, batch_dir in seed_batches:
                try:
                    result = process_seed_batch(args, batch, batch_dir, known_manifests)
                except Exception as exc:
                    state["batches"][batch] = {"status": "failed", "error": str(exc)}
                    state["last_error"] = str(exc)
                    write_worker_state(args, state_path, state, batch_names)
                    print(json.dumps({"status": "batch_failed", "batch": batch, "error": str(exc)}), flush=True)
                    return 1
                state["batches"][batch] = result
                write_worker_state(args, state_path, state, batch_names)
                print(json.dumps({"status": "batch_done", **result}), flush=True)
                if result["status"] == "admitted":
                    manifest = Path(result["report"]).parent / "m3-split.json"
                    if manifest.is_file():
                        known_manifests = sorted(set(known_manifests) | {manifest.resolve()})
            if args.once:
                print(json.dumps({"status": "worker_once_complete", "pid": os.getpid()}), flush=True)
                return 0
            time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
