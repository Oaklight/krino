"""Persistent single-instance producer for nonoverlapping public-seed batches."""

from __future__ import annotations

import argparse
import fcntl
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from data.v3.recipe import TASK_TYPES, sha256_json
from data.v3.registry import verify_manifest

SEED_ADMISSION_SCHEMA = "krino.v3.seed_scenario_admission/v1"
V2_SALVAGE_SCHEMA = "krino.v3.v2_salvage_admission/v1"
CORE_ARTIFACTS = {
    "prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json",
    "generation_report.json", "rejections.jsonl", "COMPLETE.json",
}
MANIFEST_HASH_FIELDS = {"manifest_sha256", "content_sha256", "file_sha256", "complete_sha256"}


class AdmissionError(ValueError):
    """Admission evidence is missing, conflicting, or not bound to current artifacts."""


def atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _process_identity(pid: int) -> dict[str, Any] | None:
    """Return Linux start ticks and command hash, or None for a dead process."""
    if not Path("/proc").is_dir():
        raise AdmissionError("process identity unavailable: /proc is not mounted")
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        closing = stat.rfind(")")
        fields = stat[closing + 2:].split() if closing >= 0 else []
        if len(fields) <= 19:
            raise ValueError("short proc stat")
        if fields[0] == "Z":
            return None
        start_ticks = int(fields[19])
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise AdmissionError(f"cannot verify process identity for PID {pid}: {exc}") from exc
    if not command:
        raise AdmissionError(f"cannot verify process identity for PID {pid}: empty cmdline")
    return {"start_ticks": start_ticks,
            "command_sha256": hashlib.sha256(command).hexdigest()}


def pid_alive(pid: int, *, start_ticks: int | None = None,
              command_sha256: str | None = None) -> bool:
    """Check a recorded child identity; fail closed on live-PID uncertainty."""
    try:
        identity = _process_identity(pid)
    except AdmissionError:
        raise
    except (OSError, ValueError) as exc:
        raise AdmissionError(f"process identity uncertainty for PID {pid}: {exc}") from exc
    if identity is None:
        return False
    if start_ticks is None and command_sha256 is None:
        raise AdmissionError(f"live PID {pid} has no verified child identity")
    if start_ticks is None or command_sha256 is None:
        raise AdmissionError(f"incomplete child identity for PID {pid}")
    if identity["start_ticks"] != start_ticks:
        return False
    if identity["command_sha256"] != command_sha256:
        raise AdmissionError(f"process command identity changed for PID {pid}")
    return True


def _batch_pid_alive(batch: dict[str, Any]) -> bool:
    pid = batch.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise AdmissionError(f"invalid worker PID for {batch.get('round')}: {pid!r}")
    start_ticks = batch.get("pid_start_ticks")
    command_sha256 = batch.get("pid_command_sha256")
    if start_ticks is not None and (isinstance(start_ticks, bool) or not isinstance(start_ticks, int)
                                    or start_ticks < 0):
        raise AdmissionError(f"invalid process start identity for {batch.get('round')}")
    if command_sha256 is not None and (not isinstance(command_sha256, str)
                                       or not re.fullmatch(r"[0-9a-f]{64}", command_sha256)):
        raise AdmissionError(f"invalid process command identity for {batch.get('round')}")
    return pid_alive(pid, start_ticks=start_ticks, command_sha256=command_sha256)


def _batch_key(value: Any) -> str:
    return str(value or "").strip().lower()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise AdmissionError(f"cannot read JSON evidence {path}: {exc}") from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError) as exc:
        raise AdmissionError(f"cannot read JSONL evidence {path}: {exc}") from exc


def _is_superseded(path: Path, data: dict[str, Any]) -> bool:
    return (data.get("superseded") is True
            or str(data.get("verification", "")).upper() == "SUPERSEDED"
            or any(".superseded" in part.lower() or part.lower().startswith("superseded-")
                   for part in path.parts))


def _is_held(path: Path, data: dict[str, Any]) -> bool:
    status = str(data.get("status") or data.get("verification") or "").upper()
    return (data.get("reservoir") is True or data.get("held") is True
            or status in {"RESERVOIR", "HELD"}
            or any(part.lower() in {"reservoir", "held"} for part in path.parts))


def _count_map(value: Any, path: Path, field: str, allowed: set[str]) -> dict[str, int]:
    if not isinstance(value, dict):
        raise AdmissionError(f"{path}: {field} must be an object")
    result: dict[str, int] = {}
    for key, count in value.items():
        if key not in allowed or isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise AdmissionError(f"{path}: invalid {field} entry {key!r}: {count!r}")
        if count:
            result[key] = count
    return result


def _manifest_counts(manifest: dict[str, Any], path: Path) -> tuple[Counter, Counter, Counter, list[dict[str, Any]]]:
    if manifest.get("kind") != "v3_batch_manifest" or manifest.get("schema_version") != 1:
        raise AdmissionError(f"{path}: unsupported registry manifest schema")
    try:
        errors = verify_manifest(manifest)
    except Exception as exc:
        raise AdmissionError(f"{path}: invalid registry manifest: {exc}") from exc
    if errors:
        raise AdmissionError(f"{path}: registry manifest verification failed: {'; '.join(errors)}")
    rows = manifest["rows"]
    accepted = [row for row in rows if row.get("state") == "accepted"]
    for row in accepted:
        if row.get("split") not in {"train", "eval", "protected_eval"}:
            raise AdmissionError(f"{path}: accepted row {row.get('row_id')} has no valid split")
        if not row.get("cluster_id"):
            raise AdmissionError(f"{path}: accepted row {row.get('row_id')} has no cluster_id")
    eligible = [row for row in accepted if row.get("split") != "protected_eval"]
    if accepted:
        screening = manifest.get("screening")
        protected_count = screening.get("protected_hash_count") if isinstance(screening, dict) else None
        if (not isinstance(screening, dict) or screening.get("exact_dedup") is not True
                or bool(screening.get("unprotected"))
                or isinstance(protected_count, bool) or not isinstance(protected_count, int)
                or protected_count <= 0):
            raise AdmissionError(f"{path}: accepted rows lack protected exact-dedup screening")
    all_tasks = Counter(row["task_type"] for row in accepted)
    all_splits = Counter(row["split"] for row in accepted)
    eligible_tasks = Counter(row["task_type"] for row in eligible)
    return all_tasks, all_splits, eligible_tasks, accepted


class Producer:
    def __init__(self, root: Path, repo: Path, config: dict[str, Any], ledger: Path, rate_file: Path):
        self.root, self.repo = root, repo
        self.cfg = config
        self.ledger, self.rate_file = ledger, rate_file
        self.state_path = root / "producer-state.json"
        self.log_path = root / "producer.log"
        self.stop_path = root / "STOP"
        self.quarantine_registry_path = Path(self.cfg["quarantine_registry"]) if self.cfg.get("quarantine_registry") else None
        self.quarantine_registry_sha256 = self.cfg.get("quarantine_registry_sha256")
        if (self.quarantine_registry_path is None) != (self.quarantine_registry_sha256 is None):
            raise AdmissionError("quarantine registry path and SHA-256 must be configured together")
        self._quarantine_view: dict[str, Any] | None = None
        self.env = dict(os.environ)
        self.env["PYTHONPATH"] = str(repo) + os.pathsep + self.env.get("PYTHONPATH", "")
        self.targets = config.get("targets", {"choice": 9000, "noul": 6000, "score": 5000})
        self.yields = config.get("expected_yield", {"choice": 0.75, "noul": 0.75, "score": 0.75})
        self.models = config.get("models", ["ergo", "nemochonk-nano"])
        self.lock_handle = open(root / "producer.lock", "w")
        fcntl.flock(self.lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def log(self, message: str) -> None:
        line = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + " " + message
        print(line, flush=True)
        with self.log_path.open("a") as handle:
            handle.write(line + "\n")

    def load(self) -> dict[str, Any]:
        return json.loads(self.state_path.read_text()) if self.state_path.exists() else {"next_seq": 1, "batches": []}

    def save(self, state: dict[str, Any]) -> None:
        # Every producer state write, not only recovery, revalidates covered rows.
        self._quarantine_view_for_state(state)
        atomic_json(self.state_path, state)

    def _artifact_roots(self, admission_root: Path) -> list[Path]:
        configured = self.cfg.get("artifact_roots")
        if configured is not None:
            return [Path(value) for value in configured]
        # The production layout keeps public_seeds beside wave3_alcf. Explicit
        # roots remain available for tests and other deployments.
        candidate = admission_root.parent / "public_seeds"
        return [candidate] if candidate.is_dir() else []

    def _find_artifact_dir(self, batch_id: str, roots: list[Path]) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", batch_id):
            raise AdmissionError(f"unsafe batch_id {batch_id!r}")
        matches: dict[str, Path] = {}
        for root in roots:
            if not root.is_dir():
                continue
            for candidate in root.glob(f"**/{batch_id}"):
                if candidate.is_dir():
                    resolved = candidate.resolve()
                    matches[str(resolved)] = resolved
        if not matches:
            raise AdmissionError(f"no local artifact directory for {batch_id}; configured roots: {roots}")
        if len(matches) != 1:
            raise AdmissionError(f"multiple local artifact directories for {batch_id}: {sorted(matches)}")
        return next(iter(matches.values()))

    def _validate_local_artifacts(self, batch_id: str, report_path: Path,
                                  data: dict[str, Any], accepted: list[dict[str, Any]],
                                  registry_rejected_ids: set[str], roots: list[Path]) -> dict[str, Any]:
        directory = self._find_artifact_dir(batch_id, roots)
        artifacts = data.get("artifact_sha256")
        if not isinstance(artifacts, dict) or not CORE_ARTIFACTS <= set(artifacts):
            raise AdmissionError(f"{report_path}: artifact_sha256 lacks required core artifacts")
        for name, claimed in artifacts.items():
            relative = Path(str(name))
            if relative.is_absolute() or ".." in relative.parts or not re.fullmatch(r"[0-9a-f]{64}", str(claimed)):
                raise AdmissionError(f"{report_path}: invalid artifact binding {name!r}")
            path = directory / relative
            if not path.is_file() or sha256_file(path) != claimed:
                actual = sha256_file(path) if path.is_file() else "missing"
                raise AdmissionError(f"{report_path}: artifact hash mismatch for {batch_id}/{name}: {claimed} != {actual}")
        prompts = _read_jsonl(directory / "prompts.jsonl")
        prompt_ids = [str(row.get("prompt_id") or "") for row in prompts]
        if not prompt_ids or any(not value for value in prompt_ids) or len(prompt_ids) != len(set(prompt_ids)):
            raise AdmissionError(f"{report_path}: prompt IDs are missing or duplicated for {batch_id}")
        prompt_hash = hashlib.sha256("\n".join(sorted(prompt_ids)).encode()).hexdigest()
        build = _read_json(directory / "build_report.json")
        complete = _read_json(directory / "COMPLETE.json")
        if (_batch_key(build.get("round")) != _batch_key(batch_id)
                or _batch_key(build.get("namespace")) != _batch_key(batch_id)
                or build.get("prompt_ids_sha256") != prompt_hash):
            raise AdmissionError(f"{report_path}: build report is not bound to {batch_id} prompts")
        from data.v3.seeds.verify import verify_generations
        try:
            verification = verify_generations(prompts, _read_jsonl(directory / "generations.jsonl"))
        except (KeyError, TypeError, ValueError) as exc:
            raise AdmissionError(f"{report_path}: independent generation verification failed: {exc}") from exc
        exact_ids = set(verification["exact_ids"])
        failed_ids = set(verification["failed_ids"])
        accepted_ids = {str(row["row_id"]) for row in accepted}
        if not accepted_ids <= exact_ids:
            raise AdmissionError(f"{report_path}: registry accepted IDs are not independently exact")
        registry_rejected = exact_ids - accepted_ids
        if registry_rejected != registry_rejected_ids:
            raise AdmissionError(f"{report_path}: registry rejection IDs differ from independent exact accounting")
        complete_failed_rows = complete.get("failed_prompt_ids")
        if (not isinstance(complete_failed_rows, list)
                or any(not isinstance(value, str) for value in complete_failed_rows)):
            raise AdmissionError(f"{report_path}: COMPLETE failed_prompt_ids must be a string list")
        complete_failed = set(complete_failed_rows)
        independent_failed = data.get("independent_failed")
        independent_exact = data.get("independent_exact_gold")
        if (not isinstance(independent_failed, list)
                or any(not isinstance(value, str) for value in independent_failed)
                or isinstance(independent_exact, bool) or not isinstance(independent_exact, int)):
            raise AdmissionError(f"{report_path}: independent generation evidence is missing or invalid")
        if (complete.get("complete") is not True or complete.get("prompt_total") != len(prompt_ids)
                or complete.get("exact_gold") != len(exact_ids)
                or complete.get("failed_prompts") != len(failed_ids)
                or len(complete_failed_rows) != len(complete_failed)
                or complete_failed != failed_ids
                or independent_exact != len(exact_ids)
                or set(independent_failed) != failed_ids
                or len(independent_failed) != len(failed_ids)):
            raise AdmissionError(f"{report_path}: COMPLETE/report generation evidence differs from recomputation")
        for name in ("admission/manifest.json", "admission_manifest.json"):
            if name not in artifacts:
                continue
            local_manifest = _read_json(directory / name)
            if (_batch_key(local_manifest.get("batch_id")) != _batch_key(batch_id)
                    or _batch_key(local_manifest.get("namespace")) != _batch_key(batch_id)
                    or local_manifest.get("prompt_ids_sha256") != prompt_hash):
                raise AdmissionError(f"{report_path}: local admission manifest identity mismatch")
            if (local_manifest.get("prompt_total") != len(prompt_ids)
                    or local_manifest.get("independently_verified_total") != len(exact_ids)):
                raise AdmissionError(f"{report_path}: local admission manifest generation counts mismatch")
            prompt_by_id = {str(row["prompt_id"]): row for row in prompts}
            expected_by_type = dict(Counter(prompt_by_id[prompt_id]["task"] for prompt_id in exact_ids))
            expected_by_source = dict(Counter(prompt_by_id[prompt_id]["source_name"] for prompt_id in exact_ids))
            expected_by_model = dict(Counter(verification["latest"][prompt_id].get("model")
                                             for prompt_id in exact_ids))
            if (local_manifest.get("expected_admissible_by_type") != expected_by_type
                    or local_manifest.get("expected_admissible_by_source") != expected_by_source
                    or local_manifest.get("verified_by_model") != expected_by_model):
                raise AdmissionError(f"{report_path}: local admission manifest breakdown mismatch")
            failure_rows = local_manifest.get("failures")
            if not isinstance(failure_rows, list):
                raise AdmissionError(f"{report_path}: local admission manifest failures must be a list")
            failure_ids = {str(row.get("prompt_id") or "") for row in failure_rows if isinstance(row, dict)}
            if len(failure_ids) != len(failure_rows) or failure_ids != failed_ids:
                raise AdmissionError(f"{report_path}: local admission manifest failures mismatch")
            local_artifacts = local_manifest.get("artifacts_sha256")
            if not isinstance(local_artifacts, dict):
                raise AdmissionError(f"{report_path}: local admission manifest lacks artifact hashes")
            for artifact_name, claimed in local_artifacts.items():
                relative = Path(str(artifact_name))
                path = directory / relative
                if (relative.is_absolute() or ".." in relative.parts or not path.is_file()
                        or sha256_file(path) != claimed):
                    raise AdmissionError(f"{report_path}: local manifest artifact mismatch: {artifact_name}")
            current_body = {key: value for key, value in local_manifest.items() if key not in MANIFEST_HASH_FIELDS}
            current_digest = sha256_json(current_body)
            legacy_body = {key: value for key, value in local_manifest.items()
                           if key not in {"manifest_sha256", "content_sha256", "file_sha256"}}
            legacy_digest = sha256_json(legacy_body)
            full_body = {key: value for key, value in local_manifest.items() if key != "manifest_sha256"}
            full_digests = {
                sha256_json(full_body),
                hashlib.sha256((json.dumps(full_body, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()).hexdigest(),
            }
            claimed_content = local_manifest.get("content_sha256")
            claimed_manifest = local_manifest.get("manifest_sha256")
            current_pair = claimed_content == current_digest and claimed_manifest == current_digest
            legacy_pair = claimed_content in (None, legacy_digest) and (
                claimed_manifest == legacy_digest or claimed_manifest in full_digests
            )
            if name == "admission/manifest.json":
                valid_hash = bool(claimed_manifest) and (current_pair or legacy_pair)
            else:
                valid_hash = (claimed_manifest in {current_digest, legacy_digest, *full_digests}
                              and claimed_content in (None, current_digest, legacy_digest))
            if not valid_hash:
                raise AdmissionError(f"{report_path}: local admission manifest content hash mismatch")
            claimed_complete = local_manifest.get("complete_sha256")
            if claimed_complete is not None and claimed_complete != sha256_file(directory / "COMPLETE.json"):
                raise AdmissionError(f"{report_path}: local admission manifest COMPLETE hash mismatch")
            claimed_file = local_manifest.get("file_sha256")
            if claimed_file is not None and claimed_file != sha256_file(directory / name):
                raise AdmissionError(f"{report_path}: local admission manifest file hash mismatch")
        return {"artifact_dir": str(directory), "prompt_ids_sha256": prompt_hash,
                "failed_ids": sorted(failed_ids)}

    def _load_admission_record(self, path: Path, data: dict[str, Any], kind: str,
                               roots: list[Path]) -> dict[str, Any]:
        batch_id = str(data.get("batch_id") or "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", batch_id):
            raise AdmissionError(f"{path}: invalid batch_id {batch_id!r}")
        claimed_self_hash = data.get("verification_sha256")
        if claimed_self_hash is not None:
            report_body = {key: value for key, value in data.items() if key != "verification_sha256"}
            expected_self_hash = hashlib.sha256((json.dumps(
                report_body, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()).hexdigest()
            if claimed_self_hash != expected_self_hash:
                raise AdmissionError(f"{path}: admission report self-hash mismatch")
        manifest_path = path.parent / "m3-split.json"
        manifest = _read_json(manifest_path)
        if _batch_key(manifest.get("batch_id")) != _batch_key(batch_id):
            raise AdmissionError(f"{path}: report and registry manifest batch IDs differ")
        all_tasks, all_splits, eligible_tasks, accepted = _manifest_counts(manifest, manifest_path)
        registry_rejected_ids = {str(row["row_id"]) for row in manifest["rows"]
                                 if row.get("state") in {"rejected", "quarantined"} and row.get("reason")}
        report_tasks = _count_map(data.get("accepted_by_type"), path, "accepted_by_type", set(TASK_TYPES))
        report_splits = _count_map(data.get("accepted_by_split"), path, "accepted_by_split",
                                   {"train", "eval", "protected_eval"})
        accepted_total = data.get("registry_accepted")
        if (report_tasks != dict(all_tasks) or report_splits != dict(all_splits)
                or isinstance(accepted_total, bool) or not isinstance(accepted_total, int)
                or accepted_total != len(accepted)):
            raise AdmissionError(f"{path}: reported counts do not match registry manifest rows")
        if kind == "seed" and (accepted_total <= 0 or not accepted):
            raise AdmissionError(f"{path}: zero-accepted seed admission is not releasable")
        final_hash = data.get("final_manifest_sha256")
        body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        if (final_hash != manifest.get("manifest_sha256") or final_hash != sha256_json(body)
                or data.get("final_manifest_file_sha256") != sha256_file(manifest_path)):
            raise AdmissionError(f"{path}: final registry manifest hash binding failed")
        local = (self._validate_local_artifacts(batch_id, path, data, accepted, registry_rejected_ids, roots)
                 if kind == "seed" else {"artifact_dir": None, "prompt_ids_sha256": None, "failed_ids": []})
        expected_rejections = registry_rejected_ids | set(local["failed_ids"])
        if kind == "seed" and expected_rejections:
            rejected_path = path.parent / "rejected.jsonl"
            report_rejections = _read_jsonl(rejected_path) if rejected_path.is_file() else []
            rejection_reasons = {str(row.get("id") or row.get("prompt_id") or row.get("row_id") or ""):
                                 str(row.get("reason") or "") for row in report_rejections}
            if not expected_rejections <= set(rejection_reasons):
                raise AdmissionError(f"{path}: report-stage rejection evidence is incomplete")
            if any(not rejection_reasons[value] for value in expected_rejections):
                raise AdmissionError(f"{path}: report-stage rejection reason is missing")
        return {
            "batch_id": batch_id,
            "kind": kind,
            "counts": dict(eligible_tasks),
            "manifest_sha256": final_hash,
            "registry_accepted": accepted_total,
            "report_path": str(path),
            "report_sha256": sha256_file(path),
            "row_ids": [str(row["row_id"]) for row in accepted],
            "content_hashes": [str(row["content_sha256"]) for row in accepted],
            **local,
        }

    def _quarantine_view_for_state(self, state: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if getattr(self, "quarantine_registry_path", None) is None:
            return None
        from data.v3.quarantine_runtime import load_runtime_registry
        try:
            view = load_runtime_registry(
                self.quarantine_registry_path, self.quarantine_registry_sha256,
                producer_state=state)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise AdmissionError(f"quarantine registry verification failed: {exc}") from exc
        if state is not None and Path(self.state_path).resolve() != Path(view["producer_state_path"]).resolve():
            raise AdmissionError("producer state path does not match pinned quarantine registry")
        configured_roots = self.cfg.get("artifact_roots")
        if configured_roots is not None:
            expected_roots = {Path(value).resolve() for value in configured_roots}
            pinned_roots = {Path(value).resolve() for value in view["producer_lane_roots"].values()}
            if pinned_roots != expected_roots:
                raise AdmissionError("producer artifact roots do not match pinned quarantine lane roots")
        self._quarantine_view = view
        return view

    def _is_quarantined(self, batch: dict[str, Any], path: Path | None = None,
                        report: dict[str, Any] | None = None) -> bool:
        view = getattr(self, "_quarantine_view", None)
        if view is None:
            return False
        key = _batch_key(batch.get("round") if isinstance(batch, dict) else batch)
        if key not in {_batch_key(value) for value in view["batch_ids"]}:
            return False
        covered_id = next(value for value in view["batch_ids"] if _batch_key(value) == key)
        if isinstance(batch, dict):
            expected = view["producer_batches"].get(covered_id)
            if batch != expected:
                raise AdmissionError(f"covered producer quarantine state mismatch: {key}")
        if path is not None:
            from data.v3.quarantine_runtime import _same_file
            expected_report = view["report_paths"].get(covered_id)
            if expected_report is None or not _same_file(Path(expected_report), path):
                raise AdmissionError(f"covered quarantine report path mismatch: {key}")
            if report is not None and (report.get("registry_accepted") != 0 or report.get("independent_exact_gold") != 0):
                raise AdmissionError(f"covered quarantine report is no longer explicit zero: {key}")
        return True

    def admission_index(self) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
        self._quarantine_view_for_state(getattr(self, "_current_state", None))
        index: dict[str, dict[str, int]] = {}
        total: Counter = Counter()
        self._admission_records: dict[str, dict[str, Any]] = {}
        self._held_batch_ids: set[str] = set()
        root = Path(self.cfg["admission_root"])
        if not root.is_dir():
            raise AdmissionError(f"admission root does not exist: {root}")
        roots = self._artifact_roots(root)
        selected_lane = self.cfg.get("admission_lane", "public_seed")
        candidates: list[tuple[Path, dict[str, Any], str, str, bool, bool]] = []
        for name in sorted(glob.glob(str(root / "**/admission-verification.json"), recursive=True)):
            path = Path(name)
            data = _read_json(path)
            if not isinstance(data, dict):
                raise AdmissionError(f"{path}: admission report must be an object")
            if str(data.get("verification", "")).upper() == "VERIFICATION_ONLY":
                # Independent recomputation evidence is not an admission
                # decision and must not affect totals, holds, or gating.
                continue
            batch_id = str(data.get("batch_id") or "")
            key = _batch_key(batch_id)
            if self._is_quarantined(key, path, data):
                # Historical zero-exact evidence is never an active admission.
                continue
            superseded = _is_superseded(path, data)
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", batch_id):
                if superseded:
                    continue
                raise AdmissionError(f"{path}: invalid batch_id {batch_id!r}")
            schema = data.get("schema")
            held = _is_held(path, data)
            if held and not schema and not key.startswith(("wave3-", "v2-salvage-")):
                # Older reservoir notifications did not carry a schema. They
                # are held evidence, never admission evidence.
                lane, kind = "public_seed", "held"
            elif schema == V2_SALVAGE_SCHEMA:
                lane, kind = "v2_salvage", "v2"
            elif schema == SEED_ADMISSION_SCHEMA:
                if key.startswith("v2-salvage-"):
                    raise AdmissionError(f"{path}: seed schema is attached to a V2 salvage batch")
                lane, kind = "public_seed", "seed"
            elif not schema and key.startswith("wave3-"):
                lane, kind = "wave3_legacy", "legacy"
            elif superseded:
                continue
            else:
                raise AdmissionError(f"{path}: unsupported admission schema {schema!r}")
            if lane == selected_lane:
                candidates.append((path, data, lane, kind, superseded, held))
        held_ids = {_batch_key(data.get("batch_id")) for path, data, lane, kind, superseded, held in candidates
                    if held and not superseded}
        groups: dict[str, list[tuple[Path, dict[str, Any], str]]] = defaultdict(list)
        for path, data, lane, kind, superseded, held in candidates:
            key = _batch_key(data.get("batch_id"))
            if superseded or held:
                continue
            if str(data.get("verification", "")).upper() != "PASS":
                raise AdmissionError(f"{path}: active admission verification is not PASS")
            groups[key].append((path, data, kind))
        conflict = held_ids & set(groups)
        if conflict:
            raise AdmissionError(f"active PASS and held/reservoir records conflict for {sorted(conflict)}")
        loaded: list[dict[str, Any]] = []
        for key, items in sorted(groups.items()):
            if key in held_ids:
                continue
            records = [self._load_admission_record(path, data, kind, roots) for path, data, kind in items]
            first = records[0]
            for other in records[1:]:
                if (other["manifest_sha256"] != first["manifest_sha256"]
                        or other["kind"] != first["kind"]
                        or other["counts"] != first["counts"]
                        or other["artifact_dir"] != first["artifact_dir"]
                        or other["prompt_ids_sha256"] != first["prompt_ids_sha256"]):
                    raise AdmissionError(f"conflicting active admission records for {key}")
            loaded.append(first)
        seen_manifests: dict[str, str] = {}
        seen_rows: dict[tuple[str, str], str] = {}
        for record in loaded:
            key = _batch_key(record["batch_id"])
            manifest_hash = record["manifest_sha256"]
            if manifest_hash in seen_manifests:
                raise AdmissionError(f"registry manifest {manifest_hash} is claimed by multiple batches")
            seen_manifests[manifest_hash] = key
            for field in ("row_ids", "content_hashes"):
                for value in record[field]:
                    identity = (field, value)
                    if identity in seen_rows:
                        raise AdmissionError(f"duplicate accepted {field} across {seen_rows[identity]} and {key}")
                    seen_rows[identity] = key
            index[key] = dict(record["counts"])
            self._admission_records[key] = record
            total.update(record["counts"])
        self._held_batch_ids = held_ids
        return index, dict(total)

    def refresh_admissions(self, state: dict[str, Any], index: dict[str, dict[str, int]]) -> bool:
        changed = False
        records = getattr(self, "_admission_records", {})
        held_ids = getattr(self, "_held_batch_ids", set())
        self._quarantine_view_for_state(state)
        for batch in state["batches"]:
            if self._is_quarantined(batch):
                # Verified terminal history is excluded from active admission,
                # while exclusion_paths() retains all original seeds/prompts.
                continue
            if batch.get("inflight_excluded"):
                # Historical pilot batches were explicitly removed from this
                # controller's accounting and need no new admission record.
                continue
            before = dict(batch)
            directory = Path(batch["dir"])
            round_key = _batch_key(batch.get("round"))
            namespace_key = _batch_key(batch.get("namespace"))
            if not round_key or round_key != namespace_key:
                raise AdmissionError(f"batch round/namespace mismatch: {batch.get('round')} / {batch.get('namespace')}")
            manifest_path = directory / "admission" / "manifest.json"
            manifest_data = _read_json(manifest_path) if manifest_path.is_file() else {}
            manifest_held = (_is_held(manifest_path, manifest_data)
                             and not _is_superseded(manifest_path, manifest_data)) if manifest_path.is_file() else False
            sibling_held = False
            for name in {directory.name, str(batch.get("namespace")), str(batch.get("round"))}:
                sibling = directory.parent / f"{name}-reservoir" / "admission-verification.json"
                if sibling.is_file():
                    sibling_data = _read_json(sibling)
                    if _is_held(sibling, sibling_data) and not _is_superseded(sibling, sibling_data):
                        sibling_held = True
            held = (batch.get("held") is True or batch.get("reservoir") is True
                    or str(batch.get("status", "")).lower() in {"held", "reservoir"}
                    or round_key in held_ids or manifest_held or sibling_held)
            if held:
                batch["held"] = True
                batch["reservoir"] = True
                batch["admitted"] = False
                batch.pop("admitted_at", None)
                if batch != before:
                    changed = True
                continue
            record = records.get(round_key)
            if record is not None and record.get("kind") == "seed" and record.get("registry_accepted", 0) <= 0:
                raise AdmissionError(f"zero-accepted seed admission is not releasable for {round_key}")
            if record is None:
                if batch.get("admitted"):
                    raise AdmissionError(f"previously admitted batch {round_key} has no current valid admission record")
                continue
            if batch.get("status") != "complete":
                raise AdmissionError(f"admission record exists for non-complete batch {round_key}")
            if record["kind"] == "seed":
                if Path(record["artifact_dir"]).resolve() != directory.resolve():
                    raise AdmissionError(f"admission artifact directory mismatch for {round_key}")
                if not batch.get("prompt_ids_sha256") or record["prompt_ids_sha256"] != batch["prompt_ids_sha256"]:
                    raise AdmissionError(f"admission prompt-set hash mismatch for {round_key}")
                stored_manifest_hash = batch.get("admission_manifest_sha256")
                if stored_manifest_hash and stored_manifest_hash != sha256_file(manifest_path):
                    raise AdmissionError(f"local admission manifest changed after completion for {round_key}")
            if (batch.get("admitted") and batch.get("registry_manifest_sha256")
                    and batch["registry_manifest_sha256"] != record["manifest_sha256"]):
                raise AdmissionError(f"registry manifest changed after admission for {round_key}")
            batch["admitted"] = True
            batch.setdefault("admitted_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            batch["registry_manifest_sha256"] = record["manifest_sha256"]
            batch["admission_verification_sha256"] = record["report_sha256"]
            batch["admission_report_path"] = record["report_path"]
            if batch != before:
                changed = True
        return changed

    def inflight(self, state: dict[str, Any]) -> dict[str, float]:
        expected: Counter = Counter()
        for batch in state["batches"]:
            if self._is_quarantined(batch) or batch.get("held") or batch.get("inflight_excluded"):
                continue
            if batch["status"] == "generating" or (batch["status"] == "complete" and not batch.get("admitted")):
                for task, count in batch.get("by_task", {}).items():
                    expected[task] += count * self.yields.get(task, 0.75)
        return dict(expected)

    def exclusion_paths(self, state: dict[str, Any]) -> tuple[list[str], list[str]]:
        seeds = [name for pattern in self.cfg.get("initial_exclude_seeds", []) for name in glob.glob(pattern)]
        prompts = [name for pattern in self.cfg.get("initial_exclude_prompts", []) for name in glob.glob(pattern)]
        for batch in state["batches"]:
            directory = Path(batch["dir"])
            seeds.append(str(directory / "seeds.jsonl"))
            prompts.append(str(directory / "prompts.jsonl"))
        return [name for name in seeds if Path(name).exists()], [name for name in prompts if Path(name).exists()]

    def source_args(self) -> list[str]:
        args: list[str] = []
        sources = self.cfg.get("sources", {})
        flags = (("seeds", "--seeds"), ("wikidata", "--wikidata"), ("wikidata_file", "--wikidata-file"),
                 ("pypi", "--pypi"), ("pypi_file", "--pypi-file"), ("github_openapi", "--github-openapi"),
                 ("github_license", "--github-license"), ("k8s_openapi", "--k8s-openapi"),
                 ("k8s_license", "--k8s-license"), ("openapi_limit", "--openapi-limit"),
                 ("knowledge_sources", "--knowledge-sources"), ("denylist", "--denylist"),
                 ("recipe", "--recipe"), ("protected_dir", "--protected-dir"),
                 ("protected_manifest", "--protected-manifest"),
                 ("protected_row_hashes", "--protected-row-hashes"))
        for key, flag in flags:
            value = sources.get(key)
            if value not in (None, "", 0):
                args += [flag, str(value)]
        for name in sources.get("protected_files", []):
            args += ["--protected-file", str(name)]
        return args

    def launch_generate(self, batch: dict[str, Any], state: dict[str, Any]) -> None:
        if self.stop_path.exists():
            raise AdmissionError(f"operator STOP file present; refusing generation launch for {batch['round']}")
        command = [sys.executable, "-m", "data.v3.seeds.run", "generate", "--dir", batch["dir"],
                   "--models", ",".join(self.models), "--rate", str(self.cfg.get("rate", 8)),
                   "--max-attempts", str(self.cfg.get("max_attempts", 3)),
                   "--retries", str(self.cfg.get("retries", 2)),
                   "--max-tokens", str(self.cfg.get("max_tokens", 1024)),
                   "--shared-rate-file", str(self.rate_file),
                   "--shared-rate-per-s", str(self.cfg.get("shared_rate_per_s", 18))]
        if self.cfg.get("reasoning_effort"):
            command += ["--reasoning-effort", self.cfg["reasoning_effort"]]
        logfile = open(self.root / f"{batch['round']}-generate.log", "a")
        process = subprocess.Popen(command, cwd=self.repo, env=self.env, stdout=logfile,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        batch.update(status="generating", pid=process.pid, generate_rounds=batch.get("generate_rounds", 0) + 1,
                     last_launched=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        try:
            identity = _process_identity(process.pid)
        except Exception as exc:
            batch["pid_identity_error"] = f"{type(exc).__name__}: {exc}"
            self.save(state)
            raise
        if identity is None:
            batch["pid_identity_error"] = "worker exited before process identity could be captured"
            self.save(state)
            raise AdmissionError(f"cannot capture live child identity for {batch['round']} PID {process.pid}")
        batch["pid_start_ticks"] = identity["start_ticks"]
        batch["pid_command_sha256"] = identity["command_sha256"]
        batch.pop("pid_identity_error", None)
        self.save(state)
        self.log(f"launched {batch['round']} generation pid={process.pid} round={batch['generate_rounds']}")

    def _release_reservation(self, batch: dict[str, Any]) -> None:
        if not self.cfg.get("release_reservation_on_complete", True):
            return
        from data.v3.shared_ledger import ReservationLedger
        owner = self.cfg.get("owner", "krino-public-seed-producer")
        ledger = ReservationLedger(self.ledger)
        matches = [entry for entry in ledger.entries()
                   if entry.get("round") == batch["round"] and entry.get("owner") == owner]
        active = [entry for entry in matches if entry.get("status") == "active"]
        if len(active) > 1:
            raise AdmissionError(f"multiple active reservations for {batch['round']}: {len(active)}")
        if active:
            ledger.release(round=batch["round"], owner=owner)
            batch["reservation_released"] = True
            return
        if any(entry.get("status") == "released" for entry in matches):
            batch["reservation_released"] = True
            return
        raise AdmissionError(f"no active or released reservation for {batch['round']}")

    def complete(self, batch: dict[str, Any], state: dict[str, Any]) -> None:
        from data.v3.seeds.verify import verify_generations
        directory = Path(batch["dir"])
        prompts = read_jsonl(directory / "prompts.jsonl")
        attempts = read_jsonl(directory / "generations.jsonl")
        if prompts and not attempts:
            raise AdmissionError(f"no generation attempts for {batch['round']}")
        try:
            verification = verify_generations(prompts, attempts)
        except (KeyError, TypeError, ValueError) as exc:
            raise AdmissionError(f"generation verification failed for {batch['round']}: {exc}") from exc
        exact = set(verification["exact_ids"])
        failed = [q["prompt_id"] for q in prompts if q["prompt_id"] in verification["failed_ids"]]
        if prompts and not exact:
            batch["status"] = "failed"
            batch["terminal"] = True
            batch["failure_category"] = "zero_exact_generation"
            batch["failed_prompts"] = len(failed)
            batch["exact_gold"] = 0
            batch["pid"] = None
            release_error = None
            try:
                self._release_reservation(batch)
            except Exception as exc:
                release_error = exc
                batch["reservation_release_error"] = f"{type(exc).__name__}: {exc}"
            self.save(state)
            if release_error is not None:
                self.log(f"reservation release failed for zero-exact batch {batch['round']}: {release_error}")
                raise AdmissionError(
                    f"zero exact generations for {batch['round']}; reservation release failed: {release_error}"
                ) from release_error
            self.log(f"batch {batch['round']} FAILED zero exact after generation; admission and next batch are blocked")
            raise AdmissionError(f"zero exact generations for {batch['round']}; refusing COMPLETE/admission")
        marker_path = directory / "COMPLETE.json"
        manifest_path = directory / "admission" / "manifest.json"
        if marker_path.exists():
            marker = _read_json(marker_path)
            if manifest_path.exists():
                admission = _read_json(manifest_path)
            else:
                from data.v3.seeds.admission import write_admission_manifest
                admission = write_admission_manifest(directory)
        else:
            if manifest_path.exists():
                raise AdmissionError(f"admission manifest exists without COMPLETE for {batch['round']}")
            report_path = directory / "generation_report.json"
            report = _read_json(report_path) if report_path.exists() else {}
            marker = {"round": batch["round"], "namespace": batch["namespace"], "complete": True,
                      "prompt_total": len(prompts), "exact_gold": len(exact), "failed_prompts": len(failed),
                      "failed_prompt_ids": failed, "by_task": batch.get("by_task", {}), "models": self.models,
                      "prompt_ids_sha256": batch.get("prompt_ids_sha256"),
                      "files": {name: sha256_file(directory / name) for name in
                                ("prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json", "generation_report.json")
                                if (directory / name).exists()},
                      "generation_report": report, "split": "unassigned",
                      "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            atomic_json(marker_path, marker)
            from data.v3.seeds.admission import write_admission_manifest
            admission = write_admission_manifest(directory)
        if (marker.get("complete") is not True
                or _batch_key(marker.get("round")) != _batch_key(batch["round"])
                or _batch_key(marker.get("namespace")) != _batch_key(batch["namespace"])
                or marker.get("prompt_ids_sha256") != batch.get("prompt_ids_sha256")
                or marker.get("prompt_total") != len(prompts)
                or marker.get("exact_gold") != len(exact)
                or marker.get("failed_prompts") != len(failed)
                or set(marker.get("failed_prompt_ids") or []) != set(failed)):
            raise AdmissionError(f"existing COMPLETE does not match current generation for {batch['round']}")
        if (_batch_key(admission.get("batch_id")) != _batch_key(batch["round"])
                or _batch_key(admission.get("namespace")) != _batch_key(batch["namespace"])
                or admission.get("prompt_ids_sha256") != batch.get("prompt_ids_sha256")):
            raise AdmissionError(f"existing admission manifest identity mismatch for {batch['round']}")
        batch["admission_manifest_sha256"] = sha256_file(manifest_path)
        batch["admission_manifest_content_sha256"] = admission.get("content_sha256") or admission.get("manifest_sha256")
        if self.cfg.get("seed_index_root"):
            from data.v3.seeds.index import SeedIndex
            used_seeds = read_jsonl(directory / "seeds.jsonl")
            usage = SeedIndex(self.cfg["seed_index_root"]).mark_used(batch["round"], used_seeds)
            batch["seed_usage_sha256"] = usage["usage_sha256"]
        try:
            self._release_reservation(batch)
        except Exception as exc:
            batch["reservation_release_error"] = f"{type(exc).__name__}: {exc}"
            self.save(state)
            self.log(f"reservation release failed for {batch['round']}: {exc}")
            raise AdmissionError(f"reservation release failed for {batch['round']}: {exc}") from exc
        batch.update(status="complete", completed_at=marker["created"], exact_gold=len(exact),
                     failed_prompts=len(failed), pid=None)
        self.save(state)
        self.log(f"batch {batch['round']} COMPLETE exact={len(exact)}/{len(prompts)} failed={len(failed)}")

    def _recover_batches(self, state: dict[str, Any]) -> None:
        # Fail closed even for direct callers: covered rows must match the
        # currently pinned registry immediately before any recovery action.
        self._quarantine_view_for_state(state)
        for batch in state["batches"]:
            if self._is_quarantined(batch):
                # Verified terminal history is never recovered or relaunched.
                continue
            status = batch.get("status")
            pid = batch.get("pid")
            if status == "built":
                if pid and _batch_pid_alive(batch):
                    raise AdmissionError(f"built batch {batch['round']} already has a live worker")
                if (Path(batch["dir"]) / "COMPLETE.json").exists():
                    self.complete(batch, state)
                else:
                    self.launch_generate(batch, state)
                continue
            if status != "generating":
                continue
            if batch.get("pid") is None:
                raise AdmissionError(f"generating batch {batch['round']} has no worker PID")
            if _batch_pid_alive(batch):
                continue
            directory = Path(batch["dir"])
            report_path = directory / "generation_report.json"
            if (directory / "COMPLETE.json").exists():
                self.complete(batch, state)
                continue
            if not report_path.exists():
                if batch.get("generate_rounds", 0) >= self.cfg.get("max_generate_rounds", 4):
                    raise AdmissionError(f"generation report missing after bounded retries for {batch['round']}")
                self.log(f"resume {batch['round']} missing_report previous_pid={pid}")
                self.launch_generate(batch, state)
                continue
            report = _read_json(report_path)
            pending = report.get("pending_after_run")
            if isinstance(pending, bool) or not isinstance(pending, int) or pending < 0:
                raise AdmissionError(f"invalid pending_after_run for {batch['round']}: {pending!r}")
            if pending and batch.get("generate_rounds", 0) < self.cfg.get("max_generate_rounds", 4):
                self.log(f"resume {batch['round']} pending={pending} previous_pid={pid}")
                self.launch_generate(batch, state)
            elif pending:
                raise AdmissionError(f"generation still pending after bounded retries for {batch['round']}: {pending}")
            else:
                self.complete(batch, state)

    def _release_failed_build(self, round_id: str) -> None:
        from data.v3.shared_ledger import ReservationLedger
        owner = self.cfg.get("owner", "krino-public-seed-producer")
        ledger = ReservationLedger(self.ledger)
        active = [entry for entry in ledger.entries()
                  if entry.get("round") == round_id and entry.get("owner") == owner
                  and entry.get("status") == "active"]
        if len(active) > 1:
            raise AdmissionError(f"multiple active reservations for failed build {round_id}")
        if active:
            ledger.release(round=round_id, owner=owner)
            self.log(f"released reservation for failed build {round_id}")

    def _block_build(self, state: dict[str, Any], sequence: int, round_id: str,
                     directory: Path, reason: str, *, advance: bool,
                     status: str = "blocked") -> bool:
        if any(_batch_key(batch.get("round")) == _batch_key(round_id)
               and batch.get("status") in {"blocked", "failed"} for batch in state["batches"]):
            return False
        marker = Path(str(directory) + ".failed.json")
        created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        event_path = self.root / f"{round_id}.{status}-{created.replace(':', '')}-{os.getpid()}.json"
        event = {"round": round_id, "namespace": round_id, "status": status, "reason": reason,
                 "directory": str(directory), "failure_marker": str(marker) if marker.exists() else None,
                 "failure_marker_sha256": sha256_file(marker) if marker.is_file() else None,
                 "created": created}
        atomic_json(event_path, event)
        state["batches"].append({"round": round_id, "namespace": round_id, "dir": str(directory),
                                 "status": status, "terminal": True, "admitted": False,
                                 "by_task": {}, "reason": reason, "event_path": str(event_path)})
        if advance:
            state["next_seq"] = sequence + 1
        self.save(state)
        self.log(f"{status}: build {round_id}: {reason}; event={event_path}")
        return False

    def _zero_exact_blocker(self, state: dict[str, Any]) -> dict[str, Any] | None:
        return next((batch for batch in state["batches"]
                     if batch.get("terminal") is True
                     and batch.get("failure_category") == "zero_exact_generation"), None)

    def build_next(self, state: dict[str, Any], admitted: dict[str, int]) -> bool:
        blocker = self._zero_exact_blocker(state)
        if blocker is not None:
            self.log(f"stop: terminal zero-exact generation failure blocks build: {blocker.get('round')}")
            return False
        from data.v3.scaleout_alloc import normalized_allocation, remaining_deficits
        expected = self.inflight(state)
        deficits = remaining_deficits(self.targets, admitted, expected)
        total = sum(deficits.values())
        if total < self.cfg.get("min_batch", 50):
            self.log(f"stop: deficits below minimum: {deficits} admitted={admitted} expected={expected}")
            return False
        enabled = self.cfg.get("enabled_tasks")
        allocation_targets = self.targets
        allocation_deficits = deficits
        if enabled:
            allocation_targets = {task: self.targets[task] for task in enabled}
            allocation_deficits = {task: deficits[task] for task in enabled}
            total = sum(allocation_deficits.values())
        size = min(self.cfg.get("prompts_per_batch", 300), int(total))
        counts = normalized_allocation(allocation_deficits, allocation_targets, size,
                                       slack=self.cfg.get("slack", 0.25))
        if sum(counts.values()) < self.cfg.get("min_batch", 50):
            self.log(f"stop: enabled allocation below minimum: {counts} deficits={deficits}")
            return False
        sequence = state["next_seq"]
        round_id = f"{self.cfg.get('namespace_prefix', 'PS')}{sequence:03d}"
        if any(_batch_key(batch.get("round")) == _batch_key(round_id)
               and batch.get("status") in {"blocked", "failed"} for batch in state["batches"]):
            self.log(f"stop: {round_id} has a persisted terminal/blocked build event")
            return False
        directory = self.root / round_id
        failure_marker = Path(str(directory) + ".failed.json")
        if directory.exists():
            return self._block_build(state, sequence, round_id, directory,
                                     "existing directory requires manual recovery; refusing deletion or overwrite",
                                     advance=False)
        if failure_marker.exists():
            archived = self.root / (f"{round_id}.failed.pre-restart-"
                                    f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}.json")
            os.replace(failure_marker, archived)
            self.log(f"archived previous failed marker for {round_id}: {archived}")
        seed_paths, prompt_paths = self.exclusion_paths(state)
        command = [sys.executable, "-m", "data.v3.seeds.run", "build", "--out", str(directory),
                   "--namespace", round_id, "--round", round_id, "--reserve-ledger", str(self.ledger),
                   "--owner", self.cfg.get("owner", "krino-public-seed-producer"),
                   "--models", ",".join(self.models), "--prompts", str(size),
                   "--task-counts", ",".join(f"{task}={counts.get(task, 0)}" for task in ("choice", "noul", "score")),
                   "--seed", str(self.cfg.get("seed", 20261224) + sequence),
                   "--max-template-share", str(self.cfg.get("max_template_share", 0.3))]
        command += self.source_args()
        for path in seed_paths:
            command += ["--exclude-seeds", path]
        for path in prompt_paths:
            command += ["--exclude-prompts", path]
        self.log(f"building {round_id} counts={counts} deficits={deficits} admitted={admitted} "
                 f"expected={expected} exclusions={len(seed_paths)}/{len(prompt_paths)}")
        max_build_attempts = self.cfg.get("max_build_attempts", 3)
        for build_attempt in range(max_build_attempts):
            if build_attempt:
                command[command.index("--seed") + 1] = str(self.cfg.get("seed", 20261224) + sequence + build_attempt)
            with (self.root / f"{round_id}-build.log").open("a") as output:
                process = subprocess.run(command, cwd=self.repo, env=self.env, stdout=output, stderr=subprocess.STDOUT)
            if process.returncode == 0:
                break
            failure_marker = Path(str(directory) + ".failed.json")
            failure = _read_json(failure_marker) if failure_marker.is_file() else None
            expected_seed = int(command[command.index("--seed") + 1])
            if (not isinstance(failure, dict) or failure.get("round") != round_id
                    or failure.get("namespace") != round_id or failure.get("seed") != expected_seed):
                self._release_failed_build(round_id)
                return self._block_build(state, sequence, round_id, directory,
                                         "build failed without a bound strict-shortfall marker", advance=False)
            self._release_failed_build(round_id)
            if build_attempt + 1 >= max_build_attempts:
                return self._block_build(state, sequence, round_id, directory,
                                         f"strict build shortfall after {max_build_attempts} attempts; see {round_id}-build.log",
                                         advance=True, status="failed")
            attempt = build_attempt + 1
            archived_directory = self.root / f"{round_id}.attempt-{attempt}-failed"
            archived_marker = self.root / f"{round_id}.attempt-{attempt}.failed.json"
            if archived_directory.exists() or archived_marker.exists():
                return self._block_build(state, sequence, round_id, directory,
                                         "failed-attempt archive already exists; refusing overwrite", advance=False)
            if directory.exists():
                os.replace(directory, archived_directory)
            os.replace(failure_marker, archived_marker)
            self.log(f"retry {round_id} build attempt={build_attempt + 2} after strict shortfall; "
                     f"archived attempt={attempt}")
        else:
            return False
        if failure_marker.exists():
            return self._block_build(state, sequence, round_id, directory,
                                     "successful build has an unexpected stale failure marker", advance=False)
        report = _read_json(directory / "build_report.json")
        expected_tasks = {task: count for task, count in counts.items() if count}
        if (_batch_key(report.get("round")) != _batch_key(round_id)
                or _batch_key(report.get("namespace")) != _batch_key(round_id)
                or report.get("prompts") != size or report.get("summary", {}).get("by_task") != expected_tasks):
            return self._block_build(state, sequence, round_id, directory,
                                     "successful build report is not bound to the requested batch", advance=False)
        batch = {"round": round_id, "namespace": round_id, "dir": str(directory), "status": "built",
                 "by_task": report["summary"]["by_task"], "prompt_ids_sha256": report["prompt_ids_sha256"],
                 "exclusions_sha256": report["exclusions_sha256"], "prompts": report["prompts"],
                 "generate_rounds": 0, "admitted": False}
        state["batches"].append(batch)
        state["next_seq"] = sequence + 1
        self.save(state)
        self.launch_generate(batch, state)
        return True

    def _validate_live_built(self, state: dict[str, Any]) -> None:
        for batch in state["batches"]:
            if (batch.get("status") == "built" and batch.get("pid")
                    and _batch_pid_alive(batch)):
                raise AdmissionError(f"built batch {batch['round']} already has a live worker")

    def _active_batches(self, state: dict[str, Any]) -> list[dict[str, Any]]:
        return [batch for batch in state["batches"]
                if batch.get("status") in {"generating", "held", "reservoir"}
                and batch.get("pid") and _batch_pid_alive(batch)]

    def run(self) -> int:
        state = self.load()
        self._quarantine_view_for_state(state)
        self.log(f"producer_start pid={os.getpid()} next_seq={state['next_seq']} batches={len(state['batches'])}")
        while True:
            state = self.load()
            self._current_state = state
            try:
                # Revalidate covered entries after every reload and before any
                # recovery, completion, launch, admission, or build action.
                self._quarantine_view_for_state(state)
                # A live PID attached to a merely built batch is inconsistent,
                # not a healthy child to wait for, even when STOP is present.
                self._validate_live_built(state)
                # Never recover a dead entry into a new launch after operator STOP.
                # An already-live generation child is left alone to finish first.
                if self.stop_path.exists():
                    self.log("stop: operator STOP file present; any live child is left untouched")
                    break
                if self._active_batches(state):
                    time.sleep(self.cfg.get("poll_seconds", 10))
                    continue
                self._recover_batches(state)
                state = self.load()
                self._current_state = state
                self._quarantine_view_for_state(state)
                self._validate_live_built(state)
                if self.stop_path.exists():
                    self.log("stop: operator STOP file present; any live child is left untouched")
                    break
                if self._active_batches(state):
                    time.sleep(self.cfg.get("poll_seconds", 10))
                    continue
                blocker = self._zero_exact_blocker(state)
                if blocker is not None:
                    self.log(f"stop: terminal zero-exact generation failure blocks next batch: {blocker.get('round')}")
                    break
                maximum = self.cfg.get("max_batches", 0)
                if maximum and state["next_seq"] - 1 >= maximum:
                    self.log(f"stop: max_batches={maximum} reached")
                    break
                index, admitted = self.admission_index()
                if self.refresh_admissions(state, index):
                    self.save(state)
                    state = self.load()
                    self._current_state = state
                    self._quarantine_view_for_state(state)
                if self.cfg.get("require_admission_before_next", True):
                    pending = [batch for batch in state["batches"]
                               if batch["status"] == "complete" and not batch.get("held")
                               and not batch.get("inflight_excluded") and not batch.get("admitted")]
                    built = [batch for batch in state["batches"] if batch["status"] == "built"]
                    if pending or built:
                        time.sleep(self.cfg.get("poll_seconds", 10))
                        continue
                _, admitted = self.admission_index()
                previous_sequence = state["next_seq"]
                built = self.build_next(state, admitted)
                if not built:
                    continued_after_exhaustion = (state["next_seq"] > previous_sequence
                                                  and state["batches"]
                                                  and state["batches"][-1].get("status") == "failed"
                                                  and str(state["batches"][-1].get("reason", "")).startswith("strict build shortfall"))
                    if not continued_after_exhaustion:
                        break
            except AdmissionError as exc:
                self.log(f"stop: controller validation failed: {exc}")
                return 2
            time.sleep(self.cfg.get("poll_seconds", 10))
        self.log(f"producer_exit pid={os.getpid()}")
        return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--rate-file", required=True, type=Path)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.repo))
    args.root.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    return Producer(args.root, args.repo, config, args.ledger, args.rate_file).run()


if __name__ == "__main__":
    sys.exit(main())
