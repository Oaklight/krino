"""Independent admission for public seed-scenario batches.

This path never converts seed generations into a gen_stage ledger. It verifies
the producer artifact hashes, recomputes program gold from the prompt state and
structured records, applies protected/V2/benchmark gates, and then uses the
existing registry build/screen/split/ci-gate lifecycle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from data.format import TypedQuestion
from data.intake.leakage import ReferenceIndex
from data.intake.normalize import norm_sha256
from data.v3 import recipe as R
from data.v3 import registry as REG
from data.v3.matched_gold import benchmark_hit

SCHEMA = "krino.v3.seed_scenario_admission/v1"
GOLD_KINDS = {"program_gold", "teacher_distill", "hybrid"}
CHECKS = {
    "exact_label_match",
    "exact_bool_match",
    "exact_count_match",
    "exact_float_match",
    "exact_percent_match",
}
REQUIRED_FILES = (
    "prompts.jsonl",
    "seeds.jsonl",
    "generations.jsonl",
    "build_report.json",
    "screen_report.json",
    "generation_report.json",
    "rejections.jsonl",
    "COMPLETE.json",
)
OPTIONAL_FILES = ("screen_report.json", "admission_manifest.json", "admission/manifest.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path: Path, value: Mapping[str, Any]) -> str:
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
    return hashlib.sha256(data).hexdigest()


def write_verification_report(path: Path, result: Mapping[str, Any]) -> dict[str, Any]:
    """Write a report whose embedded self-hash covers the body without that field."""
    body = dict(result)
    body.pop("verification_sha256", None)
    body_bytes = (json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    report = {**body, "verification_sha256": hashlib.sha256(body_bytes).hexdigest()}
    atomic_json(path, report)
    return report


def _compact_sha256(value: Mapping[str, Any]) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def _pretty_sha256(value: Mapping[str, Any]) -> str:
    data = (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    return hashlib.sha256(data).hexdigest()


def _verify_admission_manifest(batch_dir: Path, relative: str, complete_path: Path) -> str:
    """Verify current and legacy producer manifest hash contracts."""
    path = batch_dir / relative
    manifest = read_json(path)
    hash_fields = {"manifest_sha256", "content_sha256", "file_sha256", "complete_sha256"}
    current_body = {key: value for key, value in manifest.items() if key not in hash_fields}
    current_digest = _compact_sha256(current_body)
    legacy_content_body = {
        key: value
        for key, value in manifest.items()
        if key not in {"manifest_sha256", "content_sha256", "file_sha256"}
    }
    legacy_content_digest = _compact_sha256(legacy_content_body)
    full_body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    full_digests = {_compact_sha256(full_body), _pretty_sha256(full_body)}
    claimed_content = manifest.get("content_sha256")
    claimed_manifest = manifest.get("manifest_sha256")
    current_pair = claimed_content == current_digest and claimed_manifest == current_digest
    legacy_pair = claimed_content in (None, legacy_content_digest) and (
        claimed_manifest == legacy_content_digest or claimed_manifest in full_digests
    )
    if relative == "admission/manifest.json":
        if not claimed_manifest or not (current_pair or legacy_pair):
            raise ValueError(f"admission manifest content hash mismatch: {relative}")
    elif (
        claimed_manifest not in {current_digest, legacy_content_digest, *full_digests}
        or claimed_content not in (None, current_digest, legacy_content_digest)
    ):
        raise ValueError(f"admission manifest content hash mismatch: {relative}")
    claimed_complete = manifest.get("complete_sha256")
    if claimed_complete is not None and claimed_complete != sha256_file(complete_path):
        raise ValueError(f"admission manifest COMPLETE hash mismatch: {relative}")
    claimed_file = manifest.get("file_sha256")
    if claimed_file is not None and claimed_file != sha256_file(path):
        raise ValueError(f"admission manifest file hash mismatch: {relative}")
    for name, digest in (manifest.get("artifacts_sha256") or {}).items():
        artifact = batch_dir / name
        if not artifact.is_file() or sha256_file(artifact) != digest:
            raise ValueError(f"admission manifest artifact mismatch: {name}")
    return sha256_file(path)


def verify_artifacts(batch_dir: Path) -> dict[str, str]:
    complete_path = batch_dir / "COMPLETE.json"
    if not complete_path.is_file():
        raise ValueError(f"COMPLETE.json is required: {batch_dir}")
    complete = read_json(complete_path)
    if complete.get("complete") is not True:
        raise ValueError(f"batch is not complete: {complete_path}")
    files = complete.get("files") or {}
    hashes: dict[str, str] = {}
    for name in REQUIRED_FILES:
        path = batch_dir / name
        if not path.is_file():
            if name in OPTIONAL_FILES:
                continue
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        if name in files and files[name] != digest:
            raise ValueError(f"artifact hash mismatch: {name}")
        hashes[name] = digest
    for relative in ("admission/manifest.json", "admission_manifest.json"):
        if not (batch_dir / relative).is_file():
            continue
        manifest = read_json(batch_dir / relative)
        hashes[relative] = _verify_admission_manifest(batch_dir, relative, complete_path)
        for name in (manifest.get("artifacts_sha256") or {}):
            hashes[name] = sha256_file(batch_dir / name)
    prompt_ids = {row["prompt_id"] for row in read_jsonl(batch_dir / "prompts.jsonl")}
    failed = set(complete.get("failed_prompt_ids") or [])
    if len(prompt_ids) != int(complete.get("prompt_total") or -1):
        raise ValueError("prompt count does not match COMPLETE")
    if failed - prompt_ids:
        raise ValueError("COMPLETE failed prompt ids are not in prompts.jsonl")
    return hashes


CORE_REPORT_ARTIFACTS = (
    "prompts.jsonl",
    "seeds.jsonl",
    "generations.jsonl",
    "build_report.json",
    "generation_report.json",
    "rejections.jsonl",
    "COMPLETE.json",
)


_STAGE_SCRIPT_NAMES = frozenset({
    "pipeline_verify.py", "wave3-registry-admission-generic.py", "seed_scenario_admission.py",
})
_STAGE_MODULE_COMMANDS = {
    "data.v3.gen_stage": frozenset({"finalize"}),
    "data.generator_bakeoff.scale_cli": frozenset({"merge"}),
    "data.v3.seeds.run": frozenset({"build", "generate"}),
}
_STAGE_MODULE_GLOBAL_VALUE_OPTIONS = {
    "data.v3.gen_stage": frozenset({
        "--dir", "--reference-dir", "--dedup-corpus", "--shard", "--topup", "--task",
        "--n", "--start", "--cap", "--quotas", "--admission-manifest",
        "--reference-manifest", "--dedup-manifest", "--gateway-evidence", "--generation-evidence",
    }),
    "data.generator_bakeoff.scale_cli": frozenset(),
    "data.v3.seeds.run": frozenset(),
}
_STAGE_MODULE_COMMAND_OPTIONS = {
    "data.v3.gen_stage": {
        "finalize": (_STAGE_MODULE_GLOBAL_VALUE_OPTIONS["data.v3.gen_stage"],
                     frozenset({"--require-distinct-solver"}), frozenset()),
        "build": (_STAGE_MODULE_GLOBAL_VALUE_OPTIONS["data.v3.gen_stage"], frozenset(), frozenset()),
        "generate": (_STAGE_MODULE_GLOBAL_VALUE_OPTIONS["data.v3.gen_stage"], frozenset(), frozenset()),
    },
    "data.generator_bakeoff.scale_cli": {
        "merge": (frozenset({"--out", "--admission-manifest", "--gateway-evidence"}),
                  frozenset(), frozenset({"--dirs"})),
        "plan": (frozenset({
            "--out", "--per-task", "--shards", "--seed", "--prefix", "--generator", "--solver",
            "--generation-effort", "--exclude-prompts", "--pool-size", "--family", "--domains",
            "--zone-year", "--gateway-evidence", "--reserve-ledger", "--reservation-owner",
            "--reservation-phase",
        }), frozenset({"--alcf-only"}), frozenset()),
        "run": (frozenset({
            "--prompts", "--dir", "--workers", "--initial-per-model", "--max-per-model", "--timeout",
            "--shared-rate-file", "--shared-rate-per-s", "--shared-rate-burst", "--executor-workers",
            "--admission-manifest", "--gateway-evidence", "--shard", "--shards",
        }), frozenset({"--no-shared-limiter", "--require-alcf-plan", "--backfill-legacy-fingerprints"}),
         frozenset()),
    },
    "data.v3.seeds.run": {
        "build": (frozenset({
            "--out", "--namespace", "--round", "--reserve-ledger", "--owner", "--models",
            "--exclude-seeds", "--exclude-prompts", "--seeds", "--wikidata", "--wikidata-file",
            "--pypi", "--pypi-file", "--github-openapi", "--github-license", "--k8s-openapi",
            "--k8s-license", "--openapi-limit", "--denylist", "--prompts", "--task-counts",
            "--seed", "--max-template-share", "--retrieved-at", "--knowledge-sources", "--recipe",
            "--protected-dir", "--protected-manifest", "--protected-row-hashes", "--protected-file",
        }), frozenset(), frozenset()),
        "generate": (frozenset({
            "--dir", "--models", "--n", "--rate", "--timeout", "--max-tokens", "--max-attempts",
            "--retries", "--reasoning-effort", "--shared-rate-file", "--shared-rate-per-s",
            "--shared-rate-burst", "--provider-state", "--circuit-threshold", "--circuit-cooldown",
        }), frozenset({"--only-failures"}), frozenset()),
    },
}

_IGNORED_STAGE_EXECUTABLES = frozenset({"ps", "pytest", "py.test", "sh", "bash", "zsh", "dash", "env", "timeout"})


def _stage_module_command(module: str, arguments: list[str]) -> str | None:
    """Parse stage positionals using each module's actual argparse layout."""
    commands = _STAGE_MODULE_COMMANDS.get(module)
    if commands is None or not arguments:
        return None
    option_commands = _STAGE_MODULE_COMMAND_OPTIONS[module]
    # gen_stage has one flat parser, so its options may precede the positional.
    # scale_cli and seeds.run use subparsers; their options are valid only after
    # the actual subcommand, not as global options before it.
    flat_parser = module == "data.v3.gen_stage"
    command = None if flat_parser else arguments[0]
    if not flat_parser and command not in commands:
        return None
    positionals = []
    index = 0 if flat_parser else 1
    while index < len(arguments):
        argument = arguments[index]
        if argument == "--":
            positionals.extend(arguments[index + 1:])
            break
        if argument.startswith("-"):
            option, separator, _ = argument.partition("=")
            applicable = option_commands.values() if command is None else [option_commands.get(command, ())]
            matched = False
            for value_options, flag_options, multi_options in applicable:
                if option in flag_options:
                    if separator:
                        return None
                    matched = True
                    index += 1
                    break
                if option in value_options:
                    if separator:
                        matched = True
                        index += 1
                        break
                    if index + 1 >= len(arguments) or arguments[index + 1].startswith("-"):
                        return None
                    matched = True
                    index += 2
                    break
                if option in multi_options:
                    if separator:
                        return None
                    index += 1
                    start = index
                    while index < len(arguments) and not arguments[index].startswith("-"):
                        index += 1
                    if index == start:
                        return None
                    matched = True
                    break
            if not matched:
                return None
            continue
        positionals.append(argument)
        index += 1
        if flat_parser and command is None:
            command = argument
            if command not in option_commands:
                return None
    if flat_parser:
        if len(positionals) != 1:
            return None
        command = positionals[0]
    elif positionals:
        return None
    return command if command in commands else None


def _stage_process_kind(arguments: list[str]) -> str | None:
    """Classify actual stage entry points, not filenames in arbitrary command text."""
    if not arguments:
        return None
    executable = Path(arguments[0]).name
    if (executable in _IGNORED_STAGE_EXECUTABLES
            or not re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", executable)):
        return None
    index = 1
    while index < len(arguments) and arguments[index].startswith("-"):
        option = arguments[index]
        if option in {"-c", "-m"}:
            if option == "-c" or index + 1 >= len(arguments):
                return None
            index += 1
            break
        if option in {"-W", "-X", "--check-hash-based-pycs", "--enable", "--disable"}:
            index += 2
        else:
            index += 1
    if index >= len(arguments):
        return None
    entry = arguments[index]
    if entry.endswith(".py"):
        name = Path(entry).name
        if name in _STAGE_SCRIPT_NAMES or name == "persistent_admission_worker.py":
            return "worker" if name == "persistent_admission_worker.py" else "stage"
        return None
    if arguments[index - 1] == "-m":
        module, *module_arguments = arguments[index:]
        if _stage_module_command(module, module_arguments) is not None:
            return "stage"
    return None


def _positive_count(value: Any) -> bool:
    return type(value) is int and value > 0


def _reject_explicit_zero(report: Mapping[str, Any], report_path: Path) -> None:
    for field in ("registry_accepted", "independent_exact_gold"):
        if field in report and report[field] == 0:
            raise ValueError(f"explicit zero {field} is not releasable: {report_path}")


def _decision_counts(report: Mapping[str, Any], report_path: Path, batch_dir: Path,
                     admitted_dir: Path, reconciliation_path: Path | None,
                     reconciliation_sha256: str | None, checkpoint_path: Path | None) -> tuple[int, int, dict[str, Any] | None]:
    """Require positive counts, using only Wave3's hash-bound reconciliation evidence."""
    from data.v3.legacy_reconciliation import reconcile_legacy_report

    _reject_explicit_zero(report, report_path)
    fields = ("registry_accepted", "independent_exact_gold")
    for field in fields:
        if field in report and not _positive_count(report[field]):
            raise ValueError(f"{field} must be an explicit positive integer at {report_path}")
    missing = [field for field in fields if field not in report]
    if reconciliation_path is None and not missing:
        return report["registry_accepted"], report["independent_exact_gold"], None
    if reconciliation_path is None:
        raise ValueError(f"missing legacy counts require a versioned reconciliation sidecar: {report_path}")
    expected_sha256 = reconciliation_sha256 or sha256_file(report_path)
    result = reconcile_legacy_report(
        report_path, batch_dir, admitted_dir,
        checkpoint_path=checkpoint_path or reconciliation_path,
        expected_sha256=expected_sha256,
    )
    if result["status"] != "verified":
        raise ValueError(f"legacy reconciliation {result['status']}: {'; '.join(result['reasons'])}")
    if result.get("restoration_authorized") is not False:
        raise ValueError("reconciliation must not grant restoration authorization")
    evidence = result.get("evidence") or {}
    for field, actual in (("report_path", report_path), ("batch_dir", batch_dir), ("admitted_dir", admitted_dir)):
        claimed = evidence.get(field)
        if not isinstance(claimed, str) or Path(claimed).resolve() != actual.resolve():
            raise ValueError(f"reconciliation {field} substitution: {claimed} != {actual}")
    checkpoint = checkpoint_path or reconciliation_path
    entry = evidence.get("checkpoint_entry")
    if not isinstance(entry, dict) or not isinstance(entry.get("directory"), str):
        raise ValueError("reconciliation lacks checkpoint directory binding")
    candidates = [(checkpoint.parent / entry["directory"]).resolve(),
                  (checkpoint.parent.parent / entry["directory"]).resolve()]
    existing = [candidate for candidate in candidates if candidate.is_dir()]
    if admitted_dir.resolve() not in existing:
        raise ValueError(f"checkpoint report directory substitution: {candidates} != {admitted_dir.resolve()}")
    source_root = checkpoint.parent.parent.parent / "public_seeds"
    source_candidates = [
        source_root / "continuous" / report["batch_id"],
        source_root / "controller" / report["batch_id"],
        source_root / report["batch_id"],
    ]
    if batch_dir.resolve() not in [candidate.resolve() for candidate in source_candidates]:
        raise ValueError(f"reconciliation source directory substitution: {batch_dir} not in {source_candidates}")
    if not batch_dir.is_dir():
        raise ValueError(f"reconciliation source directory is missing: {batch_dir}")
    reconstructed = evidence.get("reconstructed_fields") or {}
    values = {
        "registry_accepted": reconstructed.get("registry_accepted"),
        "independent_exact_gold": reconstructed.get("independent_exact_gold"),
    }
    for field in fields:
        if not _positive_count(values[field]):
            raise ValueError(f"reconciliation did not verify positive {field} at {report_path}")
        if field in report and report[field] != values[field]:
            raise ValueError(f"present {field} conflicts with verified reconciliation at {report_path}")
    metadata = {"schema": result["schema"], "status": result["status"],
                "expected_sha256": expected_sha256,
                "reconstructed_fields": sorted(missing),
                "restoration_authorized": False}
    return values["registry_accepted"], values["independent_exact_gold"], metadata


def verify_existing_admission(report_path: Path, batch_dir: Path, admitted_dir: Path, batch_id: str, recipe_path: Path | None = None,
                              reconciliation_path: Path | None = None, reconciliation_sha256: str | None = None,
                              checkpoint_path: Path | None = None) -> dict[str, Any]:
    """Revalidate an existing PASS report against current source and registry bytes."""
    report = read_json(report_path)
    if report.get("verification") != "PASS" or report.get("batch_id") != batch_id:
        raise ValueError(f"existing seed admission is not a PASS for {batch_id}: {report_path}")
    registry_accepted, independent_exact_gold, _ = _decision_counts(
        report, report_path, batch_dir, admitted_dir, reconciliation_path,
        reconciliation_sha256, checkpoint_path)
    current_hashes = verify_artifacts(batch_dir)
    if "screen_report_sha256" in report:
        screen_report, current_screen_hash = load_screen_report(batch_dir)
        if report["screen_report_sha256"] != current_screen_hash:
            raise ValueError(f"seed admission screen report hash mismatch: {report_path}")
        if recipe_path is not None and screen_report.get("recipe_sha256") != sha256_file(recipe_path):
            raise ValueError(f"seed admission recipe hash mismatch: {report_path}")
    recorded_hashes = report.get("artifact_sha256")
    if not isinstance(recorded_hashes, dict):
        raise ValueError(f"seed admission lacks artifact bindings: {report_path}")
    missing = [name for name in CORE_REPORT_ARTIFACTS if name not in recorded_hashes]
    if missing:
        raise ValueError(f"seed admission lacks core artifact bindings: {report_path}:{missing}")
    for name, digest in recorded_hashes.items():
        if current_hashes.get(name) != digest:
            raise ValueError(f"seed admission artifact binding mismatch: {report_path}:{name}")
    prompts = read_jsonl(batch_dir / "prompts.jsonl")
    generation = verify_generations(batch_dir, prompts)
    if independent_exact_gold != generation["exact"]:
        raise ValueError(
            f"seed admission independent exact gold mismatch: {report_path}:"
            f"{independent_exact_gold} != {generation['exact']}")
    if "independent_failed" in report and report["independent_failed"] != generation["failed"]:
        raise ValueError(f"seed admission independent failures mismatch: {report_path}")
    if "independent_by_task" in report and report["independent_by_task"] != generation["by_task"]:
        raise ValueError(f"seed admission independent task counts mismatch: {report_path}")
    complete = read_json(batch_dir / "COMPLETE.json")
    if complete.get("exact_gold") is not None and complete["exact_gold"] != generation["exact"]:
        raise ValueError(f"seed admission COMPLETE exact gold mismatch: {report_path}")
    if set(complete.get("failed_prompt_ids") or []) != set(generation["failed"]):
        raise ValueError(f"seed admission COMPLETE failures mismatch: {report_path}")
    manifest_path = admitted_dir / "m3-split.json"
    final = read_json(manifest_path)
    errors = REG.verify_manifest(final)
    if errors:
        raise ValueError(f"seed registry manifest is invalid: {manifest_path}:{errors}")
    if report.get("final_manifest_sha256") != final.get("manifest_sha256"):
        raise ValueError(f"seed admission manifest hash mismatch: {report_path}")
    if report.get("final_manifest_file_sha256") != sha256_file(manifest_path):
        raise ValueError(f"seed admission manifest file hash mismatch: {report_path}")
    accepted = [row for row in final["rows"] if row["state"] == "accepted"]
    if registry_accepted != len(accepted):
        raise ValueError(f"seed admission accepted count mismatch: {report_path}")
    by_type = dict(Counter(row["task_type"] for row in accepted))
    by_split = dict(Counter(row.get("split") for row in accepted))
    if report.get("accepted_by_type") != by_type or report.get("accepted_by_split") != by_split:
        raise ValueError(f"seed admission accepted strata mismatch: {report_path}")
    claimed_self_hash = report.get("verification_sha256")
    if claimed_self_hash is not None:
        body = {key: value for key, value in report.items() if key != "verification_sha256"}
        if claimed_self_hash != _pretty_sha256(body):
            raise ValueError(f"seed admission report self-hash mismatch: {report_path}")
    return report


def _table_rows(state: str) -> list[dict[str, str]]:
    lines = state.splitlines()
    try:
        start = lines.index("Table:") + 1
    except ValueError as exc:
        raise ValueError("prompt state has no Table section") from exc
    header = lines[start].split(" | ")
    rows = []
    for line in lines[start + 1 :]:
        if not line or line.startswith("Intent:"):
            break
        values = line.split(" | ")
        if len(values) != len(header):
            raise ValueError(f"malformed table row: {line!r}")
        rows.append(dict(zip(header, values)))
    if not rows:
        raise ValueError("prompt table is empty")
    return rows


def _conditions(state: str, marker: str) -> list[tuple[str, str]]:
    lines = state.splitlines()
    prefix = marker + " "
    for line in lines:
        if line.startswith(prefix):
            text = line[len(prefix) :].rstrip(".")
            return _parse_conditions(text)
    # Legacy controller wording: "Intent: pick the single item that satisfies
    # both constraints required_param = x and method = y." or "... every
    # constraint: ...". Only these explicit forms are accepted.
    for line in lines:
        if line.startswith("Intent: pick the single item that satisfies "):
            text = line
            for marker_text in (
                "satisfies both constraints ",
                "satisfies every constraint: ",
                "satisfies every constraint ",
            ):
                if marker_text in text:
                    text = text.split(marker_text, 1)[1]
                    break
            else:
                continue
            return _parse_conditions(text.rstrip("."))
    raise ValueError(f"condition marker not found: {marker}")


def _parse_conditions(text: str) -> list[tuple[str, str]]:
    conditions = []
    for part in re.split(r"; | and ", text):
        if " = " not in part:
            raise ValueError(f"malformed condition: {part!r}")
        key, value = part.split(" = ", 1)
        conditions.append((key.strip(), value.strip()))
    if not conditions:
        raise ValueError("empty condition list")
    return conditions


def _structured_records(prompt: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    records = prompt.get("records") or []
    if not records:
        raise ValueError("prompt has no structured records")
    return {str(record["label"]): dict(record.get("attrs") or {}) for record in records}


def _validate_table(prompt: Mapping[str, Any], records: Mapping[str, dict[str, Any]]) -> None:
    if prompt.get("table_hidden"):
        if "No attribute table is provided" not in str(prompt.get("state") or ""):
            raise ValueError("table_hidden prompt lacks hidden-table notice")
        return
    table = _table_rows(str(prompt.get("state") or ""))
    if {row["label"] for row in table} != set(records):
        raise ValueError("table labels do not match structured records")
    # The rendered table contains only constraint columns; non-constraint
    # attributes remain in records/provenance and are not expected in the table.
    columns = set(table[0]) - {"label"}
    for label, attrs in records.items():
        row = next(row for row in table if row["label"] == label)
        for key in columns:
            if key in attrs and row.get(key) != str(attrs[key]):
                raise ValueError(f"record/table attribute mismatch: {label}:{key}")


def _choice_gold(prompt: Mapping[str, Any], records: Mapping[str, dict[str, Any]], state: str) -> str:
    conditions = _conditions(state, "Intent: pick the single item that satisfies every constraint:")
    matches = [
        label
        for label, attrs in records.items()
        if all(attrs.get(key) == value for key, value in conditions)
    ]
    if len(matches) != 1:
        raise ValueError(f"choice gold is not unique: {matches}")
    expected = matches[0]
    declared = prompt.get("constraint_attrs")
    if declared is not None and {key for key, _ in conditions} != set(declared):
        raise ValueError("choice constraints do not match constraint_attrs")
    candidates_line = next((line for line in state.splitlines() if line.startswith("Candidates: ")), None)
    if candidates_line is None:
        raise ValueError("choice candidates are missing")
    candidates = [part.strip() for part in candidates_line[len("Candidates: ") :].rstrip(".").split("; ")]
    if set(candidates) != set(records) or expected not in candidates:
        raise ValueError("choice candidates do not match records/gold")
    return expected


def _noul_gold(prompt: Mapping[str, Any], records: Mapping[str, dict[str, Any]], state: str) -> bool:
    statement = next((line for line in state.splitlines() if line.startswith("Statement: ")), None)
    if statement is None:
        raise ValueError("noul statement is missing")
    statement = statement[len("Statement: ") :].rstrip(".")
    negated = statement.startswith("It is false that ")
    if negated:
        statement = statement[len("It is false that ") :]
    comparison = " matches more listed attributes than " in statement
    if comparison:
        left_label, remainder = statement.split(" matches more listed attributes than ", 1)
        right_label = remainder.split(":", 1)[0]
        conditions = _conditions(remainder, right_label + ":")
        left = records[left_label]
        right = records[right_label]
        expected = sum(left.get(key) == value for key, value in conditions) > sum(
            right.get(key) == value for key, value in conditions
        )
    else:
        label = statement.split(" has ", 1)[0]
        conditions = _conditions(statement, label + " has")
        row = records[label]
        expected = all(row.get(key) == value for key, value in conditions)
    if negated:
        expected = not expected
    declared = prompt.get("constraint_attrs")
    if declared is not None and {key for key, _ in conditions} != set(declared):
        raise ValueError("noul constraints do not match constraint_attrs")
    return expected


def _score_gold(prompt: Mapping[str, Any], records: Mapping[str, dict[str, Any]], state: str) -> Any:
    check = (prompt.get("gold") or {}).get("check")
    item = None
    for line in state.splitlines():
        if not line.startswith("Intent:"):
            continue
        # Current: "... satisfied for <label>."; legacy: "... satisfied by <label>."
        for marker in (" satisfied for ", " satisfied by "):
            if marker in line:
                item = line.rsplit(marker, 1)[1].rstrip(".")
                break
        if item:
            break
    if item not in records:
        raise ValueError(f"score item is missing: {item!r}")
    conditions = _conditions(state, "Conditions:")
    row = records[item]
    satisfied = sum(row.get(key) == value for key, value in conditions)
    total = len(conditions)
    declared = prompt.get("constraint_attrs")
    if declared is not None and ({key for key, _ in conditions} != set(declared) or total != len(declared)):
        raise ValueError("score constraints do not match constraint_attrs")
    if check == "exact_count_match":
        return satisfied
    if check == "exact_float_match":
        return round(satisfied / total, 4)
    if check == "exact_percent_match":
        return round(100 * satisfied / total, 2)
    raise ValueError(f"unsupported score check: {check!r}")


def recompute_gold(prompt: Mapping[str, Any]) -> Any:
    """Recompute program gold from structured records and prompt constraints."""
    gold = prompt.get("gold") or {}
    if gold.get("kind") != "program_gold":
        raise ValueError(f"unsupported gold kind: {gold.get('kind')!r}")
    check = gold.get("check")
    if check not in CHECKS:
        raise ValueError(f"unsupported gold check: {check!r}")
    task = prompt.get("task")
    state = str(prompt.get("state") or "")
    records = _structured_records(prompt)
    _validate_table(prompt, records)
    if task == "choice":
        expected = _choice_gold(prompt, records, state)
    elif task == "noul":
        expected = _noul_gold(prompt, records, state)
    elif task == "score":
        expected = _score_gold(prompt, records, state)
    else:
        raise ValueError(f"unsupported task: {task!r}")
    if "value" not in gold or gold["value"] != expected:
        raise ValueError(f"gold value mismatch: claimed {gold.get('value')!r} recomputed {expected!r}")
    return expected


def latest_generations(rows: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    latest: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        prompt_id = str(row.get("prompt_id") or "")
        attempt = row.get("attempt")
        if not prompt_id or not isinstance(attempt, int):
            raise ValueError("generation row lacks prompt_id/attempt")
        previous = latest.get(prompt_id)
        if previous is None or attempt > int(previous.get("attempt") or -1):
            latest[prompt_id] = row
    return latest


def verify_generations(batch_dir: Path, prompts: list[Mapping[str, Any]]) -> dict[str, Any]:
    prompt_by_id = {str(row["prompt_id"]): row for row in prompts}
    generations = read_jsonl(batch_dir / "generations.jsonl")
    latest = latest_generations(generations)
    if set(latest) != set(prompt_by_id):
        raise ValueError("generation prompt ids do not match prompts.jsonl")
    exact = 0
    failed = []
    by_task = Counter()
    for prompt_id, prompt in prompt_by_id.items():
        generation = latest[prompt_id]
        expected_prompt_hash = hashlib.sha256(str(prompt["state"]).encode()).hexdigest()
        if generation.get("prompt_sha256") != expected_prompt_hash:
            raise ValueError(f"generation prompt hash mismatch: {prompt_id}")
        if generation.get("status") != "ok":
            failed.append(prompt_id)
            continue
        answer = generation.get("answer")
        expected = recompute_gold(prompt)
        task = prompt["task"]
        valid_type = (
            (task == "choice" and isinstance(answer, str))
            or (task == "noul" and isinstance(answer, bool))
            or (task == "score" and isinstance(answer, (int, float)) and not isinstance(answer, bool))
        )
        if not valid_type or answer != expected:
            failed.append(prompt_id)
            continue
        exact += 1
        by_task[task] += 1
    return {"exact": exact, "failed": failed, "by_task": dict(by_task), "latest": latest}


def to_typed_question(prompt: Mapping[str, Any], gold_value: Any) -> TypedQuestion:
    task = prompt["task"]
    state = str(prompt["state"])
    instructions = next(
        (line for line in reversed(state.splitlines()) if line.startswith("Return exactly one JSON object")),
        "Answer the question using the provided table and constraints.",
    )
    source = f"seed:{prompt.get('source_name')}"
    group = str(prompt.get("template_id") or prompt["prompt_id"])
    common = dict(id=str(prompt["prompt_id"]), state=state, source=source, split="unassigned", group=group)
    if task == "choice":
        labels = [str(record["label"]) for record in prompt.get("records") or []]
        if len(labels) != len(set(labels)) or gold_value not in labels:
            raise ValueError(f"choice labels are invalid for {prompt['prompt_id']}")
        criteria = {chr(65 + index): label for index, label in enumerate(labels)}
        label = next(key for key, value in criteria.items() if value == gold_value)
        return TypedQuestion.choice(
            **common,
            instructions=instructions,
            criteria=criteria,
            label=label,
        )
    if task == "noul":
        if not isinstance(gold_value, bool):
            raise ValueError("noul gold is not bool")
        return TypedQuestion.noul(**common, instructions=instructions, label=gold_value)
    if task == "score":
        check = (prompt.get("gold") or {}).get("check")
        k = len(prompt.get("constraint_attrs") or [])
        if k <= 0:
            # Legacy prompts omit constraint_attrs; conditions are parsed later.
            k = len(_conditions(state, "Conditions:"))
        if check == "exact_count_match":
            answers = [float(index) for index in range(k + 1)]
        elif check == "exact_float_match":
            levels = prompt.get("levels")
            if not isinstance(levels, list) or len(levels) != k + 1:
                raise ValueError("score float levels are invalid")
            answers = [float(level) for level in levels]
        elif check == "exact_percent_match":
            answers = [round(100 * index / k, 2) for index in range(k + 1)]
        else:
            raise ValueError(f"unsupported score check: {check!r}")
        value = float(gold_value)
        if value not in answers:
            raise ValueError(f"score gold is outside answers: {value} not in {answers}")
        label = float(answers.index(value))
        criteria = [str(answer) for answer in answers]
        return TypedQuestion.score(
            **common,
            instructions=instructions,
            criteria=criteria,
            label=label,
        )
    raise ValueError(f"unsupported task: {task!r}")


def build_catalog(prompts: list[Mapping[str, Any]], recipe: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    sources = {}
    for prompt in prompts:
        source_name = str(prompt.get("source_name") or "unknown")
        provenance = prompt.get("provenance") or {}
        license_verdict = str(prompt.get("license_verdict") or provenance.get("license_verdict") or "unresolved")
        if license_verdict != "permissive":
            raise ValueError(f"non-permissive seed source: {source_name}:{license_verdict}")
        source_id = f"seed:{source_name}"
        if source_id in sources:
            continue
        families = recipe["benchmark_exclusion"]["denylist_families"]
        hit = benchmark_hit(source_name, families) or benchmark_hit(str(prompt.get("family") or ""), families)
        if hit:
            raise ValueError(f"seed source hits benchmark family: {source_name}:{hit}")
        sources[source_id] = {
            "source_id": source_id,
            "task_types": ["choice", "noul", "score"],
            "role": "train",
            "provenance_tier": "execution",
            "source_kind": str(prompt.get("source_kind") or "documentation"),
            "origin": f"Public seed scenario {source_name}; independent program-gold recomputation and protected screen",
            "license": {
                "verdict": "permissive",
                "evidence": json.dumps(
                    {
                        "license_id": prompt.get("license_id"),
                        "license_evidence_url": provenance.get("license_evidence_url"),
                        "source_revision": provenance.get("source_revision"),
                        "record_sha256": provenance.get("record_sha256"),
                    },
                    sort_keys=True,
                ),
            },
            "benchmark_screen": {
                "verdict": "not_benchmark",
                "evidence": f"Independent denylist and V2 quarantine screen; batch evidence {evidence.get('screen_report.json')}",
            },
            "available_rows": 0,
            "weight": 1,
            "tags": [],
        }
    catalog = {"schema_version": 1, "sources": sorted(sources.values(), key=lambda row: row["source_id"])}
    errors = R.validate_catalog(catalog, recipe)
    if errors:
        raise ValueError("; ".join(errors))
    return catalog


def run_registry(
    *,
    repo: Path,
    recipe_path: Path,
    catalog_path: Path,
    rows_path: Path,
    out_dir: Path,
    batch_id: str,
    protected_hashes: Path,
    known_manifests: list[Path],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe = R.load_recipe(recipe_path)
    catalog = R.load_json(catalog_path)
    manifests = [R.load_json(path) for path in known_manifests]
    protected = protected_hashes.read_text().split()
    if not protected:
        raise ValueError("protected hash list is empty")

    def run(args: list[str], log: str) -> None:
        command = [sys.executable, "-m", "data.v3", *map(str, args)]
        completed = subprocess.run(command, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
        (out_dir / f"{log}.out").write_text(completed.stdout)
        (out_dir / f"{log}.err").write_text(completed.stderr)
        if completed.returncode:
            raise RuntimeError(f"{log} failed: {completed.stderr[-2000:]}")

    m0 = out_dir / "m0-candidate.json"
    m1 = out_dir / "m1-screened.json"
    m2 = out_dir / "m2-accepted.json"
    m3 = out_dir / "m3-split.json"
    run(["build-batch", "--recipe", recipe_path, "--catalog", catalog_path, "--batch-id", batch_id, "--rows", rows_path, "--out", m0], "build")
    screen_args = ["screen", m0, "--recipe", recipe_path, "--protected-hashes", protected_hashes, "--out", m1]
    for manifest in known_manifests:
        screen_args.extend(["--known-manifest", manifest])
    run(screen_args, "screen")
    run(["transition", m1, "--to", "accepted", "--all-in-state", "candidate", "--reason", "Independent seed-gold recomputation and protected/V2/benchmark gates passed", "--out", m2], "accept")
    split_args = ["split", m2, "--recipe", recipe_path, "--catalog", catalog_path, "--out", m3]
    for manifest in known_manifests:
        split_args.extend(["--known-manifest", manifest])
    run(split_args, "split")
    run(["verify", m0, m1, m2, m3], "verify")
    run(["check-split", m3, *map(str, known_manifests), "--catalog", catalog_path, "--protected-hashes", protected_hashes], "check-split")
    run(["ci-gate", "--recipe", recipe_path, "--catalog", catalog_path, "--protected-hashes", protected_hashes, m3], "ci-gate")
    final = R.load_json(m3)
    errors = REG.verify_manifest(final) + REG.ci_gate(recipe, catalog, [final], protected)
    errors += REG.check_split([final, *manifests], catalog, protected)
    if errors:
        raise ValueError("; ".join(errors))
    return final


def load_screen_report(batch_dir: Path) -> tuple[Mapping[str, Any], str]:
    path = batch_dir / "screen_report.json"
    if path.is_file():
        return read_json(path), sha256_file(path)
    build_path = batch_dir / "build_report.json"
    build = read_json(build_path)
    screen = build.get("screen")
    if not isinstance(screen, Mapping):
        raise ValueError("screen report is missing from screen_report.json and build_report.json")
    return screen, sha256_file(build_path)


SELF_CORPUS_PREFIXES = (
    "00-clean-calibration-",
    "01-plans-",
    "02-plans-",
    "03-plans-",
    "04-plans-",
    "05-plans-",
    "06-plans-",
)


def load_independent_references(protected_dir: Path, protected_manifest: Path) -> tuple[ReferenceIndex, dict[str, Any]]:
    manifest = read_json(protected_manifest)
    independent = ReferenceIndex()
    excluded = []
    for name, digest in sorted(manifest.items()):
        path = protected_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"protected reference hash mismatch: {name}")
        if name.startswith(SELF_CORPUS_PREFIXES):
            excluded.append({"file": name, "sha256": digest, "reason": "same_corpus_or_plan_reference"})
        else:
            independent.add_file(path, origin=name)
    if not independent.files:
        raise ValueError("no independent protected references loaded")
    return independent, {
        "independent_files": independent.files,
        "independent_rows": len(independent.recs),
        "independent_protected_hashes": len(independent.protected_hashes()),
        "same_corpus_exclusions": excluded,
    }


def admit_batch(args: argparse.Namespace) -> dict[str, Any]:
    batch_dir = args.batch_dir.resolve()
    repo = args.repo.resolve()
    recipe_path = args.recipe.resolve()
    prompts = read_jsonl(batch_dir / "prompts.jsonl")
    generation = verify_generations(batch_dir, prompts)
    if not _positive_count(generation["exact"]):
        raise ValueError("seed batch has zero independently exact rows; admission is forbidden")
    hashes = verify_artifacts(batch_dir)
    recipe = R.load_recipe(recipe_path)
    screen_report, screen_report_sha256 = load_screen_report(batch_dir)
    if screen_report.get("recipe_sha256") != sha256_file(recipe_path):
        raise ValueError("screen report recipe file hash mismatch")
    if int(screen_report.get("protected_row_hash_count") or -1) <= 0:
        raise ValueError("screen report has no protected row hashes")
    complete = read_json(batch_dir / "COMPLETE.json")
    if set(generation["failed"]) != set(complete.get("failed_prompt_ids") or []):
        raise ValueError("independently recomputed failures differ from COMPLETE")

    typed_rows = []
    rejected = []
    for prompt in prompts:
        prompt_id = str(prompt["prompt_id"])
        if prompt_id in generation["failed"]:
            rejected.append({"id": prompt_id, "reason": "generation_or_gold_mismatch"})
            continue
        generation_row = generation["latest"][prompt_id]
        gold_value = recompute_gold(prompt)
        typed = to_typed_question(prompt, gold_value)
        row = typed.to_dict()
        row["id"] = prompt_id
        row["task_type"] = prompt["task"]
        row["content_sha256"] = norm_sha256(row)
        row["norm_sha256"] = row["content_sha256"]
        row["source_row_id"] = str((prompt.get("provenance") or {}).get("seed_id") or prompt_id)
        row["raw_sha256"] = hashlib.sha256(str(prompt.get("state") or "").encode()).hexdigest()
        row["provenance"] = "execution"
        row["provenance_tier"] = "execution"
        row["label_kind"] = "option" if prompt["task"] == "choice" else ("level" if prompt["task"] == "score" else None)
        row["seed_scenario"] = {
            "domain": prompt.get("domain"),
            "operation": prompt.get("operation"),
            "semantic_complexity": prompt.get("semantic_complexity"),
            "template_id": prompt.get("template_id"),
            "family": prompt.get("family"),
            "source_name": prompt.get("source_name"),
            "source_kind": prompt.get("source_kind"),
            "license_id": prompt.get("license_id"),
            "license_verdict": prompt.get("license_verdict"),
            "gold_kind": (prompt.get("gold") or {}).get("kind"),
            "gold_check": (prompt.get("gold") or {}).get("check"),
            "provenance": prompt.get("provenance"),
            "generation_model": generation_row.get("model"),
            "generation_prompt_sha256": generation_row.get("prompt_sha256"),
        }
        row = {key: value for key, value in row.items() if value is not None}
        typed_rows.append(row)

    # Independent protected/V2/benchmark leakage screen before registry admission.
    reference, reference_evidence = load_independent_references(
        args.protected_dir.resolve(), args.protected_manifest.resolve()
    )
    protected_hashes = set(reference.protected_hashes())
    if not protected_hashes:
        raise ValueError("protected reference index is empty")
    out_dir = args.out.resolve()
    independent_hashes_path = out_dir.parent / f"{args.batch_id}-independent-protected-hashes.txt"
    independent_hashes_path.write_text("".join(sorted(protected_hashes)) + "\n")
    leaked = []
    for row in typed_rows:
        hit = reference.check(row)
        if hit:
            leaked.append({"id": row["id"], "reason": f"protected:{hit[0]}:{hit[1]}"})
            continue
        shared, ref, _ = reference.gram_overlap(row)
        if shared >= 3:
            leaked.append({"id": row["id"], "reason": f"protected_shingle:{ref}:{shared}"})
    if leaked:
        rejected.extend(leaked)
        typed_rows = [row for row in typed_rows if row["id"] not in {item["id"] for item in leaked}]

    if args.reservoir:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError(f"reservoir output refuses overwrite: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        result = {
            "schema": SCHEMA,
            "verification": "RESERVOIR",
            "batch_id": args.batch_id,
            "artifact_sha256": hashes,
            "screen_report_sha256": screen_report_sha256,
            "reference_evidence": reference_evidence,
            "independent_protected_hashes_path": str(independent_hashes_path),
            "independent_protected_hash_count": len(protected_hashes),
            "independent_exact_gold": generation["exact"],
            "independent_failed": generation["failed"],
            "independent_by_task": generation["by_task"],
            "candidate_rows": len(typed_rows),
            "rejected": len(rejected),
            "rejected_by_reason": dict(Counter(row["reason"].split(":", 1)[0] for row in rejected)),
            "registry_accepted": 0,
            "reservoir": True,
            "reason": "checkpoint reached; held for owner decision rather than over-target admission",
            "v2_leakage_gate": "FAIL (unchanged)",
            "public_release": "not_cleared",
        }
        rows_path = out_dir / "rows.jsonl"
        rows_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in typed_rows))
        rejected_path = out_dir / "rejected.jsonl"
        rejected_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rejected))
        return write_verification_report(out_dir / "admission-verification.json", result)

    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"admission output refuses overwrite: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog = build_catalog(prompts, recipe, hashes)
    catalog_path = out_dir / "catalog.json"
    atomic_json(catalog_path, catalog)
    rows_path = out_dir / "rows.jsonl"
    rows_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in typed_rows))
    rejected_path = out_dir / "rejected.jsonl"
    rejected_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rejected))
    known = [
        path.resolve()
        for path in args.known_manifest
        if "V2-SALVAGE" not in str(path) and "v2is-" not in str(path)
    ]
    final = run_registry(
        repo=repo,
        recipe_path=recipe_path,
        catalog_path=catalog_path,
        rows_path=rows_path,
        out_dir=out_dir,
        batch_id=args.batch_id,
        protected_hashes=args.protected_hashes,
        known_manifests=known,
    )
    accepted = [row for row in final["rows"] if row["state"] == "accepted"]
    result = {
        "schema": SCHEMA,
        "verification": "PASS",
        "batch_id": args.batch_id,
        "artifact_sha256": hashes,
        "screen_report_sha256": screen_report_sha256,
        "reference_evidence": reference_evidence,
        "independent_exact_gold": generation["exact"],
        "independent_failed": generation["failed"],
        "independent_by_task": generation["by_task"],
        "rejected": len(rejected),
        "rejected_by_reason": dict(Counter(row["reason"].split(":", 1)[0] for row in rejected)),
        "registry_accepted": len(accepted),
        "accepted_by_type": dict(Counter(row["task_type"] for row in accepted)),
        "accepted_by_split": dict(Counter(row.get("split") for row in accepted)),
        "final_manifest_sha256": final["manifest_sha256"],
        "final_manifest_file_sha256": sha256_file(out_dir / "m3-split.json"),
        "v2_leakage_gate": "FAIL (unchanged)",
        "public_release": "not_cleared",
        "method": "Independent artifact hash verification, program-gold recomputation, protected/V2/benchmark screen, and registry build/screen/split/ci-gate",
    }
    if not _positive_count(result.get("registry_accepted")) or not _positive_count(result.get("independent_exact_gold")):
        raise ValueError("new admission lacks explicit positive accepted/exact counts")
    result_path = out_dir / "admission-verification.json"
    return write_verification_report(result_path, result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--protected-dir", type=Path, required=True)
    parser.add_argument("--protected-manifest", type=Path, required=True)
    parser.add_argument("--protected-hashes", type=Path, required=True)
    parser.add_argument("--known-manifest", action="append", default=[], type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reservoir", action="store_true", help="verify and screen but do not registry-admit; record reservoir status")
    parser.add_argument("--verify-existing", action="store_true", help="revalidate an existing report without registry writes")
    parser.add_argument("--reconciliation", type=Path)
    parser.add_argument("--reconciliation-sha256")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    if args.verify_existing:
        if args.reservoir:
            parser.error("--verify-existing and --reservoir are mutually exclusive")
        result = verify_existing_admission(
            args.out / "admission-verification.json", args.batch_dir, args.out, args.batch_id, args.recipe,
            reconciliation_path=args.reconciliation, reconciliation_sha256=args.reconciliation_sha256,
            checkpoint_path=args.checkpoint,
        )
    else:
        result = admit_batch(args)
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
