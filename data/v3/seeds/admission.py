"""Stable machine-readable admission manifest for public-seed scenario batches."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from .run import _read_jsonl
from .verify import select_generations

SCHEMA = "krino.v3.seed_scenario_admission/v1"
ARTIFACTS = ("prompts.jsonl", "seeds.jsonl", "generations.jsonl", "build_report.json",
             "screen_report.json", "generation_report.json", "rejections.jsonl", "COMPLETE.json")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_admission_manifest(batch_dir: str | Path) -> dict[str, Any]:
    directory = Path(batch_dir)
    prompts = _read_jsonl(directory/"prompts.jsonl")
    attempts = _read_jsonl(directory/"generations.jsonl")
    selection = select_generations(prompts, attempts)
    latest = selection["latest"]
    exact_ids = set(selection["exact_ids"])
    by_id = {q["prompt_id"]: q for q in prompts}
    independently_verified = []
    failures = []
    for prompt_id, question in by_id.items():
        row = latest.get(prompt_id)
        if row is None:
            failures.append({"prompt_id":prompt_id, "reason":"missing_generation"})
            continue
        if prompt_id in exact_ids:
            independently_verified.append(prompt_id)
        else:
            failures.append({"prompt_id":prompt_id, "reason":row.get("status", "gold_mismatch"),
                             "model":row.get("model"), "answer":row.get("answer"),
                             "expected":question["gold"]["value"]})
    by_task = Counter(by_id[pid]["task"] for pid in independently_verified)
    by_source = Counter(by_id[pid]["source_name"] for pid in independently_verified)
    by_model = Counter(latest[pid]["model"] for pid in independently_verified)
    build = json.loads((directory/"build_report.json").read_text())
    complete_path = directory/"COMPLETE.json"
    complete = json.loads(complete_path.read_text()) if complete_path.exists() else None
    artifacts = {name:sha256_file(directory/name) for name in ARTIFACTS if (directory/name).exists()}
    manifest = {
        "schema":SCHEMA, "batch_id":build.get("round", directory.name),
        "namespace":build.get("namespace", directory.name),
        "prompt_ids_sha256":build.get("prompt_ids_sha256"),
        "exclusions_sha256":build.get("exclusions_sha256"),
        "reservation":build.get("reservation"), "models":build.get("models", []),
        "split":"unassigned", "admission_route":"v3_seed_scenario",
        "prompt_total":len(prompts), "independently_verified_total":len(independently_verified),
        "expected_admissible_by_type":dict(by_task), "expected_admissible_by_source":dict(by_source),
        "verified_by_model":dict(by_model), "failures":failures,
        "artifacts_sha256":artifacts, "complete_sha256":sha256_file(complete_path) if complete else None,
        "complete_reported":complete,
        "verification_method":"recompute program gold and shared check_gold semantics; prefer exact attempt; ignore ledger exact_gold flags",
        "v2_rows_imported":False,
    }
    manifest["content_sha256"] = hashlib.sha256(json.dumps(
        {k:v for k,v in manifest.items() if k not in ("manifest_sha256", "content_sha256")},
        sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return manifest


def write_admission_manifest(batch_dir: str | Path) -> dict[str, Any]:
    """Write the nested manifest using the worker's canonical hash contract."""
    directory = Path(batch_dir)
    manifest = build_admission_manifest(directory)
    hash_fields = {"manifest_sha256", "content_sha256", "file_sha256", "complete_sha256"}
    for field in hash_fields:
        manifest.pop(field, None)
    body = {key: value for key, value in manifest.items() if key not in hash_fields}
    digest = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    manifest["manifest_sha256"] = digest
    manifest["content_sha256"] = digest
    destination = directory/"admission"/"manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    # file_sha256 is optional; omitting it avoids a second self-reference.
    output = json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False)+"\n"
    temporary = destination.with_name(destination.name+f".{os.getpid()}.tmp")
    temporary.write_text(output)
    temporary.replace(destination)
    root_optional = directory/"admission_manifest.json"
    if root_optional.exists():
        root_optional.unlink()
    return manifest
