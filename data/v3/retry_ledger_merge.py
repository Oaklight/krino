"""Idempotently merge failed-generation retry ledgers into a new batch directory.

Original merged artifacts are read-only. The output is a new directory containing
one prompt per `prompt_id` (retry prompt wins for actual generator/solver while
preserving `recovery.original_*`), one ledger record per key (successful records
win over failed ones), and evidence binding the retry manifest/COMPLETE hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def validate_retry(retry_dir: Path) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    complete_path = retry_dir / "COMPLETE.json"
    manifest_path = retry_dir / "recovery_manifest.json"
    if not complete_path.is_file() or not manifest_path.is_file():
        raise ValueError(f"retry metadata is required: {retry_dir}")
    complete = read_json(complete_path)
    manifest = read_json(manifest_path)
    if complete.get("complete") is not True:
        raise ValueError(f"retry is not complete: {complete_path}")
    if complete.get("recovery_manifest_sha256") != sha256_file(manifest_path):
        raise ValueError(f"retry manifest hash mismatch: {manifest_path}")
    shards = sorted(path for path in retry_dir.glob("shard-*") if path.is_dir())
    expected = manifest.get("shards") or []
    if [path.name for path in shards] != sorted(expected):
        raise ValueError(f"retry shard set mismatch: {retry_dir}")
    files = complete.get("files") or {}
    for shard in shards:
        for name in ("prompts.jsonl", "calls.jsonl", "generation_admission_evidence.json"):
            current = shard / name
            if not current.is_file() or files.get(shard.name, {}).get(name) != sha256_file(current):
                raise ValueError(f"retry shard hash mismatch: {shard}:{name}")
    return manifest, complete, shards


def merge_prompts(original: Iterable[Mapping[str, Any]], retry: Iterable[Mapping[str, Any]], failed_ids: set[str]) -> list[dict[str, Any]]:
    prompts = {str(row["prompt_id"]): dict(row) for row in original}
    retry_ids = set()
    for row in retry:
        prompt_id = str(row["prompt_id"])
        retry_ids.add(prompt_id)
        if prompt_id not in prompts:
            raise ValueError(f"retry prompt is not in the original batch: {prompt_id}")
        if prompt_id not in failed_ids:
            raise ValueError(f"retry prompt was not declared failed: {prompt_id}")
        original = dict(prompts[prompt_id])
        original_generator = original.get("generator")
        original_solver = original.get("solver")
        # Request fingerprints are bound to the original prompt identity. Keep
        # generator/solver unchanged and record the actual retry substitution in
        # recovery fields; changing them would invalidate every original ledger
        # fingerprint and silently rewrite request provenance.
        # Retry prompts are selected only when the original generation had no
        # successful record, so their merged prompt must match the retry request
        # (including actual retry generator/solver). Untouched prompts retain
        # the original payload and key order.
        merged = dict(row)
        recovery = dict(row.get("recovery") or {})
        recovery.setdefault("original_generator", original_generator)
        recovery.setdefault("original_solver", original_solver)
        recovery["retry_generator"] = row.get("generator")
        recovery["retry_solver"] = row.get("solver")
        recovery["retry_prompt_sha256"] = hashlib.sha256(
            json.dumps(row, ensure_ascii=False).encode()
        ).hexdigest()
        merged["recovery"] = recovery
        prompts[prompt_id] = merged
    if retry_ids != failed_ids:
        raise ValueError("retry prompt ids do not equal the recovery manifest failed ids")
    return [prompts[key] for key in sorted(prompts)]


def merge_calls(original: Iterable[Mapping[str, Any]], retry: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    merged: dict[str, dict[str, Any]] = {}
    replaced_failed = 0
    for row in list(original) + list(retry):
        key = str(row.get("key") or "")
        if not key:
            raise ValueError("ledger record without key")
        old = merged.get(key)
        if old is None:
            merged[key] = dict(row)
            continue
        if old == row:
            continue
        old_ok = bool(old.get("ok"))
        new_ok = bool(row.get("ok"))
        if old_ok and new_ok:
            raise ValueError(f"conflicting successful ledger records for key: {key}")
        if new_ok and not old_ok:
            merged[key] = dict(row)
            replaced_failed += 1
        elif old_ok and not new_ok:
            continue
        else:
            # Both failed: keep the original deterministically; the retry failure
            # remains visible in retry shard provenance.
            continue
    return [merged[key] for key in sorted(merged)], replaced_failed


def merge_batch(original_dir: Path, retry_dir: Path, out_dir: Path) -> dict[str, Any]:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"retry merge output refuses overwrite: {out_dir}")
    for name in ("prompts.jsonl", "calls.jsonl", "generation_admission_evidence.json"):
        if not (original_dir / name).is_file():
            raise FileNotFoundError(original_dir / name)
    original_evidence = read_json(original_dir / "generation_admission_evidence.json")
    if original_evidence.get("prompts_sha256") != sha256_file(original_dir / "prompts.jsonl"):
        raise ValueError("original merged prompt hash mismatch")
    if original_evidence.get("ledger_sha256") != sha256_file(original_dir / "calls.jsonl"):
        raise ValueError("original merged ledger hash mismatch")
    manifest, complete, shards = validate_retry(retry_dir)
    failed_ids = set(manifest.get("failed_prompt_ids") or [])
    retry_prompts = [row for shard in shards for row in read_jsonl(shard / "prompts.jsonl")]
    retry_calls = [row for shard in shards for row in read_jsonl(shard / "calls.jsonl")]
    prompts = merge_prompts(read_jsonl(original_dir / "prompts.jsonl"), retry_prompts, failed_ids)
    calls, replaced_failed = merge_calls(read_jsonl(original_dir / "calls.jsonl"), retry_calls)
    # Preserve JSON key order: prompt text embeds record objects, and request
    # fingerprints bind the exact serialized prompt text. sort_keys=True would
    # reorder nested record keys and invalidate every original fingerprint.
    prompts_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prompts).encode()
    calls_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in calls).encode()
    shard_provenance = []
    for shard in shards:
        shard_provenance.append({
            "directory": str(shard),
            "prompts_sha256": sha256_file(shard / "prompts.jsonl"),
            "ledger_sha256": sha256_file(shard / "calls.jsonl"),
            "evidence_sha256": sha256_file(shard / "generation_admission_evidence.json"),
        })
    evidence = dict(original_evidence)
    evidence["prompts_sha256"] = hashlib.sha256(prompts_bytes).hexdigest()
    evidence["ledger_sha256"] = hashlib.sha256(calls_bytes).hexdigest()
    evidence["retry_merge"] = {
        "original_dir": str(original_dir),
        "original_prompts_sha256": sha256_file(original_dir / "prompts.jsonl"),
        "original_ledger_sha256": sha256_file(original_dir / "calls.jsonl"),
        "retry_dir": str(retry_dir),
        "recovery_manifest_sha256": sha256_file(retry_dir / "recovery_manifest.json"),
        "complete_sha256": sha256_file(retry_dir / "COMPLETE.json"),
        "retry_prompts": len(retry_prompts),
        "retry_ledger_records": len(retry_calls),
        "replaced_failed_records": replaced_failed,
        "shards": shard_provenance,
    }
    evidence_bytes = (json.dumps(evidence, indent=2, sort_keys=True) + "\n").encode()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.retry-", dir=out_dir.parent))
    try:
        (staging / "prompts.jsonl").write_bytes(prompts_bytes)
        (staging / "calls.jsonl").write_bytes(calls_bytes)
        (staging / "generation_admission_evidence.json").write_bytes(evidence_bytes)
        if out_dir.exists():
            if any(out_dir.iterdir()):
                raise ValueError(f"retry merge output appeared during publication: {out_dir}")
            out_dir.rmdir()
        os.replace(staging, out_dir)
    finally:
        if staging.exists():
            for path in sorted(staging.rglob("*"), reverse=True):
                if path.is_file() or path.is_symlink():
                    path.unlink()
                elif path.is_dir():
                    path.rmdir()
            staging.rmdir()
    return {
        "out_dir": str(out_dir),
        "prompts": len(prompts),
        "ledger_records": len(calls),
        "retry_prompts": len(retry_prompts),
        "replaced_failed_records": replaced_failed,
        "prompts_sha256": hashlib.sha256(prompts_bytes).hexdigest(),
        "ledger_sha256": hashlib.sha256(calls_bytes).hexdigest(),
        "evidence_sha256": hashlib.sha256(evidence_bytes).hexdigest(),
        "recovery_manifest_sha256": sha256_file(retry_dir / "recovery_manifest.json"),
        "complete_sha256": sha256_file(retry_dir / "COMPLETE.json"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-merged", type=Path, required=True)
    parser.add_argument("--retry-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = merge_batch(args.original_merged, args.retry_dir, args.out)
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
