#!/usr/bin/env python3
"""Build canonical v3: benchmark-family-clean training corpus.

Reads the frozen canonical v2 artifact read-only, drops every row whose
provenance family is denied by ``data/benchmark_family_denylist.json``, and
writes a NEW versioned artifact.  Canonical v2 bytes, manifests, and plans are
never modified.  Unknown provenance aborts the build (fail closed).

Execution model:
* inputs are split into deterministic line-boundary chunks;
* bounded worker processes classify chunks and write one atomic shard each;
* shards are merged in chunk order into a temp file, fsynced, hash-validated,
  and atomically renamed to the output path;
* shard and output SHA-256 values, counts, and per-family audits are written to
  a build manifest.

Usage:
    python scripts/build_clean_canonical_v3.py \
        --corpus /path/to/frozen/krino-canonical-234285.jsonl \
        --out /shared/canonical-v3/corpus/krino-canonical-v3-clean.jsonl \
        --shard-dir /shared/canonical-v3/shards \
        --build-manifest /shared/canonical-v3/manifests/canonical_v3_build.json \
        --workers 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.family_denylist import (  # noqa: E402
    ALLOWED,
    DENIED,
    UNKNOWN,
    classify_record,
    load_manifest,
    manifest_sha_path,
)

_MANIFEST: dict[str, Any] | None = None
_SHARD_ROOT: Path | None = None


def _init_worker(manifest: dict[str, Any], shard_root: str) -> None:
    global _MANIFEST, _SHARD_ROOT
    _MANIFEST = manifest
    _SHARD_ROOT = Path(shard_root)


def _chunks(path: Path, workers: int) -> list[tuple[int, int]]:
    size = path.stat().st_size
    if size == 0:
        return []
    bounds = [0]
    with path.open("rb") as handle:
        for index in range(1, workers):
            target = size * index // workers
            handle.seek(target)
            if target > 0:
                handle.readline()
            pos = handle.tell()
            if bounds[-1] < pos < size:
                bounds.append(pos)
    bounds.append(size)
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _filter_chunk(args: tuple[int, str, int, int]) -> dict[str, Any]:
    shard_index, path_str, start, end = args
    manifest = _MANIFEST
    shard_root = _SHARD_ROOT
    assert manifest is not None and shard_root is not None
    shard_root.mkdir(parents=True, exist_ok=True)
    shard_path = shard_root / f"chunk-{shard_index:04d}.jsonl"
    tmp_path = shard_root / f".chunk-{shard_index:04d}.jsonl.tmp.{os.getpid()}"
    counters = {
        "status": Counter(),
        "family": Counter(),
        "source": Counter(),
        "domain": Counter(),
        "type": Counter(),
        "split": Counter(),
        "provenance": Counter(),
        "reason": Counter(),
    }
    rows = 0
    kept = 0
    teacher_rows = 0
    answerable_false = 0
    ids: list[str] = []
    denied_samples: list[dict[str, str]] = []
    shard_bytes = 0
    with Path(path_str).open("rb") as source, tmp_path.open("wb") as sink:
        source.seek(start)
        while source.tell() < end:
            line = source.readline()
            if not line:
                break
            if not line.strip():
                continue
            record = json.loads(line.decode("utf-8"))
            decision = classify_record(record, manifest)
            rows += 1
            counters["status"][decision.status] += 1
            counters["family"][decision.family] += 1
            counters["source"][decision.source] += 1
            question = record.get("question") or {}
            counters["type"][str(question.get("type"))] += 1
            counters["split"][str(record.get("split"))] += 1
            counters["provenance"][str(record.get("provenance"))] += 1
            counters["reason"][decision.reason] += 1
            if decision.domain:
                counters["domain"][decision.domain] += 1
            if record.get("teacher_probs"):
                teacher_rows += 1
            if record.get("answerable") is False:
                answerable_false += 1
            if decision.unknown:
                raise SystemExit(
                    f"FAIL CLOSED: unknown provenance row {decision.detail!r} "
                    f"source={decision.source!r}: {decision.reason}"
                )
            if decision.allowed:
                out_line = line if line.endswith(b"\n") else line + b"\n"
                sink.write(out_line)
                shard_bytes += len(out_line)
                kept += 1
                ids.append(str(record.get("id")))
            elif len(denied_samples) < 5:
                denied_samples.append(
                    {
                        "id": decision.detail,
                        "source": decision.source,
                        "family": decision.family,
                        "reason": decision.reason,
                    }
                )
        sink.flush()
        os.fsync(sink.fileno())
    os.replace(tmp_path, shard_path)
    return {
        "shard_index": shard_index,
        "shard": str(shard_path),
        "shard_sha256": _sha256_file(shard_path),
        "shard_bytes": shard_bytes,
        "rows": rows,
        "kept": kept,
        "teacher_rows": teacher_rows,
        "answerable_false": answerable_false,
        "counters": {key: dict(value) for key, value in counters.items()},
        "denied_samples": denied_samples,
        "ids": ids,
    }


def _merge_counter(results: list[dict[str, Any]], key: str) -> dict[str, int]:
    total: Counter[str] = Counter()
    for result in results:
        total.update(result["counters"].get(key, {}))
    return dict(sorted(total.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--build-manifest", type=Path, required=True)
    parser.add_argument(
        "--denylist", type=Path, default=ROOT / "data" / "benchmark_family_denylist.json"
    )
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing clean artifact: {args.out}")

    manifest = load_manifest(args.denylist)
    denylist_sha = _sha256_file(args.denylist)
    expected = manifest["audited_artifact"]["sha256"]
    started = time.monotonic()
    input_sha = _sha256_file(args.corpus)
    if input_sha != expected:
        raise SystemExit(
            f"refusing to build: input sha256 {input_sha} != audited v2 {expected}"
        )
    input_bytes = args.corpus.stat().st_size
    if input_bytes != manifest["audited_artifact"]["bytes"]:
        raise SystemExit(
            f"input bytes {input_bytes} != audited {manifest['audited_artifact']['bytes']}"
        )
    print(
        f"input verified: {args.corpus.name} sha256={input_sha} bytes={input_bytes}",
        flush=True,
    )

    chunks = _chunks(args.corpus, args.workers)
    if not chunks:
        raise SystemExit("input corpus is empty")
    payloads = [
        (index, str(args.corpus), start, end)
        for index, (start, end) in enumerate(chunks)
    ]
    args.shard_dir.mkdir(parents=True, exist_ok=True)
    if args.workers == 1 or len(payloads) == 1:
        _init_worker(manifest, str(args.shard_dir))
        results = [_filter_chunk(payload) for payload in payloads]
    else:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(
            processes=min(args.workers, len(payloads)),
            initializer=_init_worker,
            initargs=(manifest, str(args.shard_dir)),
        ) as pool:
            results = pool.map(_filter_chunk, payloads)
    results.sort(key=lambda result: result["shard_index"])

    rows_in = sum(result["rows"] for result in results)
    kept = sum(result["kept"] for result in results)
    denied = sum(result["counters"]["status"].get(DENIED, 0) for result in results)
    unknown = sum(result["counters"]["status"].get(UNKNOWN, 0) for result in results)
    allowed = sum(result["counters"]["status"].get(ALLOWED, 0) for result in results)
    assert unknown == 0
    assert rows_in == allowed + denied, (rows_in, allowed, denied)
    assert kept == allowed
    assert rows_in == manifest["audited_artifact"]["rows"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_name(args.out.name + f".tmp.{os.getpid()}")
    out_hash = hashlib.sha256()
    out_bytes = 0
    try:
        with tmp_out.open("wb") as sink:
            for result in results:
                shard_path = Path(result["shard"])
                with shard_path.open("rb") as source:
                    for block in iter(lambda: source.read(1 << 20), b""):
                        sink.write(block)
                        out_hash.update(block)
                        out_bytes += len(block)
            sink.flush()
            os.fsync(sink.fileno())
        output_sha = out_hash.hexdigest()
        if out_bytes != sum(result["shard_bytes"] for result in results):
            raise SystemExit("merged bytes do not match shard byte total")
        os.replace(tmp_out, args.out)
        os.chmod(args.out, 0o644)
    finally:
        if tmp_out.exists():
            tmp_out.unlink()

    ids = sorted(ident for result in results for ident in result["ids"])
    assert len(ids) == kept
    ids_sha = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    sha_path = args.out.with_name(args.out.name + ".sha256")
    tmp_sha = sha_path.with_name(sha_path.name + f".tmp.{os.getpid()}")
    tmp_sha.write_text(f"{output_sha}  {args.out.name}\n", encoding="utf-8")
    os.chmod(tmp_sha, 0o644)
    os.replace(tmp_sha, sha_path)

    elapsed = time.monotonic() - started
    result = {
        "schema": "krino-canonical-v3-build/v1",
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "benchmark-family-exclusion-by-provenance-not-near-dup",
        "denylist": {
            "name": args.denylist.name,
            "sha256": denylist_sha,
            "manifest_pin": manifest_sha_path(args.denylist).read_text().split()[0]
            if manifest_sha_path(args.denylist).exists()
            else None,
        },
        "input": {
            "name": args.corpus.name,
            "path": str(args.corpus),
            "sha256": input_sha,
            "bytes": input_bytes,
            "rows": rows_in,
            "role": "frozen canonical v2, read-only, unchanged",
        },
        "output": {
            "name": args.out.name,
            "path": str(args.out),
            "sha256": output_sha,
            "bytes": out_bytes,
            "rows": kept,
            "ids_sha256": ids_sha,
        },
        "execution": {
            "workers": min(args.workers, len(payloads)),
            "shards": len(results),
            "elapsed_seconds": round(elapsed, 3),
            "throughput_rows_per_second": round(rows_in / elapsed, 1) if elapsed else None,
            "throughput_mib_per_second": round(
                (input_bytes / (1024 * 1024)) / elapsed, 2
            )
            if elapsed
            else None,
        },
        "counts": {
            "rows_in": rows_in,
            "allowed": allowed,
            "denied": denied,
            "unknown": unknown,
            "by_status": _merge_counter(results, "status"),
            "by_family": _merge_counter(results, "family"),
            "by_source": _merge_counter(results, "source"),
            "by_domain": _merge_counter(results, "domain"),
            "by_type": _merge_counter(results, "type"),
            "by_split": _merge_counter(results, "split"),
            "by_provenance": _merge_counter(results, "provenance"),
            "by_reason": _merge_counter(results, "reason"),
            "teacher_probs_rows": sum(result["teacher_rows"] for result in results),
            "answerable_false_rows": sum(
                result["answerable_false"] for result in results
            ),
        },
        "shards": [
            {
                "index": result["shard_index"],
                "name": Path(result["shard"]).name,
                "sha256": result["shard_sha256"],
                "bytes": result["shard_bytes"],
                "rows_in": result["rows"],
                "rows_kept": result["kept"],
            }
            for result in results
        ],
        "checks": {
            "input_sha256_matches_frozen_v2": True,
            "output_written_atomically": True,
            "unknown_rows_refused": unknown == 0,
            "output_rows_equal_allowed": kept == allowed,
            "canonical_v2_preserved": True,
        },
    }
    build_path = args.build_manifest
    build_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_build = build_path.with_name(build_path.name + f".tmp.{os.getpid()}")
    tmp_build.write_text(
        json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.chmod(tmp_build, 0o644)
    os.replace(tmp_build, build_path)
    print(
        json.dumps(
            {
                "out": str(args.out),
                "sha256": output_sha,
                "bytes": out_bytes,
                "rows_in": rows_in,
                "rows_kept": kept,
                "rows_denied": denied,
                "workers": min(args.workers, len(payloads)),
                "elapsed_seconds": round(elapsed, 3),
                "throughput_rows_per_second": result["execution"][
                    "throughput_rows_per_second"
                ],
                "build_manifest": str(build_path),
            },
            indent=1,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
