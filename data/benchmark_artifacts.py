"""Build the two frozen benchmark artifacts and immutable manifests.

Public Bench 1 is assembled from actual public leaderboard benchmark datasets
with verified permissive licences (HF/parquet provenance and hashes recorded).
Krino Bench 1 is a held-out golden slice carved from the authoritative cleaned
canonical v2 by whole semantic/source/template clusters.

Both artifacts are eval-only.  Their manifests list every excluded id,
normalized state key and source/group cluster key, plus the SHA-256 of the
materialized JSONL, so a future train plan can fail closed on any sibling.
The builders are deterministic: source/item ordering is by SHA-256 of stable
keys, and output writes are atomic (temporary file + fsync + rename).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.benchmark_gate import (  # noqa: E402
    ARTIFACT_SCHEMA,
    BANDS,
    GATE_SCHEMA,
    MANIFEST_SCHEMA,
    NGRAM,
    NUM_PERM,
    SEED,
    GateError,
    canonical_json,
    canonical_question,
    iter_jsonl,
    label_text,
    load_verified_manifest,
    normalise_state,
    question_digest,
    sha256_file,
    state_key,
    write_atomic,
    write_sha256_sidecar,
)

AUTHORITATIVE_CANONICAL_V2_SHA = (
    "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
)
AUTHORITATIVE_CANONICAL_V1_SHA = (
    "8eb3b2a490a04c600bd652ebeed738c02976bb77e731b337efa513805c62e4f6"
)
NEAR_DUP_ARTIFACT = ROOT / "research" / "235-near-duplicate-clusters.json"

# Actual public leaderboard benchmark datasets, all permissive per
# data/licence_manifest.json (verified at build time).  No local JevBench 231
# and no Benchmark Heaven JevBench item is used here: research/64 records that
# the local 231-row proxy and the external versioned JevBench are distinct.
PUBLIC_BENCH_SOURCES: dict[str, dict[str, Any]] = {
    "mmlu": {
        "dataset": "cais/mmlu",
        "url": "https://huggingface.co/datasets/cais/mmlu",
        "eval_config_splits": {"all": ["test", "validation"]},
        "task": "general_knowledge_multiple_choice",
        "licence_group": "mmlu",
        "leaderboard_family": "MMLU",
    },
    "arc": {
        "dataset": "allenai/ai2_arc",
        "url": "https://huggingface.co/datasets/allenai/ai2_arc",
        "eval_config_splits": {
            "ARC-Easy": ["test", "validation"],
            "ARC-Challenge": ["test", "validation"],
        },
        "task": "science_reasoning_multiple_choice",
        "licence_group": "arc",
        "leaderboard_family": "AI2 Reasoning Challenge",
    },
    "winogrande": {
        "dataset": "allenai/winogrande",
        "url": "https://huggingface.co/datasets/allenai/winogrande",
        "eval_config_splits": {"winogrande_xl": ["validation"]},
        "task": "commonsense_pronoun_resolution",
        "licence_group": "winogrande",
        "leaderboard_family": "WinoGrande",
    },
    "commonsenseqa": {
        "dataset": "tau/commonsense_qa",
        "url": "https://huggingface.co/datasets/tau/commonsense_qa",
        "eval_config_splits": {"default": ["validation"]},
        "task": "commonsense_reasoning_multiple_choice",
        "licence_group": "commonsenseqa",
        "leaderboard_family": "CommonsenseQA",
    },
    "piqa": {
        "dataset": "ybisk/piqa",
        "url": "https://huggingface.co/datasets/ybisk/piqa",
        "eval_config_splits": {"plain_text": ["validation"]},
        "task": "physical_intuition_multiple_choice",
        "licence_group": "piqa",
        "leaderboard_family": "PIQA",
    },
    "swag": {
        "dataset": "allenai/swag",
        "url": "https://huggingface.co/datasets/allenai/swag",
        "eval_config_splits": {"regular": ["validation"]},
        "task": "grounded_commonsense_completion",
        "licence_group": "swag",
        "leaderboard_family": "SWAG",
    },
    "banking77": {
        "dataset": "legacy-datasets/banking77",
        "url": "https://huggingface.co/datasets/legacy-datasets/banking77",
        "eval_config_splits": {"default": ["test"]},
        "task": "intent_classification",
        "licence_group": "banking77",
        "leaderboard_family": "BANKING77",
    },
    "tabfact": {
        "dataset": "wenhu/tab_fact",
        "url": "https://huggingface.co/datasets/wenhu/tab_fact",
        "eval_config_splits": {"tab_fact": ["validation", "test"]},
        "task": "table_fact_verification",
        "licence_group": "tabfact",
        "leaderboard_family": "TabFact",
    },
    "boolq": {
        "dataset": "google/boolq",
        "url": "https://huggingface.co/datasets/google/boolq",
        "eval_config_splits": {"default": ["validation"]},
        "task": "boolean_question_answering",
        "licence_group": "boolq",
        "leaderboard_family": "BoolQ",
    },
    "fever": {
        "dataset": "copenlu/fever_gold_evidence",
        "url": "https://huggingface.co/datasets/copenlu/fever_gold_evidence",
        "eval_config_splits": {"default": ["validation"]},
        "task": "fact_verification_choice",
        "licence_group": "fever",
        "leaderboard_family": "FEVER",
    },
    "mnli": {
        "dataset": "nyu-mll/multi_nli",
        "url": "https://huggingface.co/datasets/nyu-mll/multi_nli",
        "eval_config_splits": {"default": ["validation_matched"]},
        "task": "natural_language_inference",
        "licence_group": "mnli",
        "leaderboard_family": "MNLI",
    },
    "hotpotqa": {
        "dataset": "hotpotqa/hotpot_qa",
        "url": "https://huggingface.co/datasets/hotpotqa/hotpot_qa",
        "eval_config_splits": {"distractor": ["validation"]},
        "task": "multi_hop_reading_comprehension",
        "licence_group": "hotpotqa",
        "leaderboard_family": "HotpotQA",
    },
    "drop": {
        "dataset": "ucinlp/drop",
        "url": "https://huggingface.co/datasets/ucinlp/drop",
        "eval_config_splits": {"default": ["validation"]},
        "task": "discrete_reasoning_reading_comprehension",
        "licence_group": "drop",
        "leaderboard_family": "DROP",
    },
}

LICENCE_MANIFEST = ROOT / "data" / "licence_manifest.json"
HELDOUT_MANIFEST = ROOT / "model" / "experiments" / "canonical" / "heldout_6400.json"


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _jsonl_row_text(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _source_licences() -> dict[str, dict[str, Any]]:
    payload = json.loads(LICENCE_MANIFEST.read_text(encoding="utf-8"))
    return payload.get("groups") or {}


def _write_manifest_bundle(
    out_dir: Path,
    manifest: dict[str, Any],
    *,
    artifact_name: str,
    rows_text: list[str],
) -> dict[str, Any]:
    """Write artifact, manifest and sha256 sidecars atomically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / artifact_name
    artifact_bytes = ("\n".join(rows_text) + "\n").encode("utf-8") if rows_text else b""
    write_atomic(artifact_path, artifact_bytes)
    artifact_sha = sha256_file(artifact_path)
    manifest = dict(manifest)
    manifest["artifact"] = {
        "path": artifact_name,
        "format": "jsonl",
        "schema": ARTIFACT_SCHEMA,
        "records": len(rows_text),
        "bytes": len(artifact_bytes),
        "sha256": artifact_sha,
        "storage_key": None,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_text = canonical_json(manifest)
    write_atomic(manifest_path, manifest_text.encode("utf-8"))
    manifest_sha = write_sha256_sidecar(manifest_path)
    return {
        "out_dir": str(out_dir),
        "artifact": {"path": str(artifact_path), "bytes": len(artifact_bytes), "sha256": artifact_sha},
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha},
    }


# ---------------------------------------------------------------------------
# Canonical scanning helpers (parallel byte shards)


_CANONICAL_SCAN_WORK: tuple[str, list[tuple[int, int]], str, str] | None = None


def _scan_shard_worker(shard_idx: int):
    assert _CANONICAL_SCAN_WORK is not None
    path_str, bounds, near_dup_path, mode = _CANONICAL_SCAN_WORK
    start, end = bounds[shard_idx]
    near_map: dict[str, str] = {}
    if mode == "krino":
        payload = json.loads(Path(near_dup_path).read_text(encoding="utf-8"))
        near_map = payload.get("state_to_cluster") or {}
    rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    with open(path_str, "rb") as handle:
        handle.seek(start)
        while handle.tell() < end:
            line = handle.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            item_id = str(raw.get("id", ""))
            source = str(raw.get("source", ""))
            group = raw.get("group")
            question = raw.get("question") or {}
            q_type = str(question.get("type", ""))
            skey = state_key(raw.get("state", ""))
            if mode == "krino":
                rows.append(
                    {
                        "id": item_id,
                        "source": source,
                        "group": str(group) if group is not None else "",
                        "q_type": q_type,
                        "state_key": skey,
                        "provenance": raw.get("provenance"),
                        "label_kind": raw.get("label_kind"),
                        "answerable": raw.get("answerable"),
                        "has_label": raw.get("label") is not None,
                        "near_dup_cluster": near_map.get(skey),
                        "question_digest": question_digest(question),
                    }
                )
            else:
                selected_rows.append(
                    {
                        "id": item_id,
                        "source": source,
                        "group": str(group) if group is not None else "",
                        "state_key": skey,
                    }
                )
    return rows if mode == "krino" else selected_rows, os.getpid()


def _parallel_byte_shards(path: Path, workers: int) -> list[tuple[int, int]]:
    size = path.stat().st_size
    if size == 0:
        return [(0, 0)]
    workers = max(1, min(int(workers), 128))
    starts: list[int] = []
    with path.open("rb") as handle:
        for i in range(workers):
            raw_start = i * size // workers
            if raw_start == 0:
                start = 0
            else:
                handle.seek(raw_start - 1)
                handle.readline()
                start = handle.tell()
            if start >= size:
                continue
            if not starts or start > starts[-1]:
                starts.append(start)
    if not starts or starts[0] != 0:
        starts.insert(0, 0)
    bounds = []
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else size
        if start < end:
            bounds.append((start, end))
    return bounds or [(0, size)]


def scan_canonical(
    path: Path,
    *,
    workers: int,
    mode: str = "krino",
    near_dup_path: Path | None = None,
    progress: bool = False,
) -> tuple[list[dict[str, Any]], list[int], float]:
    """Scan canonical JSONL in parallel byte shards; returns merged rows + pids."""
    path = Path(path)
    if not path.is_file():
        raise GateError(f"canonical artifact is missing: {path}")
    started = time.time()
    bounds = _parallel_byte_shards(path, workers)
    global _CANONICAL_SCAN_WORK
    _CANONICAL_SCAN_WORK = (
        str(path),
        bounds,
        str(near_dup_path or NEAR_DUP_ARTIFACT),
        mode,
    )
    rows: list[dict[str, Any]] = []
    pids: list[int] = []
    if len(bounds) <= 1:
        part, pid = _scan_shard_worker(0)
        rows.extend(part)
        pids.append(pid)
    else:
        context = multiprocessing.get_context("fork")
        with context.Pool(processes=min(workers, len(bounds))) as pool:
            for part, pid in pool.imap(_scan_shard_worker, range(len(bounds))):
                rows.extend(part)
                pids.append(pid)
    if progress:
        print(
            f"canonical scan ({mode}): {len(rows)} rows in {time.time() - started:.1f}s "
            f"using {len(bounds)} shard(s)",
            file=sys.stderr,
            flush=True,
        )
    return rows, sorted(set(pids)), time.time() - started


_SELECT_WORK: tuple[str, list[tuple[int, int]], str] | None = None


def _extract_selected_worker(shard_idx: int):
    assert _SELECT_WORK is not None
    path_str, bounds, selected_json = _SELECT_WORK
    selected = set(json.loads(selected_json))
    start, end = bounds[shard_idx]
    out: list[dict[str, Any]] = []
    with open(path_str, "rb") as handle:
        handle.seek(start)
        while handle.tell() < end:
            line = handle.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            if str(raw.get("id")) in selected:
                out.append(raw)
    return out, os.getpid()


def extract_selected_rows(
    path: Path,
    selected_ids: set[str],
    *,
    workers: int,
    progress: bool = False,
) -> tuple[list[dict[str, Any]], list[int], float]:
    path = Path(path)
    started = time.time()
    bounds = _parallel_byte_shards(path, max(1, workers))
    global _SELECT_WORK
    _SELECT_WORK = (str(path), bounds, json.dumps(sorted(selected_ids)))
    rows: list[dict[str, Any]] = []
    pids: list[int] = []
    if len(bounds) <= 1:
        part, pid = _extract_selected_worker(0)
        rows.extend(part)
        pids.append(pid)
    else:
        context = multiprocessing.get_context("fork")
        with context.Pool(processes=min(workers, len(bounds))) as pool:
            for part, pid in pool.imap(_extract_selected_worker, range(len(bounds))):
                rows.extend(part)
                pids.append(pid)
    rows.sort(key=lambda row: str(row.get("id")))
    if progress:
        print(
            f"selected extraction: {len(rows)} rows in {time.time() - started:.1f}s",
            file=sys.stderr,
            flush=True,
        )
    return rows, sorted(set(pids)), time.time() - started


# ---------------------------------------------------------------------------
# Krino Bench 1


class _UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def _load_existing_eval_ids() -> set[str]:
    ids: set[str] = set()
    if HELDOUT_MANIFEST.is_file():
        payload = json.loads(HELDOUT_MANIFEST.read_text(encoding="utf-8"))
        ids.update(str(v) for v in payload.get("ids", []))
    for rel in (
        "data/benchmarks/dev/dev_800.jsonl",
        "data/benchmarks/openjev/authored_holdout.jsonl",
        "data/benchmarks/openjev/authored144.jsonl",
        "data/benchmarks/jevbench/easy.jsonl",
        "data/benchmarks/jevbench/hard.jsonl",
        "data/benchmarks/jevbench/original.jsonl",
    ):
        path = ROOT / rel
        if path.is_file():
            for row in iter_jsonl(path):
                if "id" in row:
                    ids.add(str(row["id"]))
    return ids


def _build_krino_clusters(
    meta: list[dict[str, Any]],
    existing_eval_ids: set[str],
    *,
    max_cluster_size: int,
    avoid_state_keys: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reason_counts: collections.Counter[str] = collections.Counter()
    existing_eval_ids = set(existing_eval_ids)
    avoid_state_keys = set(avoid_state_keys or ())
    # Index rows that belong to existing eval instruments so whole clusters
    # touching them are excluded from the new benchmark.
    eval_positions = {i for i, row in enumerate(meta) if row["id"] in existing_eval_ids}
    if eval_positions:
        reason_counts["rows_in_existing_eval"] = len(eval_positions)

    def is_valid_gold(row: dict[str, Any]) -> bool:
        if row.get("provenance") != "gold":
            return False
        if row.get("answerable") is False:
            return False
        if row.get("label_kind") == "withheld_gold":
            return False
        if not row.get("has_label"):
            return False
        return True

    union = _UnionFind(len(meta))
    seen: dict[tuple[str, str], int] = {}
    eval_cluster_roots: set[int] = set()
    for i, row in enumerate(meta):
        relations = [
            ("state", row["state_key"]),
            ("source_group", row["source"] + "\x00" + row["group"]),
        ]
        nd = row.get("near_dup_cluster")
        if nd:
            relations.append(("near_dup", str(nd)))
        for kind, value in relations:
            if not value:
                continue
            key = (kind, value)
            first = seen.get(key)
            if first is None:
                seen[key] = i
            else:
                union.union(first, i)
    for pos in eval_positions:
        eval_cluster_roots.add(union.find(pos))

    groups: dict[int, list[int]] = collections.defaultdict(list)
    for i in range(len(meta)):
        groups[union.find(i)].append(i)

    eligible: list[dict[str, Any]] = []
    for root, members in groups.items():
        member_rows = [meta[i] for i in members]
        if root in eval_cluster_roots or any(str(r["id"]) in existing_eval_ids for r in member_rows):
            reason_counts["cluster_touches_existing_eval"] += 1
            continue
        if any(str(r["state_key"]) in avoid_state_keys for r in member_rows):
            reason_counts["cluster_contains_avoided_state"] += 1
            continue
        if len(members) > max_cluster_size:
            reason_counts["cluster_over_max_size"] += 1
            continue
        if not all(is_valid_gold(r) for r in member_rows):
            reason_counts["cluster_not_all_valid_gold"] += 1
            continue
        cluster_key = _sha256_str("\n".join(sorted(str(r["id"]) for r in member_rows)))
        types = collections.Counter(r["q_type"] for r in member_rows)
        sources = collections.Counter(r["source"] for r in member_rows)
        eligible.append(
            {
                "cluster_key": cluster_key,
                "member_ids": sorted(str(r["id"]) for r in member_rows),
                "rows": member_rows,
                "size": len(member_rows),
                "types": dict(types),
                "sources": dict(sources),
                "source_groups": sorted({f"{r['source']}\x00{r['group']}" for r in member_rows}),
                "state_keys": sorted({r["state_key"] for r in member_rows}),
                "near_dup_clusters": sorted(
                    {str(r["near_dup_cluster"]) for r in member_rows if r.get("near_dup_cluster")}
                ),
            }
        )
    summary = {
        "total_rows": len(meta),
        "components": len(groups),
        "eligible_clusters": len(eligible),
        "eligible_rows": sum(c["size"] for c in eligible),
        "rejected": dict(sorted(reason_counts.items())),
    }
    return eligible, summary


def select_krino_clusters(
    eligible: list[dict[str, Any]],
    *,
    targets: dict[str, int] | None = None,
    total_target: int = 6000,
    max_total: int = 6600,
    slack: float = 1.15,
    synthetic_cap: int = 2500,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically pick whole clusters until the target size is met.

    The synthetic-source cap keeps the canonical synthetic majority from
    crowding out non-synthetic sources while preserving whole clusters and the
    declared type bands.  No cluster is ever split.
    """
    if targets is None:
        targets = {"noul": 2880, "choice": 2400, "score": 720}
    upper = {key: int(round(value * slack)) for key, value in targets.items()}
    ordered = sorted(eligible, key=lambda c: c["cluster_key"])
    chosen: list[dict[str, Any]] = []
    counts: collections.Counter[str] = collections.Counter()
    total = 0
    synthetic_rows = 0

    def is_synthetic(cluster: dict[str, Any]) -> bool:
        return "synthetic" in cluster["sources"]

    for cluster in ordered:
        if total >= total_target:
            break
        if total + cluster["size"] > max_total:
            continue
        types = cluster["types"]
        if any(counts[t] + n > upper.get(t, total_target) for t, n in types.items()):
            continue
        if is_synthetic(cluster) and synthetic_rows + cluster["size"] > synthetic_cap:
            continue
        chosen.append(cluster)
        total += cluster["size"]
        counts.update(types)
        if is_synthetic(cluster):
            synthetic_rows += cluster["size"]
    # If type bounds or the synthetic cap starved the target, keep filling
    # deterministically without splitting a cluster, still respecting the cap.
    if total < total_target:
        selected_keys = {c["cluster_key"] for c in chosen}
        for cluster in ordered:
            if total >= total_target:
                break
            if cluster["cluster_key"] in selected_keys:
                continue
            if total + cluster["size"] > max_total:
                continue
            if is_synthetic(cluster) and synthetic_rows + cluster["size"] > synthetic_cap:
                continue
            chosen.append(cluster)
            total += cluster["size"]
            counts.update(cluster["types"])
            if is_synthetic(cluster):
                synthetic_rows += cluster["size"]
    chosen.sort(key=lambda c: c["cluster_key"])
    return chosen, {
        "targets": targets,
        "total_target": total_target,
        "max_total": max_total,
        "slack": slack,
        "synthetic_cap": synthetic_cap,
        "selected_clusters": len(chosen),
        "selected_rows": total,
        "selected_by_type": dict(sorted(counts.items())),
        "selected_synthetic_rows": synthetic_rows,
    }


def _load_state_key_file(path: Path | None) -> set[str]:
    if path is None:
        return set()
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        if "state_keys" in payload:
            return {str(v) for v in payload["state_keys"]}
        if "reports" in payload:
            keys: set[str] = set()
            for report in payload["reports"]:
                for match in report.get("near_duplicate_matches", []):
                    if match.get("benchmark_state_key"):
                        keys.add(str(match["benchmark_state_key"]))
            return keys
    if isinstance(payload, list):
        return {str(v) for v in payload}
    raise GateError(f"{path}: unrecognised state-key file")


def build_krino_bench(
    *,
    canonical: Path,
    out_dir: Path,
    workers: int,
    max_cluster_size: int = 250,
    avoid_state_keys: set[str] | None = None,
    avoid_state_key_files: Sequence[Path] | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    canonical = Path(canonical)
    canonical_sha = sha256_file(canonical)
    if canonical_sha != AUTHORITATIVE_CANONICAL_V2_SHA:
        raise GateError(
            f"canonical v2 sha256 mismatch: expected {AUTHORITATIVE_CANONICAL_V2_SHA}, "
            f"got {canonical_sha} at {canonical}"
        )
    started = time.time()
    meta, scan_pids, scan_seconds = scan_canonical(
        canonical,
        workers=workers,
        mode="krino",
        near_dup_path=NEAR_DUP_ARTIFACT,
        progress=progress,
    )
    existing_eval = _load_existing_eval_ids()
    avoided = set(avoid_state_keys or ())
    for path in avoid_state_key_files or []:
        avoided.update(_load_state_key_file(Path(path)))
    eligible, cluster_summary = _build_krino_clusters(
        meta, existing_eval, max_cluster_size=max_cluster_size, avoid_state_keys=avoided
    )
    chosen, selection_summary = select_krino_clusters(eligible)
    selected_ids = {rid for cluster in chosen for rid in cluster["member_ids"]}
    if not chosen:
        raise GateError("Krino Bench selection produced zero clusters")
    rows, extract_pids, extract_seconds = extract_selected_rows(
        canonical, selected_ids, workers=workers, progress=progress
    )
    if len(rows) != len(selected_ids):
        missing = sorted(selected_ids - {str(r.get("id")) for r in rows})
        raise GateError(f"selected ids missing from canonical extraction: {missing[:5]}")

    # Write clean TypedQuestion rows with eval-only split and deterministic bytes.
    rows_text: list[str] = []
    by_type: collections.Counter[str] = collections.Counter()
    by_source: collections.Counter[str] = collections.Counter()
    by_label_kind: collections.Counter[str] = collections.Counter()
    by_provenance: collections.Counter[str] = collections.Counter()
    licences = _source_licences()
    by_licence: collections.Counter[str] = collections.Counter()
    licence_notes: dict[str, dict[str, Any]] = {}
    for row in rows:
        row = dict(row)
        row["split"] = "test"
        rows_text.append(_jsonl_row_text(row))
        src = str(row.get("source", ""))
        by_source[src] += 1
        q_type = str((row.get("question") or {}).get("type", ""))
        by_type[q_type] += 1
        lk = row.get("label_kind")
        if lk is not None:
            by_label_kind[str(lk)] += 1
        by_provenance[str(row.get("provenance", ""))] += 1
        group = licences.get(src)
        if src == "synthetic":
            by_licence["synthetic_inherited_research_use_only"] += 1
            licence_notes[src] = {
                "verdict": "inherited",
                "note": "seeded synthetic domains inherit their seed dataset terms; canonical policy is research use only (data/licence_manifest.json, research/30)",
            }
        elif group:
            by_licence[group.get("verdict", "unknown")] += 1
            licence_notes[src] = {
                "verdict": group.get("verdict"),
                "note": group.get("note"),
                "evidence": group.get("evidence"),
            }
        else:
            by_licence["unmapped"] += 1
            licence_notes[src] = {"verdict": "unmapped", "note": "no group entry in licence_manifest.json"}

    chosen_meta = [row for cluster in chosen for row in cluster["rows"]]
    selected_state_keys = sorted({r["state_key"] for r in chosen_meta})
    selected_source_groups = sorted({f"{r['source']}\x00{r['group']}" for r in chosen_meta})
    selected_nd_clusters = sorted(
        {str(r["near_dup_cluster"]) for r in chosen_meta if r.get("near_dup_cluster")}
    )
    selected_ids_sorted = sorted(selected_ids)
    summary = {
        "schema": MANIFEST_SCHEMA,
        "name": "krino_bench_1",
        "kind": "heldout_golden_from_canonical_v2",
        "description": (
            "Held-out golden evaluation slice from the authoritative cleaned canonical v2, "
            "selected by whole semantic/source/template clusters. Eval-only; every selected "
            "cluster is excluded from future training via the manifest gate."
        ),
        "immutable": True,
        "frozen_at": "2026-12-18",
        "public_benchmark": False,
        "internal_research_use_only": True,
        "roles": {
            "train": 0,
            "validation": 0,
            "test": len(rows),
            "eval_only": len(rows),
            "train_eligible": False,
        },
        "counts": {
            "total": len(rows),
            "by_type": dict(sorted(by_type.items())),
            "by_source": dict(sorted(by_source.items())),
            "by_label_kind": dict(sorted(by_label_kind.items())),
            "by_provenance": dict(sorted(by_provenance.items())),
            "by_licence_verdict": dict(sorted(by_licence.items())),
            "clusters": len(chosen),
        },
        "provenance": {
            "corpus": "authoritative cleaned canonical v2",
            "canonical_v2_sha256": canonical_sha,
            "canonical_v1_sha256": AUTHORITATIVE_CANONICAL_V1_SHA,
            "canonical_v2_kept_ids_sha256": (
                "85096d0e3dd1acfa754b3766aba38e60c3194f644c2f018912f580c77528e9f2"
            ),
            "near_duplicate_cluster_artifact": "research/235-near-duplicate-clusters.json",
            "near_duplicate_cluster_artifact_sha256": sha256_file(NEAR_DUP_ARTIFACT),
            "selection": {
                "cluster_relations": [
                    "normalized exact state key (blake2b-128 of NFC/casefold/non-word-space state)",
                    "near-duplicate cluster from research/235 (char 5-gram MinHash, 128 perms, 32 bands, threshold 0.7)",
                    "source/template cluster: (source, group), including synthetic family groups",
                ],
                "whole_cluster_selection": True,
                "eligibility": {
                    "max_cluster_size": max_cluster_size,
                    "all_members_valid_gold": True,
                    "provenance": "gold",
                    "exclude_answerable_false": True,
                    "exclude_label_kind_withheld_gold": True,
                    "exclude_clusters_touching_existing_eval": True,
                "avoided_state_keys": {
                    "count": len(avoided),
                    "sha256": _sha256_str("\n".join(sorted(avoided))),
                    "note": "exact-confirmed near-duplicate states found by an earlier gate round are avoided so their whole cluster is not selected",
                },
                },
                "existing_eval_exclusions": {
                    "heldout_6400_ids": 6424,
                    "dev_800_ids": 828,
                    "authored_holdout_ids": 255,
                    "authored144_ids": 144,
                    "jevbench_public_ids": 231,
                    "note": "whole cluster skipped if any member id is in an existing eval instrument",
                },
                "cluster_summary": cluster_summary,
                "selection_summary": selection_summary,
                "excluded_cluster_keys_sha256": _sha256_str("\n".join(c["cluster_key"] for c in chosen)),
            },
            "licensing": {
                "policy": "research use only (data/licence_manifest.json; research/30)",
                "per_source": dict(sorted(licence_notes.items())),
                "note": "Krino Bench 1 is internal research-use-only derived from canonical v2; Public Bench 1 is the separately permissively-licensed public artifact.",
            },
        },
        "gate": {
            "schema": GATE_SCHEMA,
            "policy": "hard-zero-cluster-exclusion",
            "fail_closed": True,
            "exclusion_entrypoint": "scripts/check_benchmark_gate.py",
            "builder_entrypoint": "scripts/build_benchmark_artifacts.py",
            "excluded_ids": selected_ids_sorted,
            "excluded_ids_sha256": _sha256_str("\n".join(selected_ids_sorted)),
            "state_keys": selected_state_keys,
            "state_keys_sha256": _sha256_str("\n".join(selected_state_keys)),
            "source_groups": selected_source_groups,
            "source_groups_sha256": _sha256_str("\n".join(selected_source_groups)),
            "near_dup_clusters": selected_nd_clusters,
            "near_dup_clusters_sha256": _sha256_str("\n".join(selected_nd_clusters)),
        },
        "build_run": {
            "worker_pids_scan": scan_pids,
            "worker_pids_extract": extract_pids,
            "scan_seconds": round(scan_seconds, 3),
            "extract_seconds": round(extract_seconds, 3),
            "scan_rows_per_second": round(len(meta) / scan_seconds, 1) if scan_seconds else None,
            "elapsed_seconds": round(time.time() - started, 3),
        },
    }
    bundle = _write_manifest_bundle(
        out_dir, summary, artifact_name="krino_bench_1.jsonl", rows_text=rows_text
    )
    # Store storage_key relative to the shared krino-data root (no absolute host path).
    manifest_path = Path(bundle["manifest"]["path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifact"]["storage_key"] = f"benchmarks/{out_dir.name}/{out_dir.name}.jsonl"
    # Rewrite manifest+sidecar so storage_key is immutable too.
    write_atomic(manifest_path, canonical_json(manifest).encode("utf-8"))
    bundle["manifest"]["sha256"] = write_sha256_sidecar(manifest_path)
    bundle["manifest"]["storage_key"] = manifest["artifact"]["storage_key"]
    return bundle


# ---------------------------------------------------------------------------
# Public Bench 1


_PUBLIC_WORK: dict[str, Any] | None = None


def _public_source_worker(source: str):
    assert _PUBLIC_WORK is not None
    cfg = _PUBLIC_WORK["sources"][source]
    raw_cache = Path(_PUBLIC_WORK["raw_cache_dir"])
    per_source = int(_PUBLIC_WORK["per_source"])
    seed = int(_PUBLIC_WORK["seed"])
    protected_ids = set(_PUBLIC_WORK["protected_ids"])
    protected_state_keys = set(_PUBLIC_WORK["protected_state_keys"])
    near_dup_excluded = _PUBLIC_WORK.get("near_dup_excluded_state_keys") or set()

    import data.pipeline as pipeline

    pipeline.DATA_DIR = raw_cache
    # Raw dataset caches are read-only inputs.  Never trigger a download or
    # write a cache file: return an empty table for an absent optional split
    # (for example mmlu auxiliary_train, which is training-only and never
    # contributes eval rows).
    def _offline_parquet(dataset: str, config: str, split: str):
        safe_name = dataset.replace("/", "__")
        cache_dir = pipeline.DATA_DIR / safe_name
        first = cache_dir / f"{config}_{split}_0000.parquet"
        if not first.exists():
            return []
        return orig_load_hf_parquet(dataset, config, split)

    orig_load_hf_parquet = pipeline._load_hf_parquet
    pipeline._load_hf_parquet = _offline_parquet
    loader = pipeline.LOADERS.get(source)
    if loader is None:
        raise GateError(f"no pipeline loader for public source {source}")
    eval_rows = 0
    excluded = collections.Counter()
    excluded_examples: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    candidates: list[tuple[str, str, dict[str, Any]]] = []
    for item in loader():
        if item.split != "test":
            continue
        eval_rows += 1
        d = item.to_dict()
        rid = str(d.get("id", ""))
        sk = state_key(d.get("state", ""))
        qd = question_digest(d.get("question"))
        if rid in protected_ids:
            excluded["id_overlap_protected"] += 1
            if len(excluded_examples) < 20:
                excluded_examples.append({"id": rid, "reason": "id_overlap_protected"})
            continue
        if sk in protected_state_keys:
            excluded["exact_state_overlap_protected"] += 1
            if len(excluded_examples) < 20:
                excluded_examples.append({"id": rid, "reason": "exact_state_overlap_protected"})
            continue
        if sk in near_dup_excluded:
            excluded["near_dup_state_overlap_protected"] += 1
            if len(excluded_examples) < 20:
                excluded_examples.append({"id": rid, "reason": "near_dup_state_overlap_protected"})
            continue
        dedupe_key = (sk, qd)
        if dedupe_key in seen_keys:
            excluded["duplicate_state_question_in_source"] += 1
            continue
        seen_keys.add(dedupe_key)
        d["split"] = "test"
        d["provenance"] = "gold"
        rank = _sha256_str(f"{seed}\0{source}\0{rid}\0{sk}\0{qd}")
        candidates.append((rank, rid, d))
    candidates.sort(key=lambda t: (t[0], t[1]))
    chosen = candidates[:per_source]
    rows = [d for _, _, d in chosen]
    return {
        "source": source,
        "pid": os.getpid(),
        "eval_rows": eval_rows,
        "clean_candidates": len(candidates),
        "excluded": dict(excluded),
        "excluded_examples": excluded_examples,
        "rows": rows,
    }


def _hash_raw_files_worker(item: tuple[str, list[str], str, str | None]):
    source, files, rel_base, cache_manifest_path = item
    entries = []
    cache_manifest: dict[str, str] = {}
    manifest_file = Path(cache_manifest_path) if cache_manifest_path else None
    if manifest_file and manifest_file.is_file():
        for line in manifest_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                cache_manifest[parts[1].strip().lstrip("./")] = parts[0]
    base = Path(rel_base)
    for path_str in files:
        path = Path(path_str)
        try:
            rel = path.relative_to(base).as_posix()
        except ValueError:
            rel = path.name
        digest = sha256_file(path)
        expected = cache_manifest.get(rel)
        entries.append(
            {
                "source": source,
                "file": rel,
                "bytes": path.stat().st_size,
                "sha256": digest,
                "cache_manifest_sha256": expected,
                "matches_cache_manifest": (expected == digest) if expected else None,
            }
        )
    return entries, os.getpid()


def _load_near_dup_state_keys(paths: Sequence[Path] | None) -> tuple[set[str], list[str]]:
    keys: set[str] = set()
    sources: list[str] = []
    for path in paths or []:
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        found: set[str] = set()
        if isinstance(payload, dict):
            if "reports" in payload:
                for report in payload["reports"]:
                    for match in report.get("near_duplicate_matches", []):
                        key = match.get("benchmark_state_key")
                        if key:
                            found.add(str(key))
            elif "near_duplicate_matches" in payload:
                for match in payload["near_duplicate_matches"]:
                    key = match.get("benchmark_state_key")
                    if key:
                        found.add(str(key))
            elif "state_keys" in payload:
                found.update(str(v) for v in payload["state_keys"])
            else:
                found.update(str(k) for k in payload.keys())
        elif isinstance(payload, list):
            found.update(str(v) for v in payload)
        keys.update(found)
        sources.append(f"{path.name}:{_sha256_str(path.name + ':' + str(len(found)))}")
    return keys, sources


def build_public_bench(
    *,
    canonical: Path | None = None,
    raw_cache_dir: Path,
    out_dir: Path,
    workers: int,
    per_source: int = 250,
    seed: int = 42,
    cache_manifest: Path | None = None,
    near_dup_exclusion_paths: Sequence[Path] | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    started = time.time()
    licences = _source_licences()
    for source, cfg in PUBLIC_BENCH_SOURCES.items():
        group = licences.get(cfg["licence_group"])
        if not group:
            raise GateError(f"{source}: licence group {cfg['licence_group']!r} missing from licence manifest")
        if group.get("verdict") != "permissive":
            raise GateError(
                f"{source}: licence verdict {group.get('verdict')!r} is not permissive; "
                "Public Bench 1 only admits verified permissive sources"
            )

    # Build protected sets from canonical v2 + existing eval instruments.
    canonical_path = Path(canonical or os.environ.get("KRINO_CANONICAL_PATH", ""))
    if not canonical_path.is_file():
        raise GateError("canonical path is required to build Public Bench protected sets")
    canonical_rows, _, _ = scan_canonical(
        canonical_path,
        workers=workers,
        mode="public_sets",
        progress=progress,
    )
    protected_ids = {str(r["id"]) for r in canonical_rows}
    protected_state_keys = {str(r["state_key"]) for r in canonical_rows}
    existing_eval_ids = _load_existing_eval_ids()
    protected_ids.update(existing_eval_ids)
    for rel in (
        "data/benchmarks/dev/dev_800.jsonl",
        "data/benchmarks/openjev/authored_holdout.jsonl",
        "data/benchmarks/openjev/authored144.jsonl",
        "data/benchmarks/jevbench/easy.jsonl",
        "data/benchmarks/jevbench/hard.jsonl",
        "data/benchmarks/jevbench/original.jsonl",
    ):
        path = ROOT / rel
        if path.is_file():
            for row in iter_jsonl(path):
                if "state" in row:
                    protected_state_keys.add(state_key(row["state"]))

    global _PUBLIC_WORK
    _PUBLIC_WORK = {
        "sources": PUBLIC_BENCH_SOURCES,
        "raw_cache_dir": str(raw_cache_dir),
        "per_source": per_source,
        "seed": seed,
        "protected_ids": sorted(protected_ids),
        "protected_state_keys": sorted(protected_state_keys),
        "near_dup_excluded_state_keys": sorted(
            _load_near_dup_state_keys(near_dup_exclusion_paths)[0]
        ),
    }
    near_dup_excluded_keys, near_dup_exclusion_sources = _load_near_dup_state_keys(
        near_dup_exclusion_paths
    )
    results: list[dict[str, Any]] = []
    source_pids: list[int] = []
    context = multiprocessing.get_context("fork")
    with context.Pool(processes=min(workers, len(PUBLIC_BENCH_SOURCES))) as pool:
        for result in pool.imap(_public_source_worker, sorted(PUBLIC_BENCH_SOURCES)):
            results.append(result)
            source_pids.append(int(result["pid"]))
            if progress:
                print(
                    f"public source {result['source']}: {len(result['rows'])} selected "
                    f"from {result['eval_rows']} eval rows",
                    file=sys.stderr,
                    flush=True,
                )
    _PUBLIC_WORK = None

    # Deterministic merge across sources; assert globally unique ids and no
    # duplicate (source, normalized state, question) rows.
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_items: set[tuple[str, str, str]] = set()
    source_stats: dict[str, dict[str, Any]] = {}
    for result in sorted(results, key=lambda r: r["source"]):
        source = result["source"]
        kept = 0
        for row in sorted(result["rows"], key=lambda r: str(r.get("id"))):
            rid = str(row.get("id"))
            sk = state_key(row.get("state", ""))
            qd = question_digest(row.get("question"))
            if rid in seen_ids or (source, sk, qd) in seen_items:
                continue
            seen_ids.add(rid)
            seen_items.add((source, sk, qd))
            rows.append(row)
            kept += 1
        source_stats[source] = {
            "eval_rows": result["eval_rows"],
            "clean_candidates": result["clean_candidates"],
            "selected": kept,
            "excluded": result["excluded"],
            "excluded_examples": result["excluded_examples"],
        }
    rows.sort(key=lambda r: (str(r.get("source", "")), str(r.get("id", ""))))

    # Provenance: actual raw parquet files used for eval splits.
    raw_root = Path(raw_cache_dir)
    raw_items = []
    cache_manifest_path = Path(cache_manifest) if cache_manifest else None
    for source, cfg in PUBLIC_BENCH_SOURCES.items():
        safe = cfg["dataset"].replace("/", "__")
        files: list[str] = []
        for config, splits in cfg["eval_config_splits"].items():
            for split in splits:
                pattern = f"{config}_{split}_*.parquet"
                files.extend(sorted(str(p) for p in (raw_root / safe).glob(pattern)))
        if not files:
            raise GateError(f"{source}: no raw parquet files found for eval splits under {raw_root / safe}")
        raw_items.append((source, files, str(raw_root), str(cache_manifest_path) if cache_manifest_path else None))
    raw_entries: list[dict[str, Any]] = []
    raw_pids: list[int] = []
    with context.Pool(processes=min(workers, len(raw_items))) as pool:
        for entries, pid in pool.imap(_hash_raw_files_worker, raw_items):
            raw_entries.extend(entries)
            raw_pids.append(int(pid))
    raw_entries.sort(key=lambda e: (e["source"], e["file"]))

    rows_text = [_jsonl_row_text(row) for row in rows]
    by_type: collections.Counter[str] = collections.Counter()
    by_source: collections.Counter[str] = collections.Counter()
    by_task: collections.Counter[str] = collections.Counter()
    by_family: collections.Counter[str] = collections.Counter()
    for row in rows:
        src = str(row.get("source", ""))
        by_source[src] += 1
        by_type[str((row.get("question") or {}).get("type", ""))] += 1
        cfg = PUBLIC_BENCH_SOURCES.get(src, {})
        by_task[str(cfg.get("task", "unknown"))] += 1
        by_family[str(cfg.get("leaderboard_family", "unknown"))] += 1

    ids_sorted = sorted(str(r["id"]) for r in rows)
    state_keys_sorted = sorted({state_key(r.get("state", "")) for r in rows})
    # Public Bench 1 is an item-level public test-set slice, not a whole
    # source/group cluster carve-out: same-source training rows are allowed and
    # are caught by the exact and near-duplicate gates instead.
    source_groups_sorted: list[str] = []
    licence_notes = {}
    for source, cfg in PUBLIC_BENCH_SOURCES.items():
        group = licences[cfg["licence_group"]]
        licence_notes[source] = {
            "group": cfg["licence_group"],
            "verdict": group.get("verdict"),
            "note": group.get("note"),
            "evidence": group.get("evidence"),
            "licence_manifest_note": "verified permissive at build time",
        }
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "name": "public_bench_1",
        "kind": "public_leaderboard_benchmark_eval_only",
        "description": (
            "Permissively licensed evaluation slice assembled from actual public leaderboard "
            "benchmark datasets; deterministic per-source sample after removing normalized "
            "exact overlaps with canonical v2 and existing eval instruments. Eval-only."
        ),
        "immutable": True,
        "frozen_at": "2026-12-18",
        "public_benchmark": True,
        "internal_research_use_only": False,
        "important_distinction": (
            "This artifact does not use Krino's local 231-item JevBench proxy and does not use "
            "Benchmark Heaven's versioned JevBench. research/64 records that those two are "
            "different instruments."
        ),
        "roles": {
            "train": 0,
            "validation": 0,
            "test": len(rows),
            "eval_only": len(rows),
            "train_eligible": False,
        },
        "counts": {
            "total": len(rows),
            "by_type": dict(sorted(by_type.items())),
            "by_source": dict(sorted(by_source.items())),
            "by_task": dict(sorted(by_task.items())),
            "by_leaderboard_family": dict(sorted(by_family.items())),
        },
        "provenance": {
            "kind": "public_leaderboard_benchmark_datasets",
            "selection": {
                "sampling": "deterministic SHA-256 rank per (source,id,state_key,question); keep first per_source",
                "per_source_cap": per_source,
                "seed": seed,
                "exclusions_before_sampling": [
                    "protected id overlap (canonical v2 ids + existing eval ids)",
                    "normalized exact state key overlap (canonical v2 + existing eval states)",
                    "duplicate (normalized state, canonical question) inside a source",
                ],
                "type_mapping": "unified TypedQuestion split='test', role='eval_only'",
                "existing_eval_instruments_excluded": [
                    "heldout_6400", "dev_800", "authored_holdout", "authored144", "jevbench_public_231"
                ],
                "crino_bench_note": "canonical v2 is a superset of the Krino Bench 1 candidate pool, so exact filtering also keeps Public Bench 1 disjoint from Krino Bench 1 at normalized-state level",
                "near_dup_exclusions": {
                    "count": len(near_dup_excluded_keys),
                    "state_keys": sorted(near_dup_excluded_keys),
                    "state_keys_sha256": _sha256_str("\n".join(sorted(near_dup_excluded_keys))),
                    "report_inputs": near_dup_exclusion_sources,
                    "note": "rows whose normalized state had an exact-confirmed Jaccard>=0.7 near-duplicate against canonical v2 were excluded before freezing; frozen canonical data was not modified",
                },
            },
            "source_datasets": [
                {
                    "source": source,
                    "dataset": cfg["dataset"],
                    "url": cfg["url"],
                    "eval_config_splits": cfg["eval_config_splits"],
                    "task": cfg["task"],
                    "leaderboard_family": cfg["leaderboard_family"],
                    "licence": licence_notes[source],
                    "stats": source_stats[source],
                }
                for source, cfg in sorted(PUBLIC_BENCH_SOURCES.items())
            ],
            "raw_parquet_files": raw_entries,
            "raw_cache_manifest": str(cache_manifest_path.name)
            if cache_manifest_path and cache_manifest_path.is_file()
            else None,
            "raw_cache_manifest_sha256": sha256_file(cache_manifest_path)
            if cache_manifest_path and cache_manifest_path.is_file()
            else None,
            "licensing": {
                "policy": "permissive sources only (verified data/licence_manifest.json)",
                "per_source": dict(sorted(licence_notes.items())),
                "share_alike_notes": {
                    s: n["note"]
                    for s, n in licence_notes.items()
                    if "share-alike" in str(n.get("note", "")).lower()
                },
            },
        },
        "gate": {
            "schema": GATE_SCHEMA,
            "policy": "hard-zero-cluster-exclusion",
            "fail_closed": True,
            "exclusion_entrypoint": "scripts/check_benchmark_gate.py",
            "builder_entrypoint": "scripts/build_benchmark_artifacts.py",
            "excluded_ids": ids_sorted,
            "excluded_ids_sha256": _sha256_str("\n".join(ids_sorted)),
            "state_keys": state_keys_sorted,
            "state_keys_sha256": _sha256_str("\n".join(state_keys_sorted)),
            "source_groups": source_groups_sorted,
            "source_groups_sha256": _sha256_str("\n".join(source_groups_sorted)),
        },
        "build_run": {
            "worker_pids_sources": sorted(set(source_pids)),
            "worker_pids_raw_hash": sorted(set(raw_pids)),
            "source_workers": len(PUBLIC_BENCH_SOURCES),
            "elapsed_seconds": round(time.time() - started, 3),
        },
    }
    bundle = _write_manifest_bundle(
        out_dir, manifest, artifact_name="public_bench_1.jsonl", rows_text=rows_text
    )
    manifest_path = Path(bundle["manifest"]["path"])
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    saved["artifact"]["storage_key"] = f"benchmarks/{out_dir.name}/{out_dir.name}.jsonl"
    write_atomic(manifest_path, canonical_json(saved).encode("utf-8"))
    bundle["manifest"]["sha256"] = write_sha256_sidecar(manifest_path)
    bundle["manifest"]["storage_key"] = saved["artifact"]["storage_key"]
    return bundle


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=("public", "krino", "all"), required=True)
    parser.add_argument("--canonical", type=Path, default=None)
    parser.add_argument("--raw-cache-dir", type=Path, default=None)
    parser.add_argument("--cache-manifest", type=Path, default=None)
    parser.add_argument("--near-dup-exclusions", type=Path, action="append", default=[])
    parser.add_argument("--out-root", type=Path, required=True,
                        help="directory on shared storage where artifact/manifest directories are written")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--per-source", type=int, default=250)
    parser.add_argument("--max-cluster-size", type=int, default=250)
    parser.add_argument("--avoid-near-dup-report", type=Path, action="append", default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    outputs: dict[str, Any] = {}
    try:
        if args.which in ("krino", "all"):
            if args.canonical is None:
                parser.error("--canonical is required for krino")
            outputs["krino_bench_1"] = build_krino_bench(
                canonical=args.canonical,
                out_dir=args.out_root / "krino_bench_1",
                workers=args.workers,
                max_cluster_size=args.max_cluster_size,
                avoid_state_key_files=args.avoid_near_dup_report,
                progress=args.progress,
            )
        if args.which in ("public", "all"):
            if args.raw_cache_dir is None or args.canonical is None:
                parser.error("--raw-cache-dir and --canonical are required for public")
            os.environ["KRINO_CANONICAL_PATH"] = str(args.canonical)
            outputs["public_bench_1"] = build_public_bench(
                canonical=args.canonical,
                raw_cache_dir=args.raw_cache_dir,
                out_dir=args.out_root / "public_bench_1",
                workers=args.workers,
                per_source=args.per_source,
                seed=args.seed,
                cache_manifest=args.cache_manifest,
                near_dup_exclusion_paths=args.near_dup_exclusions,
                progress=args.progress,
            )
    except GateError as exc:
        print(f"build failed closed: {exc}", file=sys.stderr)
        return 2
    print(canonical_json({"schema": "krino-benchmark-build/v1", "outputs": outputs}), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
