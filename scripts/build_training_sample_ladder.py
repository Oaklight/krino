#!/usr/bin/env python3
"""Build a deterministic, nested training sample ladder from clean v3.

Samples only from the benchmark-family-clean canonical v3 artifact, after
verifying its SHA-256.  Every row is checked by the fail-closed family guard
and by the frozen Public Bench1 / Krino Bench1 exclusion sets (exact id,
normalized state, state key, group, and MinHash/LSH near-duplicates at
Jaccard >= 0.7).  No row from canonical v2 is backfilled.

Stratification dimensions and deterministic nesting:

* task family (clean synthetic domain), source, answer-space difficulty
  bucket, length bucket, teacher-agreement bucket;
* within each stratum rows are ordered by ``sha256(seed:row_id)``;
* strata are interleaved by exact-rational stride scheduling (first event at
  total/count; each next event adds total/count).  Taking the first N rows of
  this single global order guarantees S0 subset S1 subset S2 ... strictly.

Requested rungs: S0=1024, S1=8192, S2=32768, S3=131072, S4=524288, full 1M.
Rungs larger than the eligible clean corpus are marked ``pending`` with
reason ``insufficient_clean_rows``; no contaminated backfill is ever used.

Tokens are measured as whitespace-separated state tokens because no model
tokenizer is available in this offline data path; the manifest labels the proxy
and reports quantiles per rung.

Usage:
    python scripts/build_training_sample_ladder.py \
        --corpus /shared/canonical-v3/corpus/krino-canonical-v3-clean.jsonl \
        --expected-corpus-sha256 <sha256> \
        --denylist data/benchmark_family_denylist.json \
        --bench1-freeze data/bench1_freeze.json \
        --bench1-exclusions /shared/canonical-v3/bench1/bench1_exclusions.json \
        --out-dir /shared/canonical-v3/samples \
        --workers 32
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import multiprocessing
import os
import random
import re
import struct
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

try:  # optional fast path; pure-Python fallback keeps tests minimal
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.family_denylist import (  # noqa: E402
    classify_record,
    load_manifest,
)
from data.lsh import LSHIndex, char_ngrams  # noqa: E402

SCHEMA = "krino-training-sample-ladder/v1"
DEFAULT_TARGETS = "S0=1024,S1=8192,S2=32768,S3=131072,S4=524288,full_1m=1000000"
NON_WORD = re.compile(r"[\W_]+", re.UNICODE)
NEAR_DUP_NUM_PERM = 128
NEAR_DUP_BANDS = 32
NEAR_DUP_SEED = 42
NEAR_DUP_THRESHOLD = 0.7
NEAR_DUP_MOD = (1 << 31) - 1
DEFAULT_SEED = 42

_RNG = random.Random(NEAR_DUP_SEED)
_PERM_A = [_RNG.randint(1, NEAR_DUP_MOD - 1) for _ in range(NEAR_DUP_NUM_PERM)]
_PERM_B = [_RNG.randint(0, NEAR_DUP_MOD - 1) for _ in range(NEAR_DUP_NUM_PERM)]
_NP_A = _np.asarray(_PERM_A, dtype=_np.int64) if _np is not None else None
_NP_B = _np.asarray(_PERM_B, dtype=_np.int64) if _np is not None else None
_NGRAM_HASH_CACHE: dict[str, int] = {}

_MANIFEST: dict[str, Any] | None = None
_BENCH1_IDS: frozenset[str] = frozenset()
_BENCH1_STATES: frozenset[str] = frozenset()
_BENCH1_STATE_KEYS: frozenset[str] = frozenset()
_BENCH1_GROUPS: frozenset[str] = frozenset()
_PUBLIC_IDS: frozenset[str] = frozenset()
_PUBLIC_STATES: frozenset[str] = frozenset()
_KRINO_IDS: frozenset[str] = frozenset()
_KRINO_STATES: frozenset[str] = frozenset()
_LSH: LSHIndex | None = None
_LSH_SIGS: list[tuple[int, ...]] = []


def normalize_state(text: Any) -> str:
    value = unicodedata.normalize("NFC", str(text or "")).casefold()
    return NON_WORD.sub(" ", value).strip()


def state_key(text: Any) -> str:
    return hashlib.blake2b(
        normalize_state(text).encode("utf-8"), digest_size=16
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_bench1_freeze(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"missing Bench1 freeze manifest: {path}")
    sha_path = path.with_name(path.name + ".sha256")
    if not sha_path.is_file():
        raise SystemExit(f"missing Bench1 freeze SHA-256 pin: {sha_path}")
    pin = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual = sha256_file(path)
    if pin != actual:
        raise SystemExit(f"Bench1 freeze SHA-256 mismatch: {pin} != {actual}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "krino-bench1-freeze/v1":
        raise SystemExit(f"unexpected Bench1 freeze schema: {manifest.get('schema')}")
    return manifest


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


def _teacher_agreement(record: dict[str, Any]) -> tuple[float | None, str | None]:
    """Best available teacher probability assigned to the row's gold label."""
    tp = record.get("teacher_probs")
    if not isinstance(tp, dict) or not tp:
        return None, None
    dist: dict[str, float] | None = None
    teacher: str | None = None
    nested = tp.get("jev")
    if isinstance(nested, dict) and nested and all(
        isinstance(value, (int, float)) for value in nested.values()
    ):
        dist = nested
        teacher = "jev"
    if dist is None:
        for key in sorted(tp):
            value = tp[key]
            if isinstance(value, dict) and value and all(
                isinstance(item, (int, float)) for item in value.values()
            ):
                dist = value
                teacher = key
                break
    if dist is None:
        flat = {
            key: float(value)
            for key, value in tp.items()
            if isinstance(value, (int, float))
        }
        if flat:
            dist = flat
            teacher = record.get("teacher_name") or "flat"
    if not dist:
        return None, None
    question = record.get("question") or {}
    q_type = question.get("type")
    label = record.get("label")
    probability: float | None = None
    if q_type == "choice" and isinstance(label, str):
        value = dist.get(label)
        probability = float(value) if isinstance(value, (int, float)) else None
    elif q_type == "score":
        try:
            numeric = float(label)
            key = str(int(numeric)) if numeric.is_integer() else str(numeric)
            value = dist.get(key)
            probability = float(value) if isinstance(value, (int, float)) else None
        except (TypeError, ValueError):
            probability = None
    elif q_type == "noul" and isinstance(label, bool):
        for true_key, false_key in (
            ("true", "false"),
            ("True", "False"),
            ("yes", "no"),
            ("1", "0"),
            (True, False),
        ):
            if true_key in dist or false_key in dist:
                p_true = float(dist.get(true_key, 0.0))
                p_false = float(dist.get(false_key, 0.0))
                if p_true == 0.0 and p_false == 0.0:
                    continue
                probability = p_true if label else p_false
                break
    if probability is None:
        return None, teacher
    return probability, teacher


def _ngram_hash(ngram: str) -> int:
    value = _NGRAM_HASH_CACHE.get(ngram)
    if value is None:
        value = struct.unpack("<I", hashlib.md5(ngram.encode()).digest()[:4])[0]
        _NGRAM_HASH_CACHE[ngram] = value
    return value


def _signature(normalized: str) -> tuple[int, ...]:
    """128-permutation MinHash over character 5-grams (self-consistent LSH)."""
    if not normalized:
        return tuple([NEAR_DUP_MOD] * NEAR_DUP_NUM_PERM)
    grams = char_ngrams(normalized, 5)
    hashes = [_ngram_hash(gram) % NEAR_DUP_MOD for gram in grams]
    if _np is not None and hashes:
        values = _np.asarray(hashes, dtype=_np.int64)
        minimum = _np.full(NEAR_DUP_NUM_PERM, NEAR_DUP_MOD, dtype=_np.int64)
        # Chunk to bound temporary int64 memory on very long states.
        for start in range(0, len(values), 4096):
            block = values[start:start + 4096]
            candidates = (_NP_A[:, None] * block[None, :] + _NP_B[:, None]) % NEAR_DUP_MOD
            minimum = _np.minimum(minimum, candidates.min(axis=1))
        return tuple(int(value) for value in minimum)
    minimum = [NEAR_DUP_MOD] * NEAR_DUP_NUM_PERM
    for value in hashes:
        for index in range(NEAR_DUP_NUM_PERM):
            candidate = (_PERM_A[index] * value + _PERM_B[index]) % NEAR_DUP_MOD
            if candidate < minimum[index]:
                minimum[index] = candidate
    return tuple(minimum)


def _is_near_duplicate(normalized: str) -> bool:
    global _LSH, _LSH_SIGS
    if not normalized or _LSH is None or not _LSH_SIGS:
        return False
    signature = _signature(normalized)
    candidates = _LSH.query(signature)
    for index in candidates:
        other = _LSH_SIGS[index]
        estimate = sum(a == b for a, b in zip(signature, other)) / NEAR_DUP_NUM_PERM
        if estimate >= NEAR_DUP_THRESHOLD:
            return True
    return False


def _feature_chunk(args: tuple[int, str, int, int, int]) -> dict[str, Any]:
    chunk_index, path_str, start, end, seed = args
    manifest = _MANIFEST
    assert manifest is not None
    rows: list[dict[str, Any]] = []
    excluded = Counter()
    rows_in = 0
    denied_or_unknown = 0
    first_error: str | None = None
    with Path(path_str).open("rb") as handle:
        handle.seek(start)
        while handle.tell() < end:
            line = handle.readline()
            if not line:
                break
            if not line.strip():
                continue
            rows_in += 1
            text = line.decode("utf-8").rstrip("\r\n")
            record = json.loads(text)
            decision = classify_record(record, manifest)
            if not decision.allowed:
                denied_or_unknown += 1
                first_error = (
                    f"{decision.status}:{decision.family}:{decision.source}:"
                    f"{decision.reason}:{record.get('id')}"
                )
                continue
            ident = str(record.get("id") or "")
            normalized = normalize_state(record.get("state"))
            key = state_key(record.get("state"))
            group = record.get("group")
            group_text = str(group) if group is not None else ""
            reason = None
            if ident in _BENCH1_IDS:
                reason = "bench1_id"
            elif key in _BENCH1_STATE_KEYS:
                reason = "bench1_state_key"
            elif normalized and normalized in _BENCH1_STATES:
                reason = "bench1_state_exact"
            elif group_text and group_text in _BENCH1_GROUPS:
                reason = "bench1_group"
            elif _is_near_duplicate(normalized):
                reason = "bench1_near_dup"
            if reason is not None:
                excluded[reason] += 1
                continue
            question = record.get("question") or {}
            q_type = str(question.get("type") or "")
            criteria = question.get("criteria")
            if isinstance(criteria, dict):
                n_options = len(criteria)
            elif isinstance(criteria, list):
                n_options = len(criteria)
            else:
                n_options = 0
            if q_type == "noul" and n_options < 2:
                n_options = 2
            n_options = max(2, n_options)
            k_bucket = (
                "k2"
                if n_options <= 2
                else "k3_4"
                if n_options <= 4
                else "k5_8"
                if n_options <= 8
                else "k9plus"
            )
            state_text = str(record.get("state") or "")
            tokens = len(state_text.split())
            chars = len(state_text)
            length_bucket = (
                "lt64"
                if tokens < 64
                else "64_127"
                if tokens < 128
                else "128_255"
                if tokens < 256
                else "256_511"
                if tokens < 512
                else "ge512"
            )
            agreement, teacher_name = _teacher_agreement(record)
            if agreement is None:
                teacher_bucket = "none"
            elif agreement >= 0.8:
                teacher_bucket = "high"
            elif agreement >= 0.5:
                teacher_bucket = "mid"
            else:
                teacher_bucket = "low"
            domain = decision.domain or decision.family
            source = decision.source
            stratum = "|".join(
                [domain, source, k_bucket, length_bucket, teacher_bucket]
            )
            priority = hashlib.sha256(
                f"{seed}:{ident}".encode("utf-8")
            ).hexdigest()
            rows.append(
                {
                    "raw": text,
                    "id": ident,
                    "priority": priority,
                    "stratum": stratum,
                    "state_key": key,
                    "normalized_state": normalized,
                    "group": group_text,
                    "features": {
                        "task_family": domain,
                        "source": source,
                        "q_type": q_type,
                        "label_kind": record.get("label_kind"),
                        "n_options": n_options,
                        "difficulty_bucket": k_bucket,
                        "token_estimate": tokens,
                        "state_chars": chars,
                        "length_bucket": length_bucket,
                        "teacher_present": bool(record.get("teacher_probs")),
                        "teacher_agreement": agreement,
                        "teacher_name": teacher_name,
                        "teacher_bucket": teacher_bucket,
                        "split": record.get("split"),
                    },
                }
            )
    return {
        "chunk_index": chunk_index,
        "rows_in": rows_in,
        "denied_or_unknown": denied_or_unknown,
        "first_error": first_error,
        "excluded": dict(excluded),
        "rows": rows,
    }


def _quantiles(values: Iterable[int]) -> dict[str, float | int | None]:
    ordered = sorted(int(value) for value in values)
    if not ordered:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
            "mean": None,
        }

    def pick(q: float) -> int:
        index = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
        return ordered[index]

    return {
        "count": len(ordered),
        "min": ordered[0],
        "p25": pick(0.25),
        "p50": pick(0.5),
        "p75": pick(0.75),
        "p90": pick(0.9),
        "p95": pick(0.95),
        "p99": pick(0.99),
        "max": ordered[-1],
        "mean": round(sum(ordered) / len(ordered), 3),
    }


def _parse_targets(spec: str) -> list[tuple[str, int]]:
    targets: list[tuple[str, int]] = []
    for part in spec.split(","):
        name, _, raw = part.partition("=")
        name = name.strip()
        if not name or not raw.strip().isdigit():
            raise SystemExit(f"bad target spec: {part!r}")
        targets.append((name, int(raw)))
    targets.sort(key=lambda item: item[1])
    return targets


def _stride_order(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Deterministic nested global order over eligible rows."""
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_stratum[row["stratum"]].append(row)
    for stratum in by_stratum:
        by_stratum[stratum].sort(key=lambda row: (row["priority"], row["id"]))
    total = len(rows)
    heap: list[tuple[Fraction, str, int]] = []
    # Uniformly spread each stratum's picks across the whole sequence: a
    # deterministic hash phase in [0,1) times its stride gives the first event
    # inside [0, total/count), so rare strata (for example teacher-labelled
    # rows) can appear in every rung instead of only at the tail.
    phases: dict[str, Fraction] = {}
    for stratum in sorted(by_stratum):
        count = len(by_stratum[stratum])
        digest = hashlib.sha256(f"{seed}:{stratum}".encode("utf-8")).digest()
        phase = Fraction(int.from_bytes(digest[:8], "big"), 1 << 64)
        phases[stratum] = phase
        heapq.heappush(
            heap, (phase * Fraction(total, count), stratum, 0)
        )
    positions = {stratum: 0 for stratum in by_stratum}
    order: list[dict[str, Any]] = []
    while heap:
        _time, stratum, pick = heapq.heappop(heap)
        rows_in_stratum = by_stratum[stratum]
        index = positions[stratum]
        if index >= len(rows_in_stratum):
            continue
        order.append(rows_in_stratum[index])
        positions[stratum] = index + 1
        next_pick = pick + 1
        if next_pick < len(rows_in_stratum):
            heapq.heappush(
                heap,
                (
                    (phases[stratum] + next_pick)
                    * Fraction(total, len(rows_in_stratum)),
                    stratum,
                    next_pick,
                ),
            )
    if len(order) != total:
        raise SystemExit(f"stride scheduler produced {len(order)} of {total} rows")
    return order


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def _rung_stats(selected: list[dict[str, Any]]) -> dict[str, Any]:
    features = [row["features"] for row in selected]
    by = lambda key: dict(
        sorted(Counter(str(item.get(key)) for item in features).items())
    )
    teacher_present = [item for item in features if item["teacher_present"]]
    agreements = [
        float(item["teacher_agreement"])
        for item in features
        if item["teacher_agreement"] is not None
    ]
    token_stats = _quantiles(item["token_estimate"] for item in features)
    char_stats = _quantiles(item["state_chars"] for item in features)
    return {
        "rows": len(selected),
        "ids_sha256": hashlib.sha256(
            "\n".join(sorted(row["id"] for row in selected)).encode("utf-8")
        ).hexdigest(),
        "state_keys_sha256": hashlib.sha256(
            "\n".join(sorted(row["state_key"] for row in selected)).encode("utf-8")
        ).hexdigest(),
        "by_task_family": by("task_family"),
        "by_source": by("source"),
        "by_q_type": by("q_type"),
        "by_label_kind": by("label_kind"),
        "by_difficulty_bucket": by("difficulty_bucket"),
        "by_length_bucket": by("length_bucket"),
        "by_teacher_bucket": by("teacher_bucket"),
        "by_stratum": by("stratum"),
        "token_distribution": {
            "definition": "whitespace-separated state tokens (proxy; no tokenizer)",
            "estimate": token_stats,
            "state_chars": char_stats,
        },
        "teacher_coverage": {
            "rows_with_teacher_probs": len(teacher_present),
            "rate": round(len(teacher_present) / len(selected), 6)
            if selected
            else 0.0,
            "by_bucket": by("teacher_bucket"),
            "agreement_quantiles": _quantiles(
                [int(round(value * 10000)) for value in agreements]
            )
            if agreements
            else _quantiles([]),
            "agreement_scale": "quantiles stored scaled by 10000",
        },
    }


def main(argv: list[str] | None = None) -> int:
    global _MANIFEST, _BENCH1_IDS, _BENCH1_STATES, _BENCH1_STATE_KEYS
    global _BENCH1_GROUPS, _PUBLIC_IDS, _PUBLIC_STATES, _KRINO_IDS, _KRINO_STATES
    global _LSH, _LSH_SIGS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--expected-corpus-sha256", required=True)
    parser.add_argument(
        "--denylist", type=Path, default=ROOT / "data" / "benchmark_family_denylist.json"
    )
    parser.add_argument("--bench1-freeze", type=Path, required=True)
    parser.add_argument("--bench1-exclusions", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--targets", default=DEFAULT_TARGETS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--expected-corpus-rows", type=int, default=None,
        help="optional row-count assertion for the clean corpus",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    started = time.monotonic()
    manifest = load_manifest(args.denylist)
    _MANIFEST = manifest
    denylist_sha = sha256_file(args.denylist)
    bench1 = load_bench1_freeze(args.bench1_freeze)
    bench1_sha = sha256_file(args.bench1_freeze)
    if not args.bench1_exclusions.is_file():
        raise SystemExit(f"missing Bench1 exclusions: {args.bench1_exclusions}")
    excl_sha = sha256_file(args.bench1_exclusions)
    expected_excl = bench1.get("exclusions", {}).get("sha256")
    if excl_sha != expected_excl:
        raise SystemExit(
            f"Bench1 exclusions SHA-256 mismatch: {excl_sha} != {expected_excl}"
        )
    exclusions = json.loads(args.bench1_exclusions.read_text(encoding="utf-8"))
    _PUBLIC_IDS = frozenset(exclusions["public_bench1"]["ids"])
    _PUBLIC_STATES = frozenset(exclusions["public_bench1"]["states"])
    _KRINO_IDS = frozenset(exclusions["krino_bench1"]["ids"])
    _KRINO_STATES = frozenset(exclusions["krino_bench1"]["states"])
    _BENCH1_IDS = frozenset(exclusions["union"]["ids"])
    _BENCH1_STATES = frozenset(exclusions["union"]["states"])
    _BENCH1_STATE_KEYS = frozenset(exclusions["union"]["state_keys"])
    _BENCH1_GROUPS = frozenset(exclusions["union"]["groups"])
    all_state_keys = exclusions["union"]["state_keys"]
    if len(all_state_keys) != len(_BENCH1_STATE_KEYS):
        raise SystemExit("Bench1 state_keys inconsistent")

    corpus_sha = sha256_file(args.corpus)
    if corpus_sha != args.expected_corpus_sha256:
        raise SystemExit(
            f"clean corpus SHA-256 mismatch: {corpus_sha} != {args.expected_corpus_sha256}"
        )
    corpus_bytes = args.corpus.stat().st_size
    print(
        f"inputs verified: clean corpus sha256={corpus_sha} bench1={bench1_sha} "
        f"exclusions={excl_sha} denylist={denylist_sha}",
        flush=True,
    )

    # Build one LSH index over frozen Bench1 states (exact rational work is not
    # needed; 32 bands x 4 rows matches the repo near-duplicate rule).
    _LSH = LSHIndex(
        num_perm=NEAR_DUP_NUM_PERM, bands=NEAR_DUP_BANDS, seed=NEAR_DUP_SEED
    )
    _LSH_SIGS = []
    for index, state in enumerate(sorted(_BENCH1_STATES)):
        signature = _signature(state)
        _LSH.insert(index, signature)
        _LSH_SIGS.append(signature)

    chunks = _chunks(args.corpus, args.workers)
    if not chunks:
        raise SystemExit("clean corpus is empty")
    payloads = [
        (index, str(args.corpus), start, end, args.seed)
        for index, (start, end) in enumerate(chunks)
    ]
    if args.workers == 1 or len(payloads) == 1:
        results = [_feature_chunk(payload) for payload in payloads]
    else:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(processes=min(args.workers, len(payloads))) as pool:
            results = pool.map(_feature_chunk, payloads)
    results.sort(key=lambda result: result["chunk_index"])

    rows_in = sum(result["rows_in"] for result in results)
    denied_or_unknown = sum(result["denied_or_unknown"] for result in results)
    if denied_or_unknown:
        first = next(
            (result["first_error"] for result in results if result["first_error"]),
            "unknown",
        )
        raise SystemExit(
            f"FAIL CLOSED: clean corpus has {denied_or_unknown} denied/unknown rows; first={first}"
        )
    excluded_counts: Counter[str] = Counter()
    for result in results:
        excluded_counts.update(result["excluded"])
    eligible = [row for result in results for row in result["rows"]]
    if args.expected_corpus_rows is not None and rows_in != args.expected_corpus_rows:
        raise SystemExit(
            f"clean corpus rows {rows_in} != expected {args.expected_corpus_rows}"
        )
    # Verify zero Bench1 overlap on the eligible rows (belt and braces).
    overlap_ids = sum(1 for row in eligible if row["id"] in _BENCH1_IDS)
    overlap_keys = sum(
        1 for row in eligible if row["state_key"] in _BENCH1_STATE_KEYS
    )
    overlap_states = sum(
        1 for row in eligible if row["normalized_state"] in _BENCH1_STATES
    )
    overlap_groups = sum(
        1 for row in eligible if row["group"] and row["group"] in _BENCH1_GROUPS
    )
    assert not any([overlap_ids, overlap_keys, overlap_states, overlap_groups])

    order = _stride_order(eligible, args.seed)
    targets = _parse_targets(args.targets)
    if len(targets) != len({name for name, _ in targets}):
        raise SystemExit("duplicate rung names")
    available = len(order)
    out_root = args.out_dir
    rungs: list[dict[str, Any]] = []
    previous_ids: set[str] | None = None
    previous_name: str | None = None

    for name, target in targets:
        if target > available:
            rungs.append(
                {
                    "name": name,
                    "target_rows": target,
                    "status": "pending",
                    "reason": "insufficient_clean_rows",
                    "available_clean_rows": available,
                    "shortfall_rows": target - available,
                    "backfill_used": False,
                }
            )
            continue
        selected = order[:target]
        rung_dir = out_root / "rungs"
        rung_path = rung_dir / f"{name}_{target}.jsonl"
        rung_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = rung_path.with_name(rung_path.name + f".tmp.{os.getpid()}")
        digest = hashlib.sha256()
        byte_count = 0
        with tmp_path.open("wb") as handle:
            for row in selected:
                encoded = (row["raw"] + "\n").encode("utf-8")
                handle.write(encoded)
                digest.update(encoded)
                byte_count += len(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, rung_path)
        file_sha = digest.hexdigest()
        ids = {row["id"] for row in selected}
        if len(ids) != target:
            raise SystemExit(f"rung {name}: duplicate ids in selected rows")
        nested = True
        if previous_ids is not None:
            nested = previous_ids <= ids and {
                row["id"] for row in selected[: len(previous_ids)]
            } == previous_ids
        # Re-verify zero Bench1 overlap on the selected rows.
        rung_overlap = {
            "ids": sum(1 for row in selected if row["id"] in _BENCH1_IDS),
            "state_keys": sum(
                1 for row in selected if row["state_key"] in _BENCH1_STATE_KEYS
            ),
            "states": sum(
                1 for row in selected
                if row["normalized_state"] in _BENCH1_STATES
            ),
            "groups": sum(
                1 for row in selected
                if row["group"] and row["group"] in _BENCH1_GROUPS
            ),
            "near_dup_excluded_before_sampling": excluded_counts.get(
                "bench1_near_dup", 0
            ),
        }
        assert not any(
            rung_overlap[key] for key in ("ids", "state_keys", "states", "groups")
        )
        stats = _rung_stats(selected)
        entry = {
            "name": name,
            "target_rows": target,
            "actual_rows": target,
            "status": "produced",
            "file": str(rung_path),
            "file_name": rung_path.name,
            "sha256": file_sha,
            "bytes": byte_count,
            "nested_in_previous": nested,
            "previous_rung": previous_name,
            "bench1_overlap": rung_overlap,
            "zero_benchmark_overlap": True,
            **stats,
        }
        rungs.append(entry)
        previous_ids = ids
        previous_name = name

    produced = [rung for rung in rungs if rung["status"] == "produced"]
    elapsed = time.monotonic() - started
    ladder = {
        "schema": SCHEMA,
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "algorithm": {
            "name": "stratified_hash_strides_v1",
            "description": (
                "Rows are keyed by sha256(seed:row_id) within each stratum. "
                "Strata are interleaved by exact-rational stride scheduling "
                "with a deterministic hash phase: the k-th pick for a stratum "
                "of size c occurs at (phase + k) * total / c, with phase in "
                "[0,1). Rungs are prefixes of this single global order, so "
                "S0 subset S1 subset S2 ... strictly."
            ),
            "exact_rational": True,
            "stable_seed": args.seed,
        },
        "stratification": {
            "dimensions": [
                "task_family (clean synthetic domain)",
                "source",
                "difficulty_bucket (answer-space size: k2, k3_4, k5_8, k9plus)",
                "length_bucket (whitespace state tokens: lt64, 64_127, 128_255, 256_511, ge512)",
                "teacher_bucket (agreement: none, low<0.5, mid0.5-0.8, high>=0.8)",
            ],
            "strata_count": len({row["stratum"] for row in eligible}),
            "token_definition": (
                "whitespace-separated state tokens (proxy; no model tokenizer "
                "used in this offline data build)"
            ),
            "difficulty_definition": (
                "answer-space size bucket derived from noul=2 or criteria count"
            ),
            "teacher_agreement_definition": (
                "probability assigned to the gold label by the preferred teacher "
                "distribution (nested jev if present, else first nested dict, "
                "else flat numeric probs); absent if judge cannot map the gold key"
            ),
        },
        "inputs": {
            "clean_corpus": {
                "name": args.corpus.name,
                "path": str(args.corpus),
                "sha256": corpus_sha,
                "bytes": corpus_bytes,
                "rows": rows_in,
            },
            "denylist": {
                "name": args.denylist.name,
                "sha256": denylist_sha,
                "manifest_pin": manifest.get("policy", {}).get("fail_closed"),
            },
            "bench1_freeze": {
                "name": args.bench1_freeze.name,
                "sha256": bench1_sha,
            },
            "bench1_exclusions": {
                "name": args.bench1_exclusions.name,
                "sha256": excl_sha,
            },
        },
        "eligibility": {
            "corpus_rows": rows_in,
            "denied_or_unknown_rows": denied_or_unknown,
            "bench1_excluded_rows": sum(excluded_counts.values()),
            "bench1_excluded_by_reason": dict(sorted(excluded_counts.items())),
            "eligible_clean_rows": available,
            "bench1_overlap_in_eligible": {
                "ids": overlap_ids,
                "state_keys": overlap_keys,
                "states": overlap_states,
                "groups": overlap_groups,
            },
            "backfill_from_contaminated_v2": 0,
        },
        "execution": {
            "workers": min(args.workers, len(payloads)),
            "chunks": len(payloads),
            "elapsed_seconds": round(elapsed, 3),
            "throughput_rows_per_second": round(rows_in / elapsed, 1)
            if elapsed
            else None,
        },
        "rungs": rungs,
        "pending_rung_names": [
            rung["name"] for rung in rungs if rung["status"] == "pending"
        ],
        "checks": {
            "clean_corpus_sha256_verified": True,
            "all_rows_passed_family_guard": denied_or_unknown == 0,
            "zero_benchmark_overlap": all(
                rung.get("zero_benchmark_overlap") is True for rung in produced
            ),
            "strict_nesting_verified": all(
                rung["nested_in_previous"] for rung in produced[1:]
            ),
            "no_contaminated_backfill": True,
            "pending_rungs_explicit": all(
                rung.get("status") == "pending"
                and rung.get("reason") == "insufficient_clean_rows"
                for rung in rungs
                if rung["status"] == "pending"
            ),
        },
    }
    if not all(ladder["checks"].values()):
        raise SystemExit(f"ladder checks failed: {ladder['checks']}")
    ladder_path = out_root / "ladder_manifest.json"
    _atomic_write_text(
        ladder_path,
        json.dumps(ladder, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
    )
    ladder_sha = sha256_file(ladder_path)
    _atomic_write_text(
        ladder_path.with_name(ladder_path.name + ".sha256"),
        f"{ladder_sha}  {ladder_path.name}\n",
    )
    per_rung = {
        "schema": "krino-training-sample-ladder-rungs/v1",
        "ladder_manifest": {
            "name": ladder_path.name,
            "sha256": ladder_sha,
        },
        "rungs": [
            {
                key: rung[key]
                for key in (
                    "name",
                    "target_rows",
                    "actual_rows",
                    "status",
                    "sha256",
                    "bytes",
                    "reason",
                    "available_clean_rows",
                    "nested_in_previous",
                )
                if key in rung
            }
            for rung in rungs
        ],
    }
    _atomic_write_text(
        out_root / "rungs_manifest.json",
        json.dumps(per_rung, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
    )
    print(
        json.dumps(
            {
                "ladder_manifest": str(ladder_path),
                "sha256": ladder_sha,
                "eligible_clean_rows": available,
                "produced": [
                    {
                        "name": rung["name"],
                        "rows": rung["actual_rows"],
                        "sha256": rung["sha256"],
                    }
                    for rung in produced
                ],
                "pending": ladder["pending_rung_names"],
                "workers": min(args.workers, len(payloads)),
                "elapsed_seconds": round(elapsed, 3),
            },
            indent=1,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
