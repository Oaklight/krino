"""Reusable benchmark overlap and fail-closed cluster exclusion gates.

The gate separates three checks that are easy to conflate:

* **Normalized exact match.**  States are compared after Unicode NFC, casefold,
  every run of non-word characters (including ``_``) replaced by one space, and
  strip.  This is the #235/#66 state normalisation.  The gate's exact policy is
  hard zero: a single exact normalized-state match between a benchmark and a
  training population must fail closed.  Exact matches are classified into
  ``identical`` (same question and label), ``label_conflict`` (same question,
  different label) and ``state_repeat`` (the state recurs under a different
  question), so reports keep the distinction documented in research/16.
* **MinHash LSH candidate discovery + exact similarity confirmation.**  Unique
  normalized states are min-hashed over character 5-grams (128 permutations,
  32 bands, seed 42).  LSH band collisions propose candidate pairs only.  Each
  candidate pair is confirmed with the exact character 5-gram Jaccard at or
  above 0.7 (2*5 gram? no: exact char 5-gram set Jaccard).  Candidates below the
  threshold are recorded as false positives instead of being counted as
  leakage.
* **Cluster sibling exclusion.**  A benchmark manifest names every source/group
  and normalized state key that belongs to the selected benchmark clusters, and
  every member id.  A training population (a canonical corpus or a prompt
  plan) that still contains any of them is rejected.  This is the explicit
  fail-closed hook for future train-plan builders.

The vectorised MinHash uses a 31-bit Mersenne prime so ``a*h+b`` fits in
``uint64`` exactly.  It is a deterministic MinHash over the same character
5-grams, permutation count, band count, seed and threshold as the audit; it is
not required to be bit-identical to the legacy big-integer ``data.lsh.MinHash``.
Exact Jaccard confirmation is independent of the estimator.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import multiprocessing
import os
import re
import sys
import time
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.lsh import LSHIndex, char_ngrams  # noqa: E402

try:  # optional fast path, exact same mathematics
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

GATE_SCHEMA = "krino-benchmark-gate/v1"
REPORT_SCHEMA = "krino-overlap-report/v1"
MANIFEST_SCHEMA = "krino-benchmark-manifest/v1"
ARTIFACT_SCHEMA = "krino-benchmark-artifact/v1"

NGRAM = 5
NUM_PERM = 128
BANDS = 32
SEED = 42
NEAR_DUP_THRESHOLD = 0.7
_MOD = (1 << 31) - 1

_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


class GateError(RuntimeError):
    """Raised when a manifest, artifact or protected population is unusable.

    The gate is fail-closed: a missing/unreadable manifest, a missing checksum,
    a tampered manifest, or an unreadable artifact raises instead of silently
    reporting a pass.
    """


def normalise_state(text: Any) -> str:
    """Return the #235/#66 exact-state comparison form."""
    value = unicodedata.normalize("NFC", str(text)).casefold()
    return _NON_WORD.sub(" ", value).strip()


def state_key(text: Any) -> str:
    """``blake2b-128`` hex of :func:`normalise_state`, as #235 uses."""
    return hashlib.blake2b(normalise_state(text).encode("utf-8"), digest_size=16).hexdigest()


def canonical_question(question: dict[str, Any] | None) -> str:
    """Serialise the parts of a question that decide what is being asked."""
    question = question or {}
    criteria = question.get("criteria")
    if isinstance(criteria, dict):
        criteria_key: Any = sorted(
            (normalise_state(k), normalise_state(v)) for k, v in criteria.items()
        )
    elif isinstance(criteria, list):
        criteria_key = sorted(normalise_state(v) for v in criteria)
    else:
        criteria_key = None
    return json.dumps(
        {
            "type": question.get("type"),
            "instructions": normalise_state(question.get("instructions", "")),
            "criteria": criteria_key,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def question_digest(question: dict[str, Any] | None) -> str:
    return hashlib.blake2b(
        canonical_question(question).encode("utf-8"), digest_size=16
    ).hexdigest()


def label_text(label: Any) -> str:
    if isinstance(label, bool):
        return "true" if label else "false"
    return str(label)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` atomically with fsync, then rename into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def sha256_sidecar_path(path: Path) -> Path:
    path = Path(path)
    if path.name.endswith(".json"):
        return path.with_name(path.name[:-5] + ".sha256")
    return path.with_suffix(path.suffix + ".sha256")


def write_sha256_sidecar(path: Path) -> str:
    """Create ``<stem>.sha256`` with the standard ``<hash>  <name>`` line."""
    digest = sha256_file(path)
    sidecar = sha256_sidecar_path(path)
    write_atomic(sidecar, f"{digest}  {path.name}\n".encode("utf-8"))
    return digest


def verify_sha256_sidecar(path: Path, sidecar: Path | None = None) -> str:
    """Verify a file against its required sidecar, or raise :class:`GateError`."""
    path = Path(path)
    if not path.is_file():
        raise GateError(f"manifest file is missing: {path}")
    sidecar = Path(sidecar) if sidecar is not None else sha256_sidecar_path(path)
    if not sidecar.is_file():
        raise GateError(f"required sha256 sidecar is missing: {sidecar}")
    tokens = sidecar.read_text(encoding="utf-8").split()
    if not tokens or len(tokens[0]) != 64:
        raise GateError(f"sha256 sidecar is malformed: {sidecar}")
    expected = tokens[0].lower()
    actual = sha256_file(path)
    if actual != expected:
        raise GateError(
            f"sha256 mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GateError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if isinstance(row, dict):
                yield row


def read_id_file(path: Path) -> set[str]:
    """Read ids from JSON (``{"ids": [...]}``, list, dict) or newline text."""
    path = Path(path)
    if not path.is_file():
        raise GateError(f"id file is missing: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json" or text.lstrip().startswith(("{", "[")):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise GateError(f"{path}: invalid id JSON: {exc}") from exc
        if isinstance(payload, dict):
            payload = payload.get("ids", [])
            if isinstance(payload, dict):
                payload = list(payload)
        if not isinstance(payload, list):
            raise GateError(f"{path}: id JSON does not contain a list")
        return {str(value) for value in payload}
    return {line.strip() for line in text.splitlines() if line.strip()}


# ---------------------------------------------------------------------------
# MinHash LSH and exact confirmation


def _coeffs(num_perm: int, seed: int) -> tuple[list[int], list[int]]:
    import random

    rng = random.Random(seed)
    a = [rng.randint(1, _MOD - 1) for _ in range(num_perm)]
    b = [rng.randint(0, _MOD - 1) for _ in range(num_perm)]
    return a, b


def _ngram_hash31(ngram: str) -> int:
    return zlib.crc32(ngram.encode("utf-8")) % _MOD


def minhash_signature(
    text: str,
    *,
    ngram: int = NGRAM,
    num_perm: int = NUM_PERM,
    seed: int = SEED,
) -> tuple[int, ...]:
    """Deterministic MinHash signature over character ``ngram`` grams.

    The input should be a normalised state; :func:`char_ngrams` applies its own
    casefold/strip as in the existing LSH implementation.  The empty text maps
    to the maximum value in every permutation, which matches an empty set.
    """
    grams = char_ngrams(text, ngram)
    a, b = _coeffs(num_perm, seed)
    if not grams:
        return tuple([_MOD] * num_perm)
    hashes = [_ngram_hash31(g) for g in grams]
    if _np is not None:
        aa = _np.asarray(a, dtype=_np.uint64)
        bb = _np.asarray(b, dtype=_np.uint64)
        sig = _np.full(num_perm, _MOD, dtype=_np.uint64)
        h = _np.asarray(hashes, dtype=_np.uint64)
        for start in range(0, len(h), 2048):
            block = h[start:start + 2048]
            vals = (block[:, None] * aa[None, :] + bb[None, :]) % _MOD
            sig = _np.minimum(sig, vals.min(axis=0))
        return tuple(int(v) for v in sig)
    # Pure Python fallback for minimal installs.
    sig_list = [_MOD] * num_perm
    for hval in hashes:
        for i in range(num_perm):
            val = (a[i] * hval + b[i]) % _MOD
            if val < sig_list[i]:
                sig_list[i] = val
    return tuple(sig_list)


def minhash_jaccard(left: Sequence[int], right: Sequence[int]) -> float:
    if len(left) != len(right):
        raise ValueError("MinHash signature length mismatch")
    if not left:
        return 0.0
    return sum(x == y for x, y in zip(left, right)) / len(left)


def exact_jaccard(left_text: str, right_text: str, ngram: int = NGRAM) -> float:
    left = char_ngrams(left_text, ngram)
    right = char_ngrams(right_text, ngram)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _signature_chunk(start: int, texts: Sequence[str], ngram: int, num_perm: int, seed: int):
    return [
        (start + offset, minhash_signature(text, ngram=ngram, num_perm=num_perm, seed=seed))
        for offset, text in enumerate(texts)
    ]


def _signature_chunk_global(payload: tuple[int, int, int, int, int]):
    start, end, ngram, num_perm, seed = payload
    texts = _WORKER_TEXTS or []
    return _signature_chunk(start, texts[start:end], ngram, num_perm, seed), os.getpid()


_WORKER_TEXTS: list[str] | None = None


def compute_signatures(
    texts: Sequence[str],
    *,
    workers: int = 1,
    ngram: int = NGRAM,
    num_perm: int = NUM_PERM,
    seed: int = SEED,
    progress: bool = False,
) -> tuple[list[tuple[int, ...]], list[int], float]:
    """Compute signatures in parallel; returns ``(signatures, worker_pids, seconds)``."""
    total = len(texts)
    started = time.time()
    if total == 0:
        return [], [], 0.0
    workers = max(1, min(int(workers), total))
    signatures: list[tuple[int, ...] | None] = [None] * total
    pids: set[int] = set()
    if workers <= 1:
        chunk_size = max(1, min(256, total))
        for start in range(0, total, chunk_size):
            for index, sig in _signature_chunk(
                start, texts[start:start + chunk_size], ngram, num_perm, seed
            ):
                signatures[index] = sig
        pids.add(os.getpid())
        return [sig for sig in signatures if sig is not None], sorted(pids), time.time() - started

    context = multiprocessing.get_context("fork")
    global _WORKER_TEXTS
    _WORKER_TEXTS = list(texts)
    chunk_size = max(1, min(256, math.ceil(total / (workers * 4))))
    payloads = [
        (start, min(total, start + chunk_size), ngram, num_perm, seed)
        for start in range(0, total, chunk_size)
    ]
    try:
        with context.Pool(processes=workers) as pool:
            for result, pid in pool.imap_unordered(_signature_chunk_global, payloads):
                pids.add(pid)
                for index, sig in result:
                    signatures[index] = sig
    finally:
        _WORKER_TEXTS = None
    missing = sum(1 for sig in signatures if sig is None)
    if missing:
        raise GateError(f"MinHash signature computation missed {missing} states")
    if progress:
        print(
            f"minhash: {total} states in {time.time() - started:.1f}s with {workers} worker(s)",
            file=sys.stderr,
            flush=True,
        )
    return [sig for sig in signatures if sig is not None], sorted(pids), time.time() - started


@dataclass
class NearDupResult:
    candidate_pairs: int = 0
    confirmed_pairs: int = 0
    false_positive_pairs: int = 0
    candidate_unique_benchmark_states: int = 0
    matches: list[dict[str, Any]] = field(default_factory=list)
    false_positives: list[dict[str, Any]] = field(default_factory=list)
    max_false_positive_estimate: float = 0.0
    workers: int = 1
    pids: list[int] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "candidate_pairs": self.candidate_pairs,
            "confirmed_pairs": self.confirmed_pairs,
            "false_positive_pairs": self.false_positive_pairs,
            "candidate_unique_benchmark_states": self.candidate_unique_benchmark_states,
            "false_positive_rate": (
                self.false_positive_pairs / self.candidate_pairs
                if self.candidate_pairs
                else 0.0
            ),
            "workers": self.workers,
            "worker_pids": self.pids,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }


def near_dup_scan(
    benchmark_states: dict[str, str],
    corpus_states: dict[str, str],
    *,
    workers: int = 1,
    ngram: int = NGRAM,
    num_perm: int = NUM_PERM,
    bands: int = BANDS,
    seed: int = SEED,
    threshold: float = NEAR_DUP_THRESHOLD,
    max_examples: int = 200,
    progress: bool = False,
) -> NearDupResult:
    """Find exact-confirmed near-duplicate pairs from MinHash LSH candidates.

    ``benchmark_states`` and ``corpus_states`` map state keys to normalised
    state text.  Equal state keys are handled by the exact gate and are not
    counted here.  Every candidate pair that fails exact Jaccard is a recorded
    false positive.
    """
    started = time.time()
    result = NearDupResult(workers=workers)
    corpus_keys = sorted(corpus_states)
    if not benchmark_states or not corpus_states:
        result.elapsed_seconds = time.time() - started
        return result

    corpus_texts = [corpus_states[key] for key in corpus_keys]
    corpus_sigs, corpus_pids, _ = compute_signatures(
        corpus_texts,
        workers=workers,
        ngram=ngram,
        num_perm=num_perm,
        seed=seed,
        progress=progress,
    )
    bench_keys = sorted(benchmark_states)
    bench_texts = [benchmark_states[key] for key in bench_keys]
    bench_sigs, bench_pids, _ = compute_signatures(
        bench_texts,
        workers=workers,
        ngram=ngram,
        num_perm=num_perm,
        seed=seed,
        progress=progress,
    )
    result.pids = sorted(set(corpus_pids) | set(bench_pids))

    index = LSHIndex(num_perm=num_perm, bands=bands, seed=seed)
    for position, sig in enumerate(corpus_sigs):
        index.insert(position, sig)

    candidates: set[tuple[int, int]] = set()
    bench_candidate_states: set[int] = set()
    for bpos, bsig in enumerate(bench_sigs):
        for cpos in index.query(bsig):
            if bench_keys[bpos] == corpus_keys[cpos]:
                continue
            candidates.add((bpos, cpos))
            bench_candidate_states.add(bpos)
    result.candidate_pairs = len(candidates)
    result.candidate_unique_benchmark_states = len(bench_candidate_states)

    pairs = [
        (
            bench_keys[bpos],
            bench_texts[bpos],
            bench_sigs[bpos],
            corpus_keys[cpos],
            corpus_texts[cpos],
            corpus_sigs[cpos],
        )
        for bpos, cpos in sorted(candidates)
    ]
    confirmed, false_pos, max_est = confirm_candidate_pairs(
        pairs,
        ngram=ngram,
        threshold=threshold,
        max_examples=max(len(pairs), max_examples),
    )
    result.matches = confirmed[:max_examples]
    result.false_positives = false_pos[:max_examples]
    result.confirmed_pairs = len(confirmed)
    result.false_positive_pairs = len(false_pos)
    result.max_false_positive_estimate = max_est
    result.elapsed_seconds = time.time() - started
    return result


def confirm_candidate_pairs(
    pairs: Sequence[tuple[str, str, Sequence[int], str, str, Sequence[int]]],
    *,
    ngram: int = NGRAM,
    threshold: float = NEAR_DUP_THRESHOLD,
    max_examples: int = 200,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Confirm MinHash-LSH candidate pairs with exact character Jaccard.

    Each tuple is ``(benchmark_key, benchmark_text, benchmark_signature,
    corpus_key, corpus_text, corpus_signature)``.  Returns ``(confirmed,
    false_positives, max_false_positive_estimate)``.  The lists are capped at
    ``max_examples``; callers that need exact totals should inspect lengths when
    the input is below the cap (as the gate does with its larger cap).
    """
    gram_cache: dict[tuple[str, str], set[str]] = {}

    def grams(which: str, key: str, text: str) -> set[str]:
        cache_key = (which, key)
        found = gram_cache.get(cache_key)
        if found is None:
            found = char_ngrams(text, ngram)
            gram_cache[cache_key] = found
        return found

    confirmed: list[dict[str, Any]] = []
    false_positives: list[dict[str, Any]] = []
    max_false = 0.0
    for bkey, btext, bsig, ckey, ctext, csig in pairs:
        bgrams = grams("bench", bkey, btext)
        cgrams = grams("corpus", ckey, ctext)
        exact = len(bgrams & cgrams) / len(bgrams | cgrams) if bgrams and cgrams else 0.0
        estimate = minhash_jaccard(bsig, csig)
        entry = {
            "benchmark_state_key": bkey,
            "corpus_state_key": ckey,
            "exact_jaccard": round(exact, 6),
            "minhash_estimate": round(estimate, 6),
        }
        if exact >= threshold:
            if len(confirmed) < max_examples:
                confirmed.append(entry)
        else:
            max_false = max(max_false, estimate)
            if len(false_positives) < max_examples:
                false_positives.append(entry)
    return confirmed, false_positives, max_false


# ---------------------------------------------------------------------------
# Corpus indexing and gate


@dataclass
class ExactEntry:
    item_id: str
    source: str
    group: str | None
    question_digest: str
    label: str


@dataclass
class CorpusIndex:
    entries_by_state: dict[str, list[ExactEntry]] = field(default_factory=dict)
    ids: set[str] = field(default_factory=set)
    states: dict[str, str] = field(default_factory=dict)
    rows_seen: int = 0
    source_groups: set[tuple[str, str]] = field(default_factory=set)

    def add(
        self,
        *,
        item_id: str,
        state: str,
        source: str = "",
        group: str | None = None,
        question: dict[str, Any] | None = None,
        label: Any = None,
        state_key_override: str | None = None,
        question_digest_override: str | None = None,
    ) -> None:
        norm = normalise_state(state)
        skey = state_key_override or state_key(norm)
        self.rows_seen += 1
        self.ids.add(str(item_id))
        if norm:
            self.states.setdefault(skey, norm)
        if source or group:
            if group:
                self.source_groups.add((str(source), str(group)))
        self.entries_by_state.setdefault(skey, []).append(
            ExactEntry(
                item_id=str(item_id),
                source=str(source or ""),
                group=str(group) if group else None,
                question_digest=question_digest_override or question_digest(question),
                label=label_text(label),
            )
        )

    def merge(self, other: "CorpusIndex") -> None:
        self.rows_seen += other.rows_seen
        self.ids.update(other.ids)
        self.source_groups.update(other.source_groups)
        for key, value in other.states.items():
            self.states.setdefault(key, value)
        for key, entries in other.entries_by_state.items():
            self.entries_by_state.setdefault(key, []).extend(entries)

    def dedupe_by_id(self) -> None:
        """Collapse prompt-plan rows that repeat the same row id per option."""
        seen: set[str] = set()
        unique_entries: dict[str, list[ExactEntry]] = {}
        unique_states: dict[str, str] = {}
        for key, entries in self.entries_by_state.items():
            for entry in entries:
                if entry.item_id in seen:
                    continue
                seen.add(entry.item_id)
                unique_entries.setdefault(key, []).append(entry)
                if "text" not in unique_states and key in self.states:
                    unique_states[key] = self.states[key]
        self.entries_by_state = unique_entries
        self.states = unique_states
        self.ids = set(seen)
        self.rows_seen = len(seen)


def row_to_gate_record(row: dict[str, Any]) -> dict[str, Any]:
    """Normalise a TypedQuestion row or a prompt-plan row for the gate."""
    if "id" in row and "state" in row:
        return {
            "id": str(row["id"]),
            "state": str(row["state"]),
            "source": str(row.get("source", "")),
            "group": row.get("group"),
            "question": row.get("question") or {},
            "label": row.get("label"),
            "kind": "typed",
        }
    if "row_id" in row:
        row_id = str(row["row_id"])
        item_id = row_id.split(":", 1)[-1] if ":" in row_id else row_id
        state = row.get("state")
        return {
            "id": item_id,
            "state": str(state) if state is not None else "",
            "source": str(row.get("source", "")),
            "group": row.get("group"),
            "question": row.get("question") or {},
            "label": row.get("label"),
            "state_key_hint": row.get("state_key"),
            "kind": "plan",
        }
    raise GateError(f"unrecognised gate row shape: keys={sorted(row)[:12]}")


def build_corpus_index_from_path(
    path: Path,
    *,
    exclude_ids: set[str] | None = None,
    workers: int = 1,
    dedupe_ids: bool = False,
    progress: bool = False,
) -> tuple[CorpusIndex, list[int], float]:
    """Build a gate index from a JSONL file, using byte-shard workers if large."""
    path = Path(path)
    if not path.is_file():
        raise GateError(f"corpus file is missing: {path}")
    started = time.time()
    exclude_ids = exclude_ids or set()
    index = CorpusIndex()
    pids: list[int] = []
    if workers <= 1 or path.stat().st_size < 2_000_000:
        for row in iter_jsonl(path):
            record = row_to_gate_record(row)
            if record["id"] in exclude_ids:
                continue
            index.add(
                item_id=record["id"],
                state=record["state"],
                source=record["source"],
                group=record.get("group"),
                question=record.get("question"),
                label=record.get("label"),
                state_key_override=record.get("state_key_hint") or None,
            )
        pids.append(os.getpid())
        if dedupe_ids:
            index.dedupe_by_id()
    else:
        size = path.stat().st_size
        bounds = _byte_shards(path, workers)
        global _CORPUS_WORK
        _CORPUS_WORK = (str(path), bounds, sorted(exclude_ids))
        context = multiprocessing.get_context("fork")
        with context.Pool(processes=min(workers, len(bounds))) as pool:
            for part, pid in pool.imap(_corpus_shard_worker, range(len(bounds))):
                pids.append(pid)
                index.merge(part)
    if dedupe_ids:
        index.dedupe_by_id()
    if progress:
        print(
            f"corpus: {index.rows_seen} rows, {len(index.states)} distinct states in "
            f"{time.time() - started:.1f}s",
            file=sys.stderr,
            flush=True,
        )
    return index, sorted(set(pids)), time.time() - started


_CORPUS_WORK: tuple[str, list[tuple[int, int]], list[str]] | None = None


def _byte_shards(path: Path, workers: int) -> list[tuple[int, int]]:
    size = path.stat().st_size
    if size == 0:
        return [(0, 0)]
    workers = max(1, min(int(workers), 4096))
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


def _corpus_shard_worker(shard_idx: int):
    assert _CORPUS_WORK is not None
    path_str, bounds, exclude = _CORPUS_WORK
    exclude_set = set(exclude)
    start, end = bounds[shard_idx]
    index = CorpusIndex()
    with open(path_str, "rb") as handle:
        handle.seek(start)
        if start:
            # bounds were snapped to line starts; seek is exact
            pass
        while handle.tell() < end:
            line = handle.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GateError(f"{path_str}: invalid JSON in shard: {exc}") from exc
            record = row_to_gate_record(row)
            if record["id"] in exclude_set:
                continue
            index.add(
                item_id=record["id"],
                state=record["state"],
                source=record["source"],
                group=record.get("group"),
                question=record.get("question"),
                label=record.get("label"),
                state_key_override=record.get("state_key_hint") or None,
            )
    return index, os.getpid()


@dataclass
class BenchmarkIndex:
    manifest_path: Path
    manifest: dict[str, Any]
    ids: set[str] = field(default_factory=set)
    state_keys: set[str] = field(default_factory=set)
    source_groups: set[tuple[str, str]] = field(default_factory=set)
    states: dict[str, str] = field(default_factory=dict)
    rows: list[dict[str, Any]] = field(default_factory=list)
    exact_entries_by_state: dict[str, list[ExactEntry]] = field(default_factory=dict)


def load_verified_manifest(path: Path) -> dict[str, Any]:
    path = Path(path)
    verify_sha256_sidecar(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise GateError(f"{path}: manifest is not a JSON object")
    if payload.get("schema") != MANIFEST_SCHEMA:
        raise GateError(
            f"{path}: schema {payload.get('schema')!r} != {MANIFEST_SCHEMA!r}"
        )
    if payload.get("immutable") is not True:
        raise GateError(f"{path}: manifest does not declare immutable=true")
    gate = payload.get("gate") or {}
    if gate.get("policy") != "hard-zero-cluster-exclusion":
        raise GateError(f"{path}: missing fail-closed gate policy")
    if not gate.get("fail_closed") is True:
        raise GateError(f"{path}: gate.fail_closed must be true")
    if not isinstance(gate.get("excluded_ids", gate.get("ids")), list):
        raise GateError(f"{path}: gate.excluded_ids must be a list")
    for key in ("state_keys", "source_groups"):
        if not isinstance(gate.get(key), list):
            raise GateError(f"{path}: gate.{key} must be a list")
    return payload


def _resolve_artifact(manifest_path: Path, manifest: dict[str, Any], artifact_override: Path | None) -> Path | None:
    if artifact_override is not None:
        return Path(artifact_override)
    artifact = manifest.get("artifact") or {}
    rel = artifact.get("path")
    if not rel:
        return None
    candidate = (manifest_path.parent / str(rel)).resolve()
    if candidate.is_file():
        return candidate
    return None


def load_benchmark_index(
    manifest_path: Path,
    *,
    artifact_override: Path | None = None,
    require_artifact: bool = True,
) -> BenchmarkIndex:
    manifest_path = Path(manifest_path)
    manifest = load_verified_manifest(manifest_path)
    gate = manifest["gate"]
    index = BenchmarkIndex(manifest_path=manifest_path, manifest=manifest)
    index.ids = {str(v) for v in gate.get("excluded_ids", gate.get("ids", []))}
    index.state_keys = {str(v) for v in gate["state_keys"]}
    index.source_groups = {
        tuple(str(v).split("\x00", 1)) for v in gate["source_groups"] if "\x00" in str(v)
    }

    artifact_path = _resolve_artifact(manifest_path, manifest, artifact_override)
    artifact_meta = manifest.get("artifact") or {}
    if artifact_path is None:
        if require_artifact:
            raise GateError(
                f"{manifest_path}: artifact {artifact_meta.get('path')!r} is not present "
                "beside the manifest; supply --artifact or materialize it from storage"
            )
        return index
    if not artifact_path.is_file():
        raise GateError(f"benchmark artifact is missing: {artifact_path}")
    expected_sha = artifact_meta.get("sha256")
    if not expected_sha:
        raise GateError(f"{manifest_path}: manifest does not pin artifact sha256")
    actual_sha = sha256_file(artifact_path)
    if actual_sha != expected_sha:
        raise GateError(
            f"benchmark artifact sha256 mismatch: manifest {expected_sha}, file {actual_sha}"
        )
    if artifact_meta.get("bytes") is not None and artifact_path.stat().st_size != int(artifact_meta["bytes"]):
        raise GateError("benchmark artifact byte size does not match manifest")
    for row in iter_jsonl(artifact_path):
        record = row_to_gate_record(row)
        index.rows.append(record)
        norm = normalise_state(record["state"])
        skey = state_key(norm)
        index.states.setdefault(skey, norm)
        # Cluster exclusion keys come from the manifest only: Public Bench 1
        # intentionally has an empty source-group list, while Krino Bench 1
        # lists every selected whole cluster.
        index.exact_entries_by_state.setdefault(skey, []).append(
            ExactEntry(
                item_id=record["id"],
                source=record["source"],
                group=record.get("group"),
                question_digest=question_digest(record.get("question")),
                label=label_text(record.get("label")),
            )
        )
    if index.states and set(index.states) - index.state_keys:
        # The manifest is immutable; its state set must describe the artifact.
        extra = sorted(set(index.states) - index.state_keys)[:3]
        raise GateError(f"manifest state_keys omit artifact states: {extra}")
    return index


def _match_benchmark_entries(
    bench_entries: Iterable[ExactEntry],
    corpus_entries: Iterable[ExactEntry],
) -> list[tuple[ExactEntry, ExactEntry, str]]:
    result = []
    for b in bench_entries:
        for c in corpus_entries:
            if b.question_digest == c.question_digest:
                kind = "identical" if b.label == c.label else "label_conflict"
            else:
                kind = "state_repeat"
            result.append((b, c, kind))
    return result


def run_overlap_gate(
    benchmark: BenchmarkIndex,
    corpus: CorpusIndex,
    *,
    workers: int = 1,
    near_dup: bool = True,
    threshold: float = NEAR_DUP_THRESHOLD,
    ngram: int = NGRAM,
    num_perm: int = NUM_PERM,
    bands: int = BANDS,
    seed: int = SEED,
    max_matches: int = 20000,
    progress: bool = False,
    corpus_label: str = "corpus",
) -> dict[str, Any]:
    """Run exact, cluster-sibling and near-duplicate checks against one index."""
    started = time.time()
    bench_state_to_rows: dict[str, list[ExactEntry]] = benchmark.exact_entries_by_state
    if not bench_state_to_rows:
        bench_state_to_rows = {}
        for key, entries in corpus.entries_by_state.items():
            # First call after a manifest-only load; prefer artifact rows when present.
            pass
        # Reconstruct benchmark states from manifest state keys only when texts absent.
    # If artifact was loaded, exact entries exist.  Otherwise construct minimal
    # entries using manifest state keys and ids from the manifest.
    if not benchmark.rows:
        gate = benchmark.manifest["gate"]
        state_keys = list(gate["state_keys"])
        # Manifest without artifact cannot classify question/label; exact state
        # and id checks still work, near-dup fails closed if required.
        for key in state_keys:
            benchmark.state_keys.add(key)
        benchmark.exact_entries_by_state = {}
        bench_state_to_rows = {}

    exact_matches: list[dict[str, Any]] = []
    exact_counts = collections.Counter()
    exact_state_ids: set[str] = set()
    exact_corpus_ids: set[str] = set()

    # Prefer entries from the artifact; if absent, compare state key sets directly.
    if bench_state_to_rows:
        for skey, bentries in bench_state_to_rows.items():
            centries = corpus.entries_by_state.get(skey)
            if not centries:
                continue
            for b, c, kind in _match_benchmark_entries(bentries, centries):
                exact_counts[kind] += 1
                exact_state_ids.add(b.item_id)
                exact_corpus_ids.add(c.item_id)
                if len(exact_matches) < max_matches:
                    exact_matches.append(
                        {
                            "benchmark_id": b.item_id,
                            "corpus_id": c.item_id,
                            "kind": kind,
                            "state_key": skey,
                            "benchmark_source": b.source,
                            "corpus_source": c.source,
                        }
                    )
        exact_state_match_count = len(exact_state_ids)
    else:
        hits = sorted(benchmark.state_keys & set(corpus.entries_by_state))
        exact_state_match_count = len(hits)
        for skey in hits[:max_matches]:
            centries = corpus.entries_by_state.get(skey) or []
            exact_matches.append(
                {
                    "benchmark_state_key": skey,
                    "kind": "state_match",
                    "corpus_ids": [e.item_id for e in centries[:5]],
                    "corpus_source": centries[0].source if centries else "",
                }
            )
        for skey in hits:
            for c in corpus.entries_by_state.get(skey, []):
                exact_corpus_ids.add(c.item_id)

    id_hits = sorted(benchmark.ids & corpus.ids)
    cluster_hits: list[dict[str, Any]] = []
    cluster_hit_count = 0
    for (source, group), _ in sorted(
        ((key, None) for key in benchmark.source_groups)
    ):
        if (source, group) in corpus.source_groups:
            cluster_hit_count += 1
            if len(cluster_hits) < max_matches:
                cluster_hits.append({"source": source, "group": group})

    near = None
    near_skipped_reason = None
    if near_dup:
        if not benchmark.states:
            near_skipped_reason = "benchmark_artifact_missing_no_state_text"
        elif not corpus.states and corpus.rows_seen:
            near_skipped_reason = "corpus_has_no_state_text"
        else:
            corpus_states = corpus.states
            near = near_dup_scan(
                benchmark.states,
                corpus_states,
                workers=workers,
                ngram=ngram,
                num_perm=num_perm,
                bands=bands,
                seed=seed,
                threshold=threshold,
                progress=progress,
            )

    exact_zero = (
        exact_state_match_count == 0
        and len(id_hits) == 0
        and cluster_hit_count == 0
    )
    near_zero = (near is not None and near.confirmed_pairs == 0) if near_dup else True
    reasons: list[str] = []
    if exact_state_match_count:
        reasons.append(f"exact_state_matches={exact_state_match_count}")
    if id_hits:
        reasons.append(f"id_matches={len(id_hits)}")
    if cluster_hit_count:
        reasons.append(f"cluster_source_group_hits={cluster_hit_count}")
    if near_dup and near is None:
        reasons.append(f"near_dup_not_verifiable:{near_skipped_reason}")
    elif near is not None and near.confirmed_pairs:
        reasons.append(f"near_dup_confirmed={near.confirmed_pairs}")
    passed = exact_zero and near_zero and not (
        near_dup and near is None
    )
    if near_dup and near is None and not near_skipped_reason:
        near_skipped_reason = "not_run"
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "benchmark": benchmark.manifest.get("name"),
        "benchmark_manifest": str(benchmark.manifest_path),
        "corpus_label": corpus_label,
        "parameters": {
            "normalization": "Unicode NFC, casefold, [\\W_]+ -> single space, strip",
            "ngram": ngram,
            "num_perm": num_perm,
            "bands": bands,
            "seed": seed,
            "near_dup_threshold": threshold,
            "exact_policy": "hard-zero",
            "confirmation": "exact character 5-gram Jaccard >= threshold",
            "minhash": "CRC32 31-bit MinHash, vectorised; non-identical to legacy data.lsh estimator",
        },
        "counts": {
            "benchmark_items": len(benchmark.ids or benchmark.rows),
            "benchmark_unique_states": len(benchmark.state_keys or benchmark.states),
            "corpus_rows": corpus.rows_seen,
            "corpus_unique_states": len(corpus.states),
            "exact_state_matches": exact_state_match_count,
            "exact_match_pairs": sum(exact_counts.values()),
            "exact_identical": exact_counts.get("identical", 0),
            "exact_label_conflicts": exact_counts.get("label_conflict", 0),
            "exact_state_repeats": exact_counts.get("state_repeat", 0),
            "id_matches": len(id_hits),
            "cluster_source_group_hits": cluster_hit_count,
        },
        "exact_matches": exact_matches,
        "id_match_ids": id_hits[:max_matches],
        "cluster_source_group_hits": cluster_hits,
        "near_duplicates": near.as_dict() if near is not None else {
            "skipped": True,
            "reason": near_skipped_reason or "disabled",
        },
        "near_duplicate_matches": near.matches if near is not None else [],
        "near_duplicate_false_positives": near.false_positives if near is not None else [],
        "gate": {
            "passed": passed,
            "exact_zero": exact_zero,
            "near_dup_zero": near_zero,
            "fail_closed": True,
            "policy": "hard-zero-cluster-exclusion",
            "reasons": reasons,
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }
    return report


def exclude_benchmark_items(
    items: Sequence[Any],
    *,
    manifest_paths: Sequence[Path],
    id_of=lambda item: str(getattr(item, "id", "")),
    state_of=lambda item: str(getattr(item, "state", "")),
    source_of=lambda item: str(getattr(item, "source", "")),
    group_of=lambda item: getattr(item, "group", None),
) -> tuple[list[Any], dict[str, Any]]:
    """Drop rows that belong to a benchmark cluster; fail closed on bad input.

    This is the explicit hook for future train-plan builders.  It enforces the
    manifest's id, normalized-state and source/group cluster membership.  The
    caller still runs :func:`run_overlap_gate` (or
    ``scripts/check_benchmark_gate.py``) to exercise the MinHash near-duplicate
    gate on datasets that are not already covered by a benchmark cluster.
    """
    if not manifest_paths:
        raise GateError("no benchmark manifests supplied; refusing to build a training plan")
    indexes: list[BenchmarkIndex] = []
    for path in manifest_paths:
        indexes.append(load_benchmark_index(path, require_artifact=False))
    dropped_ids: list[str] = []
    dropped_states: list[str] = []
    dropped_groups: list[str] = []
    kept: list[Any] = []
    ids = set().union(*(idx.ids for idx in indexes))
    state_keys = set().union(*(idx.state_keys for idx in indexes))
    groups = set().union(*(idx.source_groups for idx in indexes))
    for item in items:
        item_id = id_of(item)
        skey = state_key(state_of(item))
        source = source_of(item)
        group = group_of(item)
        reason = None
        if item_id in ids:
            reason = "id"
            dropped_ids.append(item_id)
        elif skey in state_keys:
            reason = "state_key"
            dropped_states.append(item_id)
        elif group and (source, str(group)) in groups:
            reason = "source_group"
            dropped_groups.append(item_id)
        if reason is None:
            kept.append(item)
    return kept, {
        "items_in": len(items),
        "items_kept": len(kept),
        "dropped": len(items) - len(kept),
        "dropped_by_id": len(dropped_ids),
        "dropped_by_state": len(dropped_states),
        "dropped_by_source_group": len(dropped_groups),
        "dropped_ids_sample": dropped_ids[:50],
        "manifests": [str(p) for p in manifest_paths],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--artifact", type=Path, default=None,
                        help="override artifact path (single manifest)")
    parser.add_argument("--corpus", type=Path, default=None,
                        help="TypedQuestion JSONL training population")
    parser.add_argument("--plan", type=Path, default=None,
                        help="prompt-plan JSONL (id/state_key/source/group gate)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=NEAR_DUP_THRESHOLD)
    parser.add_argument("--ngram", type=int, default=NGRAM)
    parser.add_argument("--num-perm", type=int, default=NUM_PERM)
    parser.add_argument("--bands", type=int, default=BANDS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--skip-near-dup", action="store_true")
    parser.add_argument("--subtract-manifest-ids", action="store_true",
                        help="drop manifest ids from the population before the gate")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--max-matches", type=int, default=20000)
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args(argv)
    if (args.corpus is None) == (args.plan is None):
        parser.error("supply exactly one of --corpus or --plan")
    if len(args.manifest) > 1 and args.artifact is not None:
        parser.error("--artifact override supports one manifest only")

    indexes = [
        load_benchmark_index(path, artifact_override=args.artifact if len(args.manifest) == 1 else None)
        for path in args.manifest
    ]
    exclude_ids: set[str] = set()
    if args.subtract_manifest_ids:
        exclude_ids = set().union(*(idx.ids for idx in indexes))
    population = args.corpus or args.plan
    corpus, pids, read_seconds = build_corpus_index_from_path(
        population,
        exclude_ids=exclude_ids,
        workers=args.workers,
        dedupe_ids=args.plan is not None,
        progress=args.progress,
    )
    reports = []
    all_passed = True
    for index in indexes:
        report = run_overlap_gate(
            index,
            corpus,
            workers=args.workers,
            near_dup=not args.skip_near_dup,
            threshold=args.threshold,
            max_matches=args.max_matches,
            ngram=args.ngram,
            num_perm=args.num_perm,
            bands=args.bands,
            seed=args.seed,
            progress=args.progress,
            corpus_label=str(population),
        )
        report["population_read"] = {
            "path": str(population),
            "rows_indexed": corpus.rows_seen,
            "excluded_ids_before_gate": len(exclude_ids),
            "workers": len(pids),
            "worker_pids": pids,
            "read_seconds": round(read_seconds, 3),
        }
        reports.append(report)
        all_passed = all_passed and report["gate"]["passed"]
    payload = {
        "schema": "krino-overlap-gate-run/v1",
        "all_passed": all_passed,
        "reports": reports,
    }
    text = canonical_json(payload)
    if args.json_out:
        write_atomic(args.json_out, text.encode("utf-8"))
    print(text, end="")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
