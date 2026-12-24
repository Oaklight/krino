"""Independent, fail-closed leakage gate for the final V3 rows.

Canonical V2 failed its own leakage audit.  The root causes were: splits taken
from legacy assignments instead of a global cluster hash; public benchmark
test and validation material in training and scored sets; JevBench shingle
overlaps nobody adjudicated; STS-B ``stsb-test-*`` zero-label sentinels scored
as real rows; and no CI gate that refuses a dirty set.  This module re-checks
the *final* rows, whatever produced them, so a producer's own screening is
never the only line of defence.

Input is ``krino.v3.leakage_rows/1`` JSONL, one row per record::

    row_id, pool (train|eval|abstention|external), batch (train rows),
    split, cluster_id, source_id, source_family, origin_split, label, text

Optional: ``state_sha256`` (cross-checked against this module's own
normalization; a mismatch refuses the file) and ``item_sha256`` (the producer's
full-item hash, matched against the protected item list).

Checks, all required, all fail-closed (an empty reference or an empty pool is
a failure, never a pass):

``provenance``       train rows come from a non-benchmark source family and an
                     origin split of ``train`` or ``n/a``
``split_disjoint``   every cluster sits in exactly one split and one pool; no
                     row id is in two pools; non-train pools are never ``train``
``exact_overlap``    no normalized-text match between train and any other pool,
                     and none inside a pool
``near_duplicate``   no train row at or above the Jaccard threshold of any other
                     pool's row (prefix filtering: exact recall, no sampling)
``jevbench_overlap`` no row matches a JevBench reference by normalized state,
                     and no row shares ``k`` word shingles with one unless the
                     pair carries an ``adjudicated_clear`` ledger entry with an
                     evidence hash.  A normalized match is never adjudicable.
``stsb_sentinels``   no ``stsb-test-*`` row, whatever ``source_family`` says
``protected_hashes`` no row matches the protected hash list, and the list is
                     not empty

Criteria can only be tightened.  ``resolve_criteria`` refuses a looser value
rather than recording it, and ``verify_report`` re-derives PASS from the
checks so a report cannot claim a result its checks do not support.

Standard library only.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model.evaluation.v3_batch.common import (
    V3BatchError,
    family_hits,
    normalize_family,
    sha256_bytes,
    sha256_json,
)

SCHEMA_ROWS = "krino.v3.leakage_rows/1"
SCHEMA_GATE = "krino.v3.leakage_gate/1"
POOLS = ("train", "eval", "abstention", "external")
NON_TRAIN = ("eval", "abstention", "external")
REQUIRED_CHECKS = (
    "provenance",
    "split_disjoint",
    "exact_overlap",
    "near_duplicate",
    "jevbench_overlap",
    "stsb_sentinels",
    "protected_hashes",
)
CRITERIA_FLOOR: dict[str, float] = {
    "near_jaccard": 0.7,
    "near_shingle_chars": 5,
    "jevbench_shared_shingles": 3,
    "jevbench_shingle_words": 8,
}
TRAIN_ORIGIN_SPLITS = frozenset({"train", "n/a"})
_STSB_ID = re.compile(r"^(stsb|sts[-_]b)[-_](test|validation|val|dev)", re.IGNORECASE)
_STSB_TEST_ID = re.compile(r"^(stsb|sts[-_]b)[-_]test", re.IGNORECASE)


class CriteriaRelaxedError(V3BatchError):
    """A criterion is looser than the floor, or not a known criterion."""


class LeakageInputError(V3BatchError):
    """The leakage rows file is malformed."""


def resolve_criteria(overrides: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Floor criteria with any tightening applied; looser values are refused."""
    out = dict(CRITERIA_FLOOR)
    for key, value in (overrides or {}).items():
        if key not in CRITERIA_FLOOR:
            raise CriteriaRelaxedError(f"unknown criterion {key!r}")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise CriteriaRelaxedError(f"criterion {key} must be a number")
        floor = CRITERIA_FLOOR[key]
        if key in ("near_jaccard", "jevbench_shared_shingles"):
            if not 0 < value <= floor:
                raise CriteriaRelaxedError(
                    f"{key}={value} is looser than the floor {floor}: criteria can only tighten"
                )
        elif value != floor:
            raise CriteriaRelaxedError(f"{key} is fixed at {floor}")
        out[key] = value
    return out


def normalize_state(text: str) -> str:
    """NFC, casefold, non-word characters to space, whitespace collapsed."""
    folded = unicodedata.normalize("NFC", str(text)).casefold()
    return " ".join(re.sub(r"\W+", " ", folded).split())


def norm_sha256(text: str) -> str:
    return sha256_bytes(normalize_state(text).encode("utf-8"))


def char_shingles(normalized: str, n: int) -> frozenset[str]:
    """Character n-grams of the normalized text (the unit V2's audit used)."""
    if len(normalized) <= n:
        return frozenset({normalized}) if normalized else frozenset()
    return frozenset(normalized[i : i + n] for i in range(len(normalized) - n + 1))


def shingles(normalized: str, n: int) -> frozenset[str]:
    words = normalized.split()
    if not words:
        return frozenset()
    if len(words) <= n:
        return frozenset({" ".join(words)})
    return frozenset(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))


@dataclass(frozen=True)
class LRow:
    row_id: str
    pool: str
    batch: str
    split: str
    cluster_id: str
    source_id: str
    source_family: str
    origin_split: str
    label: str
    text: str
    norm: str
    norm_hash: str
    item_sha256: str = ""
    train_only: bool = False


def parse_rows(lines: Iterable[str]) -> list[LRow]:
    rows: list[LRow] = []
    errs: list[str] = []
    seen: set[tuple[str, str]] = set()
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            errs.append(f"line {number}: invalid JSON: {exc}")
            continue
        missing = [
            k
            for k in ("row_id", "pool", "split", "text")
            if not isinstance(rec.get(k), str)
        ]
        if missing:
            errs.append(f"line {number}: missing or non-string {missing}")
            continue
        if rec["pool"] not in POOLS:
            errs.append(f"line {number}: pool {rec['pool']!r} not in {list(POOLS)}")
            continue
        key = (rec["pool"], rec["row_id"])
        if key in seen:
            errs.append(f"line {number}: duplicate row {key}")
            continue
        seen.add(key)
        train_only = rec.get("train_only", False)
        if not isinstance(train_only, bool):
            errs.append(f"line {number}: train_only must be a boolean")
            continue
        norm = normalize_state(rec["text"])
        state_hash = sha256_bytes(norm.encode("utf-8"))
        claimed = rec.get("state_sha256")
        if claimed is not None and claimed != state_hash:
            errs.append(
                f"line {number}: state_sha256 {str(claimed)[:12]} disagrees with the "
                f"recomputed {state_hash[:12]}: the normalizations differ"
            )
            continue
        rows.append(
            LRow(
                row_id=rec["row_id"],
                pool=rec["pool"],
                batch=str(rec.get("batch") or ""),
                split=rec["split"],
                cluster_id=str(rec.get("cluster_id") or ""),
                source_id=str(rec.get("source_id") or ""),
                source_family=str(rec.get("source_family") or ""),
                origin_split=str(rec.get("origin_split") or ""),
                label=json.dumps(rec.get("label"), sort_keys=True),
                text=rec["text"],
                norm=norm,
                norm_hash=state_hash,
                item_sha256=str(rec.get("item_sha256") or ""),
                train_only=train_only,
            )
        )
    if errs:
        raise LeakageInputError(f"{len(errs)} problem(s): " + "; ".join(errs[:10]))
    return rows


def load_rows(path: str | Path) -> list[LRow]:
    with Path(path).open(encoding="utf-8") as handle:
        return parse_rows(handle)


def _check(
    violations: int, detail: dict[str, Any], examples: Sequence[Any]
) -> dict[str, Any]:
    return {
        "status": "pass" if violations == 0 else "fail",
        "violations": violations,
        "detail": detail,
        "examples": list(examples[:20]),
    }


def _not_run(reason: str) -> dict[str, Any]:
    return {
        "status": "fail",
        "violations": 1,
        "detail": {"reason": reason},
        "examples": [],
    }


def check_provenance(rows: Sequence[LRow], denylist: set[str]) -> dict[str, Any]:
    bad: list[str] = []
    reasons: Counter[str] = Counter()
    for r in rows:
        if r.train_only and (r.pool != "train" or r.split != "train"):
            # Marked train-only (e.g. exploratory benchmark-derived): never an eval row.
            reasons["train_only_outside_train"] += 1
            bad.append(f"{r.row_id}:train_only_outside_train")
            continue
        if r.pool != "train":
            continue
        why = []
        if not r.source_id or not r.source_family:
            why.append("missing_source")
        elif family_hits(r.source_family, denylist) or family_hits(
            r.source_id, denylist
        ):
            why.append("benchmark_family")
        if r.origin_split not in TRAIN_ORIGIN_SPLITS:
            why.append("origin_split_not_train")
        for w in why:
            reasons[w] += 1
        if why:
            bad.append(f"{r.row_id}:{'+'.join(why)}")
    return _check(len(bad), {"by_reason": dict(reasons)}, bad)


def check_split_disjoint(rows: Sequence[LRow]) -> dict[str, Any]:
    bad: list[str] = []
    reasons: Counter[str] = Counter()

    def add(reason: str, ident: str) -> None:
        reasons[reason] += 1
        bad.append(f"{reason}:{ident}")

    by_cluster: dict[str, set[str]] = defaultdict(set)
    by_cluster_pool: dict[str, set[str]] = defaultdict(set)
    pools_of_id: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if not r.cluster_id:
            add("missing_cluster", r.row_id)
        else:
            by_cluster[r.cluster_id].add(r.split)
            by_cluster_pool[r.cluster_id].add("train" if r.pool == "train" else "other")
        pools_of_id[r.row_id].add(r.pool)
        if r.pool == "train" and r.split != "train":
            add("train_pool_not_train_split", r.row_id)
        if r.pool != "train" and r.split not in ("eval", "protected_eval"):
            add("non_train_pool_in_train_split", r.row_id)
    for cluster, splits in by_cluster.items():
        if len(splits) > 1:
            add("cluster_spans_splits", cluster)
        elif len(by_cluster_pool[cluster]) > 1:
            add("cluster_spans_pools", cluster)
    for ident, pools in pools_of_id.items():
        if len(pools) > 1:
            add("row_id_in_two_pools", ident)
    return _check(
        len(bad), {"by_reason": dict(reasons), "clusters": len(by_cluster)}, bad
    )


def check_exact(rows: Sequence[LRow]) -> dict[str, Any]:
    train: dict[str, list[LRow]] = defaultdict(list)
    for r in rows:
        if r.pool == "train":
            train[r.norm_hash].append(r)
    cross: list[str] = []
    conflicts = 0
    for r in rows:
        if r.pool == "train":
            continue
        for t in train.get(r.norm_hash, ()):
            same = t.label == r.label
            conflicts += 0 if same else 1
            cross.append(
                f"{t.row_id}~{r.row_id}:{'identical' if same else 'label_conflict'}"
            )
    within: list[str] = []
    seen: dict[tuple[str, str], str] = {}
    for r in rows:
        key = (r.pool, r.norm_hash)
        if key in seen:
            within.append(f"{seen[key]}~{r.row_id}:within_{r.pool}")
        else:
            seen[key] = r.row_id
    total = len(cross) + len(within)
    return _check(
        total,
        {
            "cross_pool_pairs": len(cross),
            "label_conflicts": conflicts,
            "within_pool_pairs": len(within),
        },
        cross + within,
    )


def near_pairs(
    left: Sequence[LRow], right: Sequence[LRow], threshold: float, n_chars: int
) -> list[tuple[str, str, float]]:
    """Pairs (left, right) with char-n-gram Jaccard >= threshold, excluding normalized-equal text.

    Prefix filtering: order every set by one fixed total order; two sets with
    Jaccard >= t must share a token among the first ``len - ceil(t * len) + 1``
    of each.  Any total order is correct, so candidate generation has exact
    recall, and candidates are verified with the true Jaccard.  Only left-side
    prefixes are indexed; left sets are cached once built.
    """

    def prefix(s: frozenset[str]) -> list[str]:
        size = len(s)
        keep = size - math.ceil(threshold * size - 1e-12) + 1
        return sorted(s, key=lambda x: (hash(x), x))[:keep]

    index: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(left):
        for tok in prefix(char_shingles(r.norm, n_chars)):
            index[tok].append(i)
    out: list[tuple[str, str, float]] = []
    cache: dict[int, frozenset[str]] = {}
    for r in right:
        s = char_shingles(r.norm, n_chars)
        if not s:
            continue
        cands: set[int] = set()
        for tok in prefix(s):
            cands.update(index.get(tok, ()))
        for i in cands:
            lr = left[i]
            if lr.norm_hash == r.norm_hash:
                continue
            lset = cache.get(i)
            if lset is None:
                lset = cache[i] = char_shingles(lr.norm, n_chars)
            # Jaccard >= t needs min(|A|,|B|) / max(|A|,|B|) >= t: exact filter.
            small, big = sorted((len(lset), len(s)))
            if small < threshold * big - 1e-12:
                continue
            inter = len(lset & s)
            union = len(lset) + len(s) - inter
            if union and inter / union >= threshold:
                out.append((lr.row_id, r.row_id, round(inter / union, 4)))
    return sorted(out)


def near_pairs_reusable(
    left: Sequence[LRow],
    right: Sequence[LRow],
    threshold: float,
    n_chars: int,
    cache_path: str | Path,
    *,
    workers: int = 1,
) -> list[tuple[str, str, float]]:
    """Exact ``near_pairs`` backed by a reusable index on the right side.

    The supplied right-side rows are indexed once and reused across batches.
    The cache is keyed by every right-side row identity and by the threshold
    and shingle width; a mismatch rebuilds it atomically. Candidate filtering
    only prunes; the true Jaccard verifies every reported pair.
    """
    from model.evaluation.v3_batch.near_index import ReusableNearPairIndex

    index = ReusableNearPairIndex.load_or_build(
        cache_path, right, threshold, n_chars, workers=workers
    )
    return sorted(
        (left_row, right_row, jaccard)
        for right_row, left_row, jaccard in index.query(left)
    )


def check_near(
    rows: Sequence[LRow],
    criteria: Mapping[str, float],
    *,
    cache_path: str | Path | None = None,
    cache_pools: frozenset[str] | None = None,
) -> dict[str, Any]:
    train = [r for r in rows if r.pool == "train"]
    other = [r for r in rows if r.pool != "train"]
    threshold = criteria["near_jaccard"]
    n_chars = int(criteria["near_shingle_chars"])
    if cache_path is None:
        pairs = near_pairs(train, other, threshold, n_chars)
    elif cache_pools is None:
        pairs = near_pairs_reusable(train, other, threshold, n_chars, cache_path)
    else:
        # Cache only the stable reference pools; small batch-local pools still
        # run through the exact in-memory path. The sorted union is identical
        # to running near_pairs over all right-side rows.
        fixed = [r for r in other if r.pool in cache_pools]
        dynamic = [r for r in other if r.pool not in cache_pools]
        pairs = near_pairs_reusable(train, fixed, threshold, n_chars, cache_path)
        if dynamic:
            pairs = sorted(pairs + near_pairs(train, dynamic, threshold, n_chars))
    return _check(
        len(pairs),
        {
            "threshold": criteria["near_jaccard"],
            "shingle_chars": criteria["near_shingle_chars"],
        },
        [f"{a}~{b}:{j}" for a, b, j in pairs],
    )


def check_jevbench(
    rows: Sequence[LRow],
    reference: Sequence[tuple[str, str]],
    ledger: Mapping[str, Mapping[str, Any]],
    criteria: Mapping[str, float],
) -> dict[str, Any]:
    if not reference:
        return _not_run("empty JevBench reference: the gate would protect nothing")
    n = int(criteria["jevbench_shingle_words"])
    k = int(criteria["jevbench_shared_shingles"])
    ref_norm = {rid: normalize_state(text) for rid, text in reference}
    ref_hash = {sha256_bytes(v.encode("utf-8")): rid for rid, v in ref_norm.items()}
    index: dict[str, set[str]] = defaultdict(set)
    for rid, norm in ref_norm.items():
        for sh in shingles(norm, n):
            index[sh].add(rid)
    exact: list[str] = []
    flagged: list[str] = []
    cleared = 0
    unadjudicated: list[str] = []
    confirmed: list[str] = []
    for r in rows:
        if r.norm_hash in ref_hash:
            exact.append(f"{r.row_id}~{ref_hash[r.norm_hash]}:normalized_match")
            continue
        shared: Counter[str] = Counter()
        for sh in shingles(r.norm, n):
            for rid in index.get(sh, ()):
                shared[rid] += 1
        for rid, count in sorted(shared.items()):
            if count < k:
                continue
            key = f"{r.row_id}|{rid}"
            flagged.append(f"{key}:{count}")
            entry = ledger.get(key)
            if entry is None:
                unadjudicated.append(key)
            elif (
                entry.get("decision") == "adjudicated_clear"
                and entry.get("evidence_sha256")
                and entry.get("reviewer")
            ):
                cleared += 1
            else:
                confirmed.append(key)
    violations = len(exact) + len(unadjudicated) + len(confirmed)
    return _check(
        violations,
        {
            "normalized_matches": len(exact),
            "shingle_flagged_pairs": len(flagged),
            "adjudicated_clear": cleared,
            "unadjudicated": len(unadjudicated),
            "confirmed_or_malformed": len(confirmed),
            "min_shared_shingles": k,
            "shingle_words": n,
        },
        exact + unadjudicated + confirmed,
    )


def check_stsb(rows: Sequence[LRow]) -> dict[str, Any]:
    hits: list[str] = []
    zero_other = 0
    for r in rows:
        tokens = set(re.split(r"[^a-z0-9]+", r.source_family.lower()))
        is_stsb_family = "stsb" in tokens or {"sts", "b"} <= tokens
        if _STSB_TEST_ID.match(r.row_id) or (
            is_stsb_family and r.origin_split == "test"
        ):
            hits.append(r.row_id)
        elif _STSB_ID.match(r.row_id) and r.label in ("0", "0.0"):
            zero_other += 1
    return _check(len(hits), {"zero_label_stsb_non_test_rows_seen": zero_other}, hits)


def check_protected(
    rows: Sequence[LRow], state_hashes: set[str], item_hashes: set[str]
) -> dict[str, Any]:
    """Match rows against protected lists.  At least one list must be non-empty.

    ``state_hashes`` are compared with the recomputed hash of the normalized
    state text.  ``item_hashes`` are compared with each row's producer-supplied
    ``item_sha256`` (a hash over the full item including its label, which this
    module cannot recompute); a train-pool row without one is a violation when an
    item list is in use, because it could not be screened (reference-pool rows are
    exempt: they are the protected side).
    """
    if not state_hashes and not item_hashes:
        return _not_run("empty protected hash lists: the gate would protect nothing")
    hits: list[str] = []
    unscreened = 0
    for r in rows:
        if state_hashes and r.norm_hash in state_hashes:
            hits.append(f"{r.row_id}:{r.pool}:state")
        if item_hashes:
            if not r.item_sha256:
                # Only candidate (train) rows must be screenable; reference pools
                # are what the list protects and carry no producer item hash.
                if r.pool == "train":
                    unscreened += 1
                    hits.append(f"{r.row_id}:{r.pool}:no_item_sha256")
            elif r.item_sha256 in item_hashes:
                hits.append(f"{r.row_id}:{r.pool}:item")
    return _check(
        len(hits),
        {
            "protected_state_hashes": len(state_hashes),
            "protected_item_hashes": len(item_hashes),
            "rows_without_item_sha256": unscreened,
        },
        hits,
    )


def batch_content_sha256(pairs: Iterable[tuple[str, str]]) -> str:
    """The registry's batch hash: sha256 of canonical JSON of the sorted [row_id, hash] pairs."""
    ordered = sorted([row_id, digest] for row_id, digest in pairs)
    payload = json.dumps(
        ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return sha256_bytes(payload.encode("utf-8"))


def _train_batch_hashes(train: Sequence[LRow]) -> dict[str, str | None]:
    """Per-batch content hash recomputed from the rows; None if a row lacks ``item_sha256``."""
    by_batch: dict[str, list[LRow]] = defaultdict(list)
    for r in train:
        by_batch[r.batch].append(r)
    return {
        batch: batch_content_sha256((r.row_id, r.item_sha256) for r in rs)
        if all(r.item_sha256 for r in rs)
        else None
        for batch, rs in sorted(by_batch.items())
    }


def _digest(items: Iterable[str]) -> str:
    return sha256_bytes("\n".join(sorted(items)).encode("utf-8"))


def run_gate(
    rows: Sequence[LRow],
    *,
    denylist: Iterable[str],
    protected_state_hashes: Iterable[str] = (),
    protected_item_hashes: Iterable[str] = (),
    jevbench_reference: Sequence[tuple[str, str]],
    ledger: Mapping[str, Mapping[str, Any]] | None = None,
    criteria: Mapping[str, Any] | None = None,
    binding: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run every check and return the report with its own ``report_sha256``."""
    crit = resolve_criteria(criteria)
    protected_state = set(protected_state_hashes)
    protected_item = set(protected_item_hashes)
    ledger = ledger or {}
    deny = {normalize_family(x) for x in denylist}
    pools = {p: [r for r in rows if r.pool == p] for p in POOLS}
    checks: dict[str, dict[str, Any]] = {}
    if not pools["train"] or not pools["eval"]:
        empty = _not_run("train and eval pools must both be non-empty")
        checks = {name: dict(empty) for name in REQUIRED_CHECKS}
    else:
        checks["provenance"] = check_provenance(rows, deny)
        checks["split_disjoint"] = check_split_disjoint(rows)
        checks["exact_overlap"] = check_exact(rows)
        checks["near_duplicate"] = check_near(rows, crit)
        checks["jevbench_overlap"] = check_jevbench(
            rows, jevbench_reference, ledger, crit
        )
        checks["stsb_sentinels"] = check_stsb(rows)
        checks["protected_hashes"] = check_protected(
            rows, protected_state, protected_item
        )
    report: dict[str, Any] = {
        "schema": SCHEMA_GATE,
        "criteria": crit,
        "criteria_sha256": sha256_json(crit),
        "binding": dict(binding or {}),
        "inputs": {
            "pools": {
                p: {
                    "rows": len(rs),
                    "ids_sha256": _digest(r.row_id for r in rs),
                    "norm_sha256_list_sha256": _digest(r.norm_hash for r in rs),
                }
                for p, rs in pools.items()
            },
            "train_rows_by_batch": dict(
                sorted(Counter(r.batch for r in pools["train"]).items())
            ),
            "train_batch_content_sha256": _train_batch_hashes(pools["train"]),
            "protected_state_hashes": {
                "count": len(protected_state),
                "sha256": _digest(protected_state),
            },
            "protected_item_hashes": {
                "count": len(protected_item),
                "sha256": _digest(protected_item),
            },
            "jevbench_reference": {
                "rows": len(jevbench_reference),
                "sha256": _digest(f"{i}|{t}" for i, t in jevbench_reference),
            },
            "adjudication_ledger_sha256": sha256_json(dict(ledger)),
            "denylist_sha256": _digest(deny),
        },
        "checks": checks,
    }
    report["result"] = derive_result(report)
    report["report_sha256"] = sha256_json(
        {k: v for k, v in report.items() if k != "report_sha256"}
    )
    return report


def derive_result(report: Mapping[str, Any]) -> str:
    """PASS only if every required check is present, passing and violation-free."""
    checks = report.get("checks", {})
    for name in REQUIRED_CHECKS:
        c = checks.get(name)
        if (
            not isinstance(c, dict)
            or c.get("status") != "pass"
            or c.get("violations") != 0
        ):
            return "FAIL"
    return "PASS"


def verify_report(
    report: Mapping[str, Any], expected_binding: Mapping[str, str] | None = None
) -> list[str]:
    """Problems that make a report unusable as evidence; empty means it can be relied on."""
    errs: list[str] = []
    if report.get("schema") != SCHEMA_GATE:
        errs.append(f"schema must be {SCHEMA_GATE!r}")
        return errs
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    if sha256_json(body) != report.get("report_sha256"):
        errs.append("report_sha256 does not match the report content")
    try:
        resolved = resolve_criteria(
            {
                k: v
                for k, v in report.get("criteria", {}).items()
                if report["criteria"].get(k) != CRITERIA_FLOOR.get(k)
            }
        )
        if report.get("criteria") != resolved:
            errs.append("criteria are not the resolved floor-or-tighter set")
    except CriteriaRelaxedError as exc:
        errs.append(f"criteria relaxed: {exc}")
    if report.get("criteria_sha256") != sha256_json(report.get("criteria")):
        errs.append("criteria_sha256 does not match criteria")
    checks = report.get("checks", {})
    for name in REQUIRED_CHECKS:
        c = checks.get(name)
        if not isinstance(c, dict):
            errs.append(f"required check {name!r} is missing")
        elif (c.get("status") == "pass") != (c.get("violations") == 0):
            errs.append(
                f"check {name!r}: status {c.get('status')!r} contradicts violations {c.get('violations')!r}"
            )
    if report.get("result") != derive_result(report):
        errs.append(
            f"claimed result {report.get('result')!r} is not what the checks give ({derive_result(report)})"
        )
    if report.get("result") != "PASS" and not errs:
        failed = [n for n in REQUIRED_CHECKS if checks[n]["status"] != "pass"]
        errs.append(f"gate result is FAIL: {failed}")
    if expected_binding is not None:
        for key, want in expected_binding.items():
            if report.get("binding", {}).get(key) != want:
                errs.append(
                    f"binding {key} is {report.get('binding', {}).get(key)!r}, expected {want!r}"
                )
    return errs
