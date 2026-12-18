#!/usr/bin/env python3
"""Fail-closed leakage gate for a frozen canonical-v2 training plan.

The gate compares every configured scored evaluation set against every
configured training set (the active frozen plan's usable rows, plus optionally
the eval plan's internal train split) and exits non-zero on any exact overlap
or undocumented near-duplicate allowance.

Exact rules (normalization matches data/corpus_audit.py and
scripts/check_benchmark_leakage.py):
  * row-id overlap after stripping the plan's corpus: namespace;
  * normalized-state repeat;
  * identical item = same normalized state + same normalized full question +
    same semantic label;
  * label conflict = same normalized state + same normalized full question
    with a different label;
  * JevBench: id match, normalized-state match, or >=3 shared 8-word shingles
    against a training state.

Near-duplicate rule is evidence-gated: MinHash over character 5-grams,
128 permutations, 32 bands, seed 42, MinHash estimate >= 0.7 and exact
character 5-gram Jaccard >= 0.7. Zero verified pairs and zero answer-exposed
pairs are allowed by default. A non-zero allowance must carry a non-empty
justification, an existing evidence file whose sha256 matches the declared
value, and caps for each counted quantity that the measured value does not
exceed.

The script is standard-library only. Host paths live in a separate config
file and are never committed.

Usage:
    python scripts/check_v2_leakage_gate.py --config <host-config.json> \
        --json <gate-result.json> [--workers 40]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import re
import struct
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

NON_WORD = re.compile(r"[\W_]+", re.UNICODE)
SYNTH_TMPL = re.compile(r"^synthetic-(.+)-(\d{4})-")
JEV_TIERS = ("easy", "hard", "original")

MINHASH_NUM_PERM = 128
MINHASH_BANDS = 32
MINHASH_SEED = 42
MINHASH_NGRAM = 5
MINHASH_ROWS = MINHASH_NUM_PERM // MINHASH_BANDS
P61 = (1 << 61) - 1

_rng = random.Random(MINHASH_SEED)
_PERM_A = [_rng.randint(1, P61 - 1) for _ in range(MINHASH_NUM_PERM)]
_PERM_B = [_rng.randint(0, P61 - 1) for _ in range(MINHASH_NUM_PERM)]


class GateError(RuntimeError):
    pass


def normalize_state(text: Any) -> str:
    value = unicodedata.normalize("NFC", str(text)).casefold()
    return NON_WORD.sub(" ", value).strip()


def _norm_text(value: Any) -> str:
    return " ".join(str(value).split()).lower()


def canonical_question_criteria(question: dict[str, Any] | None) -> str:
    question = question or {}
    criteria = question.get("criteria")
    if criteria is None:
        return ""
    if isinstance(criteria, dict):
        pairs = sorted((str(k), _norm_text(v)) for k, v in criteria.items())
        return "\x1e".join(f"{k}={v}" for k, v in pairs)
    return "\x1e".join(sorted(_norm_text(o) for o in criteria))


def _norm_question_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _norm_question_value(v)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, list):
        return [_norm_question_value(v) for v in value]
    if isinstance(value, str):
        return _norm_text(value)
    return value


def canonical_question_full(question: dict[str, Any] | None) -> str:
    return json.dumps(_norm_question_value(question or {}), sort_keys=True,
                      ensure_ascii=False, separators=(",", ":"))


def label_semantic(q_type: str | None, label: Any) -> str:
    if q_type == "noul":
        if isinstance(label, bool):
            return "true" if label else "false"
        text = str(label).strip().lower()
        if text in {"true", "1", "yes", "y"}:
            return "true"
        if text in {"false", "0", "no", "n"}:
            return "false"
        return text
    if q_type == "score":
        try:
            return repr(float(label))
        except (TypeError, ValueError):
            return str(label).strip().lower()
    return str(label).strip()


def _digest(*parts: str) -> str:
    return hashlib.md5("\x1f".join(parts).encode("utf-8")).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_id(row_id: Any) -> str:
    value = str(row_id)
    return value.split(":", 1)[-1] if value.startswith("corpus:") else value


def synthetic_template(row_id: Any) -> str | None:
    match = SYNTH_TMPL.match(str(row_id))
    return f"{match.group(1)}-{match.group(2)}" if match else None


def render_jevbench_state(state: Any) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, (dict, list)):
        return json.dumps(state, indent=2, ensure_ascii=False)
    return str(state)


def record_meta(record: dict[str, Any], override_id: str | None = None) -> dict[str, Any]:
    question = record.get("question") or {}
    q_type = question.get("type")
    state = normalize_state(record.get("state", ""))
    q_crit = canonical_question_criteria(question)
    q_full = canonical_question_full(question)
    label_raw = record.get("label")
    rid = str(override_id if override_id is not None else record.get("id", ""))
    return {
        "id": rid,
        "source": record.get("source") or "",
        "split": record.get("split"),
        "q_type": q_type,
        "state_key": _digest(state),
        "state_text": state,
        "criteria_key": _digest(q_crit),
        "full_key": _digest(q_full),
        "item_crit_key": _digest(state, q_crit),
        "item_full_key": _digest(state, q_full),
        "label_sem": label_semantic(q_type, label_raw),
        "label_raw": label_raw,
        "label_type": type(label_raw).__name__,
        "group": record.get("group"),
        "template": synthetic_template(record.get("id", "")),
        "answerable": record.get("answerable"),
    }


def load_canonical(path: Path, expected_sha: str | None,
                   rows_out: dict[str, dict]) -> dict[str, Any]:
    digest = sha256_file(path)
    if expected_sha and digest != expected_sha:
        raise GateError(f"canonical sha256 {digest} != pinned {expected_sha}")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                meta = record_meta(json.loads(line))
                rows_out[meta["id"]] = meta
    return {"path": str(path), "sha256": digest, "rows": len(rows_out)}


def read_plan_usable(path: Path, canonical: dict[str, dict], expected_sha: str | None,
                     *, name: str) -> tuple[set[str], dict[str, Any]]:
    digest = sha256_file(path)
    if expected_sha and digest != expected_sha:
        raise GateError(f"plan {name} sha256 {digest} != pinned {expected_sha}")
    all_ids: set[str] = set()
    usable: set[str] = set()
    prompts = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            prompts += 1
            cid = canonical_id(row["row_id"])
            all_ids.add(cid)
            if row.get("answerable") is not False:
                usable.add(cid)
    missing = sorted(cid for cid in usable if cid not in canonical)
    if missing:
        raise GateError(f"plan {name} references {len(missing)} canonical ids not in canonical v2")
    return usable, {
        "name": name, "path": str(path), "sha256": digest, "rows": len(all_ids),
        "usable_rows": len(usable), "prompts": prompts,
        "masked_rows": len(all_ids - usable),
    }


def read_eval_plan(path: Path, canonical: dict[str, dict], expected_sha: str | None,
                   wanted_splits: Iterable[str]) -> tuple[dict[str, set[str]], dict[str, Any]]:
    digest = sha256_file(path)
    if expected_sha and digest != expected_sha:
        raise GateError(f"eval plan sha256 {digest} != pinned {expected_sha}")
    splits: dict[str, set[str]] = defaultdict(set)
    usable_splits: dict[str, set[str]] = defaultdict(set)
    rows: dict[str, tuple[str, bool]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rid = row["row_id"]
            cid = canonical_id(rid)
            if cid not in canonical:
                raise GateError(f"eval plan row {rid} not in canonical v2")
            split = row.get("internal_split", row.get("split"))
            if rid not in rows:
                rows[rid] = (split, row.get("answerable") is not False)
                splits[split].add(cid)
                if row.get("answerable") is not False:
                    usable_splits[split].add(cid)
    wanted = set(wanted_splits)
    out = {name: usable_splits[name] for name in wanted}
    info = {
        "path": str(path), "sha256": digest, "rows": len(rows),
        "splits": {sp: {"rows": len(splits[sp]), "usable": len(usable_splits[sp])}
                   for sp in sorted(splits)},
    }
    return out, info


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_jevbench_dir(directory: Path) -> list[dict[str, Any]]:
    metas: list[dict[str, Any]] = []
    for tier in JEV_TIERS:
        path = directory / f"{tier}.jsonl"
        if not path.exists():
            raise GateError(f"missing JevBench tier {path}")
        for task in iter_jsonl(path):
            q_type = task["question"]["type"]
            raw = task["expected"]
            if q_type == "noul":
                label = raw == "yes"
            elif q_type == "score":
                label = float(raw)
            else:
                label = raw
            q = {"type": q_type, "instructions": task["question"]["instructions"]}
            if task["question"].get("criteria") is not None:
                q["criteria"] = task["question"]["criteria"]
            rec = {"id": task["id"], "state": render_jevbench_state(task["state"]),
                   "question": q, "label": label, "source": "jevbench",
                   "split": "public",
                   "group": task.get("group") or task.get("family")}
            m = record_meta(rec)
            m["tier"] = tier
            m["jevbench"] = True
            metas.append(m)
    return metas


def _check_set_size(name: str, metas: list[dict[str, Any]], spec: dict[str, Any]) -> None:
    """An empty or mis-sized scored set must not pass by having nothing to compare."""
    if not metas:
        raise GateError(f"eval set {name} has zero rows (wrong split or path?)")
    expected = spec.get("expected_rows")
    if expected is not None and len(metas) != int(expected):
        raise GateError(f"eval set {name} has {len(metas)} rows, expected {expected}")


def load_eval_config(config: dict[str, Any], canonical: dict[str, dict],
                     eval_plan_sets: dict[str, set[str]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    sets: dict[str, list[dict[str, Any]]] = {}
    provenance: dict[str, Any] = {}
    cfg = config.get("eval_sets") or {}
    for name, spec in cfg.items():
        kind = spec["kind"]
        path = Path(spec["path"])
        if kind == "jevbench_dir":
            metas = load_jevbench_dir(path)
            sha = {"tiers": {tier: sha256_file(path / f"{tier}.jsonl") for tier in JEV_TIERS}}
        elif kind == "jsonl":
            split_filter = spec.get("split")
            metas = []
            for rec in iter_jsonl(path):
                if split_filter is not None and rec.get("split") != split_filter:
                    continue
                if spec.get("source_override") and not rec.get("source"):
                    rec = dict(rec)
                    rec["source"] = spec["source_override"]
                metas.append(record_meta(rec))
            sha = sha256_file(path)
        elif kind == "canonical_ids":
            ids_doc = json.loads(path.read_text())
            ids = {str(x) for x in ids_doc.get("ids", [])}
            missing = sorted(i for i in ids if i not in canonical)
            if missing:
                raise GateError(
                    f"eval set {name}: {len(missing)} ids not in canonical v2 "
                    f"(first: {missing[:3]}); a silently shrunken set cannot pass")
            metas = [canonical[i] for i in sorted(ids)]
            sha = sha256_file(path)
        else:
            raise GateError(f"unknown eval set kind {kind!r} for {name}")
        _check_set_size(name, metas, spec)
        sets[name] = metas
        provenance[name] = {"kind": kind, "path": str(path), "sha256": sha,
                            "rows": len(metas),
                            "sources": dict(Counter(m["source"] for m in metas))}

    for name, spec in (config.get("eval_plan_sets") or {}).items():
        split = spec if isinstance(spec, str) else spec["split"]
        exclude_sources = set(spec.get("exclude_sources", [])) if isinstance(spec, dict) else set()
        ids = eval_plan_sets.get(split, set())
        metas = [canonical[i] for i in sorted(ids) if canonical.get(i)]
        if exclude_sources:
            metas = [m for m in metas if m["source"] not in exclude_sources]
        _check_set_size(name, metas, spec if isinstance(spec, dict) else {})
        sets[name] = metas
        provenance[name] = {"kind": "eval_plan_split", "split": split, "rows": len(metas),
                            "exclude_sources": sorted(exclude_sources),
                            "sources": dict(Counter(m["source"] for m in metas))}

    src = config.get("source_benchmarks")
    if src:
        src_dir = Path(src["path"])
        exclude = set(src.get("exclude", []))
        include = src.get("include")
        files = sorted(src_dir.glob("*.jsonl"))
        if include is not None:
            files = [p for p in files if p.stem in set(include)]
        for path in files:
            if path.stem in exclude:
                continue
            metas = [record_meta(rec) for rec in iter_jsonl(path) if rec.get("split") == "test"]
            sets[f"source:{path.stem}"] = metas
            provenance[f"source:{path.stem}"] = {
                "kind": "source_benchmark_test", "path": str(path),
                "sha256": sha256_file(path), "rows": len(metas),
            }
    return sets, provenance


def build_train_index(metas: list[dict[str, Any]]) -> dict[str, Any]:
    idx = {
        "ids": set(), "state_keys": set(),
        "crit_items": defaultdict(set), "full_items": defaultdict(set),
        "groups": set(), "templates": set(),
    }
    for m in metas:
        idx["ids"].add(m["id"])
        idx["state_keys"].add(m["state_key"])
        idx["crit_items"][m["item_crit_key"]].add(m["label_sem"])
        idx["full_items"][m["item_full_key"]].add(m["label_sem"])
        if m["group"]:
            idx["groups"].add(f"{m['source']}\x00{m['group']}")
        if m["template"]:
            idx["templates"].add(m["template"])
    return idx


def exact_compare(metas: list[dict[str, Any]], train_idx: dict[str, Any]) -> dict[str, Any]:
    id_hits, identical_ids, conflict_ids, state_ids = [], [], [], []
    group_hits = template_hits = 0
    per_source: dict[str, dict[str, int]] = defaultdict(lambda: Counter())
    for m in metas:
        ps = per_source[m["source"] or "(none)"]
        ps["rows"] += 1
        if m["id"] in train_idx["ids"]:
            id_hits.append(m["id"]); ps["id_hits"] += 1
        if m["state_key"] in train_idx["state_keys"]:
            state_ids.append(m["id"]); ps["state_hits"] += 1
        labels = train_idx["full_items"].get(m["item_full_key"])
        if labels:
            if m["label_sem"] in labels:
                identical_ids.append(m["id"]); ps["identical"] += 1
            else:
                conflict_ids.append(m["id"]); ps["conflicts"] += 1
        else:
            labels = train_idx["crit_items"].get(m["item_crit_key"])
            if labels:
                if m["label_sem"] in labels:
                    identical_ids.append(m["id"]); ps["identical_criteria"] += 1
                else:
                    conflict_ids.append(m["id"]); ps["conflicts_criteria"] += 1
        if m["group"] and f"{m['source']}\x00{m['group']}" in train_idx["groups"]:
            group_hits += 1; ps["group_hits"] += 1
        if m["template"] and m["template"] in train_idx["templates"]:
            template_hits += 1; ps["template_hits"] += 1
    n = len(metas)
    return {
        "rows": n,
        "id_hits": len(id_hits), "id_hit_ids": id_hits,
        "identical_items": len(identical_ids), "identical_ids": identical_ids,
        "label_conflicts": len(conflict_ids), "label_conflict_ids": conflict_ids,
        "state_hits": len(state_ids), "state_hit_ids": state_ids,
        "state_repeat_rate": (len(state_ids) / n) if n else 0.0,
        "group_hits": group_hits, "template_hits": template_hits,
        "per_source": {k: dict(v) for k, v in sorted(per_source.items())},
    }


def word_shingles(text: str, n: int = 8) -> set[str]:
    words = normalize_state(text).split()
    if len(words) < n:
        return set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jevbench_shingle_check(jev: list[dict[str, Any]],
                           train_metas: list[dict[str, Any]],
                           min_shared: int = 3) -> dict[str, Any]:
    """Flag JevBench items sharing >= ``min_shared`` DISTINCT 8-word shingles.

    The count is of distinct shingles. A shingle repeated in many training rows
    (boilerplate) is one shared shingle, not many; the raw occurrence count is
    reported separately as ``max_shared_shingle_occurrences`` for diagnosis.
    ``containment`` is distinct shared shingles over the item's own shingles.
    """
    target_shingles: set[str] = set()
    jev_sets: list[set[str]] = []
    for m in jev:
        shingles = word_shingles(m.get("state_text", ""))
        jev_sets.append(shingles)
        target_shingles |= shingles
    if not target_shingles:
        return {"contaminated_items": 0, "contaminated_ids": [],
                "max_shared_shingles": 0, "max_shared_shingle_occurrences": 0,
                "min_shared": min_shared, "item_details": []}
    shared: list[set[str]] = [set() for _ in jev]
    occurrences = [0] * len(jev)
    train_ids: list[set[str]] = [set() for _ in jev]
    index: dict[str, list[int]] = defaultdict(list)
    for position, shingles in enumerate(jev_sets):
        for shingle in shingles:
            index[shingle].append(position)
    for m in train_metas:
        for shingle in word_shingles(m.get("state_text", "")):
            for position in index.get(shingle, ()):
                shared[position].add(shingle)
                occurrences[position] += 1
                if len(train_ids[position]) < 20:
                    train_ids[position].add(m["id"])
    counts = [len(s) for s in shared]
    contaminated = [i for i, count in enumerate(counts) if count >= min_shared]
    details = [{
        "id": jev[i]["id"],
        "item_shingles": len(jev_sets[i]),
        "distinct_shared_shingles": counts[i],
        "shared_shingle_occurrences": occurrences[i],
        "containment": round(counts[i] / len(jev_sets[i]), 6) if jev_sets[i] else 0.0,
        "train_ids_sample": sorted(train_ids[i])[:10],
        "shared_shingles_sample": sorted(shared[i])[:5],
    } for i in contaminated]
    return {
        "contaminated_items": len(contaminated),
        "contaminated_ids": [jev[i]["id"] for i in contaminated],
        "max_shared_shingles": max(counts, default=0),
        "max_shared_shingle_occurrences": max(occurrences, default=0),
        "min_shared": min_shared,
        "item_details": details,
    }


def char_ngrams(text: str, n: int = MINHASH_NGRAM) -> set[str]:
    text = text.lower().strip()
    if len(text) < n:
        return {text}
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def minhash_signature(text: str) -> tuple[int, ...]:
    ngrams = char_ngrams(text, MINHASH_NGRAM)
    hv = [P61] * MINHASH_NUM_PERM
    for ng in ngrams:
        h = struct.unpack("<I", hashlib.md5(ng.encode()).digest()[:4])[0]
        for i in range(MINHASH_NUM_PERM):
            value = (_PERM_A[i] * h + _PERM_B[i]) % P61
            if value < hv[i]:
                hv[i] = value
    return tuple(hv)


def _sig_batch(payload: tuple[int, list[tuple[str, str]]]) -> tuple[int, list[tuple[int, ...]]]:
    start, items = payload
    return start, [minhash_signature(text) for _, text in items]


_ND_G: dict[str, Any] = {}


def numpy_fromiter(candidates: set[int]):
    import numpy as np
    return np.fromiter(candidates, dtype=np.int64)


def _near_query(task: tuple[str, str, list[int], int, float, bool]) -> dict[str, Any]:
    eval_name, train_name, eval_positions, threshold_perm, threshold_num, require_exact = task
    sig = _ND_G["signatures"]
    sig_np = _ND_G.get("sig_np")
    buckets = _ND_G["buckets"][train_name]
    idx_to_key = _ND_G["idx_to_key"]
    state_text = _ND_G["state_text"]
    key_to_eval = _ND_G["eval_by_state"].get(eval_name, {})
    train_members = _ND_G["train_by_state"][train_name]
    text_cache: dict[str, frozenset[str]] = {}

    def ngrams_for(key: str) -> frozenset[str]:
        value = text_cache.get(key)
        if value is None:
            value = frozenset(char_ngrams(state_text[key], MINHASH_NGRAM))
            text_cache[key] = value
        return value

    pair_rows: list[dict[str, Any]] = []
    eval_ids_exposed: set[str] = set()
    train_ids_exposed: set[str] = set()
    verified_pairs = 0
    answer_pairs = 0
    candidate_state_pairs = 0
    estimate_pairs = 0
    for ei in eval_positions:
        esig = sig_np[ei] if sig_np is not None else sig[ei]
        candidates: set[int] = set()
        for band in range(MINHASH_BANDS):
            if sig_np is not None:
                key = esig[band * MINHASH_ROWS:(band + 1) * MINHASH_ROWS].tobytes()
                bucket = buckets[band].get(key)
            else:
                key = esig[band * MINHASH_ROWS:(band + 1) * MINHASH_ROWS]
                bucket = buckets[band].get(key)
            if bucket:
                candidates.update(bucket)
        candidate_state_pairs += len(candidates)
        if not candidates:
            continue
        if sig_np is not None:
            carr = numpy_fromiter(candidates)
            eqs = (sig_np[carr] == sig_np[ei]).sum(axis=1)
            keep = carr[eqs >= threshold_perm]
            iter_candidates = [(int(ti), int(eq)) for ti, eq in
                               zip(keep.tolist(), eqs[eqs >= threshold_perm].tolist())]
        else:
            iter_candidates = []
            for ti in candidates:
                tsig = sig[ti]
                equal = sum(1 for a, b in zip(esig, tsig) if a == b)
                if equal >= threshold_perm:
                    iter_candidates.append((ti, equal))
        for ti, equal in iter_candidates:
            if ti == ei:
                continue
            estimate_pairs += 1
            ek = idx_to_key[ei]
            tk = idx_to_key[ti]
            if require_exact:
                ea = ngrams_for(ek)
                tb = ngrams_for(tk)
                if not ea or not tb:
                    continue
                jac = len(ea & tb) / len(ea | tb)
                if jac < threshold_num:
                    continue
            else:
                jac = None
            verified_pairs += 1
            eval_members = key_to_eval.get(ek, [])
            train_rows = train_members.get(tk, [])
            for row in eval_members:
                eval_ids_exposed.add(row["id"])
            train_ids_exposed.update(train_rows)
            e_labels = {row["label_sem"] for row in eval_members}
            t_labels = _ND_G["train_labels"].get(train_name, {}).get(tk, set())
            if e_labels & t_labels:
                answer_pairs += 1
            if len(pair_rows) < 100:
                pair_rows.append({
                    "eval_ids_sample": [row["id"] for row in eval_members[:4]],
                    "eval_source": eval_members[0]["source"] if eval_members else None,
                    "train_ids_sample": train_rows[:4],
                    "minhash_estimate": round(equal / MINHASH_NUM_PERM, 4),
                    "exact_jaccard": round(jac, 4) if jac is not None else None,
                })
    return {
        "eval_set": eval_name, "train_set": train_name,
        "eval_states": len(eval_positions),
        "candidate_state_pairs": candidate_state_pairs,
        "minhash_estimate_ge_threshold_pairs": estimate_pairs,
        "verified_near_dup_state_pairs": verified_pairs,
        "eval_ids_exposed": sorted(eval_ids_exposed),
        "train_ids_exposed": sorted(train_ids_exposed),
        "answer_exposed_pairs": answer_pairs,
        "pairs_sample": pair_rows,
    }


def run_near_dup(eval_sets: dict[str, list[dict[str, Any]]],
                 train_sets: dict[str, list[dict[str, Any]]],
                 policy: dict[str, Any], workers: int) -> dict[str, Any]:
    threshold = float(policy.get("jaccard_threshold", 0.7))
    state_text: dict[str, str] = {}
    key_to_idx: dict[str, int] = {}
    idx_to_key: list[str] = []

    def ensure(meta: dict[str, Any]) -> str:
        key = meta["state_key"]
        if key not in state_text:
            state_text[key] = meta.get("state_text", "")
            key_to_idx[key] = len(idx_to_key)
            idx_to_key.append(key)
        return key

    train_by_state: dict[str, dict[str, list[str]]] = {}
    train_labels: dict[str, dict[str, set[str]]] = {}
    for tname, metas in train_sets.items():
        by_state: dict[str, list[str]] = defaultdict(list)
        labels_by_state: dict[str, set[str]] = defaultdict(set)
        for m in metas:
            key = ensure(m)
            by_state[key].append(m["id"])
            labels_by_state[key].add(m["label_sem"])
        train_by_state[tname] = dict(by_state)
        train_labels[tname] = dict(labels_by_state)

    eval_by_state: dict[str, dict[str, list[dict[str, Any]]]] = {}
    eval_state_positions: dict[str, list[int]] = {}
    for ename, metas in eval_sets.items():
        by_state: dict[str, list[dict[str, Any]]] = defaultdict(list)
        positions: set[int] = set()
        for m in metas:
            key = ensure(m)
            by_state[key].append({"id": m["id"], "source": m["source"],
                                  "label_sem": m["label_sem"]})
            positions.add(key_to_idx[key])
        eval_by_state[ename] = dict(by_state)
        eval_state_positions[ename] = sorted(positions)

    keys = list(state_text)
    pre = policy.get("precomputed_signatures")
    sig_np = None
    if pre:
        sig_path = Path(pre["path"])
        keys_path = Path(pre["state_keys_path"])
        actual_sig_sha = sha256_file(sig_path)
        actual_keys_sha = sha256_file(keys_path)
        if actual_sig_sha != pre.get("sha256"):
            raise GateError(f"precomputed signatures sha256 {actual_sig_sha} != {pre.get('sha256')}")
        if actual_keys_sha != pre.get("state_keys_sha256"):
            raise GateError(f"precomputed state_keys sha256 {actual_keys_sha} != {pre.get('state_keys_sha256')}")
        saved_keys = [ln.strip() for ln in keys_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        saved_idx = {k: i for i, k in enumerate(saved_keys)}
        try:
            import numpy as _np
        except Exception as exc:
            raise GateError(f"precomputed signatures require numpy: {exc!r}")
        arr = _np.load(sig_path)
        if arr.shape != (len(saved_keys), MINHASH_NUM_PERM):
            raise GateError(f"precomputed signatures shape {arr.shape} != {(len(saved_keys), MINHASH_NUM_PERM)}")
        sig_np = _np.empty((len(keys), MINHASH_NUM_PERM), dtype=arr.dtype)
        for i, key in enumerate(keys):
            idx = saved_idx.get(key)
            if idx is None:
                raise GateError(f"precomputed signatures lack state key {key}")
            sig_np[i] = arr[idx]
        signatures = []
        sig_time = 0.0
    else:
        items = [(k, state_text[k]) for k in keys]
        signatures: list[tuple[int, ...]] = [()] * len(keys)
        started = time.time()
        if workers > 1 and len(items) > 200:
            chunk = max(1, min(500, (len(items) + workers * 8 - 1) // (workers * 8)))
            chunks = [(start, items[start:start + chunk])
                      for start in range(0, len(items), chunk)]
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=workers) as pool:
                for start, batch in pool.imap_unordered(_sig_batch, chunks):
                    for offset, sig in enumerate(batch):
                        signatures[start + offset] = sig
        else:
            for i, (_, text) in enumerate(items):
                signatures[i] = minhash_signature(text)
        sig_time = time.time() - started
        try:
            import numpy as _np
            sig_np = _np.asarray(signatures, dtype=_np.uint64)
        except Exception:
            sig_np = None

    buckets_by_train: dict[str, list[dict[Any, list[int]]]] = {}
    for tname, by_state in train_by_state.items():
        buckets: list[dict[Any, list[int]]] = [defaultdict(list) for _ in range(MINHASH_BANDS)]
        for key in by_state:
            pos = key_to_idx[key]
            for band in range(MINHASH_BANDS):
                if sig_np is not None:
                    band_key = sig_np[pos][band * MINHASH_ROWS:(band + 1) * MINHASH_ROWS].tobytes()
                else:
                    band_key = signatures[pos][band * MINHASH_ROWS:(band + 1) * MINHASH_ROWS]
                buckets[band][band_key].append(pos)
        buckets_by_train[tname] = buckets

    _ND_G.update({
        "signatures": signatures, "sig_np": sig_np, "buckets": buckets_by_train,
        "idx_to_key": idx_to_key, "state_text": state_text,
        "eval_by_state": eval_by_state, "train_by_state": train_by_state,
        "train_labels": train_labels,
    })
    threshold_perm = int(threshold * MINHASH_NUM_PERM + 0.999999)
    # shard large evaluation sets so one cluster-heavy set cannot occupy a worker
    shard_size = int(policy.get("shard_size", 200))
    require_exact = bool(policy.get("require_exact_jaccard", True))
    if not require_exact and not policy.get("allow_estimate_basis", False):
        raise GateError(
            "near_dup.require_exact_jaccard=false needs near_dup.allow_estimate_basis=true; "
            "estimate-basis counts are not verified Jaccard pairs")
    tasks: list[tuple[str, str, list[int], int, float, bool]] = []
    for ename, positions in eval_state_positions.items():
        for tname in train_sets:
            for start in range(0, len(positions), shard_size):
                tasks.append((ename, tname, positions[start:start + shard_size],
                              threshold_perm, threshold, require_exact))
    merged: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    if workers > 1 and tasks:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(workers, len(tasks))) as pool:
            results_iter = pool.imap_unordered(_near_query, tasks)
            for res in results_iter:
                key = (res["eval_set"], res["train_set"])
                cur = merged.setdefault(res["eval_set"], {}).get(res["train_set"])
                if cur is None:
                    cur = {
                        "eval_set": res["eval_set"], "train_set": res["train_set"],
                        "eval_states": 0, "candidate_state_pairs": 0,
                        "minhash_estimate_ge_threshold_pairs": 0,
                        "verified_near_dup_state_pairs": 0,
                        "eval_ids_exposed": set(), "train_ids_exposed": set(),
                        "answer_exposed_pairs": 0, "pairs_sample": [],
                    }
                    merged[res["eval_set"]][res["train_set"]] = cur
                cur["eval_states"] += res["eval_states"]
                cur["candidate_state_pairs"] += res["candidate_state_pairs"]
                cur["minhash_estimate_ge_threshold_pairs"] += res["minhash_estimate_ge_threshold_pairs"]
                cur["verified_near_dup_state_pairs"] += res["verified_near_dup_state_pairs"]
                cur["answer_exposed_pairs"] += res["answer_exposed_pairs"]
                cur["eval_ids_exposed"].update(res["eval_ids_exposed"])
                cur["train_ids_exposed"].update(res["train_ids_exposed"])
                if len(cur["pairs_sample"]) < 300:
                    cur["pairs_sample"].extend(res["pairs_sample"][:300 - len(cur["pairs_sample"])])
    else:
        for task in tasks:
            res = _near_query(task)
            key = (res["eval_set"], res["train_set"])
            cur = merged.setdefault(res["eval_set"], {}).get(res["train_set"])
            if cur is None:
                cur = {
                    "eval_set": res["eval_set"], "train_set": res["train_set"],
                    "eval_states": 0, "candidate_state_pairs": 0,
                    "minhash_estimate_ge_threshold_pairs": 0,
                    "verified_near_dup_state_pairs": 0,
                    "eval_ids_exposed": set(), "train_ids_exposed": set(),
                    "answer_exposed_pairs": 0, "pairs_sample": [],
                }
                merged[res["eval_set"]][res["train_set"]] = cur
            cur["eval_states"] += res["eval_states"]
            cur["candidate_state_pairs"] += res["candidate_state_pairs"]
            cur["minhash_estimate_ge_threshold_pairs"] += res["minhash_estimate_ge_threshold_pairs"]
            cur["verified_near_dup_state_pairs"] += res["verified_near_dup_state_pairs"]
            cur["answer_exposed_pairs"] += res["answer_exposed_pairs"]
            cur["eval_ids_exposed"].update(res["eval_ids_exposed"])
            cur["train_ids_exposed"].update(res["train_ids_exposed"])
            cur["pairs_sample"].extend(res["pairs_sample"][:300 - len(cur["pairs_sample"])])
    final: dict[str, dict[str, Any]] = defaultdict(dict)
    for ename, by_train in merged.items():
        for tname, cur in by_train.items():
            final[ename][tname] = {
                "eval_set": ename, "train_set": tname,
                "eval_states": cur["eval_states"],
                "candidate_state_pairs": cur["candidate_state_pairs"],
                "minhash_estimate_ge_threshold_pairs": cur["minhash_estimate_ge_threshold_pairs"],
                "verified_near_dup_state_pairs": cur["verified_near_dup_state_pairs"],
                "basis": "exact_char5_jaccard" if require_exact else "minhash_estimate",
                "eval_rows_exposed": len(cur["eval_ids_exposed"]),
                "train_rows_exposed": len(cur["train_ids_exposed"]),
                "eval_ids_exposed": sorted(cur["eval_ids_exposed"]),
                "answer_exposed_pairs": cur["answer_exposed_pairs"],
                "pairs_sample": cur["pairs_sample"],
            }
    return {"signature_seconds": sig_time, "unique_states": len(keys),
            "basis": "exact_char5_jaccard" if require_exact else "minhash_estimate",
            "results": final}


def _check_allowance(kind: str, counts: dict[str, int], allowance: Any) -> list[str]:
    if not any(value > 0 for value in counts.values()):
        return []
    if not isinstance(allowance, dict):
        return [f"{kind}: {counts} overlap(s) with no documented allowance"]
    justification = str(allowance.get("justification", "")).strip()
    evidence_path = allowance.get("evidence_path")
    evidence_sha = str(allowance.get("evidence_sha256", "")).strip()
    if not justification or not evidence_path or not evidence_sha:
        return [f"{kind}: allowance needs justification, evidence_path and evidence_sha256"]
    evidence = Path(evidence_path)
    if not evidence.exists():
        return [f"{kind}: allowance evidence_path does not exist: {evidence_path}"]
    actual_sha = sha256_file(evidence)
    if actual_sha != evidence_sha:
        return [f"{kind}: allowance evidence sha256 {actual_sha} != declared {evidence_sha}"]
    for name, value in counts.items():
        cap = allowance.get(f"max_{name}")
        if cap is None:
            return [f"{kind}: allowance does not cap {name}"]
        if value > int(cap):
            return [f"{kind}: {name}={value} exceeds allowance cap {cap}"]
    return []


def run_gate(config: dict[str, Any], workers: int = 1) -> dict[str, Any]:
    started = time.time()
    canonical: dict[str, dict[str, Any]] = {}
    canonical_info = load_canonical(
        Path(config["canonical"]["path"]), config["canonical"].get("sha256"), canonical)
    train_sets: dict[str, list[dict[str, Any]]] = {}
    inputs: dict[str, Any] = {"canonical": canonical_info, "plans": {}}
    for plan_cfg in config.get("plans", []):
        usable, info = read_plan_usable(
            Path(plan_cfg["path"]), canonical, plan_cfg.get("sha256"), name=plan_cfg["name"])
        train_sets[plan_cfg["name"]] = [canonical[cid] for cid in usable]
        inputs["plans"][plan_cfg["name"]] = info

    eval_plan_sets: dict[str, set[str]] = {}
    ep_cfg = config.get("eval_plan")
    if ep_cfg:
        wanted = set()
        for spec in (config.get("eval_plan_sets") or {}).values():
            wanted.add(spec if isinstance(spec, str) else spec["split"])
        if config.get("include_eval_plan_train_as_training"):
            wanted.add("train")
        eval_plan_sets, ep_info = read_eval_plan(
            Path(ep_cfg["path"]), canonical, ep_cfg.get("sha256"), wanted)
        inputs["eval_plan"] = ep_info
        if config.get("include_eval_plan_train_as_training"):
            eval_train_ids = eval_plan_sets.get("train", set())
            tname = config.get("eval_plan_train_name", "evalplan_train_usable")
            train_sets[tname] = [canonical[cid] for cid in sorted(eval_train_ids)]
            inputs["plans"][tname] = {"name": tname, "source": "eval_plan_train_split",
                                      "rows": len(eval_train_ids),
                                      "usable_rows": len(eval_train_ids)}

    eval_sets, eval_provenance = load_eval_config(config, canonical, eval_plan_sets)
    inputs["eval_sets"] = eval_provenance
    if not train_sets:
        raise GateError("gate config defines no training plans")
    if not eval_sets:
        raise GateError("gate config defines no scored evaluation sets")

    policy = config.get("policy") or {}
    exact_policy = policy.get("exact") or {}
    max_id = int(exact_policy.get("max_id_overlaps", 0))
    max_ident = int(exact_policy.get("max_identical_items", 0))
    max_conflict = int(exact_policy.get("max_label_conflicts", 0))
    max_state_rate = float(exact_policy.get("max_state_repeat_rate", 0.0))
    # group/template hits are always measured; they gate only when a cap is given
    max_group = exact_policy.get("max_group_hits")
    max_group = None if max_group is None else int(max_group)
    max_template = exact_policy.get("max_template_hits")
    max_template = None if max_template is None else int(max_template)
    jev_policy = policy.get("jevbench") or {}
    max_jev = int(jev_policy.get("max_contaminated_items", 0))
    near_policy = policy.get("near_dup") or {}
    near_enabled = bool(near_policy.get("enabled", True))

    train_indices = {name: build_train_index(metas) for name, metas in train_sets.items()}
    failures: list[str] = []
    exact_results: dict[str, dict[str, Any]] = {}
    for ename, metas in eval_sets.items():
        exact_results[ename] = {}
        for tname, tidx in train_indices.items():
            res = exact_compare(metas, tidx)
            exact_results[ename][tname] = res
            if res["id_hits"] > max_id:
                failures.append(f"{ename} vs {tname}: id_hits={res['id_hits']} > {max_id}")
            if res["identical_items"] > max_ident:
                failures.append(f"{ename} vs {tname}: identical_items={res['identical_items']} > {max_ident}")
            if res["label_conflicts"] > max_conflict:
                failures.append(f"{ename} vs {tname}: label_conflicts={res['label_conflicts']} > {max_conflict}")
            if max_group is not None and res["group_hits"] > max_group:
                failures.append(f"{ename} vs {tname}: group_hits={res['group_hits']} > {max_group}")
            if max_template is not None and res["template_hits"] > max_template:
                failures.append(f"{ename} vs {tname}: template_hits={res['template_hits']} > {max_template}")
            if res["state_repeat_rate"] > max_state_rate:
                failures.append(f"{ename} vs {tname}: state_repeat_rate={res['state_repeat_rate']:.6f} > {max_state_rate}")

    jev_results: dict[str, Any] = {}
    jev_sets = {name: metas for name, metas in eval_sets.items()
                if name.startswith("jevbench") or any(m.get("jevbench") for m in metas[:1])}
    for jname, jmetas in jev_sets.items():
        jev_results[jname] = {}
        for tname, tmetas in train_sets.items():
            res = jevbench_shingle_check(jmetas, tmetas, int(jev_policy.get("min_shared_shingles", 3)))
            jev_results[jname][tname] = res
            if res["contaminated_items"] > max_jev:
                errs = _check_allowance(
                    f"jevbench_shingle:{jname} vs {tname}",
                    {"contaminated_items": res["contaminated_items"]}, jev_policy.get("allowance"))
                failures.extend(errs or [
                    f"{jname} vs {tname}: jevbench contaminated_items={res['contaminated_items']} > {max_jev}"])

    near_results: dict[str, Any] = {"enabled": near_enabled}
    if near_enabled:
        near = run_near_dup(eval_sets, train_sets, near_policy, workers)
        near_results.update(near)
        allowance = near_policy.get("allowance")
        for ename, by_train in near["results"].items():
            for tname, res in by_train.items():
                counts = {
                    "verified_near_dup_state_pairs": res["verified_near_dup_state_pairs"],
                    "answer_exposed_pairs": res["answer_exposed_pairs"],
                }
                if any(v > 0 for v in counts.values()):
                    errs = _check_allowance(f"near_dup:{ename} vs {tname}", counts, allowance)
                    if errs:
                        failures.extend(errs)
                    else:
                        near_results.setdefault("allowance_used", []).append(
                            {"eval_set": ename, "train_set": tname, "counts": counts})

    return {
        "schema": "krino-v2-leakage-gate/v1",
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "policy": policy,
        "inputs": inputs,
        "train_sets": {
            name: {"rows": len(metas), "unique_ids": len({m["id"] for m in metas}),
                   "sources": dict(Counter(m["source"] for m in metas))}
            for name, metas in train_sets.items()
        },
        "exact": exact_results,
        "jevbench_shingle": jev_results,
        "near_dup": near_results,
        "elapsed_seconds": time.time() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        result = run_gate(config, workers=max(1, args.workers))
    except GateError as exc:
        result = {"schema": "krino-v2-leakage-gate/v1", "verdict": "FAIL",
                  "failures": [str(exc)], "error": str(exc)}
    except Exception as exc:  # fail closed on any internal error
        result = {"schema": "krino-v2-leakage-gate/v1", "verdict": "FAIL",
                  "failures": [f"internal error: {exc!r}"], "error": repr(exc)}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(json.dumps({
        "verdict": result["verdict"],
        "n_failures": len(result.get("failures", [])),
        "first_failures": result.get("failures", [])[:20],
        "elapsed_seconds": result.get("elapsed_seconds"),
    }, indent=1))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
