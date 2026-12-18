#!/usr/bin/env python3
"""Independent exact + near-duplicate re-check and clean-eval whitelist builder.

This is a second implementation, deliberately sharing no matching code with
``scripts/check_v2_leakage_gate.py`` (the gate is "method A"; this file is
"method B"):

  * exact: NFKC + casefold + ``[^\\W_]+`` tokens joined by one space, SHA-1
    keys (the gate uses NFC, non-word collapsing and MD5);
  * near: exact Jaccard over word 4-gram sets, found with an exact
    prefix-filter set-similarity join. The join has no false negatives for the
    threshold (the gate uses char 5-gram MinHash/LSH with probabilistic
    recall). No hash-bucket decides a match.

Modes
  check      Flag every evaluation row that overlaps an active training set.
  whitelist  check, union the flags with a gate result (method A), drop whole
             (source, group) clusters that contain any flagged row, and write
             the surviving ids as an EXPLORATORY clean-eval whitelist.
  recheck    Re-run ``check`` on only the whitelisted ids; the whitelist is
             accepted only when every set reports zero flags.

The config uses the gate's schema (canonical, plans, eval_plan, eval_sets,
eval_plan_sets, source_benchmarks). Host paths live in the config and are never
committed. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
JEV_TIERS = ("easy", "hard", "original")
SCHEMA = "krino-independent-leakage-check/v1"
WHITELIST_SCHEMA = "krino-clean-eval-whitelist/v1"


class CheckError(RuntimeError):
    pass


# --------------------------------------------------------------------- keys
def tokens(text: Any) -> list[str]:
    return TOKEN.findall(unicodedata.normalize("NFKC", str(text)).casefold())


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def _norm(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _norm(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_norm(v) for v in value]
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    return value


def label_key(label: Any) -> str:
    if isinstance(label, bool):
        return "true" if label else "false"
    text = str(label).strip().casefold()
    if text in {"1", "yes", "y"}:
        return "true"
    if text in {"0", "no", "n"}:
        return "false"
    try:
        return repr(float(text))
    except ValueError:
        return text


def canonical_id(row_id: Any) -> str:
    value = str(row_id)
    return value.split(":", 1)[1] if value.startswith("corpus:") else value


def row_meta(rec: dict[str, Any], row_id: str | None = None) -> dict[str, Any]:
    state = str(rec.get("state", ""))
    question = json.dumps(_norm(rec.get("question") or {}), sort_keys=True,
                          ensure_ascii=False, separators=(",", ":"))
    state_key = sha1(" ".join(tokens(state)))
    return {
        "id": str(row_id if row_id is not None else rec.get("id", "")),
        "source": rec.get("source") or "",
        "group": rec.get("group"),
        "state": state,
        "state_key": state_key,
        "item_key": sha1(state_key + "\x1f" + question),
        "label": label_key(rec.get("label")),
    }


# ------------------------------------------------------------------ loading
def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_canonical(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    path = Path(cfg["path"])
    pinned = cfg.get("sha256")
    if pinned and sha256_file(path) != pinned:
        raise CheckError(f"canonical sha256 mismatch for {path}")
    return {m["id"]: m for m in (row_meta(r) for r in iter_jsonl(path))}


def read_plan(path: Path, pinned: str | None, canonical: dict[str, dict[str, Any]],
              want_splits: set[str] | None = None) -> dict[str, set[str]]:
    """Return {split: usable canonical ids}; ``answerable == False`` rows are masked."""
    if pinned and sha256_file(path) != pinned:
        raise CheckError(f"plan sha256 mismatch for {path}")
    out: dict[str, set[str]] = defaultdict(set)
    for row in iter_jsonl(path):
        cid = canonical_id(row["row_id"])
        if cid not in canonical:
            raise CheckError(f"plan row {cid} not in canonical")
        split = row.get("internal_split", row.get("split", "train"))
        if want_splits is not None and split not in want_splits:
            continue
        if row.get("answerable") is not False:
            out[split].add(cid)
    return out


def build_sets(config: dict[str, Any]) -> tuple[dict[str, list[dict[str, Any]]],
                                                 dict[str, list[dict[str, Any]]]]:
    canonical = load_canonical(config["canonical"])
    train: dict[str, list[dict[str, Any]]] = {}
    for plan in config.get("plans", []):
        ids = read_plan(Path(plan["path"]), plan.get("sha256"), canonical)
        usable = set().union(*ids.values()) if ids else set()
        train[plan["name"]] = [canonical[i] for i in sorted(usable)]
    ep_sets: dict[str, set[str]] = {}
    if config.get("eval_plan"):
        ep = config["eval_plan"]
        wanted = {s if isinstance(s, str) else s["split"]
                  for s in (config.get("eval_plan_sets") or {}).values()}
        if config.get("include_eval_plan_train_as_training"):
            wanted.add("train")
        ep_sets = read_plan(Path(ep["path"]), ep.get("sha256"), canonical, wanted)
        if config.get("include_eval_plan_train_as_training"):
            name = config.get("eval_plan_train_name", "evalplan_train_usable")
            train[name] = [canonical[i] for i in sorted(ep_sets.get("train", set()))]
    evals: dict[str, list[dict[str, Any]]] = {}
    for name, spec in (config.get("eval_sets") or {}).items():
        kind, path = spec["kind"], Path(spec["path"])
        if kind == "jevbench_dir":
            rows = []
            for tier in JEV_TIERS:
                for task in iter_jsonl(path / f"{tier}.jsonl"):
                    state = task["state"]
                    if not isinstance(state, str):
                        state = json.dumps(state, indent=2, ensure_ascii=False)
                    q = {"type": task["question"]["type"],
                         "instructions": task["question"]["instructions"]}
                    if task["question"].get("criteria") is not None:
                        q["criteria"] = task["question"]["criteria"]
                    rows.append(row_meta({"id": task["id"], "state": state, "question": q,
                                          "label": task["expected"], "source": "jevbench",
                                          "group": task.get("group") or task.get("family")}))
        elif kind == "jsonl":
            rows = [row_meta(r) for r in iter_jsonl(path)
                    if spec.get("split") is None or r.get("split") == spec["split"]]
        elif kind == "canonical_ids":
            ids = [str(i) for i in json.loads(path.read_text()).get("ids", [])]
            missing = [i for i in ids if i not in canonical]
            if missing:
                raise CheckError(f"{name}: {len(missing)} ids not in canonical")
            rows = [canonical[i] for i in sorted(set(ids))]
        else:
            raise CheckError(f"unknown eval set kind {kind!r}")
        if not rows:
            raise CheckError(f"eval set {name} has zero rows")
        evals[name] = rows
    for name, spec in (config.get("eval_plan_sets") or {}).items():
        split = spec if isinstance(spec, str) else spec["split"]
        skip = set() if isinstance(spec, str) else set(spec.get("exclude_sources", []))
        rows = [canonical[i] for i in sorted(ep_sets.get(split, set()))
                if canonical[i]["source"] not in skip]
        if not rows:
            raise CheckError(f"eval set {name} has zero rows")
        evals[name] = rows
    src = config.get("source_benchmarks")
    if src:
        include = set(src["include"]) if src.get("include") is not None else None
        for path in sorted(Path(src["path"]).glob("*.jsonl")):
            if path.stem in set(src.get("exclude", [])) or (include is not None and path.stem not in include):
                continue
            rows = [row_meta(r) for r in iter_jsonl(path) if r.get("split") == "test"]
            if rows:
                evals[f"source:{path.stem}"] = rows
    if not train or not evals:
        raise CheckError("config defines no training sets or no eval sets")
    empty = [name for name, rows in train.items() if not rows]
    if empty:
        raise CheckError(f"training set(s) with zero usable rows: {empty}")
    return train, evals


# -------------------------------------------------------------------- exact
def exact_flags(rows: list[dict[str, Any]], train: list[dict[str, Any]]) -> dict[str, list[str]]:
    ids = {m["id"] for m in train}
    states = {m["state_key"] for m in train}
    items: dict[str, set[str]] = defaultdict(set)
    for m in train:
        items[m["item_key"]].add(m["label"])
    out: dict[str, list[str]] = {"id": [], "state": [], "identical": [], "conflict": []}
    for m in rows:
        if m["id"] in ids:
            out["id"].append(m["id"])
        if m["state_key"] in states:
            out["state"].append(m["id"])
        labels = items.get(m["item_key"])
        if labels:
            out["identical" if m["label"] in labels else "conflict"].append(m["id"])
    return out


# --------------------------------------------------------------------- near
def gram_set(text: str, n: int) -> frozenset[int]:
    words = tokens(text)
    if not words:
        return frozenset()

    def h(parts: list[str]) -> int:
        return int.from_bytes(hashlib.blake2b(" ".join(parts).encode(), digest_size=8).digest(), "big")

    if len(words) < n:
        return frozenset({h(words)})
    return frozenset(h(words[i:i + n]) for i in range(len(words) - n + 1))


_G: dict[str, Any] = {}


def _ordered(grams: frozenset[int], df: dict[int, int]) -> list[int]:
    return sorted(grams, key=lambda g: (df.get(g, 0), g))


def _prefix_len(size: int, threshold: float) -> int:
    return max(size - math.ceil(threshold * size - 1e-12) + 1, 0)


def build_join_index(train_states: dict[str, tuple[str, int]], n: int, threshold: float):
    grams = {k: gram_set(text, n) for k, (text, _) in train_states.items()}
    df: dict[int, int] = defaultdict(int)
    for g in grams.values():
        for x in g:
            df[x] += 1
    postings: dict[int, list[str]] = defaultdict(list)
    for k, g in grams.items():
        ordered = _ordered(g, df)
        for x in ordered[:_prefix_len(len(ordered), threshold)]:
            postings[x].append(k)
    return grams, dict(df), dict(postings)


def _probe(task: tuple[list[tuple[str, str]], int, float]) -> list[tuple[str, str, float, int]]:
    items, n, threshold = task
    grams, df, postings, masks = _G["grams"], _G["df"], _G["postings"], _G["masks"]
    hits = []
    for ekey, text in items:
        e = gram_set(text, n)
        if not e:
            continue
        ordered = _ordered(e, df)
        cand: set[str] = set()
        for x in ordered[:_prefix_len(len(ordered), threshold)]:
            cand.update(postings.get(x, ()))
        best: dict[int, tuple[float, str]] = {}
        for tkey in cand:
            t = grams[tkey]
            if len(t) < threshold * len(e) or len(e) < threshold * len(t):
                continue
            inter = len(e & t)
            jac = inter / (len(e) + len(t) - inter)
            if jac >= threshold:
                for bit in (1, 2, 4, 8, 16, 32):
                    if masks[tkey] & bit and jac > best.get(bit, (0.0, ""))[0]:
                        best[bit] = (jac, tkey)
        for bit, (jac, tkey) in best.items():
            hits.append((ekey, tkey, jac, bit))
    return hits


def near_flags(evals: dict[str, list[dict[str, Any]]], train: dict[str, list[dict[str, Any]]],
               n: int, threshold: float, workers: int) -> dict[str, dict[str, dict[str, Any]]]:
    names = list(train)
    if len(names) > 6:
        raise CheckError("at most six training sets are supported")
    bit_of = {name: 1 << i for i, name in enumerate(names)}
    train_states: dict[str, tuple[str, int]] = {}
    train_ids_by_state: dict[str, list[str]] = defaultdict(list)
    for name, rows in train.items():
        for m in rows:
            text, mask = train_states.get(m["state_key"], (m["state"], 0))
            train_states[m["state_key"]] = (text, mask | bit_of[name])
            train_ids_by_state[m["state_key"]].append(m["id"])
    grams, df, postings = build_join_index(train_states, n, threshold)
    _G.update(grams=grams, df=df, postings=postings,
              masks={k: v[1] for k, v in train_states.items()})
    eval_states: dict[str, str] = {}
    rows_by_state: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for ename, rows in evals.items():
        for m in rows:
            eval_states[m["state_key"]] = m["state"]
            rows_by_state[m["state_key"]][ename].append(m["id"])
    items = sorted(eval_states.items())
    chunk = max(1, min(200, len(items) // max(workers * 4, 1) or 1))
    tasks = [(items[i:i + chunk], n, threshold) for i in range(0, len(items), chunk)]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            results = [h for part in pool.imap_unordered(_probe, tasks) for h in part]
    else:
        results = [h for t in tasks for h in _probe(t)]
    out: dict[str, dict[str, dict[str, Any]]] = {
        e: {t: {"flagged_ids": set(), "max_jaccard": 0.0, "pairs": 0, "sample": []} for t in names}
        for e in evals}
    for ekey, tkey, jac, bit in sorted(results, key=lambda r: (r[0], r[1], r[3])):
        tname = next(t for t, b in bit_of.items() if b == bit)
        for ename, ids in rows_by_state[ekey].items():
            cur = out[ename][tname]
            cur["flagged_ids"].update(ids)
            cur["pairs"] += 1
            cur["max_jaccard"] = max(cur["max_jaccard"], round(jac, 4))
            if len(cur["sample"]) < 20:
                cur["sample"].append({"eval_id": ids[0], "train_id": train_ids_by_state[tkey][0],
                                      "word_jaccard": round(jac, 4)})
    return out


# ------------------------------------------------------------------ drivers
def run_check(config: dict[str, Any], *, n: int = 4, threshold: float = 0.5, workers: int = 1,
              restrict: dict[str, set[str]] | None = None) -> dict[str, Any]:
    started = time.time()
    train, evals = build_sets(config)
    if restrict is not None:
        evals = {e: [m for m in rows if m["id"] in restrict[e]]
                 for e, rows in evals.items() if e in restrict}
        evals = {e: rows for e, rows in evals.items() if rows}
    near = near_flags(evals, train, n, threshold, workers) if evals else {}
    sets: dict[str, Any] = {}
    for ename, rows in evals.items():
        per_train: dict[str, Any] = {}
        flagged: set[str] = set()
        for tname, trows in train.items():
            ex = exact_flags(rows, trows)
            nr = near[ename][tname]
            per_train[tname] = {
                "exact": {k: {"count": len(set(v)), "ids": sorted(set(v))} for k, v in ex.items()},
                "near_word": {"pairs": nr["pairs"], "max_jaccard": nr["max_jaccard"],
                              "count": len(nr["flagged_ids"]),
                              "ids": sorted(nr["flagged_ids"]), "sample": nr["sample"]},
            }
            for v in ex.values():
                flagged.update(v)
            flagged.update(nr["flagged_ids"])
        sets[ename] = {"rows": len(rows), "flagged_rows": len(flagged),
                       "flagged_ids": sorted(flagged), "per_train": per_train}
    return {"schema": SCHEMA,
            "method": "independent: NFKC/SHA-1 exact + word n-gram exact Jaccard prefix-filter join",
            "near_n": n, "near_threshold": threshold,
            "train_sets": {k: len(v) for k, v in train.items()},
            "sets": sets, "elapsed_seconds": round(time.time() - started, 1)}


def gate_flagged_ids(gate_result: dict[str, Any]) -> dict[str, set[str]]:
    """Union of every eval id the gate (method A) exposed, per eval set."""
    out: dict[str, set[str]] = defaultdict(set)
    for ename, by_train in (gate_result.get("exact") or {}).items():
        for res in by_train.values():
            for key in ("id_hit_ids", "identical_ids", "label_conflict_ids", "state_hit_ids"):
                out[ename].update(res.get(key, []))
    for ename, by_train in ((gate_result.get("near_dup") or {}).get("results") or {}).items():
        for res in by_train.values():
            if "eval_ids_exposed" not in res:
                raise CheckError(f"gate result lacks eval_ids_exposed for {ename}; rerun the hardened gate")
            out[ename].update(res["eval_ids_exposed"])
    return out


def build_whitelist(config: dict[str, Any], gate_result: dict[str, Any],
                    check_result: dict[str, Any], *, cluster_disjoint: bool = False) -> dict[str, Any]:
    """Rows clean under BOTH methods, minus whole (source, group) clusters holding any flagged row.

    With ``cluster_disjoint`` a row is also dropped when its (source, group) cluster holds any
    row of any active training set (the held-out-cluster contract of the abstention instrument).
    """
    train, evals = build_sets(config)
    train_clusters = {(m["source"], m["group"]) for rows in train.values() for m in rows if m["group"]}
    gate_ids = gate_flagged_ids(gate_result)
    sets: dict[str, Any] = {}
    for ename, rows in evals.items():
        if ename not in check_result["sets"]:
            raise CheckError(f"independent check has no result for {ename}")
        a = set(gate_ids.get(ename, set()))
        b = set(check_result["sets"][ename]["flagged_ids"])
        bad = a | b
        bad_clusters = {(m["source"], m["group"]) for m in rows if m["id"] in bad and m["group"]}
        in_train_cluster = {m["id"] for m in rows
                            if cluster_disjoint and m["group"] and (m["source"], m["group"]) in train_clusters}
        clean = [m["id"] for m in rows
                 if m["id"] not in bad and m["id"] not in in_train_cluster
                 and not (m["group"] and (m["source"], m["group"]) in bad_clusters)]
        sets[ename] = {
            "rows": len(rows), "clean_rows": len(clean),
            "dropped": {"method_a_flagged": len(a), "method_b_flagged": len(b),
                        "flagged_by_both": len(a & b), "only_a": len(a - b), "only_b": len(b - a),
                        "cluster_propagation": len(rows) - len(clean) - len(bad | in_train_cluster),
                        "in_training_cluster": len(in_train_cluster)},
            "clean_ids_sha256": ids_sha256(clean), "clean_ids": sorted(clean),
        }
    return {"schema": WHITELIST_SCHEMA, "status": "exploratory",
            "use": ("Exploratory clean-subset evaluation only. Not a formal P2 pre-registered set; "
                    "a post-hoc filtered subset must not replace a pre-registered evaluation population."),
            "cluster_disjoint_from_training": cluster_disjoint,
            "gate_verdict_of_source_run": gate_result.get("verdict"),
            "gate_near_dup_basis": (gate_result.get("near_dup") or {}).get("basis"),
            "independent_check_basis": {k: check_result[k] for k in ("method", "near_n", "near_threshold")},
            "sets": sets}


def whitelist_restrict(whitelist: dict[str, Any]) -> dict[str, set[str]]:
    return {name: set(spec["clean_ids"]) for name, spec in whitelist["sets"].items() if spec["clean_ids"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("check", "whitelist", "recheck"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gate-result", type=Path)
    parser.add_argument("--check-result", type=Path, help="whitelist mode: reuse a check output")
    parser.add_argument("--whitelist", type=Path, help="recheck mode: whitelist to verify")
    parser.add_argument("--cluster-disjoint", action="store_true",
                        help="whitelist mode: also drop rows whose (source, group) cluster holds any training row")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--word-n", type=int, default=4)
    parser.add_argument("--jaccard", type=float, default=0.5)
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        code = 0
        if args.mode == "check":
            result = run_check(config, n=args.word_n, threshold=args.jaccard, workers=args.workers)
        elif args.mode == "whitelist":
            if not args.gate_result:
                parser.error("whitelist needs --gate-result")
            check = (json.loads(args.check_result.read_text()) if args.check_result else
                     run_check(config, n=args.word_n, threshold=args.jaccard, workers=args.workers))
            result = build_whitelist(config, json.loads(args.gate_result.read_text()), check,
                                     cluster_disjoint=args.cluster_disjoint)
        else:
            if not args.whitelist:
                parser.error("recheck needs --whitelist")
            wl = json.loads(args.whitelist.read_text())
            result = run_check(config, n=args.word_n, threshold=args.jaccard, workers=args.workers,
                               restrict=whitelist_restrict(wl))
            residual = {n: s["flagged_rows"] for n, s in result["sets"].items() if s["flagged_rows"]}
            result["verdict"] = "PASS" if not residual else "FAIL"
            result["residual_flagged_by_set"] = residual
            code = 0 if not residual else 1
    except CheckError as exc:  # fail closed
        result, code = {"schema": SCHEMA, "verdict": "FAIL", "error": str(exc)}, 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("schema", "verdict", "error", "residual_flagged_by_set") if k in result}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
