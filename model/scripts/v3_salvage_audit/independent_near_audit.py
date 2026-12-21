"""Independent near-duplicate, R1 id and seal audit (stdlib only, read-only).

It re-implements the gate's normalisation and character 5-gram Jaccard check
from the criteria text instead of importing the gate, so a bug in the gate
or in a driver script cannot hide in both. Train and eval states are kept in
separate sets: an eval state equal to a train state is reported as an exact
pair and is never dropped.

Usage:
    python independent_near_audit.py CONFIG_JSON OUT_JSON

CONFIG_JSON keys:
    cases: list of {name, train, others: {label: path}}  (jsonl paths)
    r1: train, eval, parent_train, parent_eval, heldout_ids_json, refs_dir
    seal: dir, file
    within_train: list of {name, train}  (optional; near pairs inside one train file)
    workers (default 8)
    threshold (default 0.7), shingle_chars (default 5)
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import multiprocessing as mp
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm(text: object) -> str:
    folded = unicodedata.normalize("NFC", str(text)).casefold()
    return " ".join(re.sub(r"\W+", " ", folded).split())


def shingles(s: str, n: int) -> frozenset[str]:
    if len(s) <= n:
        return frozenset({s}) if s else frozenset()
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def state_of(rec: dict) -> str:
    t = rec.get("state") or rec.get("text")
    if not isinstance(t, str):
        t = json.dumps(t, sort_keys=True, ensure_ascii=False)
    return t


def row_key(rec: dict) -> str:
    return str(rec.get("old_id") or rec.get("id"))


def distinct_states(rows: list[dict]) -> dict[str, str]:
    """Map normalized state to the first row id (distinct states only)."""
    out: dict[str, str] = {}
    for r in rows:
        out.setdefault(norm(state_of(r)), row_key(r))
    return out


def pairs(
    train: dict[str, str], other: dict[str, str], thr: float, n: int
) -> tuple[list, list]:
    exact = [(train[s], other[s]) for s in other if s in train]
    tsh = sorted(
        ((len(sh), s, sh) for s, sh in ((s, shingles(s, n)) for s in train)),
        key=lambda x: x[0],
    )
    lens = [x[0] for x in tsh]
    near = []
    for s, oid in other.items():
        a = shingles(s, n)
        la = len(a)
        # Jaccard >= thr needs thr * la <= lb <= la / thr
        lo = bisect.bisect_left(lens, math.ceil(thr * la - 1e-9))
        hi = bisect.bisect_right(lens, math.floor(la / thr + 1e-9))
        for lb, t, b in tsh[lo:hi]:
            if t == s:
                continue  # the equal pair is an exact pair, not a near pair
            inter = len(a & b)
            union = la + lb - inter
            j = inter / union if union else 0.0
            if j >= thr:
                near.append((train[t], oid, round(j, 4)))
    return exact, near


def run_case(case: dict, thr: float, n: int) -> dict:
    train_rows = read_jsonl(case["train"])
    train = distinct_states(train_rows)
    res: dict = {
        "name": case["name"],
        "train_path": case["train"],
        "train_sha256": sha256_file(case["train"]),
        "train_rows": len(train_rows),
        "train_distinct_states": len(train),
        "others": {},
    }
    for label, path in case["others"].items():
        rows = read_jsonl(path)
        other = distinct_states(rows)
        exact, near = pairs(train, other, thr, n)
        res["others"][label] = {
            "path": path,
            "sha256": sha256_file(path),
            "rows": len(rows),
            "distinct_states": len(other),
            "exact_state_pairs": len(exact),
            "near_pairs": len(near),
            "exact_examples": exact[:5],
            "near_examples": near[:5],
        }
    res["exact_total"] = sum(v["exact_state_pairs"] for v in res["others"].values())
    res["near_total"] = sum(v["near_pairs"] for v in res["others"].values())
    res["result"] = "PASS" if not (res["exact_total"] or res["near_total"]) else "FAIL"
    return res


_WT: dict = {}


def _wt_chunk(rng: tuple[int, int]) -> list[tuple[int, int, float]]:
    order, sets, thr = _WT["order"], _WT["sets"], _WT["thr"]
    out = []
    for ii in range(*rng):
        a = sets[order[ii]]
        la = len(a)
        for jj in range(ii + 1, len(order)):
            b = sets[order[jj]]
            lb = len(b)
            if la < thr * lb:
                break
            inter = len(a & b)
            union = la + lb - inter
            if union and inter / union >= thr:
                out.append((order[ii], order[jj], round(inter / union, 4)))
    return out


def within_train(case: dict, thr: float, n: int, workers: int) -> dict:
    """Near pairs among distinct train states; splits same-cluster from cross-cluster."""
    rows = read_jsonl(case["train"])
    states: dict[str, int] = {}
    info: list[dict] = []
    for r in rows:
        k = norm(state_of(r))
        if k not in states:
            states[k] = len(info)
            info.append(
                {"id": row_key(r), "clusters": set(), "family": r.get("source_family")}
            )
        info[states[k]]["clusters"].add(r.get("cluster_id"))
    keys = list(states)
    sets = [shingles(k, n) for k in keys]
    order = sorted(range(len(keys)), key=lambda i: len(sets[i]))
    _WT.update(order=order, sets=sets, thr=thr)
    step = max(1, len(order) // (workers * 16))
    chunks = [(i, min(i + step, len(order))) for i in range(0, len(order), step)]
    with mp.get_context("fork").Pool(workers) as pool:
        found = [x for part in pool.map(_wt_chunk, chunks) for x in part]
    same = cross = 0
    fam: Counter = Counter()
    cross_ex = []
    for i, j, jac in found:
        if info[i]["clusters"] & info[j]["clusters"]:
            same += 1
        else:
            cross += 1
            fam[tuple(sorted((str(info[i]["family"]), str(info[j]["family"]))))] += 1
            if len(cross_ex) < 5:
                cross_ex.append((info[i]["id"], info[j]["id"], jac))
    return {
        "name": case["name"],
        "train_path": case["train"],
        "train_sha256": sha256_file(case["train"]),
        "train_rows": len(rows),
        "distinct_states": len(keys),
        "near_pairs_total": len(found),
        "near_pairs_same_cluster": same,
        "near_pairs_cross_cluster": cross,
        "cross_cluster_family_pairs_top": [
            [list(k), v] for k, v in fam.most_common(10)
        ],
        "cross_cluster_examples": cross_ex,
    }


def r1_audit(cfg: dict) -> dict:
    tr = read_jsonl(cfg["train"])
    ev = read_jsonl(cfg["eval"])
    ptr = read_jsonl(cfg["parent_train"])
    pev = read_jsonl(cfg["parent_eval"])
    tid, eid = [row_key(r) for r in tr], [row_key(r) for r in ev]
    with open(cfg["heldout_ids_json"]) as f:
        held = {str(x) for x in json.load(f)["ids"]}
    ref_ids = {}
    for p in sorted(Path(cfg["refs_dir"]).glob("*.jsonl")):
        ref_ids[p.stem] = {str(r.get("id")) for r in read_jsonl(p)}
    tset, eset = set(tid), set(eid)
    tstate = {norm(state_of(r)) for r in tr}
    estate = {norm(state_of(r)) for r in ev}
    return {
        "train_rows": len(tr),
        "eval_rows": len(ev),
        "train_ids_unique": len(tset) == len(tid),
        "eval_ids_unique": len(eset) == len(eid),
        "train_eval_id_overlap": len(tset & eset),
        "train_eval_cluster_overlap": len(
            {r["cluster_id"] for r in tr} & {r["cluster_id"] for r in ev}
        ),
        "train_eval_merged_cluster_overlap": len(
            {r.get("merged_cluster_id") for r in tr}
            & {r.get("merged_cluster_id") for r in ev}
        ),
        "train_eval_state_overlap": len(tstate & estate),
        "train_ids_in_heldout_6400": len(tset & held),
        "eval_ids_in_heldout_6400": len(eset & held),
        "ids_in_protected_refs": {
            k: {"train": len(tset & v), "eval": len(eset & v)}
            for k, v in ref_ids.items()
        },
        "train_research_tier": dict(Counter(r.get("research_tier") for r in tr)),
        "eval_research_tier": dict(Counter(r.get("research_tier") for r in ev)),
        "eval_rows_with_benchmark_provenance": sum(
            1 for r in ev if r.get("benchmark_provenance")
        ),
        "train_rows_with_benchmark_provenance": sum(
            1 for r in tr if r.get("benchmark_provenance")
        ),
        "research_only_all_true": all(r.get("research_only") is True for r in tr + ev),
        "releasable_true_rows": sum(1 for r in tr + ev if r.get("releasable") is True),
        "id_set_vs_parent": {
            "train_only_in_r1": len(tset - {row_key(r) for r in ptr}),
            "train_only_in_parent": len({row_key(r) for r in ptr} - tset),
            "eval_only_in_r1": len(eset - {row_key(r) for r in pev}),
            "eval_only_in_parent": len({row_key(r) for r in pev} - eset),
        },
    }


def seal_audit(cfg: dict) -> dict:
    base = Path(cfg["dir"])
    with open(base / cfg["file"]) as f:
        lines = [x.rstrip("\n") for x in f if x.strip()]
    entries, bad = [], 0
    for ln in lines:
        m = re.match(r"^([0-9a-f]{64})  (.+)$", ln)
        if not m:
            entries.append({"line": ln, "status": "MALFORMED"})
            bad += 1
            continue
        want, rel = m.groups()
        p = base / rel
        if not p.is_file():
            entries.append({"path": rel, "status": "MISSING"})
            bad += 1
            continue
        got = sha256_file(p)
        ok = got == want
        bad += not ok
        entries.append(
            {"path": rel, "sha256": got, "status": "OK" if ok else "MISMATCH"}
        )
    return {
        "seal_file": cfg["file"],
        "seal_file_sha256": sha256_file(base / cfg["file"]),
        "entries": entries,
        "listed": len(lines),
        "not_ok": bad,
        "result": "PASS" if bad == 0 and lines else "FAIL",
    }


def main(argv: list[str]) -> int:
    with open(argv[1]) as f:
        cfg = json.load(f)
    thr = float(cfg.get("threshold", 0.7))
    n = int(cfg.get("shingle_chars", 5))
    out = {
        "schema": "krino.v3.independent_near_audit/1",
        "threshold": thr,
        "shingle_chars": n,
        "cases": [run_case(c, thr, n) for c in cfg["cases"]],
        "within_train": [
            within_train(c, thr, n, int(cfg.get("workers", 8)))
            for c in cfg.get("within_train", [])
        ],
        "r1": r1_audit(cfg["r1"]),
        "seal": seal_audit(cfg["seal"]),
    }
    with open(argv[2], "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    for c in out["cases"]:
        print(
            c["name"], c["result"], "exact", c["exact_total"], "near", c["near_total"]
        )
    for w in out["within_train"]:
        print(
            "within_train",
            w["name"],
            w["near_pairs_total"],
            "same_cluster",
            w["near_pairs_same_cluster"],
            "cross_cluster",
            w["near_pairs_cross_cluster"],
        )
    print(
        "seal",
        out["seal"]["result"],
        out["seal"]["not_ok"],
        "of",
        out["seal"]["listed"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
