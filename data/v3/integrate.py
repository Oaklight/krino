"""Integrate staged V3 generated rows with a migrated V2 batch under one global dedup and one global split.

Every candidate is checked, in order, against: the full pinned V2 corpus (admitted or not, so a V2
near-duplicate of a new row is caught), the already accepted candidates, and the protected references
(independent ``v3_gate`` on the final set).  Splits come from the global cluster hash, never from a legacy field.
Teacher soft labels are NOT merged here: they stay in their own namespaced ledger, keyed by row id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from data.intake.normalize import content_key
from data.v3 import gates as G
from data.v3 import migrate_v2 as M


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p: Path):
    for line in p.open(encoding="utf-8"):
        if line.strip():
            yield json.loads(line)


def prep(row: dict[str, Any], seed: str, frac: float) -> dict[str, Any]:
    c = G.canon(row) | {"label": row.get("label")}
    cid = row.get("cluster_id") or G.cluster_id(row)
    out = {k: row[k] for k in ("id", "source", "state", "question", "label", "provenance") if k in row}
    out.update(cluster_id=cid, split=G.global_split(cid, seed, frac), content_sha256=content_key(c),
               task_type=row["question"]["type"], origin=row.get("origin"))
    for k in ("old_id", "group", "generator", "solver", "domain", "difficulty", "shuffle", "option_ids", "seed", "policy", "legacy_split", "admission", "unicode_notice", "unicode_notice_sha256", "option_count", "generation_effort", "cluster_id"):
        if k in row:
            out[k] = row[k]
    return out


def union_state_clusters(rows: list[dict[str, Any]], seed: str, frac: float) -> int:
    """Rows that share one normalised state text (different questions about it) join one cluster, so they
    can never straddle train and eval.  The representative is the smallest cluster id of the component.
    Returns the number of rows whose cluster changed."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_state: dict[str, str] = {}
    for r in rows:
        find(r["cluster_id"])
        h = hashlib.sha256(G.canon(r)["state"].encode()).hexdigest()
        if h in by_state:
            a, b = find(by_state[h]), find(r["cluster_id"])
            if a != b:
                parent[max(a, b)] = min(a, b)
        else:
            by_state[h] = r["cluster_id"]
    changed = 0
    for r in rows:
        root = find(r["cluster_id"])
        if root != r["cluster_id"]:
            r["cluster_id"] = root
            changed += 1
        r["split"] = G.global_split(root, seed, frac)
    return changed


def integrate(v2_batch: Path | None, staged: list[tuple[str, Path]], v2_corpus: Path, protected: dict[str, Path],
              seed: str, frac: float, log=print) -> dict[str, Any]:
    idx_all = G.CandidateIndex()  # whole V2 corpus plus accepted new rows
    idx_acc = G.CandidateIndex()  # accepted rows of every origin (a migrated V2 row cannot collide with its own corpus copy)
    n_corpus = 0
    for r in read(v2_corpus):
        idx_all.add(G.canon(r) | {"label": r.get("label")})
        n_corpus += 1
    log(f"v2 corpus indexed: {n_corpus}")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    ids: set[str] = set()
    inputs = ([("v2_migrated", v2_batch)] if v2_batch else []) + staged
    for origin, path in inputs:
        for r in read(path):
            row = prep(dict(r, origin=origin), seed, frac)
            if row["id"] in ids:
                rejected.append({"id": row["id"], "origin": origin, "reason": "duplicate_id"})
                continue
            c = G.canon(row) | {"label": row.get("label")}
            hit = (idx_acc if origin == "v2_migrated" else idx_all).check(c)
            if hit:
                rejected.append({"id": row["id"], "origin": origin, "reason": hit[0], "matches": hit[1]})
                continue
            ids.add(row["id"])
            accepted.append(row)
            idx_acc.add(c)
            if origin != "v2_migrated":
                idx_all.add(c)
    merged = union_state_clusters(accepted, seed, frac)
    return {"accepted": accepted, "rejected": rejected, "v2_corpus_rows": n_corpus, "clusters_merged_by_state": merged}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-batch")
    ap.add_argument("--staged", action="append", default=[], help="origin=path")
    ap.add_argument("--v2-corpus", required=True)
    ap.add_argument("--protected", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    recipe = json.loads(G.RECIPE.read_text())
    seed, frac = recipe["split"]["seed"], float(recipe["split"]["eval_fraction"])
    protected = {kv.split("=", 1)[0]: Path(kv.split("=", 1)[1]) for kv in a.protected}
    if not protected:
        raise SystemExit("no protected references given")
    staged = [(kv.split("=", 1)[0], Path(kv.split("=", 1)[1])) for kv in a.staged]
    res = integrate(Path(a.v2_batch) if a.v2_batch else None, staged, Path(a.v2_corpus), protected, seed, frac)
    rows = res["accepted"]
    gate = M.v3_gate(rows, protected, {}, 0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rejected.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res["rejected"]))
    wrote = gate["passed"]
    if wrote:
        for name, keep in (("train.jsonl", "train"), ("dev.jsonl", "eval")):
            (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows if r["split"] == keep))
    cnt = lambda key: {k: dict(Counter(r["task_type"] for r in rows if r[key] == k)) for k in sorted({r[key] for r in rows})}
    man = {"schema": "v3-integrated-batch/v1", "accepted": False, "gate": gate, "batch_written": wrote,
           "inputs": {o: {"path_name": p.name, "sha256": sha_file(p)} for o, p in ([("v2_migrated", Path(a.v2_batch))] if a.v2_batch else []) + staged},
           "v2_corpus_rows_indexed": res["v2_corpus_rows"], "rows": len(rows),
           "by_origin_task": cnt("origin"), "by_split_task": cnt("split"),
           "clusters_merged_by_state": res["clusters_merged_by_state"], "rejected": len(res["rejected"]), "rejected_by_reason_origin": {f"{k[0]}|{k[1]}": v for k, v in Counter((r["origin"], r["reason"]) for r in res["rejected"]).items()},
           "split_seed": seed, "eval_fraction": frac,
           "files_sha256": {n: sha_file(out / n) for n in ("train.jsonl", "dev.jsonl", "rejected.jsonl") if (out / n).exists()}}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
    print(json.dumps({k: man[k] for k in ("rows", "rejected", "batch_written", "by_origin_task", "by_split_task")} | {"gate_passed": gate["passed"], "gate_checks": gate["checks"]}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
