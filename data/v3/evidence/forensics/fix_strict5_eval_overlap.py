#!/usr/bin/env python3
"""Write a new versioned copy of a staged tier without the clusters that overlap the eval split.

usage: fix_strict5_eval_overlap.py <staged_dir> <eval_jsonl> <expect_eval_sha256> <out_dir>

Overlap = normalized-text Jaccard >= 0.7 over character 5-grams (the eval gate's definition),
which includes identical normalized states. Every staged row in the same ingest cluster, or the
same family group, as an overlapping row moves to quarantine in the output. The eval file is read
only and stays byte-identical. Inputs are never modified; out_dir must not exist.
Exit code 1 if any overlap remains after the repair.
"""
import hashlib, json, os, re, sys, unicodedata, collections

def norm(t):
    return " ".join(re.sub(r"\W+", " ", unicodedata.normalize("NFC", str(t)).casefold()).split())

def sh(n, k=5):
    return frozenset({n}) if len(n) <= k and n else frozenset(n[i:i + k] for i in range(len(n) - k + 1))

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def state_pairs(rows, evals):
    A = collections.defaultdict(list); B = collections.defaultdict(list)
    for i, s in rows.items(): A[s].append(i)
    for i, s in evals.items(): B[s].append(i)
    SA = {s: sh(s) for s in A}; SB = {s: sh(s) for s in B}
    out = []
    for a, x in SA.items():
        for b, y in SB.items():
            if x and y:
                j = len(x & y) / len(x | y)
                if j >= 0.7:
                    out.append({"jaccard": round(j, 4), "exact_normalized": a == b,
                                "staged_ids": sorted(A[a]), "eval_ids": sorted(B[b])})
    return sorted(out, key=lambda p: (-p["jaccard"], p["staged_ids"]))

def main(sd, evf, expect, out):
    assert sha_file(evf) == expect, "eval file hash differs from the pinned one"
    os.makedirs(out, exist_ok=False)
    rd = lambda n: [json.loads(l) for l in open(f"{sd}/{n}.jsonl") if l.strip()]
    rows, meta = rd("rows"), rd("meta")
    R = {r["id"]: r for r in rows}; M = {m["id"]: m for m in meta}
    evrows = [json.loads(l) for l in open(evf) if l.strip()]
    E = {e["old_id"]: norm(e["state"]) for e in evrows}
    before = state_pairs({i: norm(r["state"]) for i, r in R.items()}, E)
    hit = {i for p in before for i in p["staged_ids"]}
    clusters = {M[i]["cluster_id"] for i in hit}; groups = {R[i]["group"] for i in hit}
    moved = {i for i in R if M[i]["cluster_id"] in clusters or R[i]["group"] in groups}
    keep = {i for i in R if i not in moved}
    after = state_pairs({i: norm(R[i]["state"]) for i in keep}, E)
    def write(name, items):
        with open(f"{out}/{name}.jsonl", "w") as g:
            for l in open(f"{sd}/{name}.jsonl"):
                if l.strip() and json.loads(l).get("id", json.loads(l).get("row_id")) in items:
                    g.write(l if l.endswith("\n") else l + "\n")
    for n in ("rows", "meta", "TEXT"):
        write(n, keep)
    with open(f"{out}/quarantined_eval_overlap.jsonl", "w") as g:
        for i in sorted(moved):
            g.write(json.dumps({"id": i, "group": R[i]["group"], "cluster_id": M[i]["cluster_id"],
                                "reason": "cluster_overlaps_s2r4_eval", "direct_match": i in hit}, sort_keys=True) + "\n")
    json.dump({"before": before, "after": after}, open(f"{out}/overlap_pairs.json", "w"), indent=1, sort_keys=True)
    man = {"schema": "krino.v3.staged_tier_repair/1", "version": "R1", "evidence_class": "candidate, not admitted",
           "inputs": {n: sha_file(f"{sd}/{n}.jsonl") for n in ("rows", "meta", "TEXT")} | {"eval": expect},
           "counts": {"staged_rows": len(R), "kept": len(keep), "quarantined": len(moved), "directly_matched_rows": len(hit),
                      "clusters_moved": len(clusters), "groups_moved": len(groups),
                      "state_pairs_before": len(before), "exact_before": sum(p["exact_normalized"] for p in before),
                      "near_before": sum(not p["exact_normalized"] for p in before), "state_pairs_after": len(after)},
           "outputs": {n: sha_file(f"{out}/{n}") for n in sorted(os.listdir(out))},
           "rule": "normalized-text char 5-gram Jaccard >= 0.7 (includes identical states); whole cluster and family group move",
           "eval_file_modified": False}
    man["manifest_sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    json.dump(man, open(f"{out}/manifest.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(man["counts"], indent=1)); print("manifest_sha256", man["manifest_sha256"])
    return 1 if after else 0

if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
