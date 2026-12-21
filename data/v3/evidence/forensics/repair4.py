"""Exhaustive repair: every train-vs-eval row pair is compared (size-bounded, no sketch), under both the gate's definition and
the registry's own; clusters of any pair with char-5-gram Jaccard >= 0.7 are merged and re-split until no such pair remains.
New files only."""
import json, sys, re, hashlib, unicodedata, bisect
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
IND, REPO, CORPUS, SEED, FRAC, PROT, REFDIR, SRC, TAG = sys.argv[1:10]; FRAC = float(FRAC)
sys.path.insert(0, REPO)
from data.v3 import gates as G
from data.intake.leakage import ReferenceIndex
from data.intake.normalize import norm_sha256, sha256_json, normalise_text
IND = Path(IND)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
rows = []
for sp in ("train", "eval"): rows += [json.loads(l) for l in open(IND / f"{sp}.{SRC}.jsonl")]
expl_clusters = {r["merged_cluster_id"] for r in rows if r["tier"] != "strict"}
moved = 0
for r in rows:
    if r["merged_cluster_id"] in expl_clusters and r["split"] != "train": r["split"] = "train"; moved += 1
print("rows moved from eval to train because their merged cluster holds an exploratory row:", moved, flush=True)
need = {r["old_id"] for r in rows}; V2 = {}
for l in open(CORPUS, encoding="utf-8"):
    if '"id"' in l:
        d = json.loads(l)
        if d["id"] in need: V2[d["id"]] = d
def grams(s): return {s[i:i + 5] for i in range(len(s) - 4)} if len(s) > 5 else ({s} if s else set())
def gate_set(r):
    s = " ".join(re.sub(r"\W+", " ", unicodedata.normalize("NFC", str(V2[r["old_id"]]["state"])).casefold()).split())
    return frozenset(hash(g) for g in grams(s))
def own_set(r):
    q = V2[r["old_id"]]; t = re.sub(r"\s+", " ", (normalise_text(q["state"]) + " " + normalise_text(q["question"].get("instructions", ""))).lower())
    return frozenset(hash(g) for g in grams(t))
DEFS = {"gate": [gate_set(r) for r in rows], "own": [own_set(r) for r in rows]}
unit = lambda k: int(hashlib.sha256(f"{SEED}|{k}".encode()).hexdigest()[:8], 16) / 2**32
_S = {}
def scan(rng):
    E, T, sets, tsz, tidx = _S["E"], _S["T"], _S["sets"], _S["tsz"], _S["tidx"]; out = []
    for e in E[rng[0]:rng[1]]:
        a = sets[e]; n = len(a)
        lo = bisect.bisect_left(tsz, 0.7 * n - 1e-9); hi = bisect.bisect_right(tsz, n / 0.7 + 1e-9)
        for k in range(lo, hi):
            t = tidx[k]; b = sets[t]
            if len(a & b) / len(a | b) >= 0.7: out.append((e, t))
    return out
def cross_pairs():
    E = [i for i, r in enumerate(rows) if r["split"] == "eval"]; T = [i for i, r in enumerate(rows) if r["split"] == "train"]
    found = set()
    for name, sets in DEFS.items():
        order = sorted(T, key=lambda i: len(sets[i])); _S.update(E=E, T=T, sets=sets, tsz=[len(sets[i]) for i in order], tidx=order)
        with Pool(40) as pool:
            for part in pool.imap_unordered(scan, [(a, min(a + 20, len(E))) for a in range(0, len(E), 20)]): found.update(part)
    return found
it = 0
while True:
    pairs = cross_pairs(); print("iteration", it, "cross-split pairs >= 0.7:", len(pairs), flush=True)
    if not pairs: break
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for e, t in pairs: par[f(rows[e]["merged_cluster_id"])] = f(rows[t]["merged_cluster_id"])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["merged_cluster_id"] in par: groups[f(r["merged_cluster_id"])].append(i)
    for root, ix in groups.items():
        key = min(rows[i]["content_sha256"] for i in ix); expl = any(rows[i]["tier"] != "strict" for i in ix)
        sp = "train" if expl else ("eval" if unit(key) < FRAC else "train"); mc = "m:" + hashlib.sha256(key.encode()).hexdigest()[:16]
        for i in ix: rows[i]["merged_cluster_id"] = mc; rows[i]["split"] = sp
    it += 1
    if it > 8: print("FAIL: no fixed point"); sys.exit(2)
cl = defaultdict(set)
for r in rows: cl[r["merged_cluster_id"]].add(r["split"])
refs = ReferenceIndex()
for n in ("easy", "hard", "original", "dev_800", "authored_holdout", "authored144"): refs.add_file(Path(f"{REFDIR}/{n}.jsonl"))
prot = set(open(PROT).read().split()); hits = 0
for r in rows:
    c = G.canon(V2[r["old_id"]]); c["label"] = r["label"]
    if refs.check(c) or norm_sha256(c) in prot: hits += 1
errs = hits + sum(len(v) > 1 for v in cl.values()) + sum(1 for r in rows if r["split"] == "eval" and (r["tier"] != "strict" or r["benchmark_provenance"]))
print(TAG, "rows", len(rows), "split", dict(Counter(r["split"] for r in rows)), {s: dict(Counter(r["task_type"] for r in rows if r["split"] == s)) for s in ("train", "eval")}, "protected hits", hits, "errors", errs, flush=True)
if errs: print("FAIL"); sys.exit(2)
files = {}
for sp in ("train", "eval"):
    p = IND / f"{sp}.{TAG}.jsonl"
    with open(p, "x", encoding="utf-8") as fo:
        for r in sorted((x for x in rows if x["split"] == sp), key=lambda x: x["old_id"]): fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    files[sp] = {"file": p.name, "rows": sum(1 for x in rows if x["split"] == sp), "sha256": sha(p)}
man = {"schema": "krino.v3.v2_forensic_scenario/5", "scenario": TAG, "status": "candidate_not_accepted", "admission": "none: license axes unresolved/restrictive; owner authorization required",
       "v2_status": "FAIL (unchanged)", "supersedes": SRC, "reason_superseded": "seed-template lineage: 10,721 rows retiered exploratory; their clusters moved to train and the near-duplicate fixed point re-run",
       "split": {"seed": SEED, "eval_fraction": FRAC, "unit": "merged cluster; exhaustive train-vs-eval char-5-gram Jaccard >= 0.7 under the gate and registry definitions, iterated to a fixed point", "iterations": it},
       "rows": len(rows), "by_tier": dict(Counter(r["tier"] for r in rows)), "by_task": dict(Counter(r["task_type"] for r in rows)), "files": files, "lineage_screen_file_sha256": sha(IND / "dropped.lineage_screen2.jsonl")}
man["manifest_sha256"] = sha256_json(man)
json.dump(man, open(IND / f"manifest.{TAG}.json", "x"), indent=1); print(TAG, "manifest", man["manifest_sha256"], files)
