"""Stage 3: verify a scenario's kept rows independently, assign the planned cluster split, write train/eval files + manifest (mode x)."""
import json, sys, hashlib, time
from collections import Counter, defaultdict
from pathlib import Path
SC, IND, REPO, REFDIR, ABS, PROT_HASHES, SEED, FRAC = sys.argv[1:9]
FRAC = float(FRAC)
sys.path.insert(0, REPO)
from data.intake.leakage import ReferenceIndex
from data.intake.normalize import norm_sha256, content_key, sha256_json, normalise_text
IND = Path(IND)
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
prot = set(open(PROT_HASHES).read().split())
refs = ReferenceIndex()
for n in ("easy", "hard", "original", "dev_800", "authored_holdout", "authored144"): refs.add_file(Path(f"{REFDIR}/{n}.jsonl"))
absr = ReferenceIndex(); absr.add_file(Path(ABS))
rows = [json.loads(l) for l in open(IND / f"rows.{SC}.jsonl")]
# 1. independent re-screen of the OUTPUT through the original ReferenceIndex + ingest protected-hash list
hits = Counter(); abs_hits = 0
for r in rows:
    rec = {"id": r["old_id"], "state": normalise_text(r["question"].get("_state", "")) if False else None}
t0 = time.time()
V2 = {}
want = {r["old_id"] for r in rows}
for l in open(sys.argv[9], encoding="utf-8"):
    if '"id"' in l:
        d = json.loads(l)
        if d["id"] in want: V2[d["id"]] = d
sys.path.insert(0, REPO)
from data.v3 import gates as G
for r in rows:
    c = G.canon(V2[r["old_id"]]); c["label"] = r["label"]
    h = refs.check(c)
    if h: hits["protected_ref_" + h[0]] += 1
    if norm_sha256(c) in prot: hits["ingest_protected_hash"] += 1
    if absr.check(c): abs_hits += 1
print(SC, "independent output re-screen vs 6 protected refs + ingest hashes:", dict(hits) or "0 hits", "| rows overlapping abstention_eval content (informational):", abs_hits, f"{time.time()-t0:.0f}s")
# 2. planned cluster split, same rule as registry.assign_split; any cluster with an exploratory row goes whole to train
unit = lambda k: int(hashlib.sha256(f"{SEED}|{k}".encode()).hexdigest()[:8], 16) / 2**32
by = defaultdict(list)
for r in rows: by[r["cluster_id"]].append(r)
split = {}; mixed = 0
for cid, rs in by.items():
    key = min(r["content_sha256"] for r in rs)
    expl = any(r["tier"] != "strict" for r in rs)
    if expl and any(r["tier"] == "strict" for r in rs): mixed += 1
    split[cid] = "train" if expl else ("eval" if unit(key) < FRAC else "train")
for r in rows:
    r["split"] = split[r["cluster_id"]]
    if r["tier"] != "strict": r["train_only"] = True
errs = []
cs = defaultdict(set); hs = defaultdict(set)
for r in rows: cs[r["cluster_id"]].add(r["split"]); hs[r["content_sha256"]].add(r["split"])
errs += [f"cluster {c} spans {sorted(s)}" for c, s in cs.items() if len(s) > 1]
errs += [f"content {h[:12]} spans {sorted(s)}" for h, s in hs.items() if len(s) > 1]
errs += [f"exploratory row in eval: {r['old_id']}" for r in rows if r["split"] == "eval" and r["tier"] != "strict"]
errs += [f"benchmark-derived row in eval: {r['old_id']}" for r in rows if r["split"] == "eval" and r["benchmark_provenance"]]
print(SC, "split:", dict(Counter(r["split"] for r in rows)), "by task:", {s: dict(Counter(r["task_type"] for r in rows if r["split"] == s)) for s in ("train", "eval")},
      "| clusters", len(by), "eval clusters", sum(1 for v in split.values() if v == "eval"), "| mixed-tier clusters forced to train:", mixed, "| split invariant errors:", len(errs), errs[:3])
if hits or errs: print("FAIL: not writing artifacts"); sys.exit(2)
outs = {}
for sp in ("train", "eval"):
    p = IND / f"{sp}.{SC}.jsonl"
    with open(p, "x", encoding="utf-8") as f:
        for r in sorted((x for x in rows if x["split"] == sp), key=lambda x: x["old_id"]): f.write(json.dumps(r, ensure_ascii=False) + "\n")
    outs[sp] = {"file": p.name, "rows": sum(1 for x in rows if x["split"] == sp), "sha256": sha(p)}
man = {"schema": "krino.v3.v2_forensic_scenario/1", "scenario": SC, "status": "candidate_not_accepted",
       "admission": "none: license axes unresolved/restrictive; owner authorization required", "v2_corpus_sha256": "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5", "v2_status": "FAIL (unchanged)",
       "split": {"seed": SEED, "eval_fraction": FRAC, "unit": "cluster", "rule": "min content hash per cluster; exploratory-tier clusters forced to train"},
       "rows": len(rows), "by_tier": dict(Counter(r["tier"] for r in rows)), "by_task": dict(Counter(r["task_type"] for r in rows)),
       "files": outs, "ledger": {"file": f"ledger.{SC}.jsonl", "sha256": sha(IND / f"ledger.{SC}.jsonl")}, "rows_file_sha256": sha(IND / f"rows.{SC}.jsonl"),
       "output_rescreen": {"protected_ref_hits": 0, "ingest_protected_hash_hits": 0, "refs": ["jevbench_easy", "jevbench_hard", "jevbench_original", "dev_800", "authored_holdout", "authored144"]},
       "abstention_eval_content_overlap_rows": abs_hits}
man["manifest_sha256"] = sha256_json(man)
json.dump(man, open(IND / f"manifest.{SC}.json", "x"), indent=1)
print(json.dumps(man, indent=1)[:1800])
