"""Stage 1 (read-only): record EVERY rule that fires for every V2 row, with per-reference attribution.

Mirrors data.v3.migrate_v2.screen() rule definitions exactly; differs only in that no rule short-circuits
the others. Output: one JSON line per V2 row. Nothing in the repo or the V2 corpus is modified.
"""
import json, sys, time, hashlib
from multiprocessing import Pool
from collections import defaultdict
from pathlib import Path
REPO = sys.argv[1]; OUT = Path(sys.argv[2]); CORPUS = sys.argv[3]; ABS = sys.argv[4]; HELD = sys.argv[5]; REFDIR = sys.argv[6]
sys.path.insert(0, REPO)
from data.v3 import gates as G, migrate_v2 as M
from data.intake.leakage import ReferenceIndex, load_reference, NEAR_DUP_JACCARD
from data.intake.normalize import content_key
from data.intake.quality import jaccard, record_text, shingles, sketch

REFS = {"jevbench_easy": f"{REFDIR}/easy.jsonl", "jevbench_hard": f"{REFDIR}/hard.jsonl",
        "jevbench_original": f"{REFDIR}/original.jsonl", "dev_800": f"{REFDIR}/dev_800.jsonl",
        "authored_holdout": f"{REFDIR}/authored_holdout.jsonl", "authored144": f"{REFDIR}/authored144.jsonl",
        "abstention_eval": ABS, "v2_plan_val_external": f"{REFDIR}/refs_external_val.jsonl",
        "v2_legacy_eval": f"{OUT.parent}/v2refs/v2_legacy_eval.jsonl", "v2_heldout_rows": f"{OUT.parent}/v2refs/v2_heldout_rows.jsonl"}
SHG_REFS = ("jevbench_easy", "jevbench_hard", "jevbench_original", "dev_800", "authored_holdout", "authored144", "abstention_eval")
t0 = time.time()
FAMS = G.families()
IDX, SHG, RECIDS = {}, {}, {}
for name, p in REFS.items():
    ri = ReferenceIndex(); ri.add_file(Path(p)); IDX[name] = ri
    inv, ids = defaultdict(list), []
    for rec in (load_reference(Path(p)) if name in SHG_REFS else ()):
        for g in G.grams(record_text(rec)):
            inv[g].append(len(ids))
        ids.append(str(rec["id"]))
    SHG[name] = (inv, ids)
held = json.loads(Path(HELD).read_text())
HELD_IDS = set(held["ids"]); HELD_CL = {(c["source"], c["group"]) for c in held["clusters"]}
ABS_IDS, ABS_CL = set(), set()
for l in open(ABS):
    if l.strip():
        r = json.loads(l); ABS_IDS.add(str(r["id"])); ABS_CL.add((r["source"], r.get("group")))

def rows():
    with open(CORPUS, encoding="utf-8") as f:
        for l in f:
            if l.strip():
                yield json.loads(l)
CONST = G.constant_label_groups(rows())
print(f"loaded refs+const in {time.time()-t0:.0f}s const_groups={len(CONST)}", flush=True)

def work(line):
    row = json.loads(line)
    rid = str(row["id"]); c = G.canon(row); c["label"] = row.get("label")
    tok = G.public_split_token(rid)
    sd = M.seed_source(row)
    out = {"id": rid, "source": row["source"], "task": row["question"]["type"], "group": row.get("group"),
           "legacy_split": row.get("split"), "provenance": row.get("provenance"),
           "label": M.label_ok(row), "sentinel": G.sentinel_gate(row),
           "constlabel": bool(tok and (row["source"], tok) in CONST),
           "srcsplit": G.source_split_gate(row, FAMS),
           "seed": (G.benchmark_hit(sd, FAMS) if sd else None), "seed_src": sd,
           "heldout": rid in HELD_IDS or (row["source"], row.get("group")) in HELD_CL,
           "abs_id": rid in ABS_IDS, "abs_cluster": (row["source"], row.get("group")) in ABS_CL,
           "ref": {}, "shg": {}}
    ck = content_key(c); sh = shingles(record_text(c)); sk = sketch(sh); gr = G.grams(record_text(c))
    for name in REFS:
        ri = IDX[name]
        if ck in ri.content:
            out["ref"][name] = ["exact", ri.content[ck], 1.0]
        else:
            cand = set()
            for h in sk:
                cand.update(ri.inv.get(h, ()))
            best = None
            for j in cand:
                s = jaccard(ri.sets[j], sh)
                if s >= NEAR_DUP_JACCARD and (best is None or s > best[2]):
                    best = ["near", ri.recs[j]["id"], round(s, 4)]
            if best:
                out["ref"][name] = best
        if name not in SHG_REFS: continue
        inv, ids = SHG[name]
        per = defaultdict(int)
        for g in gr:
            for i in inv.get(g, ()):
                per[i] += 1
        if per:
            i = max(per, key=per.get)
            out["shg"][name] = [per[i], ids[i]]
    return json.dumps(out, ensure_ascii=False)

if __name__ == "__main__":
    n = 0
    with open(CORPUS, encoding="utf-8") as f, open(OUT, "x", encoding="utf-8") as o, Pool(40) as pool:
        for s in pool.imap(work, (l for l in f if l.strip()), chunksize=500):
            o.write(s + "\n"); n += 1
            if n % 20000 == 0:
                print(f"{n} rows {time.time()-t0:.0f}s", flush=True)
    print("done", n, f"{time.time()-t0:.0f}s", flush=True)
