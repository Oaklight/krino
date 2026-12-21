import json, sys
from collections import Counter, defaultdict
CAUSES, LEDGER = sys.argv[1], sys.argv[2]
led = {}
for l in open(LEDGER):
    e = json.loads(l); led[e["old_id"]] = e
REFS = ["jevbench_easy","jevbench_hard","jevbench_original","dev_800","authored_holdout","authored144","abstention_eval"]
def causes(r):
    c = set()
    if r["label"]: c.add("label:" + r["label"].split(":",1)[1])
    if r["sentinel"]: c.add("sentinel")
    if r["constlabel"]: c.add("constlabel")
    if r["srcsplit"]: c.add(r["srcsplit"].split(":")[0] + ":" + r["srcsplit"].split(":")[1])
    if r["seed"]: c.add("seed_family")
    if r["heldout"]: c.add("heldout_id_or_cluster")
    for n,(k,*_) in r["ref"].items(): c.add(f"ref_{k}:{n}")
    for n,(k,_id) in r["shg"].items():
        if k >= 3: c.add(f"shg_hard:{n}")
        else: c.add(f"shg_adj:{n}")
    return c
def first(r):
    if r["label"]: return "invalid_label"
    if r["sentinel"]: return "sentinel"
    if r["constlabel"]: return "constant_label_sentinel"
    if r["srcsplit"]: return r["srcsplit"].split(":")[0]
    if r["seed"]: return "benchmark_family_seed"
    if r["heldout"]: return "protected_heldout_id_or_cluster"
    if any(k=="exact" for k,*_ in r["ref"].values()): return "protected_exact_content"
    if r["ref"]: return "protected_near_duplicate"
    if r["shg"]:
        return "protected_shingle_hard" if max(v[0] for v in r["shg"].values())>=3 else "protected_shingle_needs_adjudication"
    return None
rows = [json.loads(l) for l in open(CAUSES)]
mism = Counter(); fs = Counter()
for r in rows:
    f = first(r); r["_c"] = causes(r); r["_f"] = f
    L = led[r["id"]]
    lf = L["reason"].split(":")[0] if L["state"] in ("rejected","quarantined") and L["reason"] and not (L["reason"].startswith(("exact_duplicate","near_duplicate","license","label_conflict"))) else None
    if f is None:
        if lf is not None: mism["derived_none_ledger_"+str(lf)] += 1
    elif lf != f: mism[f"{f}!={lf}"] += 1
    fs[f] += 1
print("REPRO first-stage mismatches vs run2 ledger:", dict(mism) or "NONE")
print("first-stage derived:", dict(fs))
# independent causes
fire, sole, first_c = Counter(), Counter(), Counter()
for r in rows:
    c = r["_c"]
    for x in c: fire[x] += 1
    if len(c) == 1: sole[next(iter(c))] += 1
print("\ncause | fires | sole(only cause)")
for k,v in sorted(fire.items(), key=lambda kv:-kv[1]): print(f"{k:55s}{v:8d}{sole[k]:8d}")
dist = Counter(min(len(r["_c"]),6) for r in rows)
print("\nnumber of independent causes per row (6 = 6+):", dict(sorted(dist.items())))
# circularity
abs_only = abs_blocked = abs_self = 0
rows_first_abs = Counter()
for r in rows:
    prot = {c for c in r["_c"] if c.split(":")[0].startswith(("ref_","shg_")) }
    if any(c.endswith("abstention_eval") for c in prot):
        abs_blocked += 1
        others = {c for c in r["_c"] if not c.endswith("abstention_eval")}
        if not others: abs_only += 1; rows_first_abs[(r["_f"], led[r["id"]]["state"])] += 1
    if r["abs_id"]: abs_self += 1
print(f"\nCIRCULARITY abstention_eval: rows with any abstention_eval cause={abs_blocked}; ONLY abstention_eval causes={abs_only}; rows that ARE instrument rows (id)={abs_self}; rows in instrument clusters={sum(r['abs_cluster'] for r in rows)}")
print("sole-abstention rows by (first reason, run2 state):", dict(rows_first_abs))
print("by source (top 12) of sole-abstention rows:", Counter(r["source"] for r in rows if r["_c"] and all(c.endswith("abstention_eval") for c in r["_c"])).most_common(12))
# self hits
selfhit = sum(1 for r in rows if r["abs_id"] and r["ref"].get("abstention_eval", [None,None])[1] == r["id"])
print("instrument rows hit by their own copy:", selfhit)
# shingle strength distribution against non-abstention refs
d = Counter()
for r in rows:
    for n,(k,_) in r["shg"].items():
        if n!="abstention_eval": d[min(k,10)] += 1
print("\nshared-8gram count distribution (per row x non-abstention ref; 10=10+):", dict(sorted(d.items())))
# first-match vs sole: per first reason, how many rows have >1 independent cause
print("\nfirst reason | rows | rows with another independent cause | rows whose first reason is the SOLE cause")
byf = defaultdict(lambda:[0,0,0])
for r in rows:
    f = r["_f"]
    if f is None: continue
    byf[f][0]+=1
    if len(r["_c"])>1: byf[f][1]+=1
    else: byf[f][2]+=1
for k,v in sorted(byf.items(), key=lambda kv:-kv[1][0]): print(f"{k:45s}{v[0]:8d}{v[1]:8d}{v[2]:8d}")
