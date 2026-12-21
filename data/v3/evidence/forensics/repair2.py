"""Repair of the STRICT/TRAIN_ONLY candidate sets after the independent gate failed them (27 cross-split near-duplicate pairs,
verbatim seed text in rows the seed map calls unseeded).  New files only (mode x); V2 and earlier outputs untouched.
 1. lineage screen of strict-tier rows: state text equal to, or >=50% 8-gram covered by, any non-synthetic V2 row -> dropped
 2. merge clusters whose rows are near-duplicates (char 5-gram Jaccard >= 0.7) before the split
 3. split by merged cluster; any merged cluster holding an exploratory row goes whole to train"""
import json, sys, re, hashlib, zlib, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
IND, REPO, CORPUS, SEED, FRAC, PROT, REFDIR = sys.argv[1:8]; FRAC = float(FRAC)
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
V2 = {}; nonsyn_states = set(); nonsyn_grams = set()
for l in open(CORPUS, encoding="utf-8"):
    if not l.strip(): continue
    d = json.loads(l); V2[d["id"]] = d
    if d["source"] != "synthetic":
        st = normalise_text(d["state"]); nonsyn_states.add(hashlib.sha256(re.sub(r"\W+", " ", st.lower()).strip().encode()).hexdigest()); nonsyn_grams |= G.grams(st)
print("non-synthetic V2 states", len(nonsyn_states), "8-grams", len(nonsyn_grams), flush=True)
def lineage(rid):
    st = normalise_text(V2[rid]["state"]); g = G.grams(st)
    ex = hashlib.sha256(re.sub(r"\W+", " ", st.lower()).strip().encode()).hexdigest() in nonsyn_states
    share = (len(g & nonsyn_grams) / len(g)) if g else 0.0
    return ex, share
def c5(r):
    q = V2[r["old_id"]]
    t = re.sub(r"\s+", " ", (normalise_text(q["state"]) + " " + normalise_text(q["question"].get("instructions", ""))).lower())
    return frozenset(zlib.crc32(t[i:i + 5].encode()) for i in range(max(1, len(t) - 4)))
_G = {}
def _scan(rng):
    sets, sk, inv = _G["sets"], _G["sk"], _G["inv"]; out = []
    for i in range(*rng):
        s = sets[i]; cand = set()
        for h in sk[i]: cand.update(inv[h])
        for j in cand:
            if j <= i: continue
            u = len(s & sets[j]) / len(s | sets[j]) if (s or sets[j]) else 0
            if u >= 0.6: out.append((i, j, round(u, 4)))
    return out
def c5_gate(r):
    # the independent gate's definition: state only, NFC, casefold, non-word -> space, collapse; char 5-grams
    q = V2[r["old_id"]]
    s = " ".join(re.sub(r"\W+", " ", unicodedata.normalize("NFC", str(q["state"])).casefold()).split())
    return frozenset(zlib.crc32(s[i:i + 5].encode()) for i in range(max(1, len(s) - 4))) if len(s) > 5 else frozenset({zlib.crc32(s.encode())} if s else ())
def _build(sets):
    df = Counter()
    for s in sets: df.update(s)
    inv = defaultdict(list); sk = []
    for i, s in enumerate(sets):
        rare = [h for h in s if df[h] <= 60] or list(s)
        k = sorted(rare)[:128]; sk.append(k)
        for h in k: inv[h].append(i)
    return sk, inv
def merge_and_split(rows, tag):
    from multiprocessing import Pool
    from multiprocessing import Pool
    res = []; rngs = [(a_, min(a_ + 500, len(rows))) for a_ in range(0, len(rows), 500)]
    for name, fn in (("own", c5), ("gate", c5_gate)):
        sets = [fn(r) for r in rows]; sk, inv = _build(sets); _G.update(sets=sets, sk=sk, inv=inv)
        print(tag, name, "index built", len(inv), flush=True)
        with Pool(40) as pool: res += [p for part in pool.imap_unordered(_scan, rngs) for p in part]
    par = list(range(len(rows)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    first = {}
    for i, r in enumerate(rows):
        j = first.setdefault(r["cluster_id"], i)
        if j != i: par[f(i)] = f(j)
    pairs = Counter(); merged = 0
    for i, j, u in res:
        if u >= 0.7:
            pairs[">=0.7"] += 1
            if f(i) != f(j): par[f(i)] = f(j); merged += 1
        else: pairs["0.6-0.7"] += 1
    grp = defaultdict(list)
    for i in range(len(rows)): grp[f(i)].append(i)
    unit = lambda k: int(hashlib.sha256(f"{SEED}|{k}".encode()).hexdigest()[:8], 16) / 2**32
    for root, ix in grp.items():
        key = min(rows[i]["content_sha256"] for i in ix); expl = any(rows[i]["tier"] != "strict" for i in ix)
        sp = "train" if expl else ("eval" if unit(key) < FRAC else "train")
        mc = "m:" + hashlib.sha256(key.encode()).hexdigest()[:16]
        for i in ix: rows[i]["merged_cluster_id"] = mc; rows[i]["split"] = sp
    cross = sum(1 for i, j, u in res if u >= 0.7 and rows[i]["split"] != rows[j]["split"])
    cl = defaultdict(set)
    for r in rows: cl[r["merged_cluster_id"]].add(r["split"])
    print(tag, "rows", len(rows), "orig clusters", len({r["cluster_id"] for r in rows}), "merged clusters", len(grp), "near-dup merges", merged, dict(pairs), "| cross-split pairs >=0.7 after:", cross, "| clusters in >1 split:", sum(len(v) > 1 for v in cl.values()), flush=True)
    return cross + sum(len(v) > 1 for v in cl.values())
rows4 = [json.loads(l) for l in open(IND / "rows.S4_seed_family.jsonl")]
dropped = []; keep = []
for r in rows4:
    if r["tier"] == "strict":
        ex, share = lineage(r["old_id"])
        if ex or share >= 0.5: dropped.append({"old_id": r["old_id"], "reason": "lineage_verbatim_text_of_non_synthetic_v2_row", "exact_state": ex, "grams_share": round(share, 3)}); continue
    keep.append(r)
print("strict-tier rows dropped by lineage screen:", len(dropped), "exact", sum(d["exact_state"] for d in dropped), "of", sum(1 for r in rows4 if r["tier"] == "strict"), flush=True)
refs = ReferenceIndex()
for n in ("easy", "hard", "original", "dev_800", "authored_holdout", "authored144"): refs.add_file(Path(f"{REFDIR}/{n}.jsonl"))
prot = set(open(PROT).read().split())
out = {}
for tag, sel in (("S2R2_strict", [r for r in keep if r["tier"] == "strict"]), ("S4R2_train_only", keep)):
    rows = [dict(r) for r in sel]
    bad = merge_and_split(rows, tag)
    hits = 0
    for r in rows:
        c = G.canon(V2[r["old_id"]]); c["label"] = r["label"]
        if refs.check(c) or norm_sha256(c) in prot: hits += 1
    errs = bad + hits + sum(1 for r in rows if r["split"] == "eval" and (r["tier"] != "strict" or r["benchmark_provenance"]))
    print(tag, "protected hits", hits, "total errors", errs, "split", dict(Counter(r["split"] for r in rows)), {s: dict(Counter(r["task_type"] for r in rows if r["split"] == s)) for s in ("train", "eval")}, flush=True)
    if errs: print("FAIL: no files for", tag); continue
    files = {}
    for sp in ("train", "eval"):
        p = IND / f"{sp}.{tag}.jsonl"
        with open(p, "x", encoding="utf-8") as fo:
            for r in sorted((x for x in rows if x["split"] == sp), key=lambda x: x["old_id"]): fo.write(json.dumps(r, ensure_ascii=False) + "\n")
        files[sp] = {"file": p.name, "rows": sum(1 for x in rows if x["split"] == sp), "sha256": sha(p)}
    man = {"schema": "krino.v3.v2_forensic_scenario/2", "scenario": tag, "status": "candidate_not_accepted", "admission": "none: license axes unresolved/restrictive; owner authorization required",
           "v2_status": "FAIL (unchanged)", "supersedes": "S2R_strict" if tag.startswith("S2R") else "S4R_train_only", "reason_superseded": "independent gate FAIL: 9 cross-split near-duplicate pairs at 0.71-0.75 (shingle definition differed from the gate)",
           "split": {"seed": SEED, "eval_fraction": FRAC, "unit": "merged cluster (same cluster id or char-5-gram Jaccard >= 0.7)"}, "rows": len(rows), "by_tier": dict(Counter(r["tier"] for r in rows)),
           "by_task": dict(Counter(r["task_type"] for r in rows)), "files": files, "lineage_screen_dropped": len(dropped), "lineage_screen_file_sha256": None}
    out[tag] = (man, files)
dp = IND / "dropped.lineage_screen2.jsonl"
with open(dp, "x") as fo:
    for d in dropped: fo.write(json.dumps(d) + "\n")
for tag, (man, files) in out.items():
    man["lineage_screen_file_sha256"] = sha(dp); man["manifest_sha256"] = sha256_json(man)
    json.dump(man, open(IND / f"manifest.{tag}.json", "x"), indent=1); print(tag, "manifest", man["manifest_sha256"], files)
