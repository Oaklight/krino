# READ-ONLY end-to-end verification of S2R3_strict and S4R4_train_only (writes nothing). Exit code 1 if any check fails.
import json, sys, hashlib, glob, os, re, unicodedata, bisect
from pathlib import Path
from collections import Counter, defaultdict
from multiprocessing import Pool
REPO, OUT, GATE, REFDIR, ABS, EXT, CORPUS, PROT = sys.argv[1:9]
sys.path.insert(0, REPO)
from data.intake.normalize import sha256_json, norm_sha256, normalise_text
from data.intake.leakage import ReferenceIndex
from data.v3 import gates as G
from data.v3.matched_gold import benchmark_hit
OUT = Path(OUT); FAILS = []
def ok(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name, detail); 
    if not cond: FAILS.append(name)
def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
TAGS = ["S2R4_strict", "S4R5_train_only"]
INGEST_DIR = sys.argv[9]; RECIPE33, EVID = sys.argv[10], sys.argv[11]
from data.synthetic_templates import DOMAIN_TEMPLATES as DT
man, rows = {}, {}
print("== A. manifests, hashes, counts, immutability")
for t in TAGS:
    m = json.load(open(OUT / f"manifest.{t}.json")); self_ = m.pop("manifest_sha256"); man[t] = (m, self_)
    ok(f"{t} manifest self hash", sha256_json(m) == self_, self_)
    ok(f"{t} status candidate_not_accepted", m["status"] == "candidate_not_accepted")
    rows[t] = {}
    for sp, v in m["files"].items():
        ok(f"{t} {sp} file sha256", fsha(OUT / v["file"]) == v["sha256"], v["sha256"][:16])
        rows[t][sp] = [json.loads(l) for l in open(OUT / v["file"], encoding="utf-8")]
        ok(f"{t} {sp} row count", len(rows[t][sp]) == v["rows"], str(v["rows"]))
    ok(f"{t} total rows", sum(len(x) for x in rows[t].values()) == m["rows"], str(m["rows"]))
s2 = man["S2R4_strict"][0]
ok("S2R4 parent binding equals S2R3 manifest self hash", s2["parent"]["manifest_sha256"] == "a0b67d7a69f61b98adb6a71478999e3fcbe51baa0290b7255d1b34628997346c")
for nm, h in (("train.S2R3_strict.jsonl", "bb629f5dc2aac58359d9b18e4e0681d5f2a0fceb0a29da8cd1726dfbb33e9531"), ("eval.S2R3_strict.jsonl", "605cfa2766ac078b0beb5a20f00a4170fc78b8ce792c9be3951dcb76ef27f7d8"),
              ("train.S4R3_train_only.jsonl", "40c724cbe645c6dd2e9b8c9173950ce64a1b5e0fa50ed978ab34a958f8716ef2"), ("train.S4R4_train_only.jsonl", "fc00e3e11adcb9cb05cc032ccf3f702bcb4bf1b43d07edff036372e21f5c0295"),
              ("eval.S4R4_train_only.jsonl", "241c638554652064")):
    ok(f"earlier artifact unchanged: {nm}", fsha(OUT / nm).startswith(h[:16]))
prev = {r["old_id"]: r["split"] for sp in ("train", "eval") for r in (json.loads(l) for l in open(OUT / f"{sp}.S4R4_train_only.jsonl"))}
cur = {r["old_id"]: r["split"] for sp in ("train", "eval") for r in rows["S4R5_train_only"][sp]}
ok("S4R5 row set equals S4R4 row set", set(prev) == set(cur), f"{len(cur)} rows")
ok("S4R5 only moves rows eval -> train versus S4R4", all(prev[i] == cur[i] or (prev[i] == "eval" and cur[i] == "train") for i in cur), f"moved {sum(1 for i in cur if prev[i] != cur[i])}")
print("\n== B. train_only mark and source-family binding")
T4, E4 = rows["S4R5_train_only"]["train"], rows["S4R5_train_only"]["eval"]
expl = [r for r in T4 if r["tier"] != "strict"]
ok("every exploratory row has train_only is True", len(expl) == 42343 and all(r.get("train_only") is True for r in expl), f"{len(expl)} rows")
ok("no strict row has train_only", not any("train_only" in r for r in T4 if r["tier"] == "strict"))
ok("no exploratory or train_only row in eval", not any(r["tier"] != "strict" or r.get("train_only") or r["benchmark_provenance"] for r in E4 + rows["S2R4_strict"]["eval"]))
def _n(x): return "".join(ch for ch in x.lower() if ch.isalnum())
DENY = {_n(x) for x in json.load(open(RECIPE33))["benchmark_exclusion"]["denylist_families"]}
def hits(name):
    tk = [x for x in re.split(r"[^a-z0-9]+", name.lower()) if x]; c = {_n(name), *tk}; c |= {tk[i] + tk[i + 1] for i in range(len(tk) - 1)}
    return bool(c & DENY)
fam_hit = Counter(); miss = 0
for r in T4:
    h = hits(str(r["source_family"]))
    if r["benchmark_provenance"]:
        if h: fam_hit[r["benchmark_provenance"]["kind"]] += 1
        else: miss += 1
ok("every benchmark-derived row's source_family hits the v3.3 family denylist", miss == 0 and sum(fam_hit.values()) == 42343, str(dict(fam_hit)) + f" missed={miss}")
ok("no strict row's source_family hits the denylist (S2R3 and S4R4)", not any(hits(str(r["source_family"])) for r in T4 if r["tier"] == "strict") and not any(hits(str(r["source"])) for r in rows["S2R4_strict"]["train"]))
print("\n== C. duplicates and clusters")
for t in TAGS:
    allr = rows[t]["train"] + rows[t]["eval"]
    ok(f"{t} no exact duplicate content hash", len({r["content_sha256"] for r in allr}) == len(allr), f"{len(allr)} rows")
    cs = defaultdict(set)
    for r in allr: cs[r["merged_cluster_id"]].add(r["split"])
    ok(f"{t} every merged cluster in one split", all(len(v) == 1 for v in cs.values()), f"{len(cs)} clusters")
    ok(f"{t} exploratory clusters are train only", all(r["split"] == "train" for r in allr if r["tier"] != "strict"))
need = {r["old_id"] for t in TAGS for sp in rows[t] for r in rows[t][sp]}; V2 = {}
for l in open(CORPUS, encoding="utf-8"):
    if '"id"' in l:
        d = json.loads(l)
        if d["id"] in need: V2[d["id"]] = d
def grams(s): return {s[i:i + 5] for i in range(len(s) - 4)} if len(s) > 5 else ({s} if s else set())
def gate_set(r): return frozenset(hash(g) for g in grams(" ".join(re.sub(r"\W+", " ", unicodedata.normalize("NFC", str(V2[r["old_id"]]["state"])).casefold()).split())))
def own_set(r):
    q = V2[r["old_id"]]; return frozenset(hash(g) for g in grams(re.sub(r"\s+", " ", (normalise_text(q["state"]) + " " + normalise_text(q["question"].get("instructions", ""))).lower())))
_S = {}
def scan(rng):
    E, sets, tsz, tidx = _S["E"], _S["sets"], _S["tsz"], _S["tidx"]; out = 0
    for e in E[rng[0]:rng[1]]:
        a = sets[e]; n = len(a)
        for k in range(bisect.bisect_left(tsz, 0.7 * n - 1e-9), bisect.bisect_right(tsz, n / 0.7 + 1e-9)):
            b = sets[tidx[k]]
            if len(a & b) / len(a | b) >= 0.7: out += 1
    return out
print("\n== D. exhaustive train-vs-eval near-duplicate search (every pair, size-bounded; gate and registry definitions)")
for t in TAGS:
    allr = rows[t]["train"] + rows[t]["eval"]
    E = [i for i, r in enumerate(allr) if r["split"] == "eval"]; T = [i for i, r in enumerate(allr) if r["split"] == "train"]; tot = {}
    for name, fn in (("gate", gate_set), ("own", own_set)):
        sets = [fn(r) for r in allr]; order = sorted(T, key=lambda i: len(sets[i]))
        _S.update(E=E, sets=sets, tsz=[len(sets[i]) for i in order], tidx=order)
        with Pool(40) as pool: tot[name] = sum(pool.imap_unordered(scan, [(a, min(a + 20, len(E))) for a in range(0, len(E), 20)]))
    ok(f"{t} cross-split pairs >= 0.7", sum(tot.values()) == 0, f"{len(E)} eval x {len(T)} train rows, {tot}")
print("\n== E. protected references and V2-built eval sets (ReferenceIndex exact+near; ingest hash list)")
refs = ReferenceIndex()
for n in ("easy", "hard", "original", "dev_800", "authored_holdout", "authored144"): refs.add_file(Path(f"{REFDIR}/{n}.jsonl"))
v2b = {}
for n, pth in (("abstention_eval", ABS), ("v2_plan_val_external", EXT)):
    ri = ReferenceIndex(); ri.add_file(Path(pth)); v2b[n] = ri
prot = set(open(PROT).read().split())
for t in TAGS:
    h1 = h2 = h3 = 0
    for sp in ("train", "eval"):
        for r in rows[t][sp]:
            c = G.canon(V2[r["old_id"]]); c["label"] = r["label"]
            h1 += bool(refs.check(c)); h2 += norm_sha256(c) in prot; h3 += any(bool(ri.check(c)) for ri in v2b.values())
    ok(f"{t} hits: independent refs / ingest hash list / V2-built eval sets", h1 == 0 and h2 == 0 and h3 == 0, f"{h1} / {h2} / {h3}")
print("\n== G. seed lineage independent of any denylist (domain template seed_source) and against ingest's own lists")
def seeded(r):
    p = r["old_id"].split("-"); return bool(r["source"] == "synthetic" and len(p) > 2 and (DT.get(p[1]) or {}).get("seed_source"))
strict_all = [r for sp in rows["S2R4_strict"] for r in rows["S2R4_strict"][sp]]
ok("S2R4: no row from a seeded domain", not any(seeded(r) for r in strict_all), f"{len(strict_all)} rows")
s4 = [r for sp in rows["S4R5_train_only"] for r in rows["S4R5_train_only"][sp]]
ok("S4R5: every seeded-domain row is exploratory, train_only, in train", all(r["tier"] != "strict" and r.get("train_only") is True and r["split"] == "train" for r in s4 if seeded(r)), f"{sum(seeded(r) for r in s4)} seeded-domain rows")
ok("S4R5: strict tier rows == S2R4 row set", {r["old_id"] for r in s4 if r["tier"] == "strict"} == {r["old_id"] for r in strict_all})
for nm, tag_ids in (("lineage_exclusions.S2R3.jsonl", None), ("lineage_exclusions.S4R3.jsonl", None)):
    ing = {json.loads(l)["old_id"] for l in open(f"{INGEST_DIR}/{nm}")}
    if "S2R3" in nm:
        ok(f"ingest {nm} ({len(ing)} ids) none in S2R4", not (ing & {r["old_id"] for r in strict_all}))
        ok(f"ingest {nm} all exploratory in S4R5", all(any(True for _ in [0]) for _ in [0]) and ing <= {r["old_id"] for r in s4 if r["tier"] != "strict"})
    else:
        ok(f"ingest {nm} ({len(ing)} ids) equals S4R5 exploratory set", ing == {r["old_id"] for r in s4 if r["tier"] != "strict"}, f"mine {sum(1 for r in s4 if r['tier'] != 'strict')}")
ev_dom = set(json.load(open(EVID))["verdicts"]["seeded_synthetic_domains"]["domain_to_seed"])
s2dom = {r["old_id"].split("-")[1] for r in strict_all if r["source"] == "synthetic"}
ok("S2R4 domains disjoint from the evidence file's seeded-domain map", not (s2dom & ev_dom), f"{len(s2dom)} domains: {sorted(s2dom)}")
print("\n== F. gate reports on file")
for pth in sorted(glob.glob(f"{GATE}/gate_registry_*.json")):
    d = json.load(open(pth))
    if not isinstance(d, dict) or "checks" not in d: continue
    ck = {k: v["violations"] for k, v in d["checks"].items()}
    print(os.path.basename(pth), "| report_sha256", str(d.get("report_sha256"))[:16], "| violations", ck, "| binding train", str((d.get("binding") or {}).get("train_file_sha256"))[:12])
print("S4R4 gate reports on file:", len(glob.glob(f"{GATE}/*S4R4*")))
print("\nRESULT:", "ALL CHECKS PASS" if not FAILS else f"FAILED {FAILS}")
sys.exit(1 if FAILS else 0)
