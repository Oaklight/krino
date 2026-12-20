# READ-ONLY verification: prints to stdout only, writes nothing.
import json, sys, hashlib, glob, os
from pathlib import Path
from collections import Counter
REPO, OUT, GATE, REFDIR, ABS, EXT = sys.argv[1:7]
sys.path.insert(0, REPO)
from data.intake.normalize import sha256_json, content_key, norm_sha256
from data.intake.leakage import ReferenceIndex
from data.v3 import gates as G
def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
OUT = Path(OUT)
print("== manifest self-hash recomputation (sha256_json over the manifest without its manifest_sha256 field)")
for t in ("S2R3_strict", "S4R3_train_only"):
    m = json.load(open(OUT / f"manifest.{t}.json")); field = m.pop("manifest_sha256")
    print(t, "field", field, "recomputed", sha256_json(m), "MATCH" if field == sha256_json(m) else "MISMATCH", "| file sha256", fsha(OUT / f"manifest.{t}.json"))
    for sp, v in m["files"].items():
        a = fsha(OUT / v["file"]); n = sum(1 for _ in open(OUT / v["file"]))
        print("  ", sp, v["file"], "rows manifest", v["rows"], "actual", n, "sha manifest==actual", a == v["sha256"])
print("\n== gate reports")
for p in sorted(glob.glob(f"{GATE}/gate_registry_*.json")):
    try: d = json.load(open(p))
    except Exception as e: print(p, "unreadable", e); continue
    if not isinstance(d, dict) or "checks" not in d:
        print(os.path.basename(p), "(not a gate report: %s)" % type(d).__name__); continue
    ch = d.get("checks", {})
    print(os.path.basename(p), "| passed:", d.get("passed", d.get("status")), "| report_sha256:", str(d.get("report_sha256"))[:16], "| checks:", {k: (v.get("status"), v.get("violations")) for k, v in ch.items()} if isinstance(ch, dict) else ch, "| binding:", {k: str(v)[:12] for k, v in (d.get("binding") or {}).items()}, "| file sha256", fsha(p)[:16])
print("\n== benchmark-floor reason on S4R3 train rows (registry/production family denylist applied to the source id, as the gate does)")
fams = G.families()
from data.v3.matched_gold import benchmark_hit
for t in ("S2R3_strict", "S4R3_train_only"):
    rows = [json.loads(l) for l in open(OUT / f"train.{t}.jsonl")]
    src_hit = Counter(); no_src_hit_but_prov = Counter()
    for r in rows:
        h = benchmark_hit(str(r["source"]), fams)
        if h: src_hit[(r["tier"], h)] += 1
        elif r["benchmark_provenance"]: no_src_hit_but_prov[(r["tier"], r["benchmark_provenance"]["kind"])] += 1
    print(t, "train rows", len(rows), "tiers", dict(Counter(r["tier"] for r in rows)), "| rows whose SOURCE hits the denylist:", sum(src_hit.values()), dict(src_hit), "| rows with benchmark_provenance but source not on denylist:", sum(no_src_hit_but_prov.values()), dict(no_src_hit_but_prov), "| train_only flag on rows:", sum(1 for r in rows if r.get("train_only")), "| eval has benchmark/exploratory rows:", sum(1 for l in open(OUT / f"eval.{t}.jsonl") if json.loads(l)["benchmark_provenance"] or json.loads(l)["tier"] != "strict"))
print("\n== content overlap with V2-built eval sets (rule added in 408b95c: exact and near block in every profile)")
refs = {"abstention_eval": ABS, "v2_plan_val_external": EXT}
idx = {}
for n, p in refs.items():
    ri = ReferenceIndex(); ri.add_file(Path(p)); idx[n] = ri
V2 = {}
want = set()
rows_by = {t: [json.loads(l) for sp in ("train", "eval") for l in open(OUT / f"{sp}.{t}.jsonl")] for t in ("S2R3_strict", "S4R3_train_only")}
for t, rs in rows_by.items(): want |= {r["old_id"] for r in rs}
for l in open(sys.argv[7], encoding="utf-8"):
    if '"id"' in l:
        d = json.loads(l)
        if d["id"] in want: V2[d["id"]] = d
for t, rs in rows_by.items():
    c = Counter(); selfid = Counter()
    for r in rs:
        cc = G.canon(V2[r["old_id"]]); cc["label"] = r["label"]
        for n, ri in idx.items():
            h = ri.check(cc)
            if h:
                c[(n, h[0])] += 1
                if h[1] == r["old_id"]: selfid[n] += 1
    print(t, "rows", len(rs), "overlaps:", dict(c) or "none", "| of which the reference item is the row itself:", dict(selfid))
