"""S2R4 = S2R3 minus rows of seeded domains; S4R5pre = S4R4 with those rows retiered as exploratory seed-family (train_only).
Seeded = the synthetic domain template has a seed_source (independent of any denylist). New files only; S2R3 and S4R4 are not modified."""
import json, sys, hashlib
from pathlib import Path
from collections import Counter
OUT = Path(sys.argv[1]); sys.path.insert(0, sys.argv[2])
from data.synthetic_templates import DOMAIN_TEMPLATES as D
from data.intake.normalize import sha256_json
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def seed_of(r):
    p = r["old_id"].split("-")
    return (D.get(p[1]) or {}).get("seed_source") if r["source"] == "synthetic" and len(p) > 2 else None
def read(tag, sp): return [json.loads(l) for l in open(OUT / f"{sp}.{tag}.jsonl", encoding="utf-8")]
def write(tag, sp, rows):
    p = OUT / f"{sp}.{tag}.jsonl"
    with open(p, "x", encoding="utf-8") as f:
        for r in sorted(rows, key=lambda x: x["old_id"]): f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"file": p.name, "rows": len(rows), "sha256": sha(p)}
# ---- S2R4
p3 = json.load(open(OUT / "manifest.S2R3_strict.json")); files = {}; removed = []; kept = {}
for sp in ("train", "eval"):
    rs = read("S2R3_strict", sp); keep = []
    for r in rs:
        s = seed_of(r)
        if s: removed.append({"old_id": r["old_id"], "split": sp, "domain": r["old_id"].split("-")[1], "seed_source": s})
        else: r["source_family"] = str(r["source"]); keep.append(r)
    kept[sp] = keep; files[sp] = write("S2R4_strict", sp, keep)
rp = OUT / "dropped.seed_template_lineage.jsonl"
with open(rp, "x") as f:
    for d in sorted(removed, key=lambda x: x["old_id"]): f.write(json.dumps(d) + "\n")
man = {"schema": "krino.v3.v2_forensic_scenario/5", "scenario": "S2R4_strict", "status": "candidate_not_accepted", "admission": "none: license axes unresolved/restrictive; owner authorization required",
       "v2_status": "FAIL (unchanged)", "parent": {"scenario": "S2R3_strict", "manifest_sha256": p3["manifest_sha256"], "train_sha256": p3["files"]["train"]["sha256"], "eval_sha256": p3["files"]["eval"]["sha256"]},
       "change": "rows of synthetic domains whose template has a seed_source removed (seed lineage); remaining rows keep split and cluster; source_family bound", "removed": len(removed), "removed_by_domain": dict(Counter(d["domain"] for d in removed)),
       "removed_list_sha256": sha(rp), "split": p3["split"], "rows": sum(len(v) for v in kept.values()), "by_tier": {"strict": sum(len(v) for v in kept.values())},
       "by_task": dict(Counter(r["task_type"] for v in kept.values() for r in v)), "by_split": {k: len(v) for k, v in kept.items()}, "files": files}
man["manifest_sha256"] = sha256_json(man); json.dump(man, open(OUT / "manifest.S2R4_strict.json", "x"), indent=1)
print("S2R4", man["manifest_sha256"], man["rows"], man["by_split"], man["by_task"], "removed", len(removed), man["removed_by_domain"], files)
# ---- S4R5pre
moved = Counter()
for sp in ("train", "eval"):
    rs = read("S4R4_train_only", sp)
    for r in rs:
        s = seed_of(r)
        if s and r["tier"] == "strict":
            r["tier"] = "exploratory_seed_family"; r["benchmark_provenance"] = {"family": s, "seed_source": s, "kind": "seed", "basis": "domain template seed_source"}
            r["train_only"] = True; r["source_family"] = s; moved[sp] += 1
    write("S4R5pre", sp, rs)
print("S4R5pre retiered rows", dict(moved))
