"""Create S4R4 from S4R3 (S4R3 files are never opened for writing): add train_only=true to every exploratory row, bind
source_family (seed rows: their seed benchmark source; others: their own source). Splits, clusters and content are asserted unchanged."""
import json, sys, hashlib
from collections import Counter
from pathlib import Path
OUT = Path(sys.argv[1]); SRC, TAG = "S4R3_train_only", "S4R4_train_only"
sys.path.insert(0, sys.argv[2])
from data.intake.normalize import sha256_json
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
parent = json.load(open(OUT / f"manifest.{SRC}.json"))
for sp in ("train", "eval"):
    assert sha(OUT / parent["files"][sp]["file"]) == parent["files"][sp]["sha256"], "parent file changed"
files = {}; stats = Counter()
for sp in ("train", "eval"):
    outp = OUT / f"{sp}.{TAG}.jsonl"
    with open(OUT / f"{sp}.{SRC}.jsonl", encoding="utf-8") as fi, open(outp, "x", encoding="utf-8") as fo:
        for l in fi:
            r = json.loads(l); old = (r["split"], r["merged_cluster_id"], r["content_sha256"])
            bp = r.get("benchmark_provenance")
            if r["tier"] != "strict":
                assert bp is not None and sp == "train" and r["split"] == "train", r["old_id"]
                r["train_only"] = True; stats["train_only_marked"] += 1
            else:
                assert bp is None and "train_only" not in r
            r["source_family"] = str(bp["seed_source"]) if bp and bp["kind"] == "seed" else str(r["source"])
            stats["family_bound_" + (bp["kind"] if bp else "own")] += 1
            assert old == (r["split"], r["merged_cluster_id"], r["content_sha256"])
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    files[sp] = {"file": outp.name, "rows": parent["files"][sp]["rows"], "sha256": sha(outp)}
man = {"schema": "krino.v3.v2_forensic_scenario/4", "scenario": TAG, "status": "candidate_not_accepted", "admission": "none: license axes unresolved/restrictive; owner authorization required",
       "v2_status": "FAIL (unchanged)", "parent": {"scenario": SRC, "manifest_sha256": parent["manifest_sha256"], "train_sha256": parent["files"]["train"]["sha256"], "eval_sha256": parent["files"]["eval"]["sha256"]},
       "changes": ["train_only=true on every exploratory row", "source_family bound: seed rows carry their seed benchmark source, other rows their own source"], "unchanged": "row set, splits, merged clusters, content hashes (asserted per row)",
       "split": parent["split"], "rows": parent["rows"], "by_tier": parent["by_tier"], "by_task": parent["by_task"], "files": files, "lineage_screen_file_sha256": parent["lineage_screen_file_sha256"], "stats": dict(stats)}
man["manifest_sha256"] = sha256_json(man)
json.dump(man, open(OUT / f"manifest.{TAG}.json", "x"), indent=1)
print(TAG, man["manifest_sha256"], files, dict(stats))
