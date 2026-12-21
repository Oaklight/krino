#!/usr/bin/env python3
"""Add research-only provenance to a registry batch and write a new immutable batch.

usage: research_manifest.py <src_dir> <suffix> <out_dir> <owner_ref>
Reads train.<suffix>.jsonl, eval.<suffix>.jsonl, manifest.<suffix>.json from src_dir.
Writes new files; never edits the inputs. No row is dropped for licence reasons
unless its source family is in PROHIBITED (explicit no-training terms). None is
known today, so the set is empty and the output says so.
"""
import hashlib, json, sys, collections, os

PROHIBITED = set()  # explicit no-training prohibitions found in source terms: none


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mark(r):
    lic = r.get("license") or {}
    verdicts = [v[0] for v in lic.values() if isinstance(v, list) and v]
    releasable = bool(verdicts) and all(v == "permissive" for v in verdicts) and not r.get("train_only")
    r["research_only"] = True
    r["releasable"] = releasable
    r["research_tier"] = "benchmark_derived_train_only" if r.get("train_only") else "synthetic_provider_terms_unresolved"
    return r


src, suf, out, ref = sys.argv[1:5]
os.makedirs(out, exist_ok=False)
res = {}
for part in ("train", "eval"):
    rows = collections.Counter(); n = 0; relz = 0
    fn = f"{out}/{part}.R1_research_only.jsonl"
    with open(f"{src}/{part}.{suf}.jsonl") as f, open(fn, "w") as g:
        for l in f:
            r = json.loads(l)
            if (r.get("source_family") or r.get("source")) in PROHIBITED:
                continue
            r = mark(r); n += 1; relz += r["releasable"]; rows[r["research_tier"]] += 1
            g.write(json.dumps(r, sort_keys=True) + "\n")
    res[part] = {"file_sha256": sha(fn), "rows": n, "releasable": relz, "by_tier": dict(rows)}
parent = json.load(open(f"{src}/manifest.{suf}.json"))
man = {"schema": "krino.v3.research_only_batch/1", "batch_id": "R1_research_only",
       "evidence_class": "RESEARCH_ONLY", "v2_gate_status": "FAIL (unchanged)",
       "parent_batch": parent.get("batch_id", suf), "parent_manifest_sha256": parent.get("manifest_sha256"),
       "authorization": ref, "prohibited_families": sorted(PROHIBITED),
       "explicit_training_prohibitions_found": 0,
       "note": "research_only=true on every row; releasable=true only if every licence axis is permissive; no row is accepted for release. Provider terms for synthetic rows are unresolved, not cleared.",
       "parts": res}
man["manifest_sha256"] = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
json.dump(man, open(f"{out}/manifest.R1_research_only.json", "w"), indent=1, sort_keys=True)
print(json.dumps(res, indent=1)); print(man["manifest_sha256"])
