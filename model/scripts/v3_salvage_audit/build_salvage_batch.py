# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
"""Assemble the V2 train-only salvage batch from two counterfactual ledgers. Read-only on V2; writes only to --out.
NOT an admitted batch: no licence is approved here; generator terms stay unresolved."""

import argparse
import json
import sys
import hashlib
import collections as C
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ("repo", "corpus", "licenses", "strict", "expl", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sys.path.insert(0, a.repo)
from data.v3 import migrate_v2 as M
from data.v3 import gates as G
from data.intake.normalize import content_key

KEEP = ("eligible", "eligible_pending_license")


def load(d):
    led = {}
    for l in open(Path(d) / "ledger.jsonl"):
        e = json.loads(l)
        led[e["old_id"]] = e
    return led, json.loads((Path(d) / "label_repairs.json").read_text())


S, Srep = load(a.strict)
X, Xrep = load(a.expl)
lic = json.loads(Path(a.licenses).read_text())
recipe = json.loads(G.RECIPE.read_text())
seed, frac = recipe["split"]["seed"], float(recipe["split"]["eval_fraction"])
fams = G.families()
rows, withheld, tiers = [], [], C.Counter()
for l in open(a.corpus):
    r = json.loads(l)
    rid = str(r["id"])
    in_s = S[rid]["state"] in KEEP
    in_x = X[rid]["state"] in KEEP
    if not (in_s or in_x):
        continue
    rep = (Srep if in_s else Xrep).get(rid)
    if rep:
        r = {
            **r,
            "label": rep["to"],
            "label_kind": r.get("label_kind") or "repaired_type",
        }
    seedsrc = M.seed_source(r)
    bench = (
        ("benchmark_family_seed:" + str(G.benchmark_hit(seedsrc, fams)))
        if seedsrc and G.benchmark_hit(seedsrc, fams)
        else (
            ("benchmark_family:" + str(G.benchmark_hit(str(r["source"]), fams)))
            if G.benchmark_hit(str(r["source"]), fams)
            else "none"
        )
    )
    verdict, why = M.resolve_license(r, lic)
    cid = G.cluster_id(r)
    split = G.global_split(cid, seed, frac)
    tier = "strict" if (in_s and bench == "none") else "exploratory_benchmark_derived"
    if in_s and bench != "none":
        raise SystemExit(f"strict ledger kept a benchmark-tagged row {rid}")
    ck = content_key(G.canon(r))
    out = {
        "id": "v3m-" + hashlib.sha256(f"{rid}|{ck}".encode()).hexdigest()[:14],
        "old_id": rid,
        "source": r["source"],
        "task_type": r["question"]["type"],
        "state": r["state"],
        "question": r["question"],
        "label": r["label"],
        "cluster_id": cid,
        "split": split,
        "content_sha256": ck,
        "provenance": "v2_migrated",
        "legacy_split": r.get("split"),
        "tier": tier,
        "benchmark_tag": bench,
        "license_verdict": verdict,
        "license_blocker": why,
        "label_repaired": bool(rep),
        "admitted": False,
        "v2_ledger_state": (S if in_s else X)[rid]["state"],
    }
    (rows if split == "train" else withheld).append(out)
    tiers[(tier, split)] += 1
od = Path(a.out)
od.mkdir(parents=True, exist_ok=True)


def w(name, rs):
    p = od / name
    p.write_text(
        "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rs)
    )
    return hashlib.sha256(p.read_bytes()).hexdigest()


h1 = w("train.jsonl", rows)
h2 = w("withheld_global_split_eval.jsonl", withheld)
by = C.Counter((x["tier"], x["task_type"]) for x in rows)
man = {
    "schema": "krino.v3.v2_salvage_batch/1",
    "admitted": False,
    "status": "SCREENED, NOT ADMITTED: generator terms unresolved; no licence approved here",
    "v2_corpus_sha256": M.V2_SHA,
    "recipe_sha256": hashlib.sha256(G.RECIPE.read_bytes()).hexdigest(),
    "split_seed": seed,
    "eval_fraction": frac,
    "strict_ledger_dir": Path(a.strict).name,
    "exploratory_ledger_dir": Path(a.expl).name,
    "strict_ledger_sha256": hashlib.sha256(
        (Path(a.strict) / "ledger.jsonl").read_bytes()
    ).hexdigest(),
    "exploratory_ledger_sha256": hashlib.sha256(
        (Path(a.expl) / "ledger.jsonl").read_bytes()
    ).hexdigest(),
    "train_rows": len(rows),
    "train_sha256": h1,
    "withheld_rows": len(withheld),
    "withheld_sha256": h2,
    "train_by_tier_task": {f"{k[0]}|{k[1]}": v for k, v in sorted(by.items())},
    "train_by_license_verdict": dict(C.Counter(x["license_verdict"] for x in rows)),
    "train_by_license_blocker": dict(C.Counter(x["license_blocker"] for x in rows)),
    "train_by_benchmark_tag": dict(C.Counter(x["benchmark_tag"] for x in rows)),
    "train_by_source": dict(C.Counter(x["source"] for x in rows).most_common()),
    "label_repaired_rows": sum(x["label_repaired"] for x in rows),
}
(od / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
print(json.dumps(man, indent=1, sort_keys=True))
