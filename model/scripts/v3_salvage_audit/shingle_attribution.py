# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
"""Per-reference shingle attribution for V2 rows that stay protected in a counterfactual ledger. Read-only."""

import json
import sys
import collections as C
from pathlib import Path

repo, corpus, scen_ledger, refs, ext, out = sys.argv[1:7]
sys.path.insert(0, repo)
from data.v3 import gates as G
from data.intake.leakage import load_reference
from data.intake.quality import record_text

GROUPS = {
    "jevbench": ["easy", "hard", "original"],
    "dev_800": ["dev_800"],
    "authored": ["authored_holdout", "authored144"],
    "external_val": None,
}
refrecs = {}
for g, fl in GROUPS.items():
    paths = [Path(ext)] if fl is None else [Path(refs) / f"{f}.jsonl" for f in fl]
    refrecs[g] = [rec for p in paths for rec in load_reference(p)]
inv = {g: C.defaultdict(list) for g in GROUPS}
sinv = {g: C.defaultdict(list) for g in GROUPS}
allgrams = set()
for g, rs in refrecs.items():
    for i, rec in enumerate(rs):
        for x in G.grams(record_text(rec)):
            inv[g][x].append(i)
            allgrams.add(x)
        for x in G.grams(rec["state"]):
            sinv[g][x].append(i)
print({g: len(r) for g, r in refrecs.items()}, "ref grams", len(allgrams), flush=True)
led = {}
for l in open(scen_ledger):
    e = json.loads(l)
    led[e["old_id"]] = e
want = {k for k, e in led.items() if (e["reason"] or "").startswith("protected_")}
df = C.Counter()
rows = {}
for l in open(corpus):
    r = json.loads(l)
    rid = str(r["id"])
    gs = G.grams(record_text(G.canon(r)))
    for x in gs & allgrams:
        df[x] += 1
    if rid in want:
        rows[rid] = r
print("protected rows", len(want), "loaded", len(rows), flush=True)
COMMON = (
    20  # a shared 8-gram that occurs in >= 20 V2 rows is boilerplate, not item content
)


def best(idx, grams):
    per = C.defaultdict(set)
    for x in grams:
        for i in idx.get(x, ()):
            per[i].add(x)
    return per


res = C.Counter()
examples = {}
per_source = C.defaultdict(C.Counter)
for rid, r in rows.items():
    c = G.canon(r)
    full = G.grams(record_text(c))
    st = G.grams(c["state"])
    e = led[rid]
    hits = {}
    for g in GROUPS:
        pf = best(inv[g], full)
        ps = best(sinv[g], st)
        nf = max((len(v) for v in pf.values()), default=0)
        ns = max((len(v) for v in ps.values()), default=0)
        live = max(
            (len({x for x in v if df[x] < COMMON}) for v in pf.values()), default=0
        )
        hits[g] = (nf, ns, live)
    key = (
        "|".join(sorted(g for g, (nf, ns, lv) in hits.items() if nf >= 1))
        or "none(exact/near only)"
    )
    res[("reason", e["reason"])] += 1
    res[("groups_any_hit", key)] += 1
    hard = [g for g, (nf, ns, lv) in hits.items() if nf >= 3]
    res[("hard_groups", "|".join(sorted(hard)) or "-")] += 1
    if e["reason"] == "protected_shingle_hard":
        res[("hard:state_only>=3", any(h[1] >= 3 for h in hits.values()))] += 1
        res[("hard:content_gram(df<20)>=3", any(h[2] >= 3 for h in hits.values()))] += 1
        res[("hard:boilerplate_only", not any(h[2] >= 3 for h in hits.values()))] += 1
        per_source[r["source"]][("hard", any(h[2] >= 3 for h in hits.values()))] += 1
    if e["reason"] == "protected_shingle_needs_adjudication":
        res[("adj:content_gram(df<20)>=1", any(h[2] >= 1 for h in hits.values()))] += 1
        res[("adj:boilerplate_only", not any(h[2] >= 1 for h in hits.values()))] += 1
    examples.setdefault((e["reason"], key), (rid, hits))
rep = {
    "counts": {
        f"{a}|{b}": n for (a, b), n in sorted(res.items(), key=lambda x: str(x))
    },
    "per_source_hard(content_gram_hit True/False)": {
        s: {str(k[1]): n for k, n in c.items()} for s, c in per_source.items()
    },
    "examples": {f"{a}|{b}": [v[0], v[1]] for (a, b), v in examples.items()},
    "common_gram_df_threshold": COMMON,
}
Path(out).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep["counts"], indent=1))
