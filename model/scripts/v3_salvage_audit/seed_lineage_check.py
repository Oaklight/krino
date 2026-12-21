# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
import json
import sys
import hashlib
import collections as C

sys.path.insert(0, sys.argv[1])
corpus = sys.argv[2]
from data.v3 import migrate_v2 as M
from data.v3 import gates as G
from data.intake.normalize import normalise_text


def sh(t):
    return hashlib.sha256(normalise_text(t).encode()).hexdigest()


bench_states = {}
synth = []
for l in open(corpus):
    r = json.loads(l)
    if r["source"] == "synthetic":
        seed = M.seed_source(r)
        if seed:
            synth.append((seed, r))
    else:
        bench_states.setdefault(sh(r["state"]), r["source"])
print(
    "seeded synthetic rows",
    len(synth),
    "benchmark states indexed",
    len(bench_states),
    flush=True,
)
# 8-gram index over benchmark states of the seed's sources
gi = C.defaultdict(set)
src_rows = {}
for l in open(corpus):
    r = json.loads(l)
    if r["source"] != "synthetic":
        for g in G.grams(normalise_text(r["state"])):
            gi[g].add(r["source"])
res = C.defaultdict(C.Counter)
ex = {}
for seed, r in synth:
    st = normalise_text(r["state"])
    exact = sh(st) in bench_states
    gs = G.grams(st)
    n = len(gs)
    shared = sum(1 for g in gs if g in gi)
    frac = shared / n if n else -1
    bucket = (
        "exact_state_match"
        if exact
        else (
            "n_grams=0(short)"
            if n == 0
            else (
                "frac>=0.5" if frac >= 0.5 else ("0<frac<0.5" if frac > 0 else "frac=0")
            )
        )
    )
    res[seed][bucket] += 1
    ex.setdefault((seed, bucket), r["id"])
tot = C.Counter()
for s, c in res.items():
    tot.update(c)
print("TOTAL", dict(tot))
for s, c in sorted(res.items(), key=lambda x: -sum(x[1].values())):
    print(s, sum(c.values()), dict(c))
json.dump(
    {
        "by_seed": {s: dict(c) for s, c in res.items()},
        "total": dict(tot),
        "examples": {f"{a}|{b}": v for (a, b), v in ex.items()},
    },
    open(sys.argv[3], "w"),
    indent=1,
)
