# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
"""Independent gate on the V2 salvage batch. --refs independent: jevbench/dev_800/authored + V2 official heldout/legacy-eval item hashes.
--refs all: also the V2-derived pools (abstention_eval, external_val) -- informational, expected to fail by construction."""

import json
import sys
import argparse

ap = argparse.ArgumentParser()
for k in (
    "code",
    "train",
    "eval",
    "refs",
    "abst",
    "ext",
    "corpus",
    "heldout",
    "out",
    "mode",
    "ingest_list",
    "expect_train",
    "expect_eval",
):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sys.path.insert(0, a.code)
from model.evaluation.v3_batch import leakage_gate as lg
from model.evaluation.v3_batch import hash_audit as ha
from model.evaluation.v3_batch.common import BENCHMARK_FAMILY_FLOOR

H = lambda t: lg.sha256_bytes(lg.normalize_state(t).encode())


def readb(p):
    raw = open(p, "rb").read()
    return lg.sha256_bytes(raw), [
        json.loads(x) for x in raw.decode().splitlines() if x.strip()
    ]


tsha, train = readb(a.train)
wsha, wh = readb(a.eval)
assert tsha == a.expect_train and wsha == a.expect_eval, (tsha, wsha)
for r in train + wh:
    r["id"] = r["old_id"]
TO = [r["id"] for r in train + wh if r.get("train_only")]
rows, seen = [], set()
sib = 0
for pool, split, rs in (("train", "train", train), ("eval", "eval", wh)):
    for r in rs:
        h = H(r["state"])
        if h in seen:
            sib += 1
            continue
        seen.add(h)
        rows.append(
            dict(
                row_id=r["id"],
                pool=pool,
                batch="registry_S2_strict",
                split=split,
                cluster_id=r["cluster_id"],
                source_id=str(r["source"]),
                source_family=str(r.get("source_family") or r["source"]),
                origin_split=str(r.get("legacy_split") or ""),
                label=r["label"],
                text=r["state"],
                item_sha256=ha.item_sha256(r),
                train_only=bool(r.get("train_only")),
            )
        )
GS = set()  # pools dedupe among themselves only; a pool state equal to a batch state must stay visible to exact_overlap


def pool(path, pool_name, prefix):
    k = 0
    for l in open(path):
        r = json.loads(l)
        t = r.get("state") or r.get("text")
        if not isinstance(t, str):
            t = json.dumps(t, sort_keys=True, ensure_ascii=False)
        h = H(t)
        if h in GS:
            continue  # a state identical to a batch row is reported by the item list below
        GS.add(h)
        k += 1
        rows.append(
            dict(
                row_id=f"{prefix}:{r.get('id', k)}",
                pool=pool_name,
                batch="",
                split="protected_eval",
                cluster_id=f"{prefix}:{r.get('id', k)}",
                source_id=prefix,
                source_family=prefix,
                origin_split="test",
                label=r.get("label", r.get("expected")),
                text=t,
            )
        )
    return k


n = {}
for name in ("dev_800", "authored_holdout", "authored144"):
    n[name] = pool(f"{a.refs}/{name}.jsonl", "external", name)
if a.mode == "all":
    n["abstention"] = pool(a.abst, "abstention", "abstention_eval")
    n["external_val"] = pool(a.ext, "external", "refs_external_val")
jev = [
    (json.loads(l)["id"], json.loads(l)["state"])
    for nm in ("easy", "hard", "original")
    for l in open(f"{a.refs}/{nm}.jsonl")
]
# protected ITEM list built here from independent references + V2's own official heldout and non-train rows (no V2-derived eval pools)
items = set()
for name in ("dev_800", "authored_holdout", "authored144", "easy", "hard", "original"):
    for l in open(f"{a.refs}/{name}.jsonl"):
        r = ha.reference_record(json.loads(l))
        if r is not None and r.get("label") is not None:
            items.add(ha.item_sha256(r))
held = set(json.load(open(a.heldout))["ids"])
nl = 0
for l in open(a.corpus):
    r = json.loads(l)
    if str(r["id"]) in held or str(r.get("split") or "").lower() not in ("train", ""):
        if r.get("label") is not None and isinstance(r.get("question"), dict):
            items.add(ha.item_sha256(r))
            nl += 1
if a.mode == "all":
    for l in open(a.ext):
        r = json.loads(l)
        items.add(ha.item_sha256(r))
    for l in open(a.abst):
        r = json.loads(l)
        items.add(ha.item_sha256(r))
items |= {x.strip() for x in open(a.ingest_list) if x.strip()}
ilist = sorted(items)
print(
    "train",
    len(train),
    "eval",
    len(wh),
    "state_siblings_not_state_gated",
    sib,
    "pools",
    n,
    "item_list",
    len(ilist),
    "v2_heldout_or_nontrain_rows",
    nl,
    flush=True,
)
parsed = lg.parse_rows(json.dumps(r) for r in rows)
rep = lg.run_gate(
    parsed,
    denylist=sorted(BENCHMARK_FAMILY_FLOOR),
    protected_state_hashes=[],
    protected_item_hashes=ilist,
    jevbench_reference=jev,
    ledger={},
    binding={
        "protected_item_hashes_sha256": ha.digest(ilist),
        "train_file_sha256": tsha,
        "withheld_file_sha256": wsha,
        "batch": "registry S2_label_repair STRICT",
        "ingest_list_included": "true",
        "train_only_rows": str(len(TO)),
        "refs_mode": a.mode,
        "same_state_siblings_not_state_gated": str(sib),
        "admitted": "false",
    },
)
json.dump(rep, open(a.out, "w"), indent=1, sort_keys=True)
print(rep["result"], rep["report_sha256"])
for nme, c in rep["checks"].items():
    print(
        nme, c["status"], c.get("violations"), json.dumps(c.get("examples", ""))[:300]
    )
P = set(ilist)
hits = [r["id"] for r in train + wh if ha.item_sha256(r) in P]
json.dump(
    {"item_hits": hits, "n_rows": len(train) + len(wh)},
    open(a.out.replace(".json", ".item_audit.json"), "w"),
)
print("item_audit hits", len(hits))
