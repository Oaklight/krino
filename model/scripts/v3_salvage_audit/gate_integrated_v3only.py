# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
"""Independent gate on an integrated V3-generated-only batch (train + dev) vs protected pools. Writes no batch."""

import json
import sys

sys.path.insert(0, sys.argv[1])
from model.evaluation.v3_batch import leakage_gate as lg
from model.evaluation.v3_batch import hash_audit as ha
from model.evaluation.v3_batch.common import BENCHMARK_FAMILY_FLOOR

batch, refs, abst, ext, prot, out, trainf, devf, batch_id = sys.argv[2:11]
H = lambda t: lg.sha256_bytes(lg.normalize_state(t).encode())
EXPECT = "38bfdc05d0e8f695c8356a25fef4b87c45e80946318f42cefb9f6e6eeff9fe94"
item_hashes = [x.strip() for x in open(prot) if x.strip()]
assert ha.digest(item_hashes) == EXPECT, (
    "protected list digest differs from the pinned one"
)
rows, seen, dropped, allrows, FSHA, SIB = [], set(), 0, [], {}, []
for fname, pool, split in ((trainf, "train", "train"), (devf, "eval", "eval")):
    raw = open(f"{batch}/{fname}", "rb").read()
    FSHA[fname] = lg.sha256_bytes(raw)  # digest and parse the same bytes
    for l in raw.decode("utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        allrows.append(r)
        assert r["split"] == split, (r["id"], r["split"], fname)
        h = H(r["state"])
        if h in seen:
            dropped += 1
            SIB.append(r["id"])
            continue  # sibling: same state as a gated row; item-audited below
        seen.add(h)
        rows.append(
            dict(
                row_id=r["id"],
                pool=pool,
                batch=batch_id,
                split=split,
                cluster_id=r["cluster_id"],
                source_id="synthetic",
                source_family="synthetic_generated",
                origin_split=split,
                label=r.get("label"),
                text=r["state"],
                item_sha256=ha.item_sha256(r),
            )
        )
n_batch = len(rows)
GS = set()  # pools dedupe among themselves only; a pool state equal to a batch state must stay visible to exact_overlap


def pool(path, pool_name, prefix, key="state"):
    k = 0
    for l in open(path):
        r = json.loads(l)
        t = r.get(key) or r.get("text")
        if not isinstance(t, str):
            t = json.dumps(t, sort_keys=True, ensure_ascii=False)
        h = H(t)
        if h in GS:
            continue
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
    n[name] = pool(f"{refs}/{name}.jsonl", "external", name)
n["abstention"] = pool(abst, "abstention", "abstention_eval")
n["external_val"] = pool(ext, "external", "refs_external_val")
jev = [
    (json.loads(l)["id"], json.loads(l)["state"])
    for nm in ("easy", "hard", "original")
    for l in open(f"{refs}/{nm}.jsonl")
]
print(
    "batch_rows",
    len(allrows),
    "distinct_states",
    len(seen),
    "rows_sharing_a_state",
    dropped,
    "pools",
    n,
    "protected_item_hashes",
    len(item_hashes),
    flush=True,
)
parsed = lg.parse_rows(json.dumps(r) for r in rows)
rep = lg.run_gate(
    parsed,
    denylist=sorted(BENCHMARK_FAMILY_FLOOR),
    protected_state_hashes=[],
    protected_item_hashes=item_hashes,
    jevbench_reference=jev,
    ledger={},
    binding={
        "protected_item_hashes_sha256": ha.digest(item_hashes),
        "train_file_sha256": FSHA[trainf],
        "dev_file_sha256": FSHA[devf],
        "rows_in_files": str(len(allrows)),
        "same_state_siblings_not_state_gated": str(len(SIB)),
        "siblings_item_audited": "see item_audit",
        "batch_id": batch_id,
        "salvage_rows": "0",
    },
)
json.dump(rep, open(out, "w"), indent=1, sort_keys=True)
print(rep["result"], rep["report_sha256"])
for nme, c in rep["checks"].items():
    print(
        nme, c["status"], c.get("violations"), json.dumps(c.get("examples", ""))[:260]
    )

# item-level audit of EVERY row (siblings included) against the protected item list
P = set(item_hashes)
hits = [r["id"] for r in allrows if ha.item_sha256(r) in P]
ia = {
    "rows": len(allrows),
    "protected_item_hashes": len(P),
    "protected_hits": hits,
    "siblings": SIB,
    "file_sha256": FSHA,
    "gate_report_sha256": rep["report_sha256"],
    "gate_result": rep["result"],
}
json.dump(
    ia, open(out.replace(".json", ".item_audit.json"), "w"), indent=1, sort_keys=True
)
print("item_audit rows", len(allrows), "hits", len(hits), "siblings", len(SIB))
