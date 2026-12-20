# ruff: noqa: E402, E731, E741  (audit drivers: path bootstrap before imports; short loop names)
"""Gate-driven exclusion: drop train rows the independent gate would flag (and their same-state siblings), keep every dropped row with its reason."""

import json
import sys
import argparse
import hashlib
import collections as C
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ("code", "batch", "refs", "corpus", "heldout", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sys.path.insert(0, a.code)
from model.evaluation.v3_batch import leakage_gate as lg
from model.evaluation.v3_batch import hash_audit as ha

H = lambda t: lg.sha256_bytes(lg.normalize_state(t).encode())
rd = lambda p: [json.loads(x) for x in open(p).read().splitlines() if x.strip()]
train = rd(f"{a.batch}/train.jsonl")
wh = rd(f"{a.batch}/withheld_global_split_eval.jsonl")
items = set()
for name in ("dev_800", "authored_holdout", "authored144", "easy", "hard", "original"):
    for r in rd(f"{a.refs}/{name}.jsonl"):
        r = ha.reference_record(r)
        if r is not None and r.get("label") is not None:
            items.add(ha.item_sha256(r))
held = set(json.load(open(a.heldout))["ids"])
for l in open(a.corpus):
    v = json.loads(l)
    if (
        (str(v["id"]) in held or str(v.get("split") or "").lower() not in ("train", ""))
        and v.get("label") is not None
        and isinstance(v.get("question"), dict)
    ):
        items.add(ha.item_sha256(v))
reason = {}  # row id -> first reason
for r in train:
    if str(r.get("legacy_split") or "").lower() not in ("train", ""):
        reason.setdefault(r["id"], "origin_split_not_train")
    elif ha.item_sha256(r) in items:
        reason.setdefault(r["id"], "protected_item_hash")


# near pairs vs eval/reference pools (the gate's near_duplicate check), exact recall
def lrow(rid, pool, split, text, cid):
    return dict(
        row_id=rid,
        pool=pool,
        batch="b" if pool in ("train", "eval") else "",
        split=split,
        cluster_id=cid,
        source_id="s",
        source_family="s",
        origin_split="train" if pool == "train" else "test",
        label=None,
        text=text,
    )


seen, rows, st, PS = set(), [], {}, set()
for pool, split, rs in (("train", "train", train), ("eval", "eval", wh)):
    for r in rs:
        h = H(r["state"])
        st[r["id"]] = h
        if h in seen:
            continue
        seen.add(h)
        d = lrow(r["id"], pool, split, r["state"], r["cluster_id"])
        d["item_sha256"] = ha.item_sha256(r)
        rows.append(d)
for name in ("dev_800", "authored_holdout", "authored144"):
    for r in rd(f"{a.refs}/{name}.jsonl"):
        t = r.get("state")
        t = (
            t
            if isinstance(t, str)
            else json.dumps(t, sort_keys=True, ensure_ascii=False)
        )
        h = H(t)
        PS.add(h)
        if h in seen:
            continue
        seen.add(h)
        rows.append(
            lrow(
                f"{name}:{r['id']}",
                "external",
                "protected_eval",
                t,
                f"{name}:{r['id']}",
            )
        )
parsed = lg.parse_rows(json.dumps(r) for r in rows)
tr = [r for r in parsed if r.pool == "train"]
ot = [r for r in parsed if r.pool != "train"]
crit = lg.resolve_criteria(None)
pairs = lg.near_pairs(tr, ot, crit["near_jaccard"], int(crit["near_shingle_chars"]))
for r in train:
    if st[r["id"]] in PS:
        reason.setdefault(r["id"], "exact_state_overlap_with_protected_pool")
for l, rr, j in pairs:
    reason.setdefault(l, f"near_duplicate_of_protected_or_eval:{rr}:{j}")
by_state = C.defaultdict(list)
for r in train:
    by_state[st[r["id"]]].append(r["id"])
drop = dict(reason)
for rid in list(reason):  # same-state siblings go with their state
    for sib in by_state[st[rid]]:
        drop.setdefault(sib, "same_state_as_excluded_row")
kept = [r for r in train if r["id"] not in drop]
ex = [
    {**r, "gate_exclusion": drop[r["id"]], "pool": "train"}
    for r in train
    if r["id"] in drop
]
wh_hit = [r for r in wh if ha.item_sha256(r) in items or st[r["id"]] in PS]
ex += [{**r, "gate_exclusion": "protected_item_hash", "pool": "eval"} for r in wh_hit]
whs = {r["id"] for r in wh_hit}
wh = [r for r in wh if r["id"] not in whs]
od = Path(a.out)
od.mkdir(parents=True, exist_ok=True)


def w(n, rs):
    p = od / n
    p.write_text(
        "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rs)
    )
    return hashlib.sha256(p.read_bytes()).hexdigest()


h = {
    "train.jsonl": w("train.jsonl", kept),
    "withheld_global_split_eval.jsonl": w("withheld_global_split_eval.jsonl", wh),
    "gate_excluded.jsonl": w("gate_excluded.jsonl", ex),
}
man = {
    "input_train_rows": len(train),
    "kept": len(kept),
    "excluded": len(ex),
    "excluded_by_reason": dict(
        C.Counter(e["gate_exclusion"].split(":")[0] for e in ex)
    ),
    "excluded_by_tier_reason": {
        f"{k[0]}|{k[1]}": v
        for k, v in sorted(
            C.Counter(
                (e["tier"], e["gate_exclusion"].split(":")[0]) for e in ex
            ).items()
        )
    },
    "kept_by_tier_task": {
        f"{k[0]}|{k[1]}": v
        for k, v in sorted(C.Counter((r["tier"], r["task_type"]) for r in kept).items())
    },
    "files_sha256": h,
    "near_pairs_found": len(pairs),
    "criteria": crit,
}
(od / "repair_manifest.json").write_text(
    json.dumps(man, indent=1, sort_keys=True) + "\n"
)
print(json.dumps(man, indent=1, sort_keys=True))
