#!/usr/bin/env python3
"""Independent leakage / overlap audit for the V2 exploratory evaluation rows.

Compares the plan-order evaluation rows (plan_indep val split, built by
build_v2_planorder_rows.py) with the gold-plan training items (2400 items,
internal_split=train) and auxiliary corpora.  Checks, each computed from
content (never from plan labels alone):
  - id overlap (canonical id after the ``corpus:`` prefix)
  - state_key overlap (from the plan records)
  - normalised state text sha256 overlap
  - token 5-gram Jaccard >= 0.80 (candidate pairs from an inverted index)
  - option-text exact overlap (any option text of an item in one set that is
    an option text of an item in the other set)
It also reports the same checks restricted to the fixed 100-item probe sample
(flat[::29][:100]).

Exploratory V2 rows stay quarantined: a 0 here does not make V2 clean; it only
records what this independent audit finds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

WS = re.compile(r"\s+")
TOKEN = re.compile(r"[a-z0-9]+")


def norm_text(s: str) -> str:
    return WS.sub(" ", str(s)).strip().lower()


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def shingles5(text: str) -> set[tuple[str, ...]]:
    toks = TOKEN.findall(norm_text(text))
    return {tuple(toks[i:i + 5]) for i in range(max(0, len(toks) - 4))}


def char5_jaccard(a: str, b: str) -> float:
    na, nb = norm_text(a), norm_text(b)
    A = {na[i:i + 5] for i in range(max(0, len(na) - 4))}
    B = {nb[i:i + 5] for i in range(max(0, len(nb) - 4))}
    return len(A & B) / len(A | B) if A | B else 0.0


def jaccard_overlaps(a_items: dict[str, set], b_items: dict[str, set],
                     thresh: float = 0.8) -> dict[str, Any]:
    """Max Jaccard and pairs >= thresh via inverted index."""
    inv: dict[Any, list[str]] = defaultdict(list)
    for bid, sh in b_items.items():
        for s in sh:
            inv[s].append(bid)
    max_j = 0.0
    hits: list[tuple[str, str, float]] = []
    for aid, ash in a_items.items():
        if not ash:
            continue
        counts: dict[str, int] = defaultdict(int)
        for s in ash:
            for bid in inv.get(s, ()):
                counts[bid] += 1
        for bid, inter in counts.items():
            bsh = b_items[bid]
            # necessary condition for J >= 0.75
            if inter < 0.75 * min(len(ash), len(bsh)):
                continue
            j = inter / (len(ash) + len(bsh) - inter)
            if j > max_j:
                max_j = j
            if j >= thresh:
                hits.append((aid, bid, round(j, 4)))
    hits.sort(key=lambda x: -x[2])
    return {"max_jaccard": round(max_j, 4), "n_pairs_ge_thresh": len(hits),
            "examples": hits[:10]}


def item_sets(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    ids, states, state_keys, opts = {}, {}, {}, defaultdict(set)
    for r in rows:
        ids[r["id"]] = r
        states[r["id"]] = sha(norm_text(r["state"]))
        if r.get("state_key"):
            state_keys[r["id"]] = str(r["state_key"])
        for t in r["texts"]:
            opts[norm_text(t)].add(r["id"])
    return {"ids": ids, "states": states, "state_keys": state_keys, "opts": opts}


def compare(name_a: str, a_rows: list[dict[str, Any]], name_b: str, b_rows: list[dict[str, Any]],
            jaccard: bool = True) -> dict[str, Any]:
    A, B = item_sets(a_rows), item_sets(b_rows)
    id_ov = sorted(set(A["ids"]) & set(B["ids"]))
    st_inv = defaultdict(list)
    for bid, h in B["states"].items():
        st_inv[h].append(bid)
    st_hits = []
    for aid, h in A["states"].items():
        for bid in st_inv.get(h, ()):
            st_hits.append((aid, bid))
    sk_ov = sorted(set(A["state_keys"].values()) & set(B["state_keys"].values()))
    opt_hits = sorted(set(A["opts"]) & set(B["opts"]))
    out = {
        "a": {"name": name_a, "n_items": len(a_rows),
              "n_options": sum(len(r.get("texts", [])) for r in a_rows)},
        "b": {"name": name_b, "n_items": len(b_rows),
              "n_options": sum(len(r.get("texts", [])) for r in b_rows)},
        "id_overlap": {"n": len(id_ov), "examples": id_ov[:10]},
        "state_key_overlap": {"n": len(sk_ov), "examples": sk_ov[:10]},
        "state_sha256_overlap": {"n": len(st_hits), "examples": st_hits[:10]},
        "option_text_overlap": {"n": len(opt_hits), "examples": opt_hits[:10]},
    }
    if jaccard:
        A_sh = {r["id"]: shingles5(r["state"]) for r in a_rows}
        B_sh = {r["id"]: shingles5(r["state"]) for r in b_rows}
        jac = jaccard_overlaps(A_sh, B_sh)
        out["token_5gram_jaccard"] = jac
        # add character 5-gram Jaccard for the pair examples
        st_a = {r["id"]: r["state"] for r in a_rows if "state" in r}
        st_b = {r["id"]: r["state"] for r in b_rows if "state" in r}
        out["token_5gram_jaccard"]["examples_char5"] = [
            {"a": x, "b": y, "token5": j, "char5": round(char5_jaccard(st_a.get(x, ""), st_b.get(y, "")), 4)}
            for x, y, j in jac["examples"][:5]
        ]
    return out


def load_flat(path: str | Path) -> list[dict[str, Any]]:
    raw = Path(path).read_bytes()
    rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    return rows


def load_plan_items(plan: str | Path, split: str) -> list[dict[str, Any]]:
    """Item-level rows from a plan file via build_rows (plan option order)."""
    from model.scripts.train_panel2_lora import build_rows

    raw = Path(plan).read_bytes()
    rows, _, masked = build_rows(raw, noul_gold="role")
    out = []
    for r in rows:
        if r.split != split:
            continue
        cid = r.row_id.split(":", 1)[1] if r.row_id.startswith("corpus:") else r.row_id
        out.append({"id": cid, "state": str(r.state), "texts": [str(t) for t in r.texts],
                    "q_type": str(r.q_type)})
    return out


def load_simple_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows.append({"id": str(r.get("id")), "state": str(r.get("state", "")), "texts": []})
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--plan-indep", required=True)
    p.add_argument("--plan-train", required=True)
    p.add_argument("--eval-rows", required=True, help="plan-order flat rows file")
    p.add_argument("--out", required=True)
    p.add_argument("--plan-val", default=None, help="optional validation plan for disclosure")
    p.add_argument("--ig-rows", default=None, help="flat V3 clean rows JSONL")
    p.add_argument("--jevbench-dir", default=None)
    p.add_argument("--dev800", default=None)
    args = p.parse_args()

    eval_rows = load_flat(args.eval_rows)
    eval_sha = hashlib.sha256(Path(args.eval_rows).read_bytes()).hexdigest()
    train_items = load_plan_items(args.plan_train, "train")
    eval_plan_items = load_plan_items(args.plan_indep, "val")
    # state_key map from plan records (id -> state_key)
    import io

    sk_map: dict[str, str] = {}
    for rec_line in Path(args.plan_indep).read_text().splitlines():
        if not rec_line.strip():
            continue
        rec = json.loads(rec_line)
        if rec.get("internal_split") != "val":
            continue
        rid = str(rec["row_id"])
        cid = rid.split(":", 1)[1] if rid.startswith("corpus:") else rid
        if rec.get("state_key"):
            sk_map[cid] = rec["state_key"]
    for r in eval_rows:
        if r["id"] in sk_map:
            r["state_key"] = sk_map[r["id"]]
    probe_ids = [r["id"] for r in eval_rows[:: max(1, len(eval_rows) // 100)][:100]]
    probe_rows = [r for r in eval_rows if r["id"] in set(probe_ids)]

    report: dict[str, Any] = {
        "schema": "krino.rq2.leakage_audit/1",
        "exploratory": True,
        "leakage_gate": "UNVERIFIED_EXPLORATORY (V2 quarantined; this audit measures overlap only)",
        "hashes": {
            "plan_indep_sha256": hashlib.sha256(Path(args.plan_indep).read_bytes()).hexdigest(),
            "plan_train_sha256": hashlib.sha256(Path(args.plan_train).read_bytes()).hexdigest(),
            "eval_rows_sha256": eval_sha,
        },
        "eval": {"n_rows": len(eval_rows), "n_items_plan_val": len(eval_plan_items),
                 "n_probe_sample": len(probe_rows), "probe_ids_first5": probe_ids[:5]},
        "checks": {},
    }
    report["checks"]["eval_vs_train_plan"] = compare("eval_rows", eval_rows, "gold_plan_train_2400", train_items)
    report["checks"]["probe100_vs_train_plan"] = compare("probe_100", probe_rows, "gold_plan_train_2400", train_items)
    if args.plan_val:
        val_items = load_plan_items(args.plan_val, "val")
        report["checks"]["eval_vs_goldonly_val_plan"] = compare("eval_rows", eval_rows, "gold_plan_val", val_items)
    if args.ig_rows:
        ig = load_simple_rows(args.ig_rows)
        report["checks"]["eval_vs_v3_ig_rows"] = compare("eval_rows", eval_rows, "v3_ig_rows", ig)
    if args.jevbench_dir:
        jb = []
        for name in ("easy.jsonl", "hard.jsonl", "original.jsonl"):
            jb += load_simple_rows(Path(args.jevbench_dir) / name)
        report["checks"]["eval_vs_jevbench"] = compare("eval_rows", eval_rows, "jevbench_231", jb)
    if args.dev800:
        report["checks"]["eval_vs_dev800"] = compare("eval_rows", eval_rows, "dev_800", load_simple_rows(args.dev800))
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=1, sort_keys=True))
    for k, v in report["checks"].items():
        print(k, {kk: (vv["n"] if isinstance(vv, dict) and "n" in vv else vv) for kk, vv in v.items()
                  if kk in ("id_overlap", "state_key_overlap", "state_sha256_overlap",
                            "option_text_overlap", "token_5gram_jaccard")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
