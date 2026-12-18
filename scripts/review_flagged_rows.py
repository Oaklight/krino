#!/usr/bin/env python3
"""Row-level review of the open leakage items (L19, L21, L22) and the P2 evaluation population.

Reads the gate config schema plus outputs of ``check_v2_leakage_gate.py`` (gate result, exact
char-5 Jaccard) and ``leakage_independent_check.py check`` (independent result).

  * L21/L22: for each heldout_6400 / dev_800 row flagged by the word-4-gram join, find its best
    training match and classify it from the match itself.
  * L19: grow the JevBench item's shared shingles into the shared phrase, count the canonical rows
    that contain it, and report the longest contiguous run shared with any of them.
  * P2: the pre-registered benchmark-val population (non-synthetic val rows) against ``plan_a20k``
    only, which is the only training set the P2 arms consume.

Read-only; standard library only.
"""
from __future__ import annotations

import argparse
import difflib
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leakage_independent_check as lic  # noqa: E402

SHORT_WORDS = 20
NEAR_IDENTICAL = 0.7
LONG_RUN = 100


def longest_run(a: list[str], b: list[str]) -> int:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size


def classify(words: int, jac: float, run: int) -> str:
    if jac >= NEAR_IDENTICAL:
        return "near_identical_state"
    if words <= SHORT_WORDS:
        return "short_template_stem"
    if run >= LONG_RUN:
        return "shared_long_preamble"
    return "partial_overlap"


def review_sets(config, check, names, n, threshold):
    train, evals = lic.build_sets(config)
    train_states: dict[str, tuple[str, int]] = {}
    ids_by_state: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    bit_of = {name: 1 << i for i, name in enumerate(train)}
    for name, rows in train.items():
        for m in rows:
            text, mask = train_states.get(m["state_key"], (m["state"], 0))
            train_states[m["state_key"]] = (text, mask | bit_of[name])
            ids_by_state[m["state_key"]].append((name, m))
    grams, df, postings = lic.build_join_index(train_states, n, threshold)
    lic._G.update(grams=grams, df=df, postings=postings, masks={k: v[1] for k, v in train_states.items()})
    out: dict[str, Any] = {}
    for name in names:
        flagged = set(check["sets"][name]["flagged_ids"])
        rows = [m for m in evals[name] if m["id"] in flagged]
        details = []
        for m in rows:
            hits = lic._probe(([(m["state_key"], m["state"])], n, threshold))
            if not hits:
                continue  # flagged only by an exact rule; the exact review covers it
            ekey, tkey, jac, bit = max(hits, key=lambda h: h[2])
            train_name, trow = next((nm, r) for nm, r in ids_by_state[tkey] if bit_of[nm] & bit)
            ew, tw = lic.tokens(m["state"]), lic.tokens(trow["state"])
            run = longest_run(ew, tw)
            details.append({
                "eval_id": m["id"], "train_id": trow["id"], "train_set": train_name,
                "word_jaccard": round(jac, 4), "eval_words": len(ew), "longest_shared_run_words": run,
                "same_source": m["source"] == trow["source"], "same_group": m["group"] == trow["group"],
                "same_question": m["item_key"] == trow["item_key"], "same_label": m["label"] == trow["label"],
                "category": classify(len(ew), jac, run)})
        out[name] = {"flagged_rows": len(flagged), "reviewed": len(details),
                     "by_category": dict(Counter(d["category"] for d in details)),
                     "by_source": dict(Counter(m["source"] for m in rows)),
                     "answer_visible_pairs": sum(d["same_label"] and d["word_jaccard"] >= NEAR_IDENTICAL for d in details),
                     "rows": details}
    return out


def phrase_from_shingles(shingles: list[str]) -> str:
    """Chain 8-word shingles that overlap by seven words into one phrase."""
    parts = [s.split() for s in shingles]
    chain = parts[0]
    pending = parts[1:]
    while pending:
        for p in list(pending):
            if p[:-1] == chain[-7:]:
                chain = chain + p[-1:]
                pending.remove(p)
                break
            if p[1:] == chain[:7]:
                chain = p[:1] + chain
                pending.remove(p)
                break
        else:
            break
    return " ".join(chain)


def review_phrase(config, pool_gate, item_id):
    detail = next(d for by in pool_gate["jevbench_shingle"].values() for r in by.values()
                  for d in r["item_details"] if d["id"] == item_id)
    # item_details samples at most five shingles; the item has three, so none is lost
    phrase = phrase_from_shingles(detail["shared_shingles_sample"])
    canon = lic.load_canonical(config["canonical"])
    item = None
    for tier in lic.JEV_TIERS:
        for task in lic.iter_jsonl(Path(config["eval_sets"]["jevbench_public_231"]["path"]) / f"{tier}.jsonl"):
            if task["id"] == item_id:
                item = task["state"] if isinstance(task["state"], str) else json.dumps(task["state"], indent=2)
    iw = lic.tokens(item)
    texts = {cid: " ".join(lic.tokens(m["state"])) for cid, m in canon.items()}
    per_shingle = {}
    any_hit: set[str] = set()
    for sh in detail["shared_shingles_sample"]:
        rows_with = [cid for cid, t in texts.items() if sh in t]
        any_hit.update(rows_with)
        per_shingle[sh] = {"canonical_rows": len(rows_with),
                           "by_source": dict(Counter(canon[c]["source"] for c in rows_with))}
    runs = [longest_run(iw, lic.tokens(canon[c]["state"])) for c in any_hit]
    return {"item": item_id, "phrase": phrase, "phrase_words": len(phrase.split()),
            "item_words": len(iw), "distinct_shared_shingles": detail["distinct_shared_shingles"],
            "canonical_rows_containing_full_phrase": sum(phrase in t for t in texts.values()),
            "per_shingle": per_shingle, "rows_containing_any_shingle": len(any_hit),
            "longest_run_shared_with_any_such_row_words": max(runs, default=0)}


def review_p2(config, gate, check, set_name, plan_name):
    train, evals = lic.build_sets(config)
    rows = evals[set_name]
    exact_keys = ("id_hit_ids", "identical_ids", "label_conflict_ids", "state_hit_ids")
    ex = gate["exact"][set_name][plan_name]
    a_exact = {i for k in exact_keys for i in ex[k]}
    a_near = set(gate["near_dup"]["results"][set_name][plan_name]["eval_ids_exposed"])
    pt = check["sets"][set_name]["per_train"][plan_name]
    b_exact = {i for v in pt["exact"].values() for i in v["ids"]}
    b_near = set(pt["near_word"]["ids"])
    tiers = {"exact_either_method": a_exact | b_exact, "near_char5_gate": a_near, "near_word_independent": b_near}
    bad = a_exact | b_exact | a_near | b_near
    clusters = {(m["source"], m["group"]) for m in rows if m["id"] in bad and m["group"]}
    keep = [m["id"] for m in rows if m["id"] not in bad and not (m["group"] and (m["source"], m["group"]) in clusters)]
    exact_only = [m["id"] for m in rows if m["id"] not in tiers["exact_either_method"]]
    src_bad = Counter(m["source"] for m in rows if m["id"] in bad)
    return {"set": set_name, "training_set": plan_name, "rows": len(rows),
            "flagged": {k: len(v) for k, v in tiers.items()}, "flagged_union": len(bad),
            "flagged_by_source": dict(src_bad.most_common(12)),
            "subset_exact_clean": {"rows": len(exact_only),
                                   "ids_sha256": hashlib.sha256("\n".join(sorted(exact_only)).encode()).hexdigest()},
            "subset_clean_both_methods_cluster_propagated": {
                "rows": len(keep), "ids_sha256": hashlib.sha256("\n".join(sorted(keep)).encode()).hexdigest()},
            "_ids": {"exact_clean": sorted(exact_only), "clean_both": sorted(keep)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--independent", type=Path, required=True)
    ap.add_argument("--pool-gate", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subset-out", type=Path, required=True, help="gzip JSON with the P2 sensitivity ids")
    a = ap.parse_args()
    config = json.loads(a.config.read_text())
    gate, check = json.loads(a.gate.read_text()), json.loads(a.independent.read_text())
    result = {"schema": "krino-flagged-row-review/v1",
              "rules": {"short_template_stem_max_words": SHORT_WORDS, "near_identical_jaccard": NEAR_IDENTICAL,
                        "shared_long_preamble_min_run_words": LONG_RUN},
              "heldout_dev": review_sets(config, check, ["heldout_6400", "dev_800"], check["near_n"], check["near_threshold"]),
              "l19": review_phrase(config, json.loads(a.pool_gate.read_text()), "hard-opus-c-long_policy-05"),
              "p2": review_p2(config, gate, check, "evalplan_val_nonsynthetic", "plan_a20k")}
    ids = result["p2"].pop("_ids")
    a.subset_out.write_bytes(gzip.compress(json.dumps({
        "schema": "krino-p2-sensitivity-subset/v1", "status": "exploratory",
        "use": "Proposed pre-declared sensitivity analysis only; the P2 primary population is unchanged.",
        "set": "evalplan_val_nonsynthetic", "training_set": "plan_a20k", **ids}).encode(), 9, mtime=0))
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result["heldout_dev"][k]["by_category"] for k in result["heldout_dev"]}), json.dumps(result["l19"]), json.dumps(result["p2"]["flagged"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
