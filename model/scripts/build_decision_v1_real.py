"""Build the exploratory decision-v1 training pool and clean eval file from pinned inputs.

Stdlib only; run on the CPU host (reads the full corpus and the full plan).

    python -m model.scripts.build_decision_v1_real \
        --corpus CORPUS.jsonl --corpus-sha256 SHA \
        --plan PLAN.jsonl --plan-sha256 SHA \
        --xcheck-plan EVALPLAN.jsonl --xcheck-plan-sha256 SHA \
        --whitelist W.json.gz --whitelist-sha256 SHA --whitelist-set evalplan_val_nonsynthetic \
        --out-dir NEW_EMPTY_DIR --require-teacher

* Train pool: the usable rows of ``--plan`` (``answerable`` true, ``internal_split`` train),
  converted by ``data.decision_v1_convert``; with ``--require-teacher`` only rows that carry a
  recorded Jev teacher vector, so every arm trains on the same rows.
* Eval file: the whitelisted ids of ``--whitelist-set``, converted from the same corpus.
  Teacher is not required there (scoring is against hard gold).
* Every input is read once; the digest and the parse use the same bytes.
* The out dir must not exist or be empty. Nothing is overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

from data.decision_v1_convert import convert_rows
from data.decision_v1_split import SplitGateError, load_clean_whitelist


def _read_pinned(path: str, expect: str) -> tuple[bytes, str]:
    with open(path, "rb") as f:
        data = f.read()
    got = hashlib.sha256(data).hexdigest()
    if got != expect:
        raise SplitGateError(f"{path}: sha256 {got} != pinned {expect}")
    return data, got


def plan_usable_ids(data: bytes, *, internal_split: str = "train") -> tuple[set[str], dict]:
    usable: set[str] = set()
    masked: set[str] = set()
    splits: dict[str, int] = {}
    for line in data.splitlines():
        r = json.loads(line)
        rid = r["row_id"]
        if not rid.startswith("corpus:"):
            raise SplitGateError(f"unexpected row_id {rid!r}")
        rid = rid[len("corpus:") :]
        splits[r["internal_split"]] = splits.get(r["internal_split"], 0) + 1
        if r["internal_split"] != internal_split:
            continue
        (usable if r["answerable"] else masked).add(rid)
    both = usable & masked
    if both:
        raise SplitGateError(f"{len(both)} row ids are both answerable and masked")
    return usable, {"usable_rows": len(usable), "masked_rows": len(masked), "prompt_rows_by_internal_split": splits}


def _write_jsonl(path: str, items) -> str:
    h = hashlib.sha256()
    with open(path, "wb") as f:
        for it in sorted(items, key=lambda i: i.id):
            line = (json.dumps(it.to_dict(), sort_keys=True, ensure_ascii=False) + "\n").encode()
            h.update(line)
            f.write(line)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("corpus", "plan", "xcheck-plan", "whitelist"):
        ap.add_argument(f"--{name}", required=True)
        ap.add_argument(f"--{name}-sha256", required=True)
    ap.add_argument("--whitelist-set", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--require-teacher", action="store_true")
    ap.add_argument(
        "--include-score",
        action="store_true",
        help="also convert score rows (ordered rubric items; they carry no teacher vector, so combine "
        "with --require-teacher only if the eval file is the sole consumer). Off by default.",
    )
    args = ap.parse_args(argv)

    if os.path.isdir(args.out_dir) and os.listdir(args.out_dir):
        print(f"refusing to write into non-empty {args.out_dir}", file=sys.stderr)
        return 2
    os.makedirs(args.out_dir, exist_ok=True)

    corpus_bytes, corpus_sha = _read_pinned(args.corpus, args.corpus_sha256)
    plan_bytes, plan_sha = _read_pinned(args.plan, args.plan_sha256)
    xplan_bytes, xplan_sha = _read_pinned(args.xcheck_plan, args.xcheck_plan_sha256)
    wl = load_clean_whitelist(
        args.whitelist,
        set_name=args.whitelist_set,
        expect_sha256=args.whitelist_sha256,
        require_cluster_disjoint=False,
    )

    pool_ids, pool_info = plan_usable_ids(plan_bytes)
    xplan_train_ids, xplan_info = plan_usable_ids(xplan_bytes)
    eval_ids = set(wl.ids)

    need = pool_ids | eval_ids
    rows: dict[str, dict] = {}
    for line in corpus_bytes.splitlines():
        r = json.loads(line)
        if r["id"] in need:
            rows[r["id"]] = r
    missing_pool = sorted(pool_ids - rows.keys())
    missing_eval = sorted(eval_ids - rows.keys())
    if missing_pool or missing_eval:
        raise SplitGateError(f"ids absent from the pinned corpus: pool {len(missing_pool)}, eval {len(missing_eval)}")

    train_items, train_stats = convert_rows((rows[i] for i in sorted(pool_ids)), require_teacher=args.require_teacher, include_score=args.include_score)
    eval_items, eval_stats = convert_rows((rows[i] for i in sorted(eval_ids)), require_teacher=False, include_score=args.include_score)

    shared = {i.id for i in train_items} & {i.id for i in eval_items}
    eval_in_xplan_train = eval_ids & xplan_train_ids
    eval_in_pool = eval_ids & pool_ids
    if shared or eval_in_xplan_train or eval_in_pool:
        raise SplitGateError(
            f"eval ids overlap training: converted {len(shared)}, plan pool {len(eval_in_pool)}, "
            f"cross-check plan train {len(eval_in_xplan_train)}"
        )

    train_path = os.path.join(args.out_dir, "train.jsonl")
    eval_path = os.path.join(args.out_dir, "eval.jsonl")
    train_sha = _write_jsonl(train_path, train_items)
    eval_sha = _write_jsonl(eval_path, eval_items)

    try:
        head = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)
            ).stdout.strip()
            or None
        )
    except OSError:
        head = None
    manifest = {
        "schema": "krino-decision-v1-real-build/v1",
        "status": "exploratory",
        "note": "Exploratory R1-R3 pool. Not a formal P2 input and not a claim outside plan_a20k.",
        "code_git_head": head,
        "inputs": {
            "corpus_sha256": corpus_sha,
            "plan_sha256": plan_sha,
            "xcheck_plan_sha256": xplan_sha,
            "whitelist_decompressed_sha256": wl.sha256,
            "whitelist_set": args.whitelist_set,
            "whitelist_meta": wl.meta,
        },
        "plan": pool_info,
        "xcheck_plan": xplan_info,
        "require_teacher": args.require_teacher,
        "include_score": args.include_score,
        "train": {"path": "train.jsonl", "sha256": train_sha, **train_stats},
        "eval": {
            "path": "eval.jsonl",
            "sha256": eval_sha,
            "whitelist_ids": len(eval_ids),
            "ids_in_plan_pool": len(eval_in_pool),
            "ids_in_xcheck_plan_train": len(eval_in_xplan_train),
            **eval_stats,
        },
    }
    with open(os.path.join(args.out_dir, "build_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    print(
        json.dumps(
            {
                "train_sha256": train_sha,
                "eval_sha256": eval_sha,
                "train": train_stats["kept"],
                "eval": eval_stats["kept"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
