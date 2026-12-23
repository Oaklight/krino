#!/usr/bin/env python3
"""Extract candidate-end marker states for the bounded hybrid pilot.

The cache representation is the candidate-end state of the candidate-local
layout.  On the same rows it equals the candidate-end state of
``layout_list_score(..., "cand_tree")``; the P0-C isolated cache instead read
the all-candidate slot states.  The script checks that identity on the first
``--parity-items`` rows and writes a parity report next to the cache.

States are stored as bf16 bit patterns in int16 arrays, one file per
``(split, K)``, matching the P0-C trainer's cache format.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model.evaluation import lmhead_readout as lh
from model.evaluation import marker_local as ml
from model.scripts import lmhead_pilot as lp


def layout_sha(layout: lh.Layout) -> str:
    payload = json.dumps(
        {
            "arm": layout.arm,
            "mask": layout.mask,
            "segments": [(s.text, s.role, s.cand) for s in layout.segments],
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


@torch.inference_mode()
def extract(
    model_id: str,
    rows: list[dict],
    device: str,
    dtype: str,
    parity_items: int,
    representation: str,
) -> tuple[dict, dict]:
    reader = lp.Reader(model_id, device, None, dtype)
    states: dict[str, tuple[torch.Tensor, int, int]] = {}
    parity = []
    for index, row in enumerate(rows):
        texts = list(row["texts"])
        ids = lh.stable_ids(len(texts))
        local = ml.layout_marker_local(
            row["state"], row["instr"], texts, ids, list(range(len(texts)))
        )
        tree = lh.layout_list_score(
            row["state"],
            row["instr"],
            texts,
            ids,
            list(range(len(texts))),
            "cand_tree",
        )
        local_states = ml.candidate_states(lp, reader, local)
        tree_states = ml.candidate_states_from_cand_tree(lp, reader, tree)
        if representation == "marker_local":
            hidden = local_states
        elif representation == "cand_tree_candidate_end":
            hidden = tree_states
        else:
            raise ValueError(f"unknown representation {representation!r}")
        states[row["id"]] = (hidden.cpu(), len(texts), int(row["gold"]))
        if index < parity_items:
            diff = float((local_states - tree_states).abs().max())
            parity.append(
                {
                    "id": row["id"],
                    "candidate_end_vs_cand_tree_candidate_end_maxdiff": diff,
                    "exact": bool(torch.equal(local_states, tree_states)),
                    "dtype": dtype,
                    "layout_sha256": layout_sha(local),
                }
            )
    return states, {
        "representation": representation,
        "layout": "marker_local"
        if representation == "marker_local"
        else "list_score_cand_tree[candidate_end]",
        "dtype": dtype,
        "model": model_id,
        "parity": parity,
    }


def save_cache(states: dict, rows: list[dict], out_dir: Path) -> list[dict]:
    by_key: dict[tuple[str, int], list[tuple[str, torch.Tensor, int]]] = {}
    for row in rows:
        hidden, k, gold = states[row["id"]]
        by_key.setdefault((row.get("split", "train"), k), []).append(
            (row["id"], hidden, gold)
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for (split, k), items in sorted(by_key.items()):
        items.sort(key=lambda item: item[0])
        array = torch.stack([item[1] for item in items]).to(torch.bfloat16)
        path = out_dir / f"states_{split}_K{k}_natural.npz"
        np.savez(
            path,
            states=array.view(torch.int16).numpy(),
            gold=np.array([item[2] for item in items], dtype=np.int64),
            ids=np.array([item[0] for item in items]),
        )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        written.append(
            {
                "path": str(path),
                "split": split,
                "k": k,
                "rows": len(items),
                "sha256": digest,
            }
        )
        print("wrote", path, len(items), tuple(array.shape), flush=True)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument(
        "--representation",
        default="marker_local",
        choices=["marker_local", "cand_tree_candidate_end"],
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--parity-items", type=int, default=8)
    args = parser.parse_args()
    with Path(args.rows).open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    states, parity = extract(
        args.model,
        rows,
        args.device,
        args.dtype,
        args.parity_items,
        args.representation,
    )
    out = Path(args.out)
    written = save_cache(states, rows, out)
    report = {
        **parity,
        "rows": len(rows),
        "cache": written,
        "rows_sha256": hashlib.sha256(Path(args.rows).read_bytes()).hexdigest(),
    }
    diffs = [
        item["candidate_end_vs_cand_tree_candidate_end_maxdiff"]
        for item in parity["parity"]
    ]
    # bf16 reductions are shape-dependent: exact equality is not expected
    # between a full candidate list and a candidate-only read.  The fp32
    # identity is the representation claim.  A large bf16 gap would indicate
    # a different layout, so fail only far outside the measured noise band.
    tolerance = 2.0 if args.dtype == "bfloat16" else 1e-3
    bad = [
        item
        for item in parity["parity"]
        if item["candidate_end_vs_cand_tree_candidate_end_maxdiff"] > tolerance
    ]
    report["tolerance"] = tolerance
    report["max_abs_diff"] = max(diffs, default=0.0)
    report["exact_count"] = sum(1 for item in parity["parity"] if item["exact"])
    print("parity max", report["max_abs_diff"], "tolerance", tolerance)
    (out / "extraction_parity.json").write_text(json.dumps(report, indent=2) + "\n")
    if bad:
        raise SystemExit(
            f"candidate-end representation mismatch on {len(bad)} rows (> {tolerance})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
