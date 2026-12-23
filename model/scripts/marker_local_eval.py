#!/usr/bin/env python3
"""Bounded Marker+Tree hybrid pilot evaluation.

Four new heads (candidate-end marker states x scalar/SetHead, two seeds) are
compared with the four existing P0-C heads on the same items and orders:

* ``local_*``: candidate-end states from the marker-local layout.
* ``candend_*``: the same states read from the cand_tree candidate-end
  positions.  This is the read-position control for the P0-C comparison.
* ``p0c_causal_*``: repaired P0-C tree slot states (notes 416/417).
* ``p0c_isolated_*``: P0-C cand_tree slot states (all-candidate slots).

No checkpoint is selected here.  Every head is loaded after val-only
selection by its own trainer.  The test split is read once per run.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from model.evaluation import lmhead_readout as lh
from model.evaluation import marker_local as ml
from model.evaluation import position_bias as pb
from model.evaluation.state_extraction import slot_hidden_states
from model.scripts import lmhead_pilot as lp
from model.src.isolated_scalar_head import ScalarHead
from model.src.set_head import SetHead


def load_head(path: str, device: str):
    ck = torch.load(path, map_location="cpu")
    head = SetHead(ck["hidden"]) if ck["head"] == "set" else ScalarHead(ck["hidden"])
    head.load_state_dict(ck["state_dict"])
    head.to(device).eval()
    return head, ck


@torch.inference_mode()
def states_for(reader, row, texts, d2n, representation):
    """Dense extraction for one representation.

    The shared-prefix path in ``marker_local`` is a latency/throughput
    mechanism only.  It is not used for trained-head evaluation: in bf16 its
    shape-dependent reductions differ from the dense cache the heads were
    trained on, and on the 139 test rows that changes head predictions.
    """
    ids = lh.stable_ids(len(texts))
    if representation == "marker_local":
        layout = ml.layout_marker_local(row["state"], row["instr"], texts, ids, d2n)
        return ml.candidate_states(lp, reader, layout)
    if representation == "cand_tree_candidate_end":
        layout = lh.layout_list_score(
            row["state"], row["instr"], texts, ids, d2n, "cand_tree"
        )
        return ml.candidate_states_from_cand_tree(lp, reader, layout)
    if representation in ("tree", "cand_tree"):
        layout = lh.layout_list_score(
            row["state"], row["instr"], texts, ids, d2n, representation
        )
        return slot_hidden_states(lp, reader, layout, representation)
    raise ValueError(representation)


def remap(values: torch.Tensor, d2n: list[int]) -> torch.Tensor:
    out = torch.empty_like(values)
    out[torch.tensor(d2n)] = values
    return out


def tv(p: torch.Tensor, q: torch.Tensor) -> float:
    return float(0.5 * (p - q).abs().sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--diagnostic-split", default="test")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--ks", default="native,32,256")
    ap.add_argument("--distractors", default="random", choices=["random", "hard"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--local-scalar", required=True)
    ap.add_argument("--local-set", required=True)
    ap.add_argument("--candend-scalar", required=True)
    ap.add_argument("--candend-set", required=True)
    ap.add_argument("--p0c-causal-scalar", required=True)
    ap.add_argument("--p0c-causal-set", required=True)
    ap.add_argument("--p0c-isolated-scalar", required=True)
    ap.add_argument("--p0c-isolated-set", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    with open(args.rows) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    diag = [r for r in rows if r.get("split") == args.diagnostic_split]
    if args.limit:
        diag = diag[: args.limit]
    reader = lp.Reader(args.model, args.device, None, args.dtype)
    specs = [
        ("local_scalar", args.local_scalar, "marker_local"),
        ("local_set", args.local_set, "marker_local"),
        ("candend_scalar", args.candend_scalar, "cand_tree_candidate_end"),
        ("candend_set", args.candend_set, "cand_tree_candidate_end"),
        ("p0c_causal_scalar", args.p0c_causal_scalar, "tree"),
        ("p0c_causal_set", args.p0c_causal_set, "tree"),
        ("p0c_isolated_scalar", args.p0c_isolated_scalar, "cand_tree"),
        ("p0c_isolated_set", args.p0c_isolated_set, "cand_tree"),
    ]
    heads = {}
    head_meta = {}
    for name, path, representation in specs:
        heads[name], meta = load_head(path, args.device)
        head_meta[name] = {
            "path": path,
            "representation": representation,
            "head": meta.get("head"),
            "epoch": meta.get("epoch"),
            "selection_split": meta.get("selection_split"),
            "final_split": meta.get("final_split"),
        }
    rng = random.Random(0)
    pool = sorted(
        {t for r in rows if r.get("split") == "train" for t in r["texts"] if t.strip()}
    )
    results = {}
    raw = {}
    for k_spec in args.ks.split(","):
        target_k = None if k_spec == "native" else int(k_spec)
        per = {
            name: {
                "correct": 0,
                "n": 0,
                "pairs": 0,
                "same": 0,
                "flip_pairs": 0,
                "tv_sum": 0.0,
                "tv_pairs": 0,
                "logit_diffs": [],
            }
            for name in heads
        }
        items = []
        for row in diag:
            texts = list(row["texts"])
            gold = int(row["gold"])
            if target_k is not None and len(texts) < target_k:
                local_pool = [t for t in pool if t not in texts]
                if args.distractors == "hard":
                    texts, gold = pb.build_hard_item(
                        texts, gold, local_pool, target_k, 1
                    )
                else:
                    texts = texts + rng.sample(local_pool, target_k - len(texts))
            if target_k is not None and len(texts) > target_k:
                texts = texts[:target_k]
            k = len(texts)
            orders = {
                "canonical": list(range(k)),
                "reverse": list(reversed(range(k))),
                "random": rng.sample(range(k), k),
            }
            logits: dict[tuple[str, str], torch.Tensor] = {}
            probs: dict[tuple[str, str], torch.Tensor] = {}
            for order_name, d2n in orders.items():
                order_states = {}
                for _, _, representation in specs:
                    if representation not in order_states:
                        order_states[representation] = states_for(
                            reader, row, texts, d2n, representation
                        )
                for name, _, representation in specs:
                    state = order_states[representation]
                    valid = torch.ones(1, k, dtype=torch.bool, device=args.device)
                    with torch.no_grad():
                        out = heads[name](state.unsqueeze(0).float(), valid)[0].cpu()
                    aligned = remap(out, d2n)
                    logits[(order_name, name)] = aligned
                    probs[(order_name, name)] = torch.softmax(aligned, dim=-1)
            rec = {"id": row["id"], "gold": gold, "K": k}
            for name in heads:
                base = logits[("canonical", name)]
                pred = int(base.argmax())
                rec[name] = pred
                per[name]["correct"] += int(pred == gold)
                per[name]["n"] += 1
                per[name]["nll"] = per[name].get("nll", 0.0) + float(
                    -torch.log_softmax(base, dim=-1)[gold]
                )
                one_hot = torch.nn.functional.one_hot(torch.tensor(gold), k).float()
                per[name]["brier"] = per[name].get("brier", 0.0) + float(
                    ((torch.softmax(base, dim=-1) - one_hot) ** 2).sum()
                )
                top2 = base.topk(min(2, k)).values
                per[name]["margin"] = per[name].get("margin", 0.0) + float(
                    top2[0] - top2[1]
                )
                for other_order in ("reverse", "random"):
                    other = logits[(other_order, name)]
                    per[name]["pairs"] += 1
                    per[name]["same"] += int(int(other.argmax()) == pred)
                    per[name]["flip_pairs"] += int(int(other.argmax()) != pred)
                    per[name]["logit_diffs"].append(float((base - other).abs().max()))
                    per[name]["tv_sum"] += tv(
                        probs[("canonical", name)], probs[(other_order, name)]
                    )
                    per[name]["tv_pairs"] += 1
            items.append(rec)
            print(
                f"{k_spec} {args.distractors} item {len(items)}/{len(diag)} "
                f"{row['id']}",
                flush=True,
            )
        raw[k_spec] = items
        for name, values in per.items():
            n = max(values["n"], 1)
            values["accuracy"] = values["correct"] / n
            values["top1_agreement"] = values["same"] / max(values["pairs"], 1)
            values["flip_rate"] = values["flip_pairs"] / max(values["pairs"], 1)
            values["order_tv"] = values["tv_sum"] / max(values["tv_pairs"], 1)
            values["max_logit_diff_mean"] = sum(values["logit_diffs"]) / max(
                len(values["logit_diffs"]), 1
            )
            values["nll"] = values["nll"] / n
            values["brier"] = values["brier"] / n
            values["margin"] = values["margin"] / n
            del values["logit_diffs"]
        names = list(per)
        rng2 = random.Random(0)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                diffs = [
                    int(item[a] == item["gold"]) - int(item[b] == item["gold"])
                    for item in items
                ]
                n = len(diffs)
                obs = sum(diffs) / max(n, 1)
                boots = []
                for _ in range(2000):
                    boots.append(
                        sum(diffs[rng2.randrange(n)] for _ in range(n)) / max(n, 1)
                    )
                boots.sort()
                per[f"paired_{a}_minus_{b}"] = {
                    "delta": obs,
                    "ci95": [
                        boots[int(0.025 * len(boots))],
                        boots[int(0.975 * len(boots))],
                    ],
                    "n": n,
                }
        results[k_spec] = per
    payload = {
        "meta": {
            "model": args.model,
            "dtype": args.dtype,
            "rows": args.rows,
            "split": args.diagnostic_split,
            "n_items": len(diag),
            "distractors": args.distractors,
            "ks": args.ks,
            "heads": head_meta,
            "scope": "V2-derived exploratory; no contamination claim",
        },
        "metrics": results,
        "per_item": raw,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    summary = {
        k: {
            name: {
                key: values[key]
                for key in (
                    "accuracy",
                    "top1_agreement",
                    "flip_rate",
                    "order_tv",
                    "nll",
                    "brier",
                )
            }
            for name, values in per.items()
            if not name.startswith("paired_")
        }
        for k, per in results.items()
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
