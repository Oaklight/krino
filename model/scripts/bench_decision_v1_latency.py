"""Latency benchmark for the joint decision-v1 model (model/docs/decision-v1.md).

Measures tokenizer/collation time and forward-pass time SEPARATELY, across
batch size, candidate count, and context-length buckets, reporting p50/p95 in
milliseconds. This is CPU-only in this worktree; its numbers are a smoke
measurement that the single-forward path works end to end, not a latency
claim. Do not read any number from this script as evidence toward the goal
doc's "<100 ms per question at 2K tokens on one H100" gate -- that gate is
GPU-only and has not been measured here.

Usage:
    python -m model.scripts.bench_decision_v1_latency \
        --batch-sizes 1 8 32 --candidate-counts 2 4 8 16 32 \
        --context-lengths 32 128 --reps 5 --output model/experiments/decision_v1_latency_cpu_smoke.json
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from data.decision_v1 import DecisionV1Item
from data.decision_v1_collate import collate_decision_v1
from model.src.joint_decision_model import DEFAULT_BACKBONE, JointDecisionModel, load_joint_backbone


def _make_items(n_items: int, num_candidates: int, context_words: int) -> list[DecisionV1Item]:
    context = " ".join(f"word{i}" for i in range(context_words))
    items = []
    for i in range(n_items):
        candidates = [f"candidate option {j} with some descriptive text" for j in range(num_candidates)]
        items.append(
            DecisionV1Item(
                id=f"bench-{i}",
                context=context,
                candidates=candidates,
                target={"type": "hard_choice", "index": 0},
            )
        )
    return items


def _percentile(values: list[float], p: float) -> float:
    values = sorted(values)
    if len(values) == 1:
        return values[0]
    k = (len(values) - 1) * p
    f, c = int(k), min(int(k) + 1, len(values) - 1)
    if f == c:
        return values[f]
    return values[f] + (values[c] - values[f]) * (k - f)


def run_bench(
    model,
    tokenizer,
    batch_sizes: list[int],
    candidate_counts: list[int],
    context_lengths: list[int],
    reps: int,
    cend_token: str,
    decide_token: str,
    device: str = "cpu",
) -> list[dict]:
    results = []
    for context_words in context_lengths:
        for n_candidates in candidate_counts:
            for batch_size in batch_sizes:
                items = _make_items(batch_size, n_candidates, context_words)
                tok_ms, fwd_ms = [], []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    batch = collate_decision_v1(items, tokenizer, cend_token, decide_token)
                    t1 = time.perf_counter()
                    with torch.no_grad():
                        model(
                            batch.input_ids.to(device),
                            batch.attention_mask.to(device),
                            batch.candidate_positions.to(device),
                            batch.candidate_mask.to(device),
                            batch.decision_positions.to(device),
                        )
                    t2 = time.perf_counter()
                    tok_ms.append((t1 - t0) * 1000)
                    fwd_ms.append((t2 - t1) * 1000)
                results.append(
                    {
                        "batch_size": batch_size,
                        "num_candidates": n_candidates,
                        "context_words_approx": context_words,
                        "seq_len_tokens": int(batch.input_ids.shape[1]),
                        "tokenizer_ms_p50": round(_percentile(tok_ms, 0.5), 3),
                        "tokenizer_ms_p95": round(_percentile(tok_ms, 0.95), 3),
                        "forward_ms_p50": round(_percentile(fwd_ms, 0.5), 3),
                        "forward_ms_p95": round(_percentile(fwd_ms, 0.95), 3),
                        "device": device,
                        "reps": reps,
                    }
                )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_BACKBONE)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    parser.add_argument("--candidate-counts", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    parser.add_argument("--context-lengths", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "bfloat16", "float16"],
        help="bfloat16 matmul has no native CPU kernel on most hardware and is "
        "pathologically slow there (measured: did not finish a tiny grid in "
        "40+ minutes); float32 is the sane default for a CPU run.",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    model, tokenizer, _, _ = load_joint_backbone(args.model, dtype=dtype, device=args.device)
    joint_model = JointDecisionModel(model, model.config.hidden_size).to(args.device)
    joint_model.eval()

    results = run_bench(
        joint_model,
        tokenizer,
        args.batch_sizes,
        args.candidate_counts,
        args.context_lengths,
        args.reps,
        cend_token="[CEND]",
        decide_token="[DECIDE]",
        device=args.device,
    )

    payload = {
        "model": args.model,
        "device": args.device,
        "dtype": args.dtype,
        "note": "CPU smoke measurement, not a latency claim; see model/docs/decision-v1.md",
        "results": results,
    }
    print(json.dumps(payload, indent=2))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(payload, f, indent=2)


if __name__ == "__main__":
    main()
