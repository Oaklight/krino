#!/usr/bin/env python3
"""Matched GPU benchmark for candidate-local batched execution.

Compares the per-item and batched execution modes of both candidate
representations on the same plan-derived items.  Each measurement runs one
training-style pass (forward, loss and backward) or one eval-style pass, after
a discarded warm-up, and records median wall time, peak device memory and the
score difference between execution modes.

The benchmark is diagnostic.  It sets no bitwise gate: bf16 kernels can round
differently when the batch shape changes, so logits are compared, not required
to match exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.evaluation import position_bias as pb  # noqa: E402
from model.scripts import train_candidate_local_matched as matched  # noqa: E402


def build_items(train_plan: Path, plan_sha256: str, ks: list[int], count: int, seed: int):
    items, _ = matched.load_plan(
        train_plan, plan_sha256, "train", per_type=None, q_types=("choice",)
    )
    if not ks:
        raise ValueError("benchmark needs at least one K")
    pool = matched.synthetic_distractor_pool(max(ks))
    out = []
    for k in ks:
        cells = matched.build_eval_cells(
            items,
            pool=pool,
            choice_ks=[k],
            seed=seed,
            distractors="random",
            pool_provenance="synthetic_content_free",
        )
        for index, cell in enumerate(cells[:count]):
            item = dict(cell)
            item["orders"] = pb.training_orders(
                k, int(item["gold"]), index % k, 2, f"bench:{seed}:{k}:{index}"
            )
            out.append(item)
    return out


def run_once(model, entries, *, grad):
    """Run one matched pass with identical loss normalization in both modes."""
    model.backbone.zero_grad(set_to_none=True)
    model.head.zero_grad(set_to_none=True)
    normalization = sum(len(orders) for _, orders in entries)
    if normalization < 1:
        raise ValueError("benchmark needs at least one order")
    if grad and model.execution == "item":
        scores = []
        resources = []
        for item, orders in entries:
            score_list, resource = model.scores_many(item, orders, grad=True)
            scores.append([value.detach().float().cpu() for value in score_list])
            resources.append(resource)
            item_loss = None
            for value in score_list:
                piece = value.float().square().mean() / normalization
                item_loss = piece if item_loss is None else item_loss + piece
            if item_loss is None:
                raise RuntimeError("benchmark item produced no loss")
            # All orders of one item share its prefix graph.  Backward once
            # after summing them; separate order backwards can free that graph.
            item_loss.backward()
        return scores, resources
    if grad:
        result = model.scores_batch_many(entries, grad=True)
        loss = None
        for score_list, _ in result:
            for value in score_list:
                piece = value.float().square().mean() / normalization
                loss = piece if loss is None else loss + piece
        if loss is None:
            raise RuntimeError("benchmark produced no loss")
        loss.backward()
    else:
        with torch.no_grad():
            result = model.scores_batch_many(entries, grad=False)
    return (
        [[value.detach().float().cpu() for value in score_list] for score_list, _ in result],
        [resource for _, resource in result],
    )


def measure(model, entries, *, grad, repeats):
    run_once(model, entries, grad=grad)
    if torch.cuda.is_available():
        torch.cuda.synchronize(model.device)
        torch.cuda.empty_cache()
    times, peaks, scores = [], [], None
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(model.device)
            torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        scores, _ = run_once(model, entries, grad=grad)
        if torch.cuda.is_available():
            torch.cuda.synchronize(model.device)
        times.append(time.perf_counter() - start)
        peaks.append(
            torch.cuda.max_memory_allocated(model.device) / (1 << 30)
            if torch.cuda.is_available()
            else 0.0
        )
    times.sort()
    return {
        "median_s": statistics.median(times),
        "min_s": times[0],
        "peak_gib": max(peaks),
        "scores": scores,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-plan", type=Path, required=True)
    parser.add_argument("--train-plan-sha256", required=True)
    parser.add_argument("--arm", default="frozen", choices=matched.ARMS)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--per-k", type=int, default=4)
    parser.add_argument("--ks", default="4,32,256")
    parser.add_argument("--row-batches", default="16,32")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.per_k < 1:
        raise ValueError("repeats and per-k must be positive")
    ks = [int(value) for value in args.ks.split(",") if value.strip()]
    row_batches = tuple(int(value) for value in args.row_batches.split(",") if value.strip())
    items = build_items(args.train_plan, args.train_plan_sha256, ks, args.per_k, 42)
    by_k: dict[int, list] = {}
    for item in items:
        by_k.setdefault(len(item["texts"]), []).append(item)
    rows = []
    for name, representation in (
        ("dense", matched.DENSE_REPRESENTATION),
        ("shared", matched.SHARED_PREFIX_REPRESENTATION),
    ):
        modes = [("item", 32)] + [("batched", width) for width in row_batches]
        for execution, row_batch in modes:
            model = matched.CandidateLocalModel(
                args.arm,
                "Qwen/Qwen3-0.6B",
                args.device,
                args.dtype,
                42,
                candidate_batch=4,
                gradient_checkpointing=False,
                representation=representation,
                execution=execution,
                row_batch=row_batch,
            )
            model.set_mode(False)
            for k in ks:
                group = by_k[k]
                entries = [(item, item["orders"]) for item in group]
                for grad in (False, True):
                    result = measure(model, entries, grad=grad, repeats=args.repeats)
                    rows.append(
                        {
                            "representation": name,
                            "execution": execution,
                            "row_batch": row_batch,
                            "arm": args.arm,
                            "dtype": args.dtype,
                            "k": k,
                            "items": len(group),
                            "grad": grad,
                            "median_s": result["median_s"],
                            "min_s": result["min_s"],
                            "peak_gib": result["peak_gib"],
                            "scores": result["scores"],
                        }
                    )
                    print(
                        json.dumps({key: value for key, value in rows[-1].items() if key != "scores"}),
                        flush=True,
                    )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    for row in rows:
        if row["execution"] != "batched":
            continue
        base = next(
            entry
            for entry in rows
            if entry["representation"] == row["representation"]
            and entry["execution"] == "item"
            and entry["k"] == row["k"]
            and entry["grad"] == row["grad"]
        )
        delta = 0.0
        for left, right in zip(base["scores"], row["scores"]):
            for a, b in zip(left, right):
                delta = max(delta, float((a - b).abs().max()))
        row["score_max_abs_vs_item"] = delta
    clean = [{key: value for key, value in row.items() if key != "scores"} for row in rows]
    payload = {
        "schema": "krino.candidate_local_batched_bench/v1",
        "rows": clean,
        "arm": args.arm,
        "dtype": args.dtype,
        "implementation_sha256": matched.IMPLEMENTATION_SHA256,
        "benchmark_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "loss_normalization": "sum of per-order squared-score means divided by total order count",
        "distractor_pool_provenance": "synthetic_content_free",
        "note": "Diagnostic. Batched execution changes bf16 reduction order; score deltas are recorded, not gated.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"rows": len(clean), "out": str(args.out)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
