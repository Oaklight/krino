#!/usr/bin/env python3
"""Bounded dense-control vs native-branch pilot on Qwen3.5-0.8B-Base.

The two arms score the same candidate lists with the same prompt and readout:

``dense``
    One full forward per candidate (prefix re-encoded each time), reading two
    vocabulary logits through a float32 projection of the final hidden state.
    This is the control; it uses no cache and no sharing.
``branch``
    One prefix forward, then one forked GDN cache per row group and one batched
    suffix forward per group.  This is ``RawReranker.score_many`` with
    ``shared_prefix=True`` and eight rows per group.
``shipped``
    ``RawReranker._score_option``, the existing per-option path that reads the
    model-dtype ``lm_head``.  Reported for context; its readout differs from
    the matched pair by design.

Data: existing R5 eval-role rows, verified against the registered plan SHA-256,
deterministically subsampled per type.  Choice is evaluated at native K and at
K = 4, 32, 256.  Native K is shrunk keeping the gold, and widened with
distractors drawn only from the R5 train-role choice option inventory.  Noul
and Score stay at their native K (2 and 5).

Text only.  The vision tower is never called and no image data is read.  The
run is bounded: it evaluates a per-type subset once per cell and never trains.

Usage:
    python experiments/qwen35_hybrid_pilot/pilot.py \
        --eval-plan /path/v3_eval_plan.jsonl \
        --out-private /path/pilot_private.json \
        --out-public /path/pilot_public.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.evaluation import lmhead_readout as lh
from model.scripts.eval_gate import RAW_RERANKER_INSTRUCTION, RawReranker
from model.scripts.train_candidate_local_matched import (
    R5_PLAN_PINS,
    load_plan,
)
from model.src.shape_buckets import (
    PREFIX_BUCKETS,
    SUFFIX_BUCKETS,
    bucket_length,
    left_pad,
)

SCHEMA = "krino.qwen35_hybrid.pilot/v1"
K_CHOICES = ("native", "4", "32", "256")
GROUP_SIZE = 8
MIN_DISTRACTOR_CHARS = 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _norm(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def build_pool(items: Sequence[dict[str, Any]]) -> list[str]:
    """Distinct R5 train-role choice option texts, used only as distractors.

    The caller feeds the train-role plan; eval-role option texts are never
    added to the pool.
    """
    pool: dict[str, str] = {}
    for item in items:
        if item["q_type"] != "choice":
            continue
        for text in item["texts"]:
            text = str(text).strip()
            if len(text) < MIN_DISTRACTOR_CHARS:
                continue
            pool.setdefault(_norm(text), text)
    return [pool[key] for key in sorted(pool)]


def build_candidates(
    item: dict[str, Any], target_k: int | None, pool: Sequence[str], seed: str
) -> tuple[list[str], int, str]:
    """Matched candidate list with the gold preserved.

    ``target_k=None`` is the native list.  A smaller target keeps the gold and
    drops other options in source order; a larger target appends seeded
    distractors from the eval-role pool.  Returns texts, gold index and the
    construction label.
    """
    texts = list(item["texts"])
    gold = int(item["gold"])
    if target_k is None or target_k == len(texts):
        return texts, gold, "native"
    rng = random.Random(f"qwen35-hybrid-pilot:{seed}:{item['id']}:{target_k}")
    if target_k < len(texts):
        keep = {gold}
        others = [index for index in range(len(texts)) if index != gold]
        rng.shuffle(others)
        keep.update(others[: target_k - 1])
        kept_indices = [index for index in range(len(texts)) if index in keep]
        new_texts = [texts[index] for index in kept_indices]
        return new_texts, kept_indices.index(gold), "shrunk"
    local = [text for text in pool if _norm(text) not in {_norm(t) for t in texts}]
    if len(local) < target_k - len(texts):
        raise ValueError("distractor pool is too small for target K")
    added = rng.sample(local, target_k - len(texts))
    return texts + added, gold, "widened"


def option_labels(q_type: str, k: int) -> list[tuple[str, str]]:
    if q_type == "noul":
        return [("no", "No"), ("yes", "Yes")]
    if q_type == "score":
        return [(str(index), "") for index in range(k)]
    return [(label, "") for label in lh.stable_ids(k)]


def prompt_shape(prefix_len: int, widest: int, max_length: int) -> dict[str, int]:
    """The branch's fixed prefix bucket and suffix width for one prompt.

    Mirrors ``RawReranker.score_many``, including the 64-token suffix floor,
    so the dense control sees the same tensor shapes as a branch row.
    """
    width = max(
        64, bucket_length(widest, SUFFIX_BUCKETS, limit=max_length - prefix_len)
    )
    prefix_bucket = bucket_length(prefix_len, PREFIX_BUCKETS, limit=max_length - width)
    if prefix_bucket + width > max_length:
        prefix_bucket, width = prefix_len, widest
    return {
        "prefix_len": prefix_len,
        "prefix_bucket": prefix_bucket,
        "width": width,
        "max_length": max_length,
    }


def dense_scores(
    reranker: RawReranker,
    state: str,
    instructions: str,
    q_type: str,
    options: Sequence[tuple[str, str]],
) -> list[float]:
    """Full-forward control with the branch's padding, mask and readout.

    Each option is encoded from scratch with ``use_cache=False``: no cache
    is allocated or reused.  The prefix bucket and suffix width come from
    :func:`prompt_shape`, which mirrors ``score_many``.  The readout is the
    float32 two-token projection used by ``score_many``.
    """
    query = f"{state}\n\nQuestion: {instructions}"
    prefix_text = (
        f"<Instruct>: {RAW_RERANKER_INSTRUCTION}\n<Query>: {query}\n<Document>:"
    )
    prefix_ids = reranker.prefix_tokens + reranker.tokenizer.encode(
        prefix_text, add_special_tokens=False
    )
    prefix_len = len(prefix_ids)
    docs: list[list[int]] = []
    budget = reranker.max_length - prefix_len - len(reranker.suffix_tokens)
    for label, description in options:
        document = (
            f" Rubric level {label}: {description}"
            if q_type == "score"
            else f" Answer option {label}: {description}"
        )
        ids = reranker.tokenizer.encode(document, add_special_tokens=False)[:budget]
        docs.append(ids + reranker.suffix_tokens)
    widest = max(len(doc) for doc in docs)
    shape = prompt_shape(prefix_len, widest, reranker.max_length)
    width = shape["width"]
    prefix_bucket = shape["prefix_bucket"]
    pad_id = getattr(reranker.tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(reranker.tokenizer, "eos_token_id", None) or 0
    padded_prefix, pad = left_pad(prefix_ids, prefix_bucket, pad_id)
    prefix_tensor = torch.tensor([padded_prefix], device=reranker.device)
    prefix_mask = torch.zeros(
        1, prefix_bucket, dtype=torch.long, device=reranker.device
    )
    prefix_mask[:, pad:] = 1
    prefix_positions = torch.zeros(
        1, prefix_bucket, dtype=torch.long, device=reranker.device
    )
    prefix_positions[0, pad:] = torch.arange(prefix_len, device=reranker.device)
    head = reranker.lm_head if reranker.lm_head is not None else reranker.model.lm_head
    weight = head.weight[[reranker.false_id, reranker.true_id]].float()
    bias = getattr(head, "bias", None)
    scores: list[float] = []
    for doc in docs:
        n = len(doc)
        suffix_ids = torch.zeros(1, width, dtype=torch.long, device=reranker.device)
        suffix_ids[0, :n] = torch.tensor(doc, device=reranker.device)
        mask = torch.zeros(
            1, prefix_bucket + width, dtype=torch.long, device=reranker.device
        )
        mask[:, :prefix_bucket] = prefix_mask
        mask[:, prefix_bucket : prefix_bucket + n] = 1
        positions = torch.zeros(1, width, dtype=torch.long, device=reranker.device)
        positions[0, :n] = torch.arange(
            prefix_len, prefix_len + n, device=reranker.device
        )
        with torch.inference_mode():
            hidden = reranker.model(
                input_ids=torch.cat([prefix_tensor, suffix_ids], dim=1),
                attention_mask=mask,
                position_ids=torch.cat([prefix_positions, positions], dim=1),
                use_cache=False,
            ).last_hidden_state[:, prefix_bucket + n - 1]
            pair = hidden.float() @ weight.T
            if bias is not None:
                pair = pair + bias[[reranker.false_id, reranker.true_id]].float()
        scores.append(float(torch.softmax(pair, dim=-1)[0, 1]))
    return scores


def shipped_scores(
    reranker: RawReranker,
    state: str,
    instructions: str,
    q_type: str,
    options: Sequence[tuple[str, str]],
) -> list[float]:
    return [
        reranker._score_option(state, instructions, q_type, label, description)
        for label, description in options
    ]


def branch_scores(
    reranker: RawReranker,
    state: str,
    instructions: str,
    q_type: str,
    options: Sequence[tuple[str, str]],
) -> list[float]:
    if not reranker.is_hybrid or not reranker.shared_prefix:
        raise RuntimeError("branch arm requires the hybrid shared-prefix path")
    return reranker.score_many(
        state, instructions, q_type, list(options), group_size=GROUP_SIZE
    )


def normalize(scores: Sequence[float]) -> list[float]:
    total = sum(scores)
    if total <= 0:
        return [1.0 / len(scores) for _ in scores]
    return [float(score / total) for score in scores]


def summarize(probs: Sequence[Sequence[float]], golds: Sequence[int]) -> dict[str, Any]:
    correct = 0
    nll = 0.0
    max_prob = 0.0
    for prob, gold in zip(probs, golds):
        prediction = max(range(len(prob)), key=prob.__getitem__)
        correct += int(prediction == gold)
        nll -= math.log(max(prob[gold], 1e-12))
        max_prob += max(prob)
    n = len(golds)
    return {
        "n": n,
        "accuracy": correct / n,
        "mean_gold_nll": nll / n,
        "mean_max_prob": max_prob / n,
    }


def parity(
    dense: Sequence[Sequence[float]], branch: Sequence[Sequence[float]]
) -> dict[str, Any]:
    max_diff = 0.0
    mean_diff = 0.0
    flips = 0
    above_1e3 = 0
    elements = 0
    for left, right in zip(dense, branch):
        diffs = [abs(a - b) for a, b in zip(left, right)]
        row_max = max(diffs)
        max_diff = max(max_diff, row_max)
        mean_diff += sum(diffs)
        elements += len(diffs)
        if row_max > 1e-3:
            above_1e3 += 1
        if max(range(len(left)), key=left.__getitem__) != max(
            range(len(right)), key=right.__getitem__
        ):
            flips += 1
    n = len(dense)
    return {
        "n": n,
        "max_abs_prob_diff": max_diff,
        "mean_abs_prob_diff": mean_diff / max(elements, 1),
        "argmax_flips": flips,
        "rows_above_1e-3": above_1e3,
    }


def timed(fn, device: str) -> tuple[Any, dict[str, Any]]:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    value = fn()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    record = {
        "wall_s": time.perf_counter() - started,
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 2**30
            if str(device).startswith("cuda")
            else 0.0
        ),
    }
    return value, record


def run_arm(
    reranker: RawReranker,
    name: str,
    valid: Sequence[dict[str, Any]],
    options: Sequence[Sequence[tuple[str, str]]],
    q_type: str,
    device: str,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Score every row with one arm, warming its first item's shapes first."""
    raw: list[list[float]] = []

    def score(row: dict[str, Any], opts: Sequence[tuple[str, str]]) -> list[float]:
        if name == "dense":
            scores = dense_scores(reranker, row["state"], row["instr"], q_type, opts)
        elif name == "shipped":
            scores = shipped_scores(reranker, row["state"], row["instr"], q_type, opts)
        else:
            scores = branch_scores(reranker, row["state"], row["instr"], q_type, opts)
        return normalize(scores)

    # Warm the first item's exact shapes for this arm before the timed pass,
    # so a cold kernel load is not charged to cell one.
    if valid:
        score(valid[0], options[0])

    def call() -> None:
        for row, opts in zip(valid, options):
            raw.append(score(row, opts))

    _, timing = timed(call, device)
    return raw, timing


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-plan", type=Path, required=True)
    parser.add_argument("--eval-sha256", default=R5_PLAN_PINS["eval"]["sha256"])
    parser.add_argument("--train-plan", type=Path, required=True)
    parser.add_argument("--train-sha256", default=R5_PLAN_PINS["train"]["sha256"])
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--per-type", type=int, default=24)
    parser.add_argument("--subset-seed", type=int, default=42)
    parser.add_argument("--ks", default="native,4,32,256")
    parser.add_argument("--shipped-ks", default="native")
    parser.add_argument("--out-private", type=Path, required=True)
    parser.add_argument("--out-public", type=Path, required=True)
    args = parser.parse_args()

    plan_sha = sha256_file(args.eval_plan)
    if plan_sha != args.eval_sha256:
        raise SystemExit(
            f"eval plan SHA-256 mismatch: expected {args.eval_sha256}, got {plan_sha}"
        )
    train_sha = sha256_file(args.train_plan)
    if train_sha != args.train_sha256:
        raise SystemExit(
            f"train plan SHA-256 mismatch: expected {args.train_sha256}, got {train_sha}"
        )
    train_items, _ = load_plan(args.train_plan, args.train_sha256, "train")
    pool = build_pool(train_items)
    all_items, plan_meta = load_plan(
        args.eval_plan,
        args.eval_sha256,
        "eval",
        per_type=args.per_type,
        subset_seed=args.subset_seed,
    )
    pool_sha = hashlib.sha256(
        json.dumps(pool, separators=(",", ":")).encode()
    ).hexdigest()

    torch.manual_seed(0)
    reranker = RawReranker(args.model, args.device, loader_type="qwen35_base")
    reranker.shared_prefix = True
    warmup_started = time.perf_counter()
    reranker.warmup_prefix_buckets(rows=GROUP_SIZE)
    warmup_s = time.perf_counter() - warmup_started

    public: dict[str, Any] = {
        "schema": SCHEMA,
        "model_id": args.model,
        "model_revision": _revision(args.model),
        "data": {
            "role": "eval",
            "plan_sha256": plan_sha,
            "plan_rows": int(plan_meta.get("rows", len(all_items))),
            "train_plan_sha256": train_sha,
            "per_type": args.per_type,
            "subset_seed": args.subset_seed,
            "selection": "load_plan per_type deterministic subset",
            "distractor_pool_size": len(pool),
            "distractor_pool_sha256": pool_sha,
            "distractor_source": "R5 train-role choice option inventory only",
        },
        "protocol": {
            "arms": ["dense", "branch", "shipped"],
            "group_size": GROUP_SIZE,
            "ks": args.ks,
            "dense": "one full forward per candidate, float32 two-token readout",
            "branch": "one prefix forward + forked GDN cache, 8 rows per group",
            "readout": "softmax over false/true vocabulary logits",
            "no_tolerance_registered": True,
        },
        "env": _env(),
        "warmup_s": warmup_s,
        "cells": {},
    }
    public["protocol"]["is_hybrid"] = bool(reranker.is_hybrid)
    private = {
        "pid": os.getpid(),
        "device": args.device,
        "device_name": torch.cuda.get_device_name(args.device)
        if str(args.device).startswith("cuda")
        else "cpu",
        "eval_plan_path": str(args.eval_plan.resolve()),
        "train_plan_path": str(args.train_plan.resolve()),
        "argv": sys.argv,
    }

    for q_type in ("choice", "noul", "score"):
        items = [item for item in all_items if item["q_type"] == q_type]
        cells = K_CHOICES if q_type == "choice" else ("native",)
        for k_spec in cells:
            if k_spec not in args.ks.split(","):
                continue
            target_k = None if k_spec == "native" else int(k_spec)
            candidates = []
            for item in items:
                try:
                    texts, gold, construction = build_candidates(
                        item, target_k, pool, f"{args.subset_seed}:{q_type}"
                    )
                except ValueError as error:
                    candidates.append({"id": item["id"], "error": str(error)})
                    continue
                candidates.append(
                    {
                        "id": item["id"],
                        "state": item["state"],
                        "instr": item["instr"],
                        "texts": texts,
                        "gold": gold,
                        "construction": construction,
                    }
                )
            valid = [row for row in candidates if "error" not in row]
            options = [option_labels(q_type, len(row["texts"])) for row in valid]
            # Rebuild labels with the real option texts.
            options = [
                [
                    (label, row["texts"][index])
                    for index, (label, _) in enumerate(
                        option_labels(q_type, len(row["texts"]))
                    )
                ]
                for row in valid
            ]

            arms = ["dense", "branch"]
            if k_spec in args.shipped_ks.split(","):
                arms.append("shipped")
            probs: dict[str, list[list[float]]] = {}
            timings: dict[str, dict[str, Any]] = {}
            for arm in arms:
                probs[arm], timings[arm] = run_arm(
                    reranker, arm, valid, options, q_type, args.device
                )
            golds = [row["gold"] for row in valid]
            summary = {arm: summarize(probs[arm], golds) for arm in probs}
            for arm, values in summary.items():
                values["items_per_s"] = len(valid) / timings[arm]["wall_s"]
                values["options_per_s"] = (
                    sum(len(o) for o in options) / timings[arm]["wall_s"]
                )
            cell = {
                "n_items": len(valid),
                "skipped": len(candidates) - len(valid),
                "K_values": sorted({len(row["texts"]) for row in valid}),
                "qualities": summary,
                "parity_dense_vs_branch": parity(probs["dense"], probs["branch"]),
                **(
                    {
                        "parity_dense_vs_shipped": parity(
                            probs["dense"], probs["shipped"]
                        )
                    }
                    if "shipped" in probs
                    else {}
                ),
                "timing": {arm: {"wall_s": timings[arm]["wall_s"]} for arm in timings},
                "memory_ratio_branch_over_dense": (
                    timings["branch"]["peak_allocated_gib"]
                    / timings["dense"]["peak_allocated_gib"]
                    if timings["dense"]["peak_allocated_gib"]
                    else None
                ),
                "per_item": [
                    {
                        "id": row["id"],
                        "gold": row["gold"],
                        "K": len(row["texts"]),
                        "construction": row["construction"],
                        "probs_dense": probs["dense"][index],
                        "probs_branch": probs["branch"][index],
                        **(
                            {"probs_shipped": probs["shipped"][index]}
                            if "shipped" in probs
                            else {}
                        ),
                    }
                    for index, row in enumerate(valid)
                ],
            }
            public["cells"][f"{q_type}:{k_spec}"] = cell
            private.setdefault("cells", {})[f"{q_type}:{k_spec}"] = {
                "peak_allocated_gib": {
                    arm: timings[arm]["peak_allocated_gib"] for arm in timings
                },
                "timing_s": {arm: timings[arm]["wall_s"] for arm in timings},
            }
            shipped_text = (
                f" shipped={summary['shipped']['accuracy']:.4f}"
                if "shipped" in summary
                else ""
            )
            print(
                f"{q_type} {k_spec}: n={len(valid)} "
                f"acc dense={summary['dense']['accuracy']:.4f} "
                f"branch={summary['branch']['accuracy']:.4f}"
                f"{shipped_text} "
                f"maxdiff={cell['parity_dense_vs_branch']['max_abs_prob_diff']:.5f}",
                flush=True,
            )

    args.out_private.parent.mkdir(parents=True, exist_ok=True)
    args.out_public.parent.mkdir(parents=True, exist_ok=True)
    full = {"public": public, "private": private}
    args.out_private.write_text(json.dumps(full, indent=2, sort_keys=True) + "\n")
    args.out_public.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    print(json.dumps(public, indent=2, sort_keys=True))
    return 0


def _revision(model_id: str) -> str:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, local_files_only=True)).name


def _env() -> dict[str, Any]:
    import transformers

    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "allow_bf16_reduced_precision_reduction": bool(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        ),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }


if __name__ == "__main__":
    raise SystemExit(main())
