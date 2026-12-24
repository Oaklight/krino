#!/usr/bin/env python3
"""Bounded matched scaling follow-up for the functional GDN branch.

Reuses the pilot's matched dense and functional forward+backward paths.  Each
cell fixes one Choice item and candidate count K, then varies the candidate
batch size.  The dense control materialises every candidate as a full
head+suffix row; the functional branch encodes the head once and forks the
functional cache per candidate group.  No training, quality evaluation or new
data generation happens here.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import pilot  # noqa: E402
from model.scripts.train_candidate_local_matched import (  # noqa: E402
    R5_PLAN_PINS,
    choice_option_pool,
    load_plan,
    resize_choice_item,
)

SCHEMA = "krino.qwen35_gdn_functional.scaling_sweep/v1"
SUMMARY_SCHEMA = "krino.qwen35_gdn_functional.scaling_sweep_summary/v1"


def _cell_key(k: int, candidate_batch: int) -> str:
    return f"K{k}_cb{candidate_batch}"


def _run_cell(
    model: pilot.PilotModel,
    item: dict[str, Any],
    order: list[list[int]],
    args: argparse.Namespace,
    candidate_batch: int,
    representation: str,
) -> dict[str, Any]:
    args.candidate_batch = candidate_batch
    pilot.scaling_run(model, representation, item, order, args)  # shape warm-up
    samples = []
    for _ in range(args.reps):
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
        started = time.perf_counter()
        pilot.scaling_run(model, representation, item, order, args)
        torch.cuda.synchronize(model.device)
        samples.append(
            {
                "wall_s": time.perf_counter() - started,
                "peak_gib": torch.cuda.max_memory_allocated(model.device) / 2**30,
            }
        )
    return {
        "wall_s": min(sample["wall_s"] for sample in samples),
        "samples": len(samples),
        "peak_gib": max(sample["peak_gib"] for sample in samples),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-plan", type=Path, required=True)
    parser.add_argument("--train-sha256", default=R5_PLAN_PINS["train"]["sha256"])
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-per-type", type=int, default=256)
    parser.add_argument("--lam", type=float, default=0.5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-layers", type=int, default=4)
    parser.add_argument("--ks", default="32,64,128")
    parser.add_argument("--candidate-batches", default="4,8,16")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--out-private", type=Path, required=True)
    parser.add_argument("--out-public", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, required=True)
    args = parser.parse_args()
    if args.reps < 1:
        raise SystemExit("--reps must be positive")
    if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        raise SystemExit("this scaling sweep requires a CUDA device")

    items, report = load_plan(
        args.train_plan,
        args.train_sha256,
        "train",
        per_type=args.train_per_type,
        subset_seed=args.seed,
        q_types=pilot.Q_TYPES,
    )
    choice_items = [item for item in items if item["q_type"] == "choice"]
    if not choice_items:
        raise SystemExit("train plan has no Choice items")
    first_choice = choice_items[0]
    pool = choice_option_pool(choice_items)
    ks = [int(value) for value in args.ks.split(",")]
    candidate_batches = [int(value) for value in args.candidate_batches.split(",")]

    model = pilot.PilotModel(args.model, args.device, args)
    public: dict[str, Any] = {
        "schema": SCHEMA,
        "scope": "exploratory matched scaling follow-up; no training, quality, speed or memory claim",
        "model": {"id": args.model, "revision": model.revision},
        "env": pilot.env_info(),
        "data": {
            "train": {
                "sha256": report["sha256"],
                "rows_total": report["rows"],
                "selected_rows": report["selected_rows"],
                "subset_seed": args.seed,
            }
        },
        "config": {
            "seed": args.seed,
            "train_per_type": args.train_per_type,
            "lam": args.lam,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_layers": args.lora_layers,
            "ks": ks,
            "candidate_batches": candidate_batches,
            "reps": args.reps,
            "n_lora_modules": model.n_adapted,
            "trainable_parameters": sum(
                parameter.numel() for parameter in model.trainable
            ),
        },
        "cells": {},
    }
    private: dict[str, Any] = {
        "pid": os.getpid(),
        "device": args.device,
        "device_name": torch.cuda.get_device_name(args.device),
        "argv": sys.argv,
        "paths": {"train": str(args.train_plan)},
        "cells": {},
    }

    model.restore_trainable(model.initial_state)
    model.set_mode(True)
    for k in ks:
        item = resize_choice_item(
            first_choice,
            k,
            pool,
            random.Random(f"scaling-sweep:{args.seed}:{k}"),
            "random",
        )
        order = [list(range(k))]
        public["cells"].setdefault(str(k), {})["item_id"] = item["id"]
        for candidate_batch in candidate_batches:
            key = _cell_key(k, candidate_batch)
            cell: dict[str, Any] = {
                "K": k,
                "candidate_batch": candidate_batch,
                "item_id": item["id"],
            }
            private["cells"][key] = {}
            for representation in ("dense_batched", "functional_gdn"):
                result = _run_cell(
                    model, item, order, args, candidate_batch, representation
                )
                cell[representation] = {
                    "wall_s": result["wall_s"],
                    "samples": result["samples"],
                }
                private["cells"][key][representation] = result["peak_gib"]
            cell["wall_ratio_dense_over_functional"] = (
                cell["dense_batched"]["wall_s"] / cell["functional_gdn"]["wall_s"]
            )
            cell["memory_ratio_functional_over_dense"] = (
                private["cells"][key]["functional_gdn"]
                / private["cells"][key]["dense_batched"]
            )
            public["cells"].setdefault(str(k), {})[key] = cell
            print(json.dumps({key: cell}, sort_keys=True), flush=True)

    # Flatten the per-K grouping into one cell map for simple verification.
    cells = {
        key: cell
        for by_k in public["cells"].values()
        for key, cell in by_k.items()
        if key != "item_id"
    }
    item_ids = {str(k): by_k["item_id"] for k, by_k in public["cells"].items()}
    public["cells"] = cells
    public["item_ids"] = item_ids

    args.out_private.parent.mkdir(parents=True, exist_ok=True)
    args.out_public.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_private.write_text(
        json.dumps({"public": public, "private": private}, indent=2, sort_keys=True)
        + "\n"
    )
    args.out_public.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n")
    summary = {
        "schema": SUMMARY_SCHEMA,
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "status": "exploratory matched scaling follow-up; no claims",
        "model": public["model"],
        "data": public["data"],
        "config": public["config"],
        "item_ids": item_ids,
        "cells": {
            key: {
                "K": cell["K"],
                "candidate_batch": cell["candidate_batch"],
                "dense_wall_s": cell["dense_batched"]["wall_s"],
                "functional_wall_s": cell["functional_gdn"]["wall_s"],
                "wall_ratio": cell["wall_ratio_dense_over_functional"],
                "memory_ratio": cell["memory_ratio_functional_over_dense"],
            }
            for key, cell in cells.items()
        },
    }
    args.out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
