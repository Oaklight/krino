#!/usr/bin/env python3
"""Verify the larger batched native shared-prefix evidence and benchmark.

Explicit checks, not ``assert``; runs under ``python -O``. Raw predictions,
checkpoints, and logs stay private, so recorded recompute values are
cross-checked against recorded metrics rather than recomputed here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

HEX64 = re.compile(r"^[0-9a-f]{64}$")
TOL = 1e-12
STEPS = 512
EVAL_EVERY = 32
TRAIN_PER_TYPE = 512
SELECTION_PER_TYPE = 128
EVAL_PER_TYPE = 128
EXAMPLES = 2048
REQUIRED_CELLS = {
    "choice_K4_native",
    "choice_K4_native_subset",
    "choice_K32_random",
    "choice_K256_random",
}
ALLOWED_CELLS = REQUIRED_CELLS | {"choice_K4_random"}
CELL_COUNTS = {
    42: {"choice_K4_native": 104, "choice_K4_native_subset": 24, "choice_K4_random": 0, "choice_K32_random": 128, "choice_K256_random": 128},
    43: {"choice_K4_native": 101, "choice_K4_native_subset": 26, "choice_K4_random": 1, "choice_K32_random": 128, "choice_K256_random": 128},
}
BENCH_SPECS = {
    "bench_frozen.json": (36, (4, 32, 256), (16, 32), "frozen"),
    "bench_lora_k4_32.json": (24, (4, 32), (16, 32), "lora"),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def close(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= TOL


def is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def require_int(
    value: object,
    message: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    require(is_strict_int(value), f"{message}: expected integer, got {value!r}")
    number = int(value)
    if minimum is not None:
        require(number >= minimum, f"{message}: {number} < {minimum}")
    if maximum is not None:
        require(number <= maximum, f"{message}: {number} > {maximum}")
    return number


def require_float(value: object, message: str) -> float:
    require(not isinstance(value, bool), f"{message}: expected number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"FAIL: {message}: expected number, got {value!r}")
    require(math.isfinite(number), f"{message}: not finite ({number!r})")
    return number


def require_positive(value: object, message: str) -> float:
    number = require_float(value, message)
    require(number > 0.0, f"{message}: must be positive, got {number!r}")
    return number


def require_nonnegative(value: object, message: str) -> float:
    number = require_float(value, message)
    require(number >= 0.0, f"{message}: must be nonnegative, got {number!r}")
    return number


def require_unit(value: object, message: str) -> float:
    number = require_float(value, message)
    require(
        0.0 <= number <= 1.0 + TOL,
        f"{message}: {number!r} outside [0, 1]",
    )
    return number


def require_brier(value: object, message: str) -> float:
    number = require_float(value, message)
    require(
        0.0 <= number <= 2.0 + TOL,
        f"{message}: {number!r} outside [0, 2]",
    )
    return number


def check_benchmark(path: Path, rows: int, ks, row_batches, arm: str) -> None:
    payload = json.loads(path.read_text())
    require(payload.get("schema") == "krino.candidate_local_batched_bench/v1", f"{path.name} schema")
    require(payload.get("arm") == arm and payload.get("dtype") == "bfloat16", f"{path.name} arm/dtype")
    require(
        payload.get("implementation_sha256")
        == "daacdd0c85fe7cc1258eb91dfe86b02a398b545d5de1e2d95ad3bc66c32ccda2",
        f"{path.name} implementation hash",
    )
    script = path.parent / "bench_candidate_local_batched.py"
    require(script.is_file(), f"{path.name} benchmark script missing")
    script_hash = sha256_file(script)
    require(payload.get("benchmark_script_sha256") == script_hash, f"{path.name} benchmark script hash")
    require(payload.get("loss_normalization") == "sum of per-order squared-score means divided by total order count", f"{path.name} loss normalization")
    require(payload.get("distractor_pool_provenance") == "synthetic_content_free", f"{path.name} distractor provenance")
    entries = payload.get("rows") or []
    require(len(entries) == rows, f"{path.name} row count {len(entries)}")
    expected = {
        (rep, execution, int(rb), int(k), bool(grad))
        for rep in ("dense", "shared")
        for execution, rb in [("item", 32)] + [("batched", value) for value in row_batches]
        for k in ks
        for grad in (False, True)
    }
    seen = set()
    positive_delta = False
    for row in entries:
        key = (
            row["representation"],
            row["execution"],
            int(row["row_batch"]),
            int(row["k"]),
            bool(row["grad"]),
        )
        require(key not in seen, f"{path.name} duplicate benchmark row {key}")
        seen.add(key)
        median_s = require_positive(row["median_s"], f"{path.name} time {key}")
        min_s = require_positive(row["min_s"], f"{path.name} min time {key}")
        require(
            min_s <= median_s + TOL,
            f"{path.name} min time {key}: {min_s} > median {median_s}",
        )
        require_positive(row["peak_gib"], f"{path.name} peak {key}")
        if row["execution"] == "item":
            require("score_max_abs_vs_item" not in row, f"{path.name} item delta {key}")
        else:
            delta = row.get("score_max_abs_vs_item")
            require(delta is not None and math.isfinite(float(delta)) and float(delta) >= 0, f"{path.name} delta {key}")
            if float(delta) > 0:
                positive_delta = True
    require(seen == expected, f"{path.name} benchmark grid")
    require(positive_delta, f"{path.name} recorded a positive bf16 score delta")


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    repo = root.parents[1]
    evidence_path = root / "evidence.json"
    summary_path = root / "summary.json"
    sums_path = root / "SHA256SUMS"
    bench_paths = [root / name for name in BENCH_SPECS]
    for path in (evidence_path, summary_path, sums_path, *bench_paths):
        require(path.is_file(), f"missing public file {path.name}")

    recorded = {}
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split()
        recorded[name] = digest
    require(
        set(recorded) == {"evidence.json", "summary.json", "bench_frozen.json", "bench_lora_k4_32.json", "bench_candidate_local_batched.py"},
        "SHA256SUMS names",
    )
    for name, digest in recorded.items():
        require(HEX64.match(digest) is not None, f"{name} hash format")
        require(sha256_file(root / name) == digest, f"{name} hash mismatch")

    evidence = json.loads(evidence_path.read_text())
    summary = json.loads(summary_path.read_text())
    require(evidence["schema"] == "krino.shared_prefix_native_larger_batched_evidence/v2", "schema")
    require(summary["schema"] == "krino.shared_prefix_native_larger_batched_summary/v2", "summary schema")
    protocol = evidence["protocol"]
    require(protocol["train_per_type"] == TRAIN_PER_TYPE, "train rows")
    require(protocol["selection_per_type"] == SELECTION_PER_TYPE, "selection rows")
    require(protocol["eval_per_type"] == EVAL_PER_TYPE, "eval rows")
    require(protocol["steps"] == STEPS and protocol["eval_every"] == EVAL_EVERY, "budget")
    require(protocol["batch_rows"] == 4 and protocol["n_perm"] == 2, "batch and orders")
    require(protocol["execution"] == "batched", "execution")
    require(protocol["item_batch"] == 4 and protocol["row_batch"] == 32, "micro-batch")
    require(protocol["selection_split"] == "model_selection", "selection split")
    require(protocol["eval_split_used_for_selection"] is False, "eval used for selection")

    runs = evidence["runs"]
    require(len(runs) == 12, f"run count {len(runs)}")
    tags = [run["tag"] for run in runs]
    require(len(set(tags)) == len(tags), "duplicate run tag")
    require(
        {(run["arm"], run["seed"], run["representation"]) for run in runs}
        == {
            (arm, seed, rep)
            for arm in ("frozen", "lora", "full")
            for seed in (42, 43)
            for rep in (
                "candidate_local_shared_prefix_native_v1",
                "candidate_local_independent_causal_v2",
            )
        },
        "arm/seed/representation coverage",
    )
    implementations = {run["implementation_sha256"] for run in runs}
    require(len(implementations) == 1, f"implementation hashes {implementations}")
    implementation = next(iter(implementations))
    trainer = repo / "results" / "shared_prefix_native_implementation_daacdd0c" / "train_candidate_local_matched.py"
    require(trainer.is_file(), "trainer file for implementation binding")
    require(sha256_file(trainer) == implementation, "trainer hash != evidence implementation")

    require(len(summary["runs"]) == len(tags), "summary run count")
    summary_runs = {entry["tag"]: entry for entry in summary["runs"]}
    require(set(summary_runs) == set(tags), "summary tags")
    shared_runs = 0
    for run in runs:
        tag = run["tag"]
        require(run["train_rc"] == 0 and run["eval_rc"] == 0, f"{tag} rc")
        require(run["execution"] == "batched", f"{tag} execution")
        require(int(run["item_batch"]) == 4 and int(run["row_batch"]) == 32, f"{tag} micro-batch")
        require(isinstance(run["train_pid"], int) and run["train_pid"] > 0, f"{tag} train pid")
        require(isinstance(run["eval_pid"], int) and run["eval_pid"] > 0, f"{tag} eval pid")
        require(HEX64.match(run["selected_checkpoint_sha256"]) is not None, f"{tag} checkpoint hash")
        require(HEX64.match(run["predictions_sha256"]) is not None, f"{tag} predictions hash")
        require(run["eval_representation"] == run["representation"], f"{tag} representation")
        require(run["all_recompute_deltas_le_1e_12"] is True, f"{tag} recompute flag")
        require(int((run["actual_exposure"] or {}).get("steps", 0)) == STEPS, f"{tag} steps")
        require(int((run["actual_exposure"] or {}).get("examples", 0)) == EXAMPLES, f"{tag} examples")
        require(int(run["train_per_type"]) == TRAIN_PER_TYPE, f"{tag} train rows")
        require(int(run["selection_per_type"]) == SELECTION_PER_TYPE, f"{tag} selection rows")
        require(int(run["eval_per_type"]) == EVAL_PER_TYPE, f"{tag} eval rows")
        require(run["q_types"] == "choice", f"{tag} q_types")
        require(0 <= int(run["selected_step"]) <= STEPS, f"{tag} selected step range")
        require(int(run["selected_step"]) % EVAL_EVERY == 0, f"{tag} selected step grid")
        require_nonnegative(run["selected_macro_nll"], f"{tag} macro nll")
        tokens = int((run["actual_exposure"] or {}).get("tokens", 0))
        require(tokens > 0, f"{tag} exposure tokens")
        train_wall_s = require_positive(run["train_wall_s"], f"{tag} train wall")
        require_positive(run["eval_wall_s"], f"{tag} eval wall")
        require(close(float(run["examples_per_s"]), EXAMPLES / train_wall_s), f"{tag} examples/s arithmetic")
        require(close(float(run["processed_tokens_per_s"]), tokens / train_wall_s), f"{tag} tokens/s arithmetic")
        require_positive(run["peak_gib"], f"{tag} train vram")
        require_positive(run["eval_peak_gib"], f"{tag} eval vram")

        entry = summary_runs[tag]
        for field in ("arm", "seed", "representation", "execution", "train_pid", "eval_pid", "selected_step", "predictions_sha256"):
            require(entry[field] == run[field], f"{tag} summary {field}")
        for field in ("selected_macro_nll", "train_wall_s", "examples_per_s", "processed_tokens_per_s", "peak_gib", "eval_wall_s", "eval_peak_gib"):
            require(close(entry[field], run[field]), f"{tag} summary {field}")
        require(int(entry["tokens"]) == tokens, f"{tag} summary tokens")
        require(entry["recompute_pass"] is True, f"{tag} summary recompute")

        cells = run["metrics_by_cell"]
        require(REQUIRED_CELLS.issubset(cells) and set(cells).issubset(ALLOWED_CELLS), f"{tag} metric cells")
        expected_counts = CELL_COUNTS[int(run["seed"])]
        for cell, count in expected_counts.items():
            if count == 0:
                require(cell not in cells, f"{tag} unexpected {cell}")
            else:
                got_n = require_int(cells[cell]["choice"]["n"], f"{tag} {cell} row count", minimum=0)
                require(got_n == count, f"{tag} {cell} row count {got_n} != {count}")
        checked = set()
        total_reverse_flips = 0
        total_random_flips = 0
        total_any_flips = 0
        for check in run["recompute_checks"]:
            cell = check["cell"]
            require(cell in cells and "choice" in cells[cell], f"{tag} metric cell {cell}")
            delta = check["max_abs_delta"]
            require(delta is not None and 0.0 <= delta <= TOL, f"{tag} recompute {cell}")
            got = cells[cell]["choice"]
            rec = check["recomputed"]
            n = require_int(check["n"], f"{tag} {cell} n", minimum=0)
            got_n = require_int(got["n"], f"{tag} {cell} metric n", minimum=0)
            require(n > 0, f"{tag} {cell} n must be positive")
            require(got_n == n == expected_counts[cell], f"{tag} {cell} n")

            require_unit(got["acc"], f"{tag} {cell} acc")
            require_unit(got["acc_reverse"], f"{tag} {cell} acc_reverse")
            require_unit(got["flip_canon_vs_rev"], f"{tag} {cell} flip_canon_vs_rev")
            require_unit(got["order_tv_mean"], f"{tag} {cell} order_tv_mean")
            require_nonnegative(got["nll_categorical"], f"{tag} {cell} nll_categorical")
            require_brier(got["brier_categorical"], f"{tag} {cell} brier_categorical")
            require_unit(rec["accuracy"], f"{tag} {cell} recomputed accuracy")
            require_unit(rec["accuracy_reverse"], f"{tag} {cell} recomputed accuracy_reverse")
            require_nonnegative(rec["nll"], f"{tag} {cell} recomputed nll")
            require_brier(rec["brier"], f"{tag} {cell} recomputed brier")
            require(close(rec["accuracy"], got["acc"]), f"{tag} {cell} acc")
            require(close(rec["accuracy_reverse"], got["acc_reverse"]), f"{tag} {cell} rev")
            require(close(rec["nll"], got["nll_categorical"]), f"{tag} {cell} nll")
            require(close(rec["brier"], got["brier_categorical"]), f"{tag} {cell} brier")
            orders = check.get("orders") or {}
            require(
                set(orders) == {"reverse", "random", "items_with_any_flip"},
                f"{tag} {cell} order fields",
            )
            flips_by_order = {}
            for other in ("reverse", "random"):
                stats = orders[other]
                flips = require_int(stats["flips"], f"{tag} {cell} {other} flips", minimum=0)
                require(
                    flips <= n,
                    f"{tag} {cell} {other} flips {flips} outside [0, {n}]",
                )
                flips_by_order[other] = flips
                rate = require_unit(stats["flip_rate"], f"{tag} {cell} {other} flip_rate")
                require(close(rate, flips / n), f"{tag} {cell} {other} flip rate")
                require_unit(stats["tv_mean"], f"{tag} {cell} {other} tv_mean")
                max_diff = require_nonnegative(
                    stats["max_abs_score_diff"],
                    f"{tag} {cell} {other} max_abs_score_diff",
                )
                mean_max_diff = require_nonnegative(
                    stats["mean_max_abs_score_diff"],
                    f"{tag} {cell} {other} mean_max_abs_score_diff",
                )
                require(
                    mean_max_diff <= max_diff + TOL,
                    f"{tag} {cell} {other} mean_max_abs_score_diff {mean_max_diff} > max_abs_score_diff {max_diff}",
                )
            reverse = orders["reverse"]
            require(close(got["flip_canon_vs_rev"], reverse["flip_rate"]), f"{tag} {cell} reverse flip metric")
            require(close(got["order_tv_mean"], reverse["tv_mean"]), f"{tag} {cell} reverse tv metric")
            any_flip = require_int(
                orders["items_with_any_flip"],
                f"{tag} {cell} items_with_any_flip",
                minimum=0,
            )
            require(
                any_flip <= n,
                f"{tag} {cell} items_with_any_flip {any_flip} outside [0, {n}]",
            )
            lower = max(flips_by_order["reverse"], flips_by_order["random"])
            upper = min(n, flips_by_order["reverse"] + flips_by_order["random"])
            require(
                lower <= any_flip <= upper,
                f"{tag} {cell} items_with_any_flip {any_flip} outside [{lower}, {upper}] "
                f"implied by n={n} reverse={flips_by_order['reverse']} "
                f"random={flips_by_order['random']}",
            )
            total_reverse_flips += flips_by_order["reverse"]
            total_random_flips += flips_by_order["random"]
            total_any_flips += any_flip
            checked.add(cell)
        require(checked == set(cells), f"{tag} recompute coverage")
        order_items = sum(int(check["n"]) for check in run["recompute_checks"])
        recorded_order_items = require_int(run["order_items"], f"{tag} order_items", minimum=0)
        require(order_items == 384, f"{tag} order items {order_items}")
        require(
            recorded_order_items == order_items,
            f"{tag} order items {recorded_order_items} != {order_items}",
        )
        aggregate_flips = require_int(
            run["items_with_order_prediction_flip"],
            f"{tag} aggregate order flips",
            minimum=0,
        )
        require(
            aggregate_flips <= order_items,
            f"{tag} aggregate order flips {aggregate_flips} outside [0, {order_items}]",
        )
        aggregate_lower = max(total_reverse_flips, total_random_flips)
        aggregate_upper = min(order_items, total_reverse_flips + total_random_flips)
        require(
            aggregate_lower <= aggregate_flips <= aggregate_upper,
            f"{tag} aggregate order flips {aggregate_flips} outside "
            f"[{aggregate_lower}, {aggregate_upper}] implied by "
            f"reverse={total_reverse_flips} random={total_random_flips} "
            f"order_items={order_items}",
        )
        require(aggregate_flips == total_any_flips, f"{tag} aggregate order flips")
        expected_max = max(
            float(check["orders"][other]["max_abs_score_diff"])
            for check in run["recompute_checks"]
            for other in ("reverse", "random")
        )
        expected_mean = (
            sum(
                float(check["orders"][other]["mean_max_abs_score_diff"])
                * int(check["n"])
                for check in run["recompute_checks"]
                for other in ("reverse", "random")
            )
            / (2 * order_items)
        )
        order_max = require_nonnegative(
            run["order_max_abs_score_diff"], f"{tag} aggregate order max"
        )
        order_mean = require_nonnegative(
            run["order_mean_abs_score_diff"], f"{tag} aggregate order mean"
        )
        require(close(order_max, expected_max), f"{tag} aggregate order max")
        require(close(order_mean, expected_mean), f"{tag} aggregate order mean")
        require(
            order_mean <= order_max + TOL,
            f"{tag} aggregate order mean {order_mean} > max {order_max}",
        )
        if run["representation"] == "candidate_local_shared_prefix_native_v1":
            require(run["order_max_abs_score_diff"] == 0.0, f"{tag} shared order diff")
            require(run["order_mean_abs_score_diff"] == 0.0, f"{tag} shared order mean")
            require(run["items_with_order_prediction_flip"] == 0, f"{tag} shared order flip")
            for check in run["recompute_checks"]:
                for other in ("reverse", "random"):
                    stats = check["orders"][other]
                    require(int(stats["flips"]) == 0 and float(stats["tv_mean"]) == 0.0, f"{tag} shared {other} cell order")
                    require(float(stats["max_abs_score_diff"]) == 0.0, f"{tag} shared {other} cell max")
            shared_runs += 1
        else:
            require(float(run["order_max_abs_score_diff"]) > 0.0, f"{tag} dense order diff")
            require(float(run["order_mean_abs_score_diff"]) > 0.0, f"{tag} dense order mean")
    require(shared_runs == 6, f"shared runs {shared_runs}")

    # Benchmark artifacts and summary.
    script_hash = sha256_file(root / "bench_candidate_local_batched.py")
    require(evidence["benchmark"]["artifact_sha256"] == sha256_file(root / "bench_frozen.json"), "benchmark hash")
    require(evidence["benchmark_lora"]["artifact_sha256"] == sha256_file(root / "bench_lora_k4_32.json"), "lora benchmark hash")
    require(evidence["benchmark"]["script_sha256"] == script_hash, "benchmark script binding")
    require(evidence["benchmark_lora"]["script_sha256"] == script_hash, "lora benchmark script binding")
    require(evidence["benchmark"]["benchmark_script_sha256"] == script_hash, "benchmark payload script binding")
    require(evidence["benchmark_lora"]["benchmark_script_sha256"] == script_hash, "lora payload script binding")
    for name, (rows, ks, row_batches, arm) in BENCH_SPECS.items():
        check_benchmark(root / name, rows, ks, row_batches, arm)
    require(summary["benchmark"]["artifact_sha256"] == sha256_file(root / "bench_frozen.json"), "summary benchmark hash")
    require(summary["benchmark"]["rows"] == 36, "summary benchmark rows")
    require(summary["benchmark_lora"]["artifact_sha256"] == sha256_file(root / "bench_lora_k4_32.json"), "summary lora benchmark hash")
    require(summary["benchmark_lora"]["rows"] == 24, "summary lora benchmark rows")
    require(summary["benchmark"]["script_sha256"] == script_hash, "summary benchmark script")
    require(summary["benchmark_lora"]["script_sha256"] == script_hash, "summary lora benchmark script")
    require(evidence["wandb"].startswith("unset"), "wandb note")

    starts, ends = {}, {}
    event_count = 0
    for event in evidence["pid_ledger"]:
        event_count += 1
        for key in event:
            low = key.lower()
            require(
                "gpu" not in low and "host" not in low and "device" not in low,
                f"device field {key!r} in ledger",
            )
        for key in ("log", "outdir"):
            value = event.get(key)
            if value:
                require(value.startswith("workspace/"), f"ledger {key} not workspace-relative")
        if event.get("event") == "START":
            require(event.get("outdir") not in starts, "duplicate START outdir")
            starts[event.get("outdir")] = event
        elif event.get("event") == "END":
            require(event.get("outdir") not in ends, "duplicate END outdir")
            ends[event.get("outdir")] = event
        else:
            require(False, f"unknown ledger event {event.get('event')!r}")
    require(event_count == 48, f"ledger events {event_count}")
    require(len(starts) == 24 and len(ends) == 24, "ledger outdir counts")
    train_outs = 0
    eval_outs = 0
    for run in runs:
        train_out = run["train_outdir"]
        eval_out = "workspace/runs/eval_" + run["tag"]
        require(train_out in starts and train_out in ends, f"{run['tag']} train ledger")
        require(eval_out in starts and eval_out in ends, f"{run['tag']} eval ledger")
        require(int(starts[train_out]["pid"]) == int(reachable_pid := run["train_pid"]), f"{run['tag']} train pid ledger")
        require(int(starts[eval_out]["pid"]) == int(run["eval_pid"]), f"{run['tag']} eval pid ledger")
        require(int(ends[train_out]["pid"]) == int(reachable_pid), f"{run['tag']} train end pid")
        require(int(ends[eval_out]["pid"]) == int(run["eval_pid"]), f"{run['tag']} eval end pid")
        require(int(ends[train_out]["rc"]) == int(run["train_rc"]) == 0, f"{run['tag']} train rc ledger")
        require(int(ends[eval_out]["rc"]) == int(run["eval_rc"]) == 0, f"{run['tag']} eval rc ledger")
        train_outs += 1
        eval_outs += 1
    require(train_outs == 12 and eval_outs == 12, "ledger run coverage")

    forbidden = [
        "/" + "home/", "GPU" + "-", "gpu_" + "uuid", "H" + "100",
        "host" + "name", "gpu" + "_model", "/" + "Users/", "/" + "root/",
    ]
    scan = [
        evidence_path,
        summary_path,
        root / "README.md",
        root / "bench_frozen.json",
        root / "bench_lora_k4_32.json",
        root / "bench_candidate_local_batched.py",
        Path(__file__).resolve(),
    ]
    note = repo / "research" / "93-shared-prefix-native-batched-2026-12-24.md"
    require(note.is_file(), "research note for hygiene scan")
    scan.append(note)
    followup = repo / "research" / "97-native-batched-review-followup-2026-12-24.md"
    require(followup.is_file(), "follow-up note for hygiene scan")
    scan.append(followup)
    for path in scan:
        text = path.read_text()
        for token in forbidden:
            require(token not in text, f"forbidden public token {token!r} in {path.name}")

    print(
        "VERIFIED 12 runs; 3 arms x 2 seeds x 2 representations, batched execution, "
        "512 steps, 2048 examples, 128 selection/eval rows per type; "
        "shared order diff 0 and no flips; recorded recompute deltas <= 1e-12; "
        "36-row frozen and 24-row LoRA benchmark grids and script hashes bound; per-order metrics reconcile; summary and ledger "
        "match evidence; trainer hash, public hashes and hygiene pass"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
