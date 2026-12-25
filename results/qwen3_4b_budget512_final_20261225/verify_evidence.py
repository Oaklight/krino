#!/usr/bin/env python3
"""Verify the completed 512-step Qwen3-4B matched budget with wall-cap retries.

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
EVAL_EVERY = 64
TRAIN_PER_TYPE = 128
SELECTION_PER_TYPE = 32
EVAL_PER_TYPE = 32
EXAMPLES = 1024
REQUIRED_CELLS = {
    "choice_K4_native",
    "choice_K4_native_subset",
    "choice_K32_random",
}
ALLOWED_CELLS = REQUIRED_CELLS
CELL_COUNTS = {
    42: {"choice_K4_native": 24, "choice_K4_native_subset": 8, "choice_K32_random": 32},
    43: {"choice_K4_native": 26, "choice_K4_native_subset": 6, "choice_K32_random": 32},
}
BENCH_SPECS = {}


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


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    repo = root.parents[1]
    evidence_path = root / "evidence.json"
    summary_path = root / "summary.json"
    sums_path = root / "SHA256SUMS"
    bench_paths = []
    for path in (evidence_path, summary_path, sums_path, *bench_paths):
        require(path.is_file(), f"missing public file {path.name}")

    recorded = {}
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split()
        recorded[name] = digest
    require(
        set(recorded) == {"evidence.json", "summary.json"},
        "SHA256SUMS names",
    )
    for name, digest in recorded.items():
        require(HEX64.match(digest) is not None, f"{name} hash format")
        require(sha256_file(root / name) == digest, f"{name} hash mismatch")

    evidence = json.loads(evidence_path.read_text())
    summary = json.loads(summary_path.read_text())
    require(evidence["schema"] == "krino.qwen3_4b_budget512_final_evidence/v2", "schema")
    require(summary["schema"] == "krino.qwen3_4b_budget512_final_summary/v2", "summary schema")
    protocol = evidence["protocol"]
    require(protocol["train_per_type"] == TRAIN_PER_TYPE, "train rows")
    require(protocol["selection_per_type"] == SELECTION_PER_TYPE, "selection rows")
    require(protocol["eval_per_type"] == EVAL_PER_TYPE, "eval rows")
    require(protocol["steps"] == STEPS and protocol["eval_every"] == EVAL_EVERY, "budget")
    require(protocol["batch_rows"] == 2 and protocol["n_perm"] == 2, "batch and orders")
    require(protocol["model"] == "Qwen/Qwen3-4B", "model")
    require(protocol["model_revision"] == "1cfa9a7208912126459214e8b04321603b3df60c", "model revision")
    require(protocol["choice_eval_ks"] == [4, 32], "eval ks")
    require(protocol["execution"] == "batched", "execution")
    require(protocol["item_batch"] == 2 and protocol["row_batch"] == 8, "micro-batch")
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
        require(int(run["item_batch"]) == 2 and int(run["row_batch"]) == 8, f"{tag} micro-batch")
        require(isinstance(run["train_pid"], int) and run["train_pid"] > 0, f"{tag} train pid")
        require(isinstance(run["eval_pid"], int) and run["eval_pid"] > 0, f"{tag} eval pid")
        require(HEX64.match(run["selected_checkpoint_sha256"]) is not None, f"{tag} checkpoint hash")
        require(HEX64.match(run["predictions_sha256"]) is not None, f"{tag} predictions hash")
        require(run["eval_representation"] == run["representation"], f"{tag} representation")
        require(run["model_id"] == "Qwen/Qwen3-4B", f"{tag} model")
        require(run["model_revision"] == "1cfa9a7208912126459214e8b04321603b3df60c", f"{tag} model revision")
        require(run["model_config_sha256"] == "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a", f"{tag} model config")
        require(run["all_recompute_deltas_le_1e_12"] is True, f"{tag} recompute flag")
        require(int((run["actual_exposure"] or {}).get("steps", 0)) == STEPS, f"{tag} steps")
        require(int((run["actual_exposure"] or {}).get("examples", 0)) == EXAMPLES, f"{tag} examples")
        require(int(run["train_per_type"]) == TRAIN_PER_TYPE, f"{tag} train rows")
        require(int(run["selection_per_type"]) == SELECTION_PER_TYPE, f"{tag} selection rows")
        require(int(run["eval_per_type"]) == EVAL_PER_TYPE, f"{tag} eval rows")
        require(run["q_types"] == "choice", f"{tag} q_types")
        require(0 <= int(run["selected_step"]) <= STEPS, f"{tag} selected step range")
        require(int(run["selected_step"]) % EVAL_EVERY == 0, f"{tag} selected step grid")
        require(math.isfinite(float(run["selected_macro_nll"])), f"{tag} macro nll")
        tokens = int((run["actual_exposure"] or {}).get("tokens", 0))
        require(tokens > 0, f"{tag} exposure tokens")
        require(close(float(run["examples_per_s"]), EXAMPLES / float(run["train_wall_s"])), f"{tag} examples/s arithmetic")
        require(close(float(run["processed_tokens_per_s"]), tokens / float(run["train_wall_s"])), f"{tag} tokens/s arithmetic")
        require(float(run["peak_gib"]) > 0 and float(run["eval_peak_gib"]) > 0, f"{tag} vram")

        entry = summary_runs[tag]
        for field in ("arm", "seed", "representation", "execution", "train_pid", "eval_pid", "selected_step", "predictions_sha256"):
            require(entry[field] == run[field], f"{tag} summary {field}")
        for field in ("attempt", "code_commit"):
            require(field in entry and entry[field] == run[field], f"{tag} summary {field}")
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
                require(int(cells[cell]["choice"]["n"]) == count, f"{tag} {cell} row count")
        checked = set()
        for check in run["recompute_checks"]:
            cell = check["cell"]
            require(cell in cells and "choice" in cells[cell], f"{tag} metric cell {cell}")
            delta = check["max_abs_delta"]
            require(delta is not None and 0.0 <= delta <= TOL, f"{tag} recompute {cell}")
            got = cells[cell]["choice"]
            rec = check["recomputed"]
            require(int(got["n"]) == int(check["n"]) == expected_counts[cell], f"{tag} {cell} n")
            require(close(rec["accuracy"], got["acc"]), f"{tag} {cell} acc")
            require(close(rec["accuracy_reverse"], got["acc_reverse"]), f"{tag} {cell} rev")
            require(close(rec["nll"], got["nll_categorical"]), f"{tag} {cell} nll")
            require(close(rec["brier"], got["brier_categorical"]), f"{tag} {cell} brier")
            orders = check.get("orders") or {}
            require(
                set(orders)
                == {"reverse", "random", "items_with_any_flip", "distinct_source_questions", "sources_with_any_flip"},
                f"{tag} {cell} order fields",
            )
            for other in ("reverse", "random"):
                stats = orders[other]
                require(0 <= int(stats["flips"]) <= int(check["n"]), f"{tag} {cell} {other} flips")
                require(close(float(stats["flip_rate"]), int(stats["flips"]) / int(check["n"])), f"{tag} {cell} {other} flip rate")
                for field in ("tv_mean", "max_abs_score_diff", "mean_max_abs_score_diff"):
                    require(math.isfinite(float(stats[field])) and float(stats[field]) >= 0, f"{tag} {cell} {other} {field}")
            reverse = orders["reverse"]
            require(close(got["flip_canon_vs_rev"], reverse["flip_rate"]), f"{tag} {cell} reverse flip metric")
            require(close(got["order_tv_mean"], reverse["tv_mean"]), f"{tag} {cell} reverse tv metric")
            require(int(orders["distinct_source_questions"]) > 0, f"{tag} {cell} source count")
            require(0 <= int(orders["sources_with_any_flip"]) <= int(orders["distinct_source_questions"]), f"{tag} {cell} source flips")
            checked.add(cell)
        require(checked == set(cells), f"{tag} recompute coverage")
        order_items = sum(int(check["n"]) for check in run["recompute_checks"])
        require(order_items == 64 and int(run["order_items"]) == order_items == int(run["order_cell_rows"]), f"{tag} order cell rows")
        expected_max = max(
            float(check["orders"][other]["max_abs_score_diff"])
            for check in run["recompute_checks"] for other in ("reverse", "random")
        )
        expected_mean = sum(
            float(check["orders"][other]["mean_max_abs_score_diff"]) * int(check["n"])
            for check in run["recompute_checks"] for other in ("reverse", "random")
        ) / (2 * order_items)
        expected_cell_flips = sum(int(check["orders"]["items_with_any_flip"]) for check in run["recompute_checks"])
        expected_sources = int(run["distinct_source_questions"])
        expected_source_flips = int(run["sources_with_order_prediction_flip"])
        require(expected_sources == 32, f"{tag} expected distinct source population")
        require(0 <= expected_source_flips <= expected_sources, f"{tag} source flip bound")
        require(all(int(check["orders"]["distinct_source_questions"]) == int(check["n"]) for check in run["recompute_checks"]), f"{tag} per-cell source counts")
        require(close(run["order_max_abs_score_diff"], expected_max), f"{tag} aggregate order max")
        require(close(run["order_mean_abs_score_diff"], expected_mean), f"{tag} aggregate order mean")
        require(int(run["items_with_order_prediction_flip"]) == expected_cell_flips == int(run["cell_rows_with_order_prediction_flip"]), f"{tag} aggregate cell-row flips")
        require(int(run["distinct_source_questions"]) == expected_sources, f"{tag} distinct source count")
        require(int(run["sources_with_order_prediction_flip"]) == expected_source_flips, f"{tag} distinct source flips")
        if run["representation"] == "candidate_local_shared_prefix_native_v1":
            require(run["order_max_abs_score_diff"] == 0.0, f"{tag} shared order diff")
            require(run["order_mean_abs_score_diff"] == 0.0, f"{tag} shared order mean")
            require(run["items_with_order_prediction_flip"] == 0, f"{tag} shared order flip")
            require(run["sources_with_order_prediction_flip"] == 0, f"{tag} shared source flip")
            for check in run["recompute_checks"]:
                for other in ("reverse", "random"):
                    stats = check["orders"][other]
                    require(int(stats["flips"]) == 0 and float(stats["tv_mean"]) == 0.0, f"{tag} shared {other} cell order")
                    require(float(stats["max_abs_score_diff"]) == 0.0, f"{tag} shared {other} cell max")
                require(int(check["orders"]["sources_with_any_flip"]) == 0, f"{tag} shared cell source flip")
            shared_runs += 1
        else:
            require(float(run["order_max_abs_score_diff"]) > 0.0, f"{tag} dense order diff")
            require(float(run["order_mean_abs_score_diff"]) > 0.0, f"{tag} dense order mean")
    require(shared_runs == 6, f"shared runs {shared_runs}")

    preflight = evidence.get("preflight") or []
    require(len(preflight) == 4, "preflight record count")
    require({entry["label"] for entry in preflight} == {"q4b_full_shared_preflight", "q4b_full_dense_preflight", "q4b_shared_lora_smoke", "q4b_dense_lora_smoke"}, "preflight labels")
    for entry in preflight:
        require(entry["rc"] == 0 and isinstance(entry["pid"], int) and entry["pid"] > 0, f"{entry['label']} rc/pid")
        require(float(entry["peak_gib"]) > 0 and float(entry["peak_gib"]) < 96, f"{entry['label']} peak")
        require(entry["wandb"] == "unset", f"{entry['label']} wandb")
        require(entry["log"].startswith("workspace/") and entry["outdir"].startswith("workspace/"), f"{entry['label']} paths")
    for label in ("q4b_full_shared_preflight", "q4b_full_dense_preflight"):
        entry = next(item for item in preflight if item["label"] == label)
        memory = entry["memory_preflight"]
        require(memory.get("ok") is True and memory.get("num_params") == 3633511936, f"{label} memory plan")
        require(memory.get("required_bytes") == 58136190976 and memory.get("remaining_bytes", 0) >= memory.get("reserve_bytes", 0), f"{label} memory arithmetic")
    admission = evidence.get("admission_source") or {}
    parent = repo / "results" / "qwen3_4b_budget128_20261224" / "evidence.json"
    require(parent.is_file(), "parent 4B pilot evidence missing")
    require(admission.get("parent_evidence_sha256") == sha256_file(parent), "carried admission parent hash")
    parent_data = json.loads(parent.read_text())
    require(evidence.get("preflight") == parent_data.get("preflight"), "carried preflight records")
    require(evidence.get("preflight_ledger") == parent_data.get("preflight_ledger"), "carried preflight ledger")
    preflight_events = evidence.get("preflight_ledger") or []
    require(len(preflight_events) == 8, "preflight ledger event count")
    pre_starts, pre_ends = {}, {}
    for event in preflight_events:
        for key in event:
            low = key.lower()
            require("gpu" not in low and "host" not in low and "device" not in low, f"preflight device key {key}")
        for key in ("log", "outdir"):
            value = event.get(key)
            if value:
                require(value.startswith("workspace/"), f"preflight ledger {key}")
        if event.get("event") == "START":
            require(event.get("outdir") not in pre_starts, "duplicate preflight START")
            pre_starts[event["outdir"]] = event
        elif event.get("event") == "END":
            require(event.get("outdir") not in pre_ends, "duplicate preflight END")
            pre_ends[event["outdir"]] = event
        else:
            require(False, "unknown preflight event")
    require(len(pre_starts) == 4 and len(pre_ends) == 4, "preflight ledger pairs")
    for entry in preflight:
        outdir = entry["outdir"]
        require(outdir in pre_starts and outdir in pre_ends, f"{entry['label']} preflight ledger")
        require(int(pre_starts[outdir]["pid"]) == int(entry["pid"]), f"{entry['label']} preflight start pid")
        require(int(pre_ends[outdir]["pid"]) == int(entry["pid"]), f"{entry['label']} preflight end pid")
        require(int(pre_ends[outdir]["rc"]) == int(entry["rc"]) == 0, f"{entry['label']} preflight rc")
    require(evidence["wandb"].startswith("unset"), "wandb note")

    require(len(evidence.get("ledger_sources") or []) == 2, "ledger source count")
    require({entry["attempt"] for entry in evidence["ledger_sources"]} == {"original", "retry"}, "ledger attempts")
    require(len(evidence.get("original_failures") or []) == 6, "original failure count")
    require({entry["tag"] for entry in evidence["original_failures"]} == {run["tag"] for run in runs if run["attempt"] == "retry"}, "failure/retry tags")
    for failure in evidence["original_failures"]:
        require(failure["status"] == "incomplete_wall_cap" and failure["completed_steps"] < STEPS, f"{failure['tag']} original failure")
        require(failure["failure"]["type"] == "TimeoutError", f"{failure['tag']} timeout type")
        require(HEX64.match(failure["result_sha256"]) is not None, f"{failure['tag']} failure hash")
        require(failure["ledger_end_rc"] == 2, f"{failure['tag']} original ledger rc")
        require(failure["ledger_end_result_sha256"] == failure["result_sha256"], f"{failure['tag']} result/ledger hash")
        require(HEX64.match(failure["train_result_canonical_payload_sha256"]) is not None, f"{failure['tag']} canonical hash")
        require(isinstance(failure["ledger_end_pid"], int) and failure["ledger_end_pid"] > 0, f"{failure['tag']} ledger pid")
        require(float(failure["ledger_end_wall_s"]) >= 1800 and float(failure["wall_s"]) >= 1800, f"{failure['tag']} wall cap")
        require(int(failure["latest_checkpoint_step"]) <= int(failure["completed_steps"]), f"{failure['tag']} checkpoint step bound")
        require(failure["latest_checkpoint_step"] % EVAL_EVERY == 0, f"{failure['tag']} checkpoint grid")
        require(HEX64.match(failure["latest_checkpoint_sha256"]) is not None, f"{failure['tag']} checkpoint hash format")
        require(failure["latest_checkpoint_file_sha256"] == failure["latest_checkpoint_sha256"], f"{failure['tag']} checkpoint file hash")
        require(failure["latest_checkpoint_path"].startswith("workspace/"), f"{failure['tag']} checkpoint path")
        require(failure["retry_start_step"] == 0 and failure["retry_mode"] == "fresh_full_budget", f"{failure['tag']} retry mode")
    starts, ends = {}, {}
    count = 0
    for event in evidence["pid_ledger"]:
        count += 1
        attempt = event.get("attempt")
        require(attempt in ("original", "retry"), "ledger attempt")
        for key in event:
            low = key.lower()
            require("gpu" not in low and "host" not in low and "device" not in low, f"device key {key}")
        for key in ("log", "outdir"):
            value = event.get(key)
            if value:
                require(value.startswith("workspace/"), f"ledger {key}")
        outdir = event.get("outdir")
        key = (attempt, outdir)
        if event.get("event") == "START":
            require(key not in starts, "duplicate START")
            starts[key] = event
        elif event.get("event") == "END":
            require(key not in ends, "duplicate END")
            ends[key] = event
        else:
            require(False, "unknown event")
    require(count == 60, f"combined ledger events {count}")
    require(len(starts) == 30 and len(ends) == 30, "combined ledger pairs")
    for run in runs:
        attempt = run["attempt"]
        train_out = run["train_outdir"]
        eval_out = run["eval_outdir"]
        train_key = (attempt, train_out)
        eval_key = (attempt, eval_out)
        require(train_key in starts and train_key in ends, f"{run['tag']} train ledger")
        require(eval_key in starts and eval_key in ends, f"{run['tag']} eval ledger")
        require(int(starts[train_key]["pid"]) == int(run["train_pid"]), f"{run['tag']} train start pid")
        require(int(ends[train_key]["pid"]) == int(run["train_pid"]), f"{run['tag']} train end pid")
        require(int(starts[eval_key]["pid"]) == int(run["eval_pid"]), f"{run['tag']} eval start pid")
        require(int(ends[eval_key]["pid"]) == int(run["eval_pid"]), f"{run['tag']} eval end pid")
        require(int(ends[train_key]["rc"]) == int(run["train_rc"]) == 0, f"{run['tag']} train rc")
        require(int(ends[eval_key]["rc"]) == int(run["eval_rc"]) == 0, f"{run['tag']} eval rc")
        if attempt == "retry":
            require(starts[train_key].get("retry") is True and ends[train_key].get("retry") is True, f"{run['tag']} retry marker")
            require(starts[train_key].get("start_step") == 0, f"{run['tag']} fresh retry start step")
    require(sum(run["attempt"] == "original" for run in runs) == 6, "original run count")
    require(sum(run["attempt"] == "retry" for run in runs) == 6, "retry run count")

    forbidden = [
        "/" + "home/", "GPU" + "-", "gpu_" + "uuid", "H" + "100",
        "host" + "name", "gpu" + "_model", "/" + "Users/", "/" + "root/",
    ]
    scan = [
        evidence_path,
        summary_path,
        root / "README.md",
        Path(__file__).resolve(),
    ]
    for note_name in (
        "101-qwen3-4b-budget512-launch-2026-12-25.md",
        "102-qwen3-4b-budget512-recovery-2026-12-25.md",
        "103-qwen3-4b-budget512-final-2026-12-25.md",
    ):
        note = repo / "research" / note_name
        require(note.is_file(), f"research note for hygiene scan: {note_name}")
        scan.append(note)
    for path in scan:
        text = path.read_text()
        for token in forbidden:
            require(token not in text, f"forbidden public token {token!r} in {path.name}")
        if path.suffix == ".md":
            require("| GPU |" not in text and "GPU 0" not in text and "GPU 1" not in text, f"public GPU index in {path.name}")

    print(
        "VERIFIED 12 Qwen3-4B budget-512 runs; 3 arms x seeds 42/43 x 2 representations, "
        "batched execution, 512 steps, 1024 examples, 32 selection/eval rows per type; "
        "shared order diff 0 and no flips; recorded recompute deltas <= 1e-12; "
        "summary and ledger match evidence; trainer hash, public hashes and hygiene pass"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
