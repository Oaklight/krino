#!/usr/bin/env python3
"""Verify the next-budget shared-prefix native pilot evidence and profile.

Explicit checks, not ``assert``; runs under ``python -O``.  Raw predictions,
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
STEPS = 128
EVAL_EVERY = 16
TRAIN_PER_TYPE = 512
SELECTION_PER_TYPE = 128
EVAL_PER_TYPE = 128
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
    profile_path = root / "smallk_profile.json"
    sums_path = root / "SHA256SUMS"
    for path in (evidence_path, summary_path, profile_path, sums_path):
        require(path.is_file(), f"missing public file {path.name}")

    recorded = {}
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split()
        recorded[name] = digest
    require(
        set(recorded) == {"evidence.json", "summary.json", "smallk_profile.json"},
        "SHA256SUMS names",
    )
    for name, digest in recorded.items():
        require(HEX64.match(digest) is not None, f"{name} hash format")
        require(sha256_file(root / name) == digest, f"{name} hash mismatch")

    evidence = json.loads(evidence_path.read_text())
    summary = json.loads(summary_path.read_text())
    profile = json.loads(profile_path.read_text())
    require(evidence["schema"] == "krino.shared_prefix_native_next_evidence/v1", "schema")
    require(summary["schema"] == "krino.shared_prefix_native_next_summary/v1", "summary schema")
    protocol = evidence["protocol"]
    require(protocol["train_per_type"] == TRAIN_PER_TYPE, "train rows")
    require(protocol["selection_per_type"] == SELECTION_PER_TYPE, "selection rows")
    require(protocol["eval_per_type"] == EVAL_PER_TYPE, "eval rows")
    require(protocol["steps"] == STEPS and protocol["eval_every"] == EVAL_EVERY, "budget")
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
    trainer = repo / "results" / "shared_prefix_native_implementation_32163d50" / "train_candidate_local_matched.py"
    require(trainer.is_file(), "trainer file for implementation binding")
    require(sha256_file(trainer) == implementation, "trainer hash != evidence implementation")

    require(len(summary["runs"]) == len(tags), "summary run count")
    summary_runs = {entry["tag"]: entry for entry in summary["runs"]}
    require(set(summary_runs) == set(tags), "summary tags")
    shared_runs = 0
    for run in runs:
        tag = run["tag"]
        require(run["train_rc"] == 0 and run["eval_rc"] == 0, f"{tag} rc")
        require(isinstance(run["train_pid"], int) and run["train_pid"] > 0, f"{tag} train pid")
        require(isinstance(run["eval_pid"], int) and run["eval_pid"] > 0, f"{tag} eval pid")
        require(HEX64.match(run["selected_checkpoint_sha256"]) is not None, f"{tag} checkpoint hash")
        require(HEX64.match(run["predictions_sha256"]) is not None, f"{tag} predictions hash")
        require(run["eval_representation"] == run["representation"], f"{tag} representation")
        require(run["all_recompute_deltas_le_1e_12"] is True, f"{tag} recompute flag")
        require(int((run["actual_exposure"] or {}).get("steps", 0)) == STEPS, f"{tag} steps")
        require(int(run["train_per_type"]) == TRAIN_PER_TYPE, f"{tag} train rows")
        require(int(run["selection_per_type"]) == SELECTION_PER_TYPE, f"{tag} selection rows")
        require(int(run["eval_per_type"]) == EVAL_PER_TYPE, f"{tag} eval rows")
        require(run["q_types"] == "choice", f"{tag} q_types")
        require(0 <= int(run["selected_step"]) <= STEPS, f"{tag} selected step range")
        require(int(run["selected_step"]) % EVAL_EVERY == 0, f"{tag} selected step grid")
        require(math.isfinite(float(run["selected_macro_nll"])), f"{tag} macro nll")
        examples = int((run["actual_exposure"] or {}).get("examples", 0))
        tokens = int((run["actual_exposure"] or {}).get("tokens", 0))
        require(examples == 512 and tokens > 0, f"{tag} exposure")
        require(close(float(run["examples_per_s"]), examples / float(run["train_wall_s"])), f"{tag} examples/s arithmetic")
        require(close(float(run["processed_tokens_per_s"]), tokens / float(run["train_wall_s"])), f"{tag} tokens/s arithmetic")
        require(float(run["peak_gib"]) > 0 and float(run["eval_peak_gib"]) > 0, f"{tag} vram")

        entry = summary_runs[tag]
        for field in ("arm", "seed", "representation", "train_pid", "eval_pid", "selected_step", "predictions_sha256"):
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
            require(got["flip_canon_vs_rev"] == 0.0 and got["order_tv_mean"] == 0.0, f"{tag} {cell} order")
            checked.add(cell)
        require(checked == set(cells), f"{tag} recompute coverage")
        require(int(run["order_items"]) == 384, f"{tag} order items")
        if run["representation"] == "candidate_local_shared_prefix_native_v1":
            require(run["order_max_abs_score_diff"] == 0.0, f"{tag} shared order diff")
            require(run["order_mean_abs_score_diff"] == 0.0, f"{tag} shared order mean")
            require(run["items_with_order_prediction_flip"] == 0, f"{tag} shared order flip")
            shared_runs += 1
        else:
            require(float(run["order_max_abs_score_diff"]) > 0.0, f"{tag} dense order diff")
            require(float(run["order_mean_abs_score_diff"]) > 0.0, f"{tag} dense order mean")
    require(shared_runs == 6, f"shared runs {shared_runs}")

    # Profile artifact and summary.
    require(profile.get("schema") == "krino.shared_prefix_smallk_profile/v1", "profile schema")
    results = profile.get("results") or []
    require(len(results) == 18, f"profile rows {len(results)}")
    require(evidence["profile"]["artifact_sha256"] == sha256_file(profile_path), "profile artifact hash")
    require(evidence["profile"]["pid"] == 19654, "profile pid")
    require(evidence["profile"]["log"] == "workspace/logs/profile_smallk.log", "profile log path")
    require(summary["profile"]["artifact_sha256"] == sha256_file(profile_path), "summary profile hash")
    require(summary["profile"]["rows"] == len(results), "summary profile rows")
    for row in results:
        for key in ("dense_wall_ms", "shared_wall_ms", "prefix_gpu_ms", "suffix_forward_gpu_ms", "repeat_gpu_ms", "crop_gpu_ms", "ratio_wall"):
            require(math.isfinite(float(row[key])) and float(row[key]) >= 0, f"profile {row.get('k')}/{row.get('batch')} {key}")
    k4 = [row for row in results if row["k"] == 4 and row["batch"] == 4]
    require(len(k4) == 1 and k4[0]["ratio_wall"] > 1.0 and k4[0]["prefix_gpu_ms"] > 0, "profile K4 batch4")
    require(evidence["wandb"].startswith("unset"), "wandb note")

    starts, ends = {}, {}
    for event in evidence["pid_ledger"]:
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
            starts[event.get("outdir")] = event
        elif event.get("event") == "END":
            ends[event.get("outdir")] = event
    for run in runs:
        train_out = run["train_outdir"]
        eval_out = "workspace/runs/eval_" + run["tag"]
        require(train_out in starts and train_out in ends, f"{run['tag']} train ledger")
        require(eval_out in starts and eval_out in ends, f"{run['tag']} eval ledger")
        require(int(starts[train_out]["pid"]) == int(run["train_pid"]), f"{run['tag']} train pid ledger")
        require(int(starts[eval_out]["pid"]) == int(run["eval_pid"]), f"{run['tag']} eval pid ledger")
        require(int(ends[train_out]["rc"]) == int(run["train_rc"]) == 0, f"{run['tag']} train rc ledger")
        require(int(ends[eval_out]["rc"]) == int(run["eval_rc"]) == 0, f"{run['tag']} eval rc ledger")

    forbidden = [
        "/" + "home/", "GPU" + "-", "gpu_" + "uuid", "H" + "100",
        "host" + "name", "gpu" + "_model",
    ]
    scan = [evidence_path, summary_path, profile_path, root / "README.md", Path(__file__).resolve()]
    note = repo / "research" / "92-shared-prefix-native-next-2026-12-24.md"
    require(note.is_file(), "research note for hygiene scan")
    scan.append(note)
    for path in scan:
        text = path.read_text()
        for token in forbidden:
            require(token not in text, f"forbidden public token {token!r} in {path.name}")

    print(
        "VERIFIED 12 runs; 3 arms x 2 seeds x 2 representations, 128 steps, "
        "512 train rows/type, 128 selection rows/type, 128 eval rows/type; "
        "shared order diff 0 and no flips; recorded recompute deltas <= 1e-12; "
        "18-row small-K profile bound; summary matches evidence; "
        "trainer hash, public hashes and hygiene pass"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
