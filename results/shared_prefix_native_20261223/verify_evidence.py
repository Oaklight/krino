#!/usr/bin/env python3
"""Verify the shared-prefix native pilot evidence.

Explicit checks, not ``assert``: this runs under ``python -O`` too.  It checks
public hashes, run coverage, representation identity, recorded recomputation
values against the recorded metrics, summary/evidence agreement, control
consistency, and public hygiene.  Raw predictions, checkpoints, and logs stay
in the private workspace, so the public verifier cross-checks the recorded
recompute values but cannot recompute them from raw files.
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
GPU_UUID_KEY = "gpu_" + "uuid"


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
    for path in (evidence_path, summary_path, sums_path):
        require(path.is_file(), f"missing public file {path.name}")

    recorded = {}
    for line in sums_path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split()
        recorded[name] = digest
    require(set(recorded) == {"evidence.json", "summary.json"}, "SHA256SUMS names")
    for name, digest in recorded.items():
        require(HEX64.match(digest) is not None, f"{name} hash format")
        require(sha256_file(root / name) == digest, f"{name} hash mismatch")

    evidence = json.loads(evidence_path.read_text())
    summary = json.loads(summary_path.read_text())
    require(evidence["schema"] == "krino.shared_prefix_native_evidence/v1", "schema")
    require(summary["schema"] == "krino.shared_prefix_native_summary/v1", "summary schema")
    require(
        evidence["representations"]["dense"] == "candidate_local_independent_causal_v2",
        "dense representation name",
    )
    require(
        evidence["representations"]["shared_prefix"]
        == "candidate_local_shared_prefix_native_v1",
        "shared representation name",
    )

    runs = evidence["runs"]
    require(len(runs) == 20, f"run count {len(runs)}")
    tags = [run["tag"] for run in runs]
    require(len(set(tags)) == len(tags), "duplicate run tag")

    implementations = {run["implementation_sha256"] for run in runs}
    require(len(implementations) == 1, f"implementation hashes {implementations}")
    implementation = next(iter(implementations))
    require(HEX64.match(implementation) is not None, "implementation hash format")
    trainer = repo / "results" / "shared_prefix_native_implementation_32163d50" / "train_candidate_local_matched.py"
    require(trainer.is_file(), "trainer file for implementation binding")
    require(
        sha256_file(trainer) == implementation,
        f"trainer file hash {sha256_file(trainer)} != evidence {implementation}",
    )

    choice = [run for run in runs if run["q_types"] == "choice"]
    typed = [run for run in runs if run["q_types"] in ("noul", "score")]
    require(len(choice) == 12 and len(typed) == 8, "task coverage")
    require({run["arm"] for run in choice} == {"frozen", "lora", "full"}, "choice arms")
    require({run["seed"] for run in choice} == {42, 43}, "choice seeds")
    require({run["requested_steps"] for run in choice} == {12, 24}, "choice budgets")
    require({run["q_types"] for run in typed} == {"noul", "score"}, "typed task types")
    require(
        {(run["q_types"], run["arm"], run["representation"]) for run in typed}
        == {
            (task, arm, rep)
            for task in ("noul", "score")
            for arm in ("frozen", "full")
            for rep in (
                "candidate_local_shared_prefix_native_v1",
                "candidate_local_independent_causal_v2",
            )
        },
        "typed arm/representation coverage",
    )
    require(
        {(run["representation"], run["seed"], run["requested_steps"]) for run in choice}
        == {
            (rep, seed, steps)
            for rep in (
                "candidate_local_shared_prefix_native_v1",
                "candidate_local_independent_causal_v2",
            )
            for seed, steps in ((42, 12), (43, 24))
        },
        "choice representation/seed/budget coverage",
    )

    summary_runs = {entry["tag"]: entry for entry in summary["runs"]}
    require(set(summary_runs) == set(tags), "summary tags")
    order_shared = []
    for run in runs:
        tag = run["tag"]
        require(run["train_rc"] == 0, f"{tag} train rc {run['train_rc']}")
        require(run["eval_rc"] == 0, f"{tag} eval rc {run['eval_rc']}")
        require(isinstance(run["train_pid"], int) and run["train_pid"] > 0, f"{tag} train pid")
        require(isinstance(run["eval_pid"], int) and run["eval_pid"] > 0, f"{tag} eval pid")
        require(HEX64.match(run["selected_checkpoint_sha256"]) is not None, f"{tag} checkpoint hash")
        require(HEX64.match(run["predictions_sha256"]) is not None, f"{tag} predictions hash")
        require(run["eval_representation"] == run["representation"], f"{tag} representation mismatch")
        require(run["all_recompute_deltas_le_1e_12"] is True, f"{tag} recompute flag")
        exposure = run["actual_exposure"] or {}
        require(int(exposure.get("steps", 0)) == int(run["requested_steps"]), f"{tag} steps")
        require(math.isfinite(float(run["selected_macro_nll"])), f"{tag} macro nll")

        entry = summary_runs[tag]
        for field in ("arm", "seed", "q_types", "representation"):
            require(entry[field] == run[field], f"{tag} summary {field}")
        for field in ("train_pid", "eval_pid", "selected_step", "predictions_sha256"):
            require(entry[field] == run[field], f"{tag} summary {field}")
        require(int(entry["steps"]) == int(run["requested_steps"]), f"{tag} summary steps")
        require(int(entry["tokens"]) == int(exposure.get("tokens", -1)), f"{tag} summary tokens")
        require(close(entry["selected_macro_nll"], run["selected_macro_nll"]), f"{tag} summary nll")
        require(entry["recompute_pass"] is True, f"{tag} summary recompute")

        cells = run["metrics_by_cell"]
        require(len(cells) >= 1, f"{tag} metrics cells")
        checked_cells = set()
        for check in run["recompute_checks"]:
            cell = check["cell"]
            q_type = check["q_type"]
            require(cell in cells and q_type in cells[cell], f"{tag} missing metric cell {cell}")
            require(check["n"] > 0, f"{tag} {cell} empty")
            delta = check["max_abs_delta"]
            require(delta is not None, f"{tag} {cell} null recompute delta")
            require(delta <= TOL, f"{tag} {cell} delta {delta}")
            got = cells[cell][q_type]
            rec = check["recomputed"]
            require(int(got["n"]) == int(check["n"]), f"{tag} {cell} n")
            if q_type != "score":
                require(close(rec["accuracy"], got["acc"]), f"{tag} {cell} acc")
                require(
                    close(rec["accuracy_reverse"], got["acc_reverse"]),
                    f"{tag} {cell} reverse acc",
                )
            if q_type == "choice":
                require(close(rec["nll"], got["nll_categorical"]), f"{tag} {cell} nll")
                require(close(rec["brier"], got["brier_categorical"]), f"{tag} {cell} brier")
                require(got["flip_canon_vs_rev"] == 0.0, f"{tag} {cell} flip")
                require(got["order_tv_mean"] == 0.0, f"{tag} {cell} order tv")
            elif q_type == "score":
                require(close(rec["rps"], got["rps"]), f"{tag} {cell} rps")
                require(close(rec["level_mae"], got["level_mae"]), f"{tag} {cell} level mae")
                require(math.isfinite(float(got["rps"])), f"{tag} {cell} finite rps")
                require(math.isfinite(float(got["level_mae"])), f"{tag} {cell} finite mae")
            checked_cells.add((cell, q_type))
        require(
            checked_cells == {(cell, q) for cell, tasks in cells.items() for q in tasks},
            f"{tag} recompute cell coverage",
        )

        if run["representation"] == "candidate_local_shared_prefix_native_v1":
            require(run["order_max_abs_score_diff"] == 0.0, f"{tag} shared order diff")
            require(run["items_with_order_prediction_flip"] == 0, f"{tag} shared order flip")
            order_shared.append(tag)
    require(len(order_shared) == 10, f"shared runs with order checks {len(order_shared)}")

    controls = evidence["controls"]
    require(set(controls) == {"control_bf16", "control_fp32"}, "control set")
    for name, control in controls.items():
        require(control["status"] == "DIAGNOSTIC", f"{name} status")
        require(control["bitwise_equivalence_gate"] is False, f"{name} gate")
        require(control["top1_identity_rows"] == control["rows"] == 6, f"{name} top1 identity")
        require(control["all_deterministic"] is True, f"{name} determinism")
        case_cells = {case["cell"] for case in control["cases"]}
        require(set(control["by_cell"]) == case_cells, f"{name} control cells")
        for cell, entry in control["by_cell"].items():
            matches = [case for case in control["cases"] if case["cell"] == cell]
            require(len(matches) == 1, f"{name} {cell} case count")
            case = matches[0]
            require(entry["k"] == case["k"], f"{name} {cell} k")
            require(entry["dense_wall_s"] == case["dense_wall_s"], f"{name} {cell} dense wall")
            require(entry["shared_wall_s"] == case["shared_wall_s"], f"{name} {cell} shared wall")
            require(entry["dense_peak_gib"] == case["dense_peak_gib"], f"{name} {cell} dense peak")
            require(entry["shared_peak_gib"] == case["shared_peak_gib"], f"{name} {cell} shared peak")
            require(case["top1_identity"] is True, f"{name} {cell} top1")
            require(case["dense_deterministic"] and case["shared_deterministic"], f"{name} determinism")
            require(float(case["dense_wall_s"]) > 0 and float(case["shared_wall_s"]) > 0, f"{name} walls")
            require(float(case["shared_peak_gib"]) > 0 and float(case["dense_peak_gib"]) > 0, f"{name} peaks")

    require(len(evidence["pid_ledger"]) >= 40, "pid ledger length")
    for event in evidence["pid_ledger"]:
        require("gpu" not in event and GPU_UUID_KEY not in event, "gpu fields in ledger")
        for key in ("log", "outdir"):
            value = event.get(key)
            if value:
                require(value.startswith("workspace/"), f"ledger {key} not workspace-relative")

    # Hygiene scan over every public text file.  Forbidden tokens are assembled
    # so this script does not itself export a hostname literal.
    forbidden = ["/" + "home/", "GPU" + "-", "gpu_" + "uuid", "H" + "100"]
    scan = [evidence_path, summary_path, root / "README.md", Path(__file__).resolve()]
    note = repo / "research" / "90-shared-prefix-native-pilot-2026-12-23.md"
    if note.is_file():
        scan.append(note)
    for path in scan:
        text = path.read_text()
        for token in forbidden:
            require(token not in text, f"forbidden public token {token!r} in {path.name}")

    print(
        "VERIFIED 20 runs; 12 choice (2 seeds x 2 budgets x 2 representations x 3 arms), "
        "8 typed; shared order diff 0; controls 6/6 top-1 at bf16 and fp32; "
        "choice/typed accuracy, reverse accuracy, choice NLL/Brier and Score RPS/MAE "
        "recorded recompute deltas <= 1e-12; summary matches evidence; "
        "trainer hash, public hashes and hygiene pass"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
