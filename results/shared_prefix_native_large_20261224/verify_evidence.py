#!/usr/bin/env python3
"""Verify the larger shared-prefix native pilot evidence.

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
    require(evidence["schema"] == "krino.shared_prefix_native_large_evidence/v1", "schema")
    require(summary["schema"] == "krino.shared_prefix_native_large_summary/v1", "summary schema")
    protocol = evidence["protocol"]
    require(protocol["train_per_type"] == 256 and protocol["selection_per_type"] == 64, "protocol rows")
    require(protocol["eval_per_type"] == 64 and protocol["steps"] == 64, "protocol budget")
    require(protocol["selection_split"] == "model_selection", "selection split")
    require(protocol["eval_split_used_for_selection"] is False, "eval used for selection")

    runs = evidence["runs"]
    require(len(runs) == 12, f"run count {len(runs)}")
    tags = [run["tag"] for run in runs]
    require(len(set(tags)) == len(tags), "duplicate run tag")
    representations = {run["representation"] for run in runs}
    require(
        representations
        == {
            "candidate_local_shared_prefix_native_v1",
            "candidate_local_independent_causal_v2",
        },
        "representation coverage",
    )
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
    trainer = repo / "model" / "scripts" / "train_candidate_local_matched.py"
    require(trainer.is_file(), "trainer file for implementation binding")
    require(sha256_file(trainer) == implementation, "trainer hash != evidence implementation")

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
        require(int((run["actual_exposure"] or {}).get("steps", 0)) == 64, f"{tag} steps")
        require(math.isfinite(float(run["selected_macro_nll"])), f"{tag} macro nll")
        require(float(run["examples_per_s"]) > 0, f"{tag} examples/s")
        require(float(run["processed_tokens_per_s"]) > 0, f"{tag} tokens/s")
        require(float(run["peak_gib"]) > 0 and float(run["eval_peak_gib"]) > 0, f"{tag} vram")

        entry = summary_runs[tag]
        for field in ("arm", "seed", "representation", "train_pid", "eval_pid", "selected_step", "predictions_sha256"):
            require(entry[field] == run[field], f"{tag} summary {field}")
        require(close(entry["selected_macro_nll"], run["selected_macro_nll"]), f"{tag} summary nll")
        require(close(entry["examples_per_s"], run["examples_per_s"]), f"{tag} summary ex/s")
        require(entry["recompute_pass"] is True, f"{tag} summary recompute")

        cells = run["metrics_by_cell"]
        require(len(cells) == 4, f"{tag} metric cells {len(cells)}")
        checked = set()
        for check in run["recompute_checks"]:
            cell = check["cell"]
            require(cell in cells and "choice" in cells[cell], f"{tag} metric cell {cell}")
            require(check["n"] > 0 and check["max_abs_delta"] <= TOL, f"{tag} recompute {cell}")
            got = cells[cell]["choice"]
            rec = check["recomputed"]
            require(int(got["n"]) == int(check["n"]), f"{tag} {cell} n")
            require(close(rec["accuracy"], got["acc"]), f"{tag} {cell} acc")
            require(close(rec["accuracy_reverse"], got["acc_reverse"]), f"{tag} {cell} rev")
            require(close(rec["nll"], got["nll_categorical"]), f"{tag} {cell} nll")
            require(close(rec["brier"], got["brier_categorical"]), f"{tag} {cell} brier")
            require(got["flip_canon_vs_rev"] == 0.0 and got["order_tv_mean"] == 0.0, f"{tag} {cell} order")
            checked.add(cell)
        require(checked == set(cells), f"{tag} recompute coverage")
        if run["representation"] == "candidate_local_shared_prefix_native_v1":
            require(run["order_max_abs_score_diff"] == 0.0, f"{tag} shared order diff")
            require(run["items_with_order_prediction_flip"] == 0, f"{tag} shared order flip")
            shared_runs += 1
    require(shared_runs == 6, f"shared runs {shared_runs}")

    for event in evidence["pid_ledger"]:
        require("gpu" not in event and GPU_UUID_KEY not in event, "gpu fields in ledger")
        for key in ("log", "outdir"):
            value = event.get(key)
            if value:
                require(value.startswith("workspace/"), f"ledger {key} not workspace-relative")

    forbidden = ["/" + "home/", "GPU" + "-", "gpu_" + "uuid", "H" + "100"]
    scan = [evidence_path, summary_path, root / "README.md", Path(__file__).resolve()]
    note = repo / "research" / "91-shared-prefix-native-larger-2026-12-24.md"
    if note.is_file():
        scan.append(note)
    for path in scan:
        text = path.read_text()
        for token in forbidden:
            require(token not in text, f"forbidden public token {token!r} in {path.name}")

    print(
        "VERIFIED 12 runs; 3 arms x 2 seeds x 2 representations, 64 steps, "
        "256 train rows/type, 64 selection rows/type, 64 eval rows/type; "
        "shared order diff 0 and no flips; recorded recompute deltas <= 1e-12; "
        "summary matches evidence; trainer hash, public hashes and hygiene pass"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
