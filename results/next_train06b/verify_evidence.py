#!/usr/bin/env python3
"""Verify public train06b hashes, native K, selection, and arithmetic.

Raw predictions and checkpoints stay in the private experiment workspace. This
script verifies the committed index and config, not those unavailable files.
Explicit checks remain active under `python -O`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "next_train06b"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    evidence_path = RESULTS / "all_choice_and_typed_evidence.json"
    summary_path = RESULTS / "summary.json"
    config_path = ROOT / "model" / "configs" / "exp_0p6b_candidate_local_matched.json"
    evidence = json.loads(evidence_path.read_text())
    summary = json.loads(summary_path.read_text())
    config = json.loads(config_path.read_text())

    require(summary["evidence_index"]["sha256"] == sha256(evidence_path), "summary evidence hash")
    require(summary["config"]["sha256"] == sha256(config_path), "summary config hash")
    require(config["artifacts"]["evidence_index"]["sha256"] == sha256(evidence_path), "config evidence hash")
    require(config["implementation"]["sha256"] == evidence["implementation_sha256"], "implementation pin")
    require(sha256(ROOT / config["implementation"]["path"]) == evidence["implementation_sha256"], "implementation file hash")
    require(len(evidence["runs"]) == 12, "expected 12 runs")
    require(set(summary["runs"]) == set(evidence["runs"]) == set(config["completed_runs"]), "run roster mismatch")

    for key, run in evidence["runs"].items():
        compact = summary["runs"][key]
        bound = config["completed_runs"][key]
        require(run["consistency"] == "PASS", f"{key}: consistency")
        require(run["steps"] == 12 and run["examples"] == 48, f"{key}: steps/examples")
        require(len(run["per_step"]) == 12, f"{key}: per-step count")
        require([row["step"] for row in run["per_step"]] == list(range(1, 13)), f"{key}: step sequence")
        require(sum(row["tokens"] for row in run["per_step"]) == run["tokens"], f"{key}: token sum")
        require(sum(row["examples"] for row in run["per_step"]) == run["examples"], f"{key}: example sum")
        require(all(math.isfinite(row["loss"]) for row in run["per_step"]), f"{key}: finite loss")
        require(all(math.isfinite(row["grad_norm"]) for row in run["per_step"]), f"{key}: finite gradient")
        require(math.isclose(run["tokens"] / run["wall_s"], run["tokens_per_s"], rel_tol=1e-12), f"{key}: token throughput")
        require(math.isclose(run["examples"] / run["wall_s"], run["examples_per_s"], rel_tol=1e-12), f"{key}: example throughput")
        require(run["role_disjointness"]["all_disjoint"] is True, f"{key}: role overlap")
        require(run["train_subset"]["role"] == "train", f"{key}: train role")
        require(run["selection_subset"]["role"] == "model_selection", f"{key}: selection role")
        require(run["eval_subset"]["role"] == "eval", f"{key}: eval role")

        history = run["selection_history"]
        require([item["step"] for item in history] == [0, 6, 12], f"{key}: selection steps")
        best = min(history, key=lambda item: (item["macro_nll"], item["step"]))
        require(best["step"] == run["selected_step"], f"{key}: selected step")
        require(best["macro_nll"] == run["selected_macro_nll"], f"{key}: selected NLL")
        require(best["checkpoint_sha256"] == run["selected_checkpoint_sha256"], f"{key}: selected checkpoint")

        q_types = run["q_types"]
        require(len(q_types) == 1, f"{key}: expected one type per run")
        q_type = q_types[0]
        require(run["train_subset"]["selected_q_type"] == {q_type: 128}, f"{key}: train subset")
        require(run["selection_subset"]["selected_q_type"] == {q_type: 32}, f"{key}: selection subset")
        require(run["eval_subset"]["selected_q_type"] == {q_type: 32}, f"{key}: eval subset")
        expected_rows = 96 if q_type == "choice" else 32
        require(run["prediction_rows"] == expected_rows, f"{key}: raw prediction count")
        if q_type == "choice":
            require(run["native_k_by_cell"] == {
                "choice_K256_random": [256],
                "choice_K32_random": [32],
                "choice_K4_native": [4],
                "choice_K4_native_subset": [4],
            }, f"{key}: Choice K cells")
        else:
            expected_k = 2 if q_type == "noul" else 5
            cell = f"{q_type}_native"
            require(set(run["metrics_by_cell"]) == {cell}, f"{key}: typed metric cell")
            require(run["native_k_by_cell"] == {cell: [expected_k]}, f"{key}: native K")
            require(run["eval_subset"]["row_q_type"][q_type] >= 32, f"{key}: eval population")
        require(run["model"]["output_embedding_params_frozen"] == 155582464, f"{key}: frozen embedding count")

        for field in (
            "steps", "tokens", "examples", "wall_s", "peak_gib", "selected_step",
            "selected_macro_nll", "eval_wall_s", "eval_peak_gib",
            "train_result_file_sha256", "train_result_canonical_payload_sha256",
            "eval_result_sha256", "predictions_sha256", "selected_checkpoint_sha256",
            "metrics_by_cell",
        ):
            require(compact[field] == run[field], f"{key}: summary field {field}")
        for field in (
            "steps", "tokens", "examples", "selected_step", "selected_macro_nll",
            "train_result_file_sha256", "train_result_canonical_payload_sha256",
            "eval_result_sha256", "predictions_sha256", "selected_checkpoint_sha256",
        ):
            require(bound[field] == run[field], f"{key}: config field {field}")

    choice = [run for run in evidence["runs"].values() if run["q_types"] == ["choice"]]
    typed = [run for run in evidence["runs"].values() if run["q_types"] != ["choice"]]
    require(len(choice) == 6 and len(typed) == 6, "Choice/typed counts")
    require({run["seed"] for run in choice} == {42, 43}, "Choice seeds")
    require({run["seed"] for run in typed} == {43}, "typed seeds")
    require({run["q_types"][0] for run in typed} == {"noul", "score"}, "typed roster")

    score_full = evidence["runs"]["score_full_s43"]
    require(score_full["selected_step"] == 0, "score_full_s43: selected step")
    require(score_full["selected_checkpoint"].endswith("step_000000.pt"), "score_full_s43: checkpoint path")
    require([item["macro_nll"] for item in score_full["selection_history"]] == [
        1.5202648788690567, 1.5944768190383911, 1.600001759827137
    ], "score_full_s43: selection history")
    require(config["launch_gates"]["representation_parity"]["status"] == "PASS", "parity status")
    require(config["launch_gates"]["wandb"]["status"] == "unset/unverified", "W&B status")
    print("VERIFIED 12 runs; public hashes, native K, selection history, and internal arithmetic pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
