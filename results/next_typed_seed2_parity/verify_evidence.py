#!/usr/bin/env python3
"""Verify registered second-seed typed and parity evidence.

Raw predictions and checkpoints remain in the private experiment workspace.
This verifies the committed evidence index, not those unavailable files.
Explicit checks remain active under `python -O`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = ROOT / "results" / "next_typed_seed2_parity" / "evidence.json"
SUMMARY_PATH = ROOT / "results" / "next_typed_seed2_parity" / "summary.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    evidence = json.loads(EVIDENCE_PATH.read_text())
    summary = json.loads(SUMMARY_PATH.read_text())
    require(summary["evidence_sha256"] == sha256(EVIDENCE_PATH), "evidence hash")
    require(summary["pr_target"]["base_commit"] == "9be4cca87013cb8c9e825ffb35d064bce05126fc", "PR base")
    require(evidence["pr_target"]["base_commit"] == summary["pr_target"]["base_commit"], "evidence PR base")
    require(evidence["implementation_sha256"] == "7979db9767867ee77805f65937cb5bd51c559302ca4ffeb22c9650db4a5d84c7", "implementation pin")
    require(sha256(ROOT / "model" / "scripts" / "train_candidate_local_matched.py") == evidence["implementation_sha256"], "implementation file hash")
    require(len(evidence["runs"]) == 12, "expected 12 typed runs")
    require(len(evidence["ordinal_recompute"]) == 6, "expected six ordinal artifacts")
    require(len(evidence["parity"]) == 3, "expected three parity artifacts")
    require(evidence["wandb"]["status"] == "unset/unverified", "W&B status")
    require(set(summary["runs"]) == set(evidence["runs"]), "summary run roster")

    for key, run in evidence["runs"].items():
        q_type, arm, seed_text = key.split("_")[0], key.split("_")[1], key.rsplit("_s", 1)[1]
        seed = int(seed_text)
        require(seed in (42, 43), f"{key}: seed")
        require(arm in ("frozen", "lora", "full"), f"{key}: arm")
        require(q_type in ("noul", "score"), f"{key}: type")
        require(run["consistency"] == "PASS", f"{key}: consistency")
        require(run["steps"] == 12 and run["examples"] == 48, f"{key}: steps/examples")
        require(len(run["per_step"]) == 12, f"{key}: per-step count")
        require([row["step"] for row in run["per_step"]] == list(range(1, 13)), f"{key}: step sequence")
        require(sum(row["tokens"] for row in run["per_step"]) == run["tokens"], f"{key}: token sum")
        require(sum(row["examples"] for row in run["per_step"]) == run["examples"], f"{key}: example sum")
        require(all(math.isfinite(row["loss"]) for row in run["per_step"]), f"{key}: finite loss")
        require(all(math.isfinite(row["grad_norm"]) for row in run["per_step"]), f"{key}: finite gradient")
        require(run["role_disjointness"]["all_disjoint"] is True, f"{key}: role overlap")
        require(run["train_subset"]["role"] == "train", f"{key}: train role")
        require(run["selection_subset"]["role"] == "model_selection", f"{key}: selection role")
        require(run["eval_subset"]["role"] == "eval", f"{key}: eval role")
        require(run["train_subset"]["selected_q_type"] == {q_type: 128}, f"{key}: train subset")
        require(run["selection_subset"]["selected_q_type"] == {q_type: 32}, f"{key}: selection subset")
        require(run["eval_subset"]["selected_q_type"] == {q_type: 32}, f"{key}: eval subset")
        expected_k = 2 if q_type == "noul" else 5
        cell = f"{q_type}_native"
        require(set(run["metrics"]) >= {"n"}, f"{key}: metrics present")
        require(run["metrics"]["n"] == 32, f"{key}: eval row count")
        require("prediction_rows" in run, f"{key}: missing raw row count")
        require(run["prediction_rows"] == 32, f"{key}: raw rows")
        require("native_k_by_cell" in run, f"{key}: missing native K evidence")
        require(run["native_k_by_cell"] == {cell: [expected_k]}, f"{key}: native K")

        history = run["selection_history"]
        require([item["step"] for item in history] == [0, 6, 12], f"{key}: selection steps")
        best = min(history, key=lambda item: (item["macro_nll"], item["step"]))
        require(best["step"] == run["selected_step"], f"{key}: selected step")
        require(best["macro_nll"] == run["selected_macro_nll"], f"{key}: selected NLL")
        require(best["checkpoint_sha256"] == run["selected_checkpoint_sha256"], f"{key}: selected checkpoint")
        require(run["selected_checkpoint"].endswith(f"step_{run['selected_step']:06d}.pt"), f"{key}: checkpoint path")

        compact = summary["runs"][key]
        for field in (
            "steps", "tokens", "examples", "wall_s", "peak_gib", "selected_step",
            "selected_macro_nll", "eval_wall_s", "eval_peak_gib",
            "train_result_file_sha256", "train_result_canonical_payload_sha256",
            "eval_result_sha256", "predictions_sha256", "selected_checkpoint_sha256",
            "metrics", "selection_history", "prediction_rows", "native_k_by_cell",
        ):
            require(compact[field] == run[field], f"{key}: summary field {field}")

    for suffix, record in evidence["ordinal_recompute"].items():
        require(record["status"] == "PASS", f"{suffix}: ordinal status")
        require(record["metrics"]["n"] == 32, f"{suffix}: ordinal rows")
        require(len(record["sha256"]) == 64, f"{suffix}: ordinal hash")
        compact = summary["ordinal_recompute"][suffix]
        require(compact["sha256"] == record["sha256"], f"{suffix}: summary ordinal hash")
        require(compact["metrics"] == record["metrics"], f"{suffix}: summary ordinal metrics")

    provenance = evidence["provenance"]
    require(provenance["built_in_parity_command_used"] is False, "producer must be disclosed as custom")
    require(provenance["full_order_reverse_contract_evaluated"] is False, "full order/reverse contract must not be claimed")
    require(provenance["choice_evaluated"] is False, "Choice must not be claimed in parity pilot")
    for driver_name, driver in provenance["drivers"].items():
        driver_path = ROOT / driver["driver_path"]
        require(driver_path.is_file(), f"{driver_name}: missing registered producer")
        require(sha256(driver_path) == driver["registered_driver_sha256"], f"{driver_name}: registered producer hash")
        require(len(driver["driver_sha256"]) == 64, f"{driver_name}: raw producer hash")

    expected_parity_types = {"noul", "score"}
    for name, record in evidence["parity"].items():
        require(record["n_rows"] == 4 and len(record["rows"]) == 4, f"{name}: parity row count")
        require({row["q_type"] for row in record["rows"]} == expected_parity_types, f"{name}: parity task coverage")
        require(sum(row["q_type"] == "noul" for row in record["rows"]) == 2, f"{name}: Noul row count")
        require(sum(row["q_type"] == "score" for row in record["rows"]) == 2, f"{name}: Score row count")
        for row in record["rows"]:
            expected_k = 2 if row["q_type"] == "noul" else 5
            require(row["k"] == expected_k, f"{name}: parity native K for {row['id']}")
            require(row["q_type"] in expected_parity_types, f"{name}: parity q_type")
            require(row["prediction_identity"] is True, f"{name}: top-1 identity for {row['id']}")
            require(math.isfinite(row["max_abs_diff"]) and math.isfinite(row["logit_max_abs_diff"]), f"{name}: finite parity diagnostics")
        coverage = record["contract_coverage"]
        require(coverage["producer"].startswith("custom adapted-forward diagnostic driver"), f"{name}: custom producer disclosure")
        require(coverage["canonical_dense_vs_independent"] is True, f"{name}: canonical coverage")
        require(coverage["reverse_and_order_diagnostics_evaluated"] is False, f"{name}: reverse coverage must be false")
        require(coverage["full_parity_contract_evaluated"] is False, f"{name}: full contract must be false")
        require(coverage["choice_evaluated"] is False, f"{name}: Choice coverage must be false")
        require(coverage["rows_per_type"] == 2, f"{name}: rows per type")
        require("Canonical-only" in coverage["assurance_scope"], f"{name}: assurance scope")
        producer = record["producer"]
        require(sha256(ROOT / producer["driver_path"]) == producer["registered_driver_sha256"], f"{name}: producer binding")
        require(producer["driver_sha256"] == provenance["drivers"][Path(producer["driver_path"]).name]["driver_sha256"], f"{name}: raw producer binding")
        checkpoint_step = record["checkpoint_config"]["step"]
        if checkpoint_step == 0:
            require(record["checkpoint_training_state"].startswith("step-0 initialization"), f"{name}: step-0 label")
            require(record["interpretation_limit"].startswith("Initialization/conversion pilot only"), f"{name}: initialization limit")
        else:
            require(record["checkpoint_training_state"] == f"trained checkpoint at optimizer step {checkpoint_step}", f"{name}: trained checkpoint label")
        run_key = {"noul_lora_bf16": "noul_lora_s43", "noul_lora_explicit_fp32": "noul_lora_s43", "score_full_explicit_fp32": "score_full_s43"}[name]
        run = evidence["runs"][run_key]
        require(record["checkpoint_sha256"] == run["selected_checkpoint_sha256"], f"{name}: checkpoint does not match selected run checkpoint")
        require(record["checkpoint"] == run["selected_checkpoint"], f"{name}: checkpoint path does not match selected run checkpoint")
        require(record["checkpoint_config"]["step"] == run["selected_step"], f"{name}: checkpoint step mismatch")
        require(record["checkpoint_config"]["shared_embedding_initial_sha256"] == record["checkpoint_config"]["shared_embedding_final_sha256"], f"{name}: tied embedding unchanged")
        require(record["role_disjointness"]["all_disjoint"] is True, f"{name}: role exclusion")
        require(record["implementation_sha256"] == evidence["implementation_sha256"], f"{name}: implementation binding")
        reference = evidence["provenance"]["dense_reference_version"]
        reference_path = ROOT / reference["path"]
        require(reference_path.is_file(), f"{name}: missing pinned dense reference")
        require(sha256(reference_path) == reference["sha256"] == record["dense_reference_sha256"], f"{name}: dense reference hash mismatch")
        require(reference["base_commit"] == "48144f753e98ee773776d1d3a48777d553a06ff9", f"{name}: dense reference version")
        require(record["plan"]["sha256"] == run["eval_subset"]["sha256"] and record["plan"]["role"] == "eval", f"{name}: eval plan hash mismatch")
        binding = record["binding_verification"]
        require(binding["checkpoint_run_key"] == run_key, f"{name}: binding run key")
        require(binding["checkpoint_matches_selected_run_checkpoint"] is True, f"{name}: binding checkpoint hash")
        require(binding["checkpoint_path_matches_selected_run_checkpoint"] is True, f"{name}: binding checkpoint path")
        require(binding["dense_reference_path"] == reference["path"], f"{name}: binding reference path")
        require(binding["dense_reference_sha256"] == reference["sha256"], f"{name}: binding reference hash")
        require(binding["dense_reference_matches_registered_snapshot"] is True, f"{name}: binding reference snapshot")
        require(binding["plan_matches_registered_eval_plan"] is True, f"{name}: binding plan")

    bf16 = evidence["parity"]["noul_lora_bf16"]
    require(bf16["status"] == "FAIL" and bf16["dtype"] == "bfloat16", "native bf16 failure must remain visible")
    require(any(row["status"] == "FAIL" for row in bf16["rows"]), "bf16 failing rows")
    for name in ("noul_lora_explicit_fp32", "score_full_explicit_fp32"):
        record = evidence["parity"][name]
        require(record["status"] == "PASS" and record["dtype"] == "float32", f"{name}: fp32 pass")
        require(record["precision_conversion"].startswith("explicit post-load cast"), f"{name}: conversion disclosure")
        require(len(record["rows"]) == 4, f"{name}: parity rows")
        require(all(row["status"] == "PASS" and row["prediction_identity"] for row in record["rows"]), f"{name}: row checks")
        require(all(row["max_abs_diff"] <= record["tolerance"] and row["logit_max_abs_diff"] <= record["tolerance"] for row in record["rows"]), f"{name}: tolerances")
        require(summary["parity"][name]["sha256"] == record["sha256"], f"{name}: summary hash")
    require(summary["parity"]["noul_lora_bf16"]["sha256"] == bf16["sha256"], "bf16 summary hash")
    print("VERIFIED 12 typed runs, 6 ordinal artifacts, and 3 parity artifacts; bf16 FAIL preserved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
