#!/usr/bin/env python3
"""Recompute every public Qwen3.5 hybrid pilot claim from its artifacts.

Pure standard library.  Checks:

- ``arch.json`` architecture facts and branch/differentiability observations;
- every per-cell accuracy, NLL, mean-max-probability and parity value in
  ``pilot_public.json``, recomputed from the stored per-item arrays;
- ``summary.json`` against both artifacts, including timing-derived rates and
  the quoted architecture fields;
- SHA-256 of each artifact named in ``summary.json``.

Usage:
    python -I results/qwen35_hybrid_pilot/verify_evidence.py [DIR]
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

TOL = 1e-9
CELLS = {
    "choice:native",
    "choice:4",
    "choice:32",
    "choice:256",
    "noul:native",
    "score:native",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(probs, golds):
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


def parity(dense, branch):
    max_diff = 0.0
    mean_diff = 0.0
    flips = 0
    above = 0
    elements = 0
    for left, right in zip(dense, branch):
        diffs = [abs(a - b) for a, b in zip(left, right)]
        max_diff = max(max_diff, max(diffs))
        mean_diff += sum(diffs)
        elements += len(diffs)
        if max(diffs) > 1e-3:
            above += 1
        if max(range(len(left)), key=left.__getitem__) != max(
            range(len(right)), key=right.__getitem__
        ):
            flips += 1
    return {
        "n": len(dense),
        "max_abs_prob_diff": max_diff,
        "mean_abs_prob_diff": mean_diff / max(elements, 1),
        "argmax_flips": flips,
        "rows_above_1e-3": above,
    }


def close(left, right, label):
    if abs(left - right) > TOL:
        raise AssertionError(f"{label}: recorded {left} != recomputed {right}")


def _check_arch(arch):
    for dtype in ("bfloat16", "float32"):
        section = arch[dtype]
        config = section["config"]
        assert config["num_hidden_layers"] == 24
        assert config["layer_type_counts"] == {
            "full_attention": 6,
            "linear_attention": 18,
        }
        assert config["hidden_size"] == 1024
        assert config["num_attention_heads"] == 8
        assert config["num_key_value_heads"] == 2
        assert config["head_dim"] == 256
        assert config["linear_conv_kernel_dim"] == 4
        assert config["linear_num_key_heads"] == 16
        assert config["linear_num_value_heads"] == 16
        assert config["linear_key_head_dim"] == 128
        assert config["linear_value_head_dim"] == 128
        assert config["mamba_ssm_dtype"] == "float32"
        assert config["rope_parameters"]["partial_rotary_factor"] == 0.25
        layers = section["cache"]["layers"]
        assert len(layers) == 24
        assert (
            sum(l["cache_layer_class"] == "LinearAttentionLayer" for l in layers) == 18
        )
        assert sum(l["cache_layer_class"] == "DynamicLayer" for l in layers) == 6
        measured = section["state_bytes_measured"]
        assert set(measured) == {"96", "512", "2048"}
        assert measured["96"] < measured["512"] < measured["2048"]
        for layer in layers:
            if layer["cache_layer_class"] == "LinearAttentionLayer":
                assert layer["conv_states"]["0"]["shape"] == [1, 6144, 4]
                assert layer["recurrent_states"]["0"]["shape"] == [1, 16, 128, 128]
            else:
                assert layer["keys"]["shape"][:2] == [1, 2]
                assert layer["keys"]["shape"][3] == 256

    for dtype in ("bfloat16", "float32"):
        section = arch[dtype]["position_and_isolation"]
        assert section["cache_hash_unchanged_by_fork"] is True
        assert section["cache_reuse_after_fork"]["bit_equal"] is True
        assert section["dense_vs_branch_max_abs_hidden"] == max(
            section["dense_vs_branch_a"]["max_abs_diff"],
            section["dense_vs_branch_b"]["max_abs_diff"],
        )
        isolation = section["candidate_isolation"]
        assert isolation["swapped_row0_vs_c"]["bit_equal"] is True
        assert isolation["swapped_row1_vs_a"]["bit_equal"] is True
        assert isolation["fork_rows"] == {"conv_rows": 3, "key_rows": 3}
        assert section["branch_reset_positions_vs_dense"]["max_abs_diff"] > 0.05

    diff = arch["float32"]["differentiability"]
    assert diff["dense"]["status"] == "ok"
    assert diff["dense"]["grad_prefix_max"] > 0
    assert diff["dense"]["grad_suffix_max"] > 0
    assert diff["branch"]["status"] == "failed"
    assert "inplace operation" in diff["branch"]["error"]
    assert "[1, 16, 128, 128]" in diff["branch"]["error"]
    assert diff["backbone_param_grad"]["dense"]["status"] == "ok"
    assert diff["backbone_param_grad"]["branch"]["status"] == "failed"


def _check_pilot(pilot, arch):
    assert pilot["model_revision"] == arch["revision"]
    assert pilot["protocol"]["is_hybrid"] is True
    assert pilot["protocol"]["group_size"] == 8
    cells = pilot["cells"]
    assert set(cells) == CELLS
    total = 0
    for name, cell in cells.items():
        rows = cell["per_item"]
        total += len(rows)
        assert len(rows) == cell["n_items"]
        assert cell["skipped"] == 0
        assert cell["K_values"] == sorted({row["K"] for row in rows})
        golds = [row["gold"] for row in rows]
        for row, gold in zip(rows, golds):
            assert 0 <= gold < row["K"]
            assert len(row["probs_dense"]) == row["K"] == len(row["probs_branch"])
        for arm in ("dense", "branch", "shipped"):
            if arm == "shipped" and "shipped" not in cell["qualities"]:
                assert all("probs_shipped" not in row for row in rows)
                continue
            probs = [row[f"probs_{arm}"] for row in rows]
            expected = summarize(probs, golds)
            recorded = cell["qualities"][arm]
            assert recorded["n"] == expected["n"]
            close(recorded["accuracy"], expected["accuracy"], f"{name} {arm} accuracy")
            close(
                recorded["mean_gold_nll"],
                expected["mean_gold_nll"],
                f"{name} {arm} nll",
            )
            close(
                recorded["mean_max_prob"],
                expected["mean_max_prob"],
                f"{name} {arm} max_prob",
            )
        for suffix, arm in (
            ("dense_vs_branch", "branch"),
            ("dense_vs_shipped", "shipped"),
        ):
            if suffix not in cell:
                continue
            measured = parity(
                [row["probs_dense"] for row in rows],
                [row[f"probs_{arm}"] for row in rows],
            )
            recorded = cell[f"parity_{suffix}"]
            assert recorded["n"] == measured["n"]
            close(
                recorded["max_abs_prob_diff"],
                measured["max_abs_prob_diff"],
                f"{name} {suffix} max",
            )
            close(
                recorded["mean_abs_prob_diff"],
                measured["mean_abs_prob_diff"],
                f"{name} {suffix} mean",
            )
            assert recorded["argmax_flips"] == measured["argmax_flips"]
            assert recorded["rows_above_1e-3"] == measured["rows_above_1e-3"]
    return total


def _check_summary(summary, pilot, arch, root, *, check_hashes):
    assert "no claims" in summary["status"]
    assert summary["model"]["revision"] == pilot["model_revision"]
    assert summary["data"] == pilot["data"]
    assert summary["protocol"] == pilot["protocol"]
    assert summary["architecture"]["revision"] == arch["revision"]
    arch_summary = summary["architecture"]
    assert arch_summary["hidden_size"] == arch["bfloat16"]["config"]["hidden_size"]
    assert arch_summary["attention"] == {
        "heads": 8,
        "kv_heads": 2,
        "head_dim": 256,
        "partial_rotary_factor": 0.25,
    }
    assert arch_summary["gdn"] == {
        "conv_kernel_dim": 4,
        "key_heads": 16,
        "value_heads": 16,
        "key_head_dim": 128,
        "value_head_dim": 128,
        "recurrent_dtype": "float32",
    }
    measured = arch["bfloat16"]["state_bytes_measured"]
    assert arch_summary["state_bytes_per_row"] == measured
    branch = arch_summary["branch"]
    assert branch["cache_reuse_after_fork_bit_equal"] is True
    assert branch["cache_hash_unchanged_by_fork"] is True
    assert branch["order_swap_rows_bit_equal"] is True
    close(
        branch["dense_vs_branch_bf16_max_abs_hidden"],
        arch["bfloat16"]["position_and_isolation"]["dense_vs_branch_max_abs_hidden"],
        "summary bf16 max",
    )
    close(
        branch["dense_vs_branch_fp32_max_abs_hidden"],
        arch["float32"]["position_and_isolation"]["dense_vs_branch_max_abs_hidden"],
        "summary fp32 max",
    )
    close(
        branch["reset_positions_vs_dense_bf16_max_abs_hidden"],
        arch["bfloat16"]["position_and_isolation"]["branch_reset_positions_vs_dense"][
            "max_abs_diff"
        ],
        "summary reset max",
    )
    assert branch["differentiable_backbone_branch"].startswith("failed")
    assert branch["differentiable_backbone_dense"] == "ok"

    assert set(summary["cells"]) == CELLS
    for name, entry in summary["cells"].items():
        cell = pilot["cells"][name]
        assert entry["n_items"] == cell["n_items"]
        assert entry["K_values"] == cell["K_values"]
        for arm, value in entry["accuracy"].items():
            close(
                value,
                cell["qualities"][arm]["accuracy"],
                f"summary {name} {arm} accuracy",
            )
        for arm, value in entry["mean_gold_nll"].items():
            close(
                value,
                cell["qualities"][arm]["mean_gold_nll"],
                f"summary {name} {arm} nll",
            )
        for arm, value in entry["wall_s"].items():
            close(value, cell["timing"][arm]["wall_s"], f"summary {name} {arm} wall")
        for arm, value in entry["items_per_s"].items():
            close(
                value,
                cell["n_items"] / cell["timing"][arm]["wall_s"],
                f"summary {name} {arm} items_per_s",
            )
        options = sum(row["K"] for row in cell["per_item"])
        for arm, value in entry["options_per_s"].items():
            close(
                value,
                options / cell["timing"][arm]["wall_s"],
                f"summary {name} {arm} options_per_s",
            )
        close(
            entry["speedup_dense_over_branch"],
            cell["timing"]["dense"]["wall_s"] / cell["timing"]["branch"]["wall_s"],
            f"summary {name} speedup",
        )
        close(
            entry["memory_ratio_branch_over_dense"],
            cell["memory_ratio_branch_over_dense"],
            f"summary {name} memory ratio",
        )
        expected_parity = parity(
            [row["probs_dense"] for row in cell["per_item"]],
            [row["probs_branch"] for row in cell["per_item"]],
        )
        recorded = entry["parity_dense_vs_branch"]
        assert recorded["n"] == expected_parity["n"]
        close(
            recorded["max_abs_prob_diff"],
            expected_parity["max_abs_prob_diff"],
            f"summary {name} parity max",
        )
        close(
            recorded["mean_abs_prob_diff"],
            expected_parity["mean_abs_prob_diff"],
            f"summary {name} parity mean",
        )
        assert recorded["argmax_flips"] == expected_parity["argmax_flips"]
        assert recorded["rows_above_1e-3"] == expected_parity["rows_above_1e-3"]

    if not check_hashes:
        return
    local = {"arch.json", "pilot_public.json", "verify_evidence.py"}
    repo_root = Path(__file__).resolve().parents[2]
    repo_paths = {
        "inspect_arch.py": repo_root
        / "experiments/qwen35_hybrid_pilot/inspect_arch.py",
        "pilot.py": repo_root / "experiments/qwen35_hybrid_pilot/pilot.py",
        "test_qwen35_hybrid_pilot.py": repo_root / "tests/test_qwen35_hybrid_pilot.py",
    }
    for name, meta in summary["artifacts"].items():
        path = root / name if name in local else repo_paths.get(name)
        assert path is not None and path.is_file(), f"artifact {name} is missing"
        assert sha256(path) == meta["sha256"], f"artifact {name} hash changed"


def verify(root: Path, *, check_script_hashes: bool = True) -> dict:
    arch = json.loads((root / "arch.json").read_text())
    pilot = json.loads((root / "pilot_public.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    _check_arch(arch)
    total = _check_pilot(pilot, arch)
    _check_summary(summary, pilot, arch, root, check_hashes=check_script_hashes)
    return {"cells": len(pilot["cells"]), "items": total}


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    result = verify(root)
    print(
        f"PASS: {result['cells']} cells, {result['items']} item entries; "
        "architecture, parity, summary, and artifact hashes verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
