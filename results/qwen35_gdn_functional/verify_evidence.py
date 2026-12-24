#!/usr/bin/env python3
"""Recompute the Qwen3.5 GDN functional-branch pilot from its artifacts.

Pure standard library.  Verifies:

- registered R5 role hashes and expected row counts;
- the real-model cache evidence (stock cache fails with the in-place
  recurrent-state error; functional state carries a gradient graph);
- gradient-parity arithmetic from stored dot/norm/diff components, including
  the Gram identity ``diff_norm^2 = ||a||^2 + ||b||^2 - 2 dot`` and element /
  tensor counts pinned to the recorded trainable-parameter config;
- every selection/eval accuracy and gold NLL from stored per-item probability
  arrays, per-item identity ``(id, gold, K)`` across arms, and all deltas;
- scaling wall ratios and memory-ratio bounds from stored wall times; with
  ``--private`` the memory ratios are recomputed from the private peak record;
- ``summary.json`` reconciled against ``pilot_public.json`` and every artifact
  SHA-256 listed in the summary.

The artifact hash chain is a self-consistency check of this record; it is not
independent tamper evidence.  ``tests/test_qwen35_gdn_functional_pilot.py``
checks that mutations of the numeric fields are rejected.

Usage:
    python -I results/qwen35_gdn_functional/verify_evidence.py [DIR]
        [--private PRIVATE_JSON]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

TOL = 1e-9
GRAM_TOL = 1e-4
Q_TYPES = ("choice", "noul", "score")
R5_PINS = {
    "train": (
        "af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139",
        27896,
        72,
    ),
    "model_selection": (
        "149fd178d3ec2b4050bd3aba6874bbf9f9f50883ff5cac7f9b52e4d7e8feeb4b",
        6985,
        48,
    ),
    "eval": (
        "25ea167ce6936ff4ea952475ad5475ab16fafb8e590cdf0013d7d6242dd10ed2",
        11229,
        48,
    ),
}
ROLE_DISJOINTNESS = {"all_disjoint": True, "pairs_checked": 3}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(left, right, label):
    if abs(left - right) > TOL * max(1.0, abs(left), abs(right)):
        raise AssertionError(f"{label}: recorded {left} != recomputed {right}")


def probs_metrics(rows, label):
    correct = 0
    nll = 0.0
    ids = []
    for row in rows:
        ident = row["id"]
        assert isinstance(ident, str) and ident, f"{label} bad id"
        ids.append(ident)
        probs = row["probs"]
        gold = row["gold"]
        k = row["K"]
        assert k == len(probs) and k >= 2, f"{label} K/prob mismatch"
        assert 0 <= gold < k, f"{label} gold out of range"
        assert all(p >= 0.0 and math.isfinite(p) for p in probs), f"{label} prob"
        assert abs(sum(probs) - 1.0) < 1e-6, f"{label} probs do not sum to 1"
        prediction = max(range(k), key=probs.__getitem__)
        assert row["prediction"] == prediction, f"{label} prediction mismatch"
        correct += int(prediction == gold)
        nll -= math.log(max(probs[gold], 1e-12))
    assert len(set(ids)) == len(ids), f"{label} duplicate item ids"
    return len(rows), correct / len(rows), nll / len(rows), ids


def check_gradient_stats(stats, label, config):
    for arm in ("dense_batched", "functional_gdn"):
        entry = stats[arm]
        ce = entry["ce"]
        assert len(ce) == config["batch_items"], f"{label} {arm} ce length"
        assert all(math.isfinite(v) for v in ce), f"{label} {arm} ce non-finite"
        ce_mean = sum(ce) / len(ce)
        assert abs(entry["loss"] - ce_mean) <= 1e-6 * max(1.0, abs(ce_mean)), (
            f"{label} {arm} loss vs ce mean: {entry['loss']} != {ce_mean}"
        )
    for group in ("all", "gdn_only", "head"):
        g = stats[group]
        assert g["tensors"] > 0 and g["elements"] > 0, f"{label} {group} empty"
        assert g["nonfinite_tensors"] == 0, f"{label} {group} non-finite"
        assert g["norm_dense"] > 0 and g["norm_functional"] > 0
        assert -1.000001 <= g["cosine"] <= 1.000001
        assert g["relative_l2"] >= 0 and g["diff_norm"] >= 0
        close(
            g["cosine"],
            g["dot"] / math.sqrt(g["norm_dense"] ** 2 * g["norm_functional"] ** 2),
            f"{label} {group} cosine",
        )
        close(
            g["relative_l2"],
            g["diff_norm"] / g["norm_dense"],
            f"{label} {group} relative",
        )
        assert 0 <= g["max_abs_diff"] <= g["diff_norm"] + 1e-12
        assert g["max_abs_diff"] <= g["norm_dense"] + g["norm_functional"] + 1e-12
        rhs = g["norm_dense"] ** 2 + g["norm_functional"] ** 2 - 2.0 * g["dot"]
        lhs = g["diff_norm"] ** 2
        assert abs(lhs - rhs) <= GRAM_TOL * max(1.0, abs(lhs), abs(rhs)), (
            f"{label} {group} Gram identity: {lhs} != {rhs}"
        )
    head = stats["head"]
    assert head["tensors"] == 2, f"{label} head tensors"
    assert head["elements"] == 1025, f"{label} head elements"
    assert stats["all"]["tensors"] == config["trainable_tensors"], f"{label} tensors"
    assert stats["all"]["elements"] == config["trainable_parameters"], f"{label} params"
    assert stats["gdn_only"]["tensors"] < stats["all"]["tensors"]
    assert stats["gdn_only"]["elements"] + head["elements"] <= stats["all"]["elements"]
    dense_loss = stats["dense_batched"]["loss"]
    functional_loss = stats["functional_gdn"]["loss"]
    close(
        stats["loss_abs_diff"], abs(dense_loss - functional_loss), f"{label} loss diff"
    )
    assert stats["gdn_grad_nonzero"] is True


def check_cache(pilot):
    cache = pilot["cache"]
    assert cache["functional_layers"] == {"linear_attention": 18, "full_attention": 6}
    stock = cache["stock_backward"]
    assert stock["status"] == "failed"
    assert stock["type"] == "RuntimeError"
    assert "inplace operation" in stock["error"]
    assert "16, 128, 128" in stock["error"]
    flags = cache["functional_state_grad"]
    assert flags["linear_layers"] == 18
    assert isinstance(flags["layer_index"], int) and 0 <= flags["layer_index"] < 24
    assert flags["layers_with_recurrent_grad"] > 0
    for key in ("recurrent_has_grad_fn", "conv_has_grad_fn"):
        assert flags[key] is True, f"functional cache {key}"


def check_quality(pilot):
    all_ids = set()
    steps = pilot["config"]["steps"]
    for q_type in Q_TYPES:
        cell = pilot["quality"][q_type]
        for arm in ("dense_batched", "functional_gdn"):
            for split in ("selection", "eval"):
                recorded = cell[arm][split]
                n, accuracy, nll, ids = probs_metrics(
                    recorded["per_item"], f"{q_type}/{arm}/{split}"
                )
                assert n == recorded["n"] == 16
                close(recorded["accuracy"], accuracy, f"{q_type}/{arm}/{split} acc")
                close(recorded["mean_gold_nll"], nll, f"{q_type}/{arm}/{split} nll")
            losses = cell[arm]["train_losses"]
            assert len(losses) == steps
            assert all(math.isfinite(v) for v in losses)
        for split in ("selection", "eval"):
            dense_rows = cell["dense_batched"][split]["per_item"]
            functional_rows = cell["functional_gdn"][split]["per_item"]
            dense_ids = [r["id"] for r in dense_rows]
            functional_ids = [r["id"] for r in functional_rows]
            assert dense_ids == functional_ids, f"{q_type}/{split} id order differs"
            dense_keys = [(r["id"], r["gold"], r["K"]) for r in dense_rows]
            functional_keys = [(r["id"], r["gold"], r["K"]) for r in functional_rows]
            assert dense_keys == functional_keys, f"{q_type}/{split} item mismatch"
            for ident in dense_ids:
                assert ident not in all_ids, f"id repeated across splits: {ident}"
                all_ids.add(ident)
            if q_type == "noul":
                assert all(r["K"] == 2 for r in dense_rows), "noul K must be 2"
        deltas = cell["deltas"]
        dense = cell["dense_batched"]
        functional = cell["functional_gdn"]
        close(
            deltas["selection_nll"],
            functional["selection"]["mean_gold_nll"]
            - dense["selection"]["mean_gold_nll"],
            f"{q_type} selection delta",
        )
        close(
            deltas["eval_nll"],
            functional["eval"]["mean_gold_nll"] - dense["eval"]["mean_gold_nll"],
            f"{q_type} eval delta",
        )
        close(
            deltas["eval_accuracy"],
            functional["eval"]["accuracy"] - dense["eval"]["accuracy"],
            f"{q_type} accuracy delta",
        )


def check_scaling(pilot):
    scaling = pilot["scaling"]
    assert set(scaling) == {"2", "4", "8", "32"}
    for key, cell in scaling.items():
        dense = cell["dense_batched"]
        functional = cell["functional_gdn"]
        assert dense["K"] == int(key) == functional["K"]
        assert dense["wall_s"] > 0 and functional["wall_s"] > 0
        assert cell["wall_ratio_dense_over_functional"] > 0
        close(
            cell["wall_ratio_dense_over_functional"],
            dense["wall_s"] / functional["wall_s"],
            f"scaling {key} wall ratio",
        )
        assert 0 < cell["memory_ratio_functional_over_dense"] < 4.0


def check_private(private_path: Path, pilot):
    raw = json.loads(private_path.read_text())
    private = raw.get("private", raw)
    peaks = private.get("scaling_peak_allocated_gib")
    assert isinstance(peaks, dict), "private record lacks scaling_peak_allocated_gib"
    assert set(peaks) == set(pilot["scaling"]), "private scaling keys differ"
    for key, peak_cell in peaks.items():
        dense = peak_cell["dense_batched"]
        functional = peak_cell["functional_gdn"]
        assert dense > 0 and functional > 0
        close(
            pilot["scaling"][key]["memory_ratio_functional_over_dense"],
            functional / dense,
            f"private scaling {key} memory ratio",
        )


def check_summary(summary, pilot, root, *, check_hashes, private_path=None):
    assert "verification" not in summary, "self-attested verification block present"
    assert "no claims" in summary["status"]
    assert summary["model"] == pilot["model"]
    assert summary["data"] == pilot["data"]
    assert summary["config"] == pilot["config"]
    assert summary["role_disjointness"] == pilot["role_disjointness"]
    assert pilot["role_disjointness"] == ROLE_DISJOINTNESS
    assert summary["cache"]["functional_layers"] == pilot["cache"]["functional_layers"]
    assert summary["cache"]["stock_backward"]["status"] == "failed"
    assert summary["cache"]["stock_backward"]["type"] == "RuntimeError"
    assert summary["cache"]["stock_backward"]["has_inplace_error"] is True
    assert (
        summary["cache"]["functional_state_grad"]
        == pilot["cache"]["functional_state_grad"]
    )
    assert set(summary["gradient_parity"]) == {"bf16", "fp32"}
    for tag in ("bf16", "fp32"):
        for q_type in Q_TYPES:
            recorded = summary["gradient_parity"][tag][q_type]
            source = (
                pilot["gradient_parity"]
                if tag == "bf16"
                else pilot["gradient_parity_fp32"]
            )[q_type]
            check_gradient_stats(source, f"{tag}/{q_type}", pilot["config"])
            close(
                recorded["loss_diff"],
                source["loss_abs_diff"],
                f"summary {tag} {q_type} loss",
            )
            for group in ("all", "gdn_only", "head"):
                close(
                    recorded[group]["cosine"],
                    source[group]["cosine"],
                    f"summary {tag} {q_type} {group} cos",
                )
                close(
                    recorded[group]["relative_l2"],
                    source[group]["relative_l2"],
                    f"summary {tag} {q_type} {group} rel",
                )
            assert recorded["gdn_grad_nonzero"] is True
    assert summary["gradient_parity"]["fp32"]["choice"]["gdn_only"]["cosine"] > 0.99

    for q_type in Q_TYPES:
        summary_cell = summary["quality"][q_type]
        pilot_cell = pilot["quality"][q_type]
        for arm in ("dense_batched", "functional_gdn"):
            close(
                summary_cell[arm]["train_loss_first"],
                pilot_cell[arm]["train_losses"][0],
                f"summary {q_type} {arm} first train loss",
            )
            close(
                summary_cell[arm]["train_loss_last"],
                pilot_cell[arm]["train_losses"][-1],
                f"summary {q_type} {arm} last train loss",
            )
            # The summary stores only selection/eval metrics; reconcile them.
            for split in ("selection", "eval"):
                for field in ("n", "accuracy", "mean_gold_nll"):
                    close(
                        summary_cell[arm][split][field],
                        pilot_cell[arm][split][field],
                        f"summary {q_type} {arm} {split} {field}",
                    )
        for key, value in summary_cell["deltas"].items():
            close(value, pilot_cell["deltas"][key], f"summary {q_type} delta {key}")

    for key, cell in summary["scaling"].items():
        source = pilot["scaling"][key]
        close(
            cell["dense_wall_s"],
            source["dense_batched"]["wall_s"],
            f"summary K{key} dense wall",
        )
        close(
            cell["functional_wall_s"],
            source["functional_gdn"]["wall_s"],
            f"summary K{key} functional wall",
        )
        close(
            cell["wall_ratio"],
            source["wall_ratio_dense_over_functional"],
            f"summary K{key} wall ratio",
        )
        close(
            cell["memory_ratio"],
            source["memory_ratio_functional_over_dense"],
            f"summary K{key} memory",
        )

    if private_path is not None:
        check_private(private_path, pilot)

    if not check_hashes:
        return
    repo = Path(__file__).resolve().parents[2]
    paths = {
        "pilot_public.json": root / "pilot_public.json",
        "verify_evidence.py": root / "verify_evidence.py",
        "checks.txt": root / "checks.txt",
        "pilot.py": repo / "experiments/qwen35_gdn_functional/pilot.py",
        "functional_hybrid_cache.py": repo / "model/src/functional_hybrid_cache.py",
        "test_hybrid_functional_cache.py": repo
        / "tests/test_hybrid_functional_cache.py",
        "test_qwen35_gdn_functional_pilot.py": repo
        / "tests/test_qwen35_gdn_functional_pilot.py",
    }
    for name, meta in summary["artifacts"].items():
        path = paths.get(name)
        assert path is not None and path.is_file(), f"artifact {name} missing"
        assert sha256(path) == meta["sha256"], f"artifact {name} hash changed"


def verify(
    root: Path, *, check_hashes: bool = True, private_path: Path | None = None
) -> dict:
    pilot = json.loads((root / "pilot_public.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    assert "verification" not in pilot, "self-attested verification block present"
    assert pilot["model"]["id"] == "Qwen/Qwen3.5-0.8B-Base"
    assert set(pilot["data"]) == set(R5_PINS)
    for role, (pin, rows_total, selected_rows) in R5_PINS.items():
        cell = pilot["data"][role]
        assert cell["sha256"] == pin, f"R5 {role} hash"
        assert cell["rows_total"] == rows_total, f"R5 {role} rows_total"
        assert cell["selected_rows"] == selected_rows, f"R5 {role} selected_rows"
        assert cell["subset_seed"] == 42, f"R5 {role} seed"
    check_cache(pilot)
    for q_type in Q_TYPES:
        check_gradient_stats(
            pilot["gradient_parity"][q_type], f"bf16/{q_type}", pilot["config"]
        )
        check_gradient_stats(
            pilot["gradient_parity_fp32"][q_type], f"fp32/{q_type}", pilot["config"]
        )
    assert pilot["gradient_parity_fp32"]["choice"]["gdn_only"]["cosine"] > 0.99
    check_quality(pilot)
    check_scaling(pilot)
    check_summary(
        summary, pilot, root, check_hashes=check_hashes, private_path=private_path
    )
    return {"q_types": len(Q_TYPES), "scaling_cells": len(pilot["scaling"])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parent))
    parser.add_argument(
        "--private", help="operator-private pilot record for memory check"
    )
    args = parser.parse_args()
    result = verify(
        Path(args.root),
        private_path=Path(args.private) if args.private else None,
    )
    print(
        f"PASS: {result['q_types']} task types, {result['scaling_cells']} scaling cells; "
        "gradients, quality, cache, scaling, summary, and artifact hashes verified"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
