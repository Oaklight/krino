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
from typing import Any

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
BASE_COMMIT = "1305e70d3549cf4f5307dadf56409f8a4ff099f3"
EXECUTED_PILOT_SHA256 = (
    "9c89fe3bdee6b07abf41973afd64c7737d720fe38790126103abc6a9cbab45f5"
)
EXECUTED_NATIVE_TRAINER_SHA256 = (
    "32163d504a3ec00b7d541ab3c42693097105ba1535b2b874efb6b7a848686d04"
)
EXECUTED_POSITION_BIAS_SHA256 = (
    "655f75df224e2b12f940f298d1d8eaf3853408cbaf6810faa4a483dbe89bd235"
)
ORDER_SEMANTICS = (
    "candidate-local row order with natural-index candidate markers; "
    "scores are remapped from display slots to natural candidate order"
)
LEGACY_PERMUTATION_STATUS = "raw_per_order_scores_unavailable"
SCORE_TOL = 2e-6


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(left, right, label):
    if abs(left - right) > TOL * max(1.0, abs(left), abs(right)):
        raise AssertionError(f"{label}: recorded {left} != recomputed {right}")


def close_scores(left, right, label):
    if abs(left - right) > SCORE_TOL * max(1.0, abs(left), abs(right)):
        raise AssertionError(f"{label}: recorded {left} != recomputed {right}")


def _score_vector(values, label):
    assert isinstance(values, list) and values, f"{label} empty score vector"
    assert all(
        isinstance(value, (int, float)) and math.isfinite(value) for value in values
    ), f"{label} non-finite score"
    return [float(value) for value in values]


def remap_display_scores(display_scores: list[float], order: list[int]) -> list[float]:
    """Independently map raw display-slot scores to natural candidate order."""
    values = _score_vector(display_scores, "display scores")
    assert len(order) == len(values), "score and order lengths differ"
    assert sorted(int(candidate) for candidate in order) == list(range(len(values))), (
        "display_to_natural is not a permutation"
    )
    natural = [0.0] * len(values)
    for slot, candidate in enumerate(order):
        natural[int(candidate)] = values[slot]
    return natural


def _log_softmax(row):
    maximum = max(row)
    normalizer = sum(math.exp(value - maximum) for value in row)
    return [value - maximum - math.log(normalizer) for value in row]


def recompute_order_entry(
    entry: dict[str, Any], lam: float, label: str = "order entry"
) -> dict[str, Any]:
    """Recompute one item's CE, generalized JS and loss from raw scores."""
    gold = int(entry["gold"])
    records: list[dict[str, Any]] = entry["orders"]
    assert isinstance(records, list) and records, f"{label} has no orders"
    natural_rows = []
    order_keys = []
    for index, record in enumerate(records):
        order = [int(candidate) for candidate in record["order"]]
        display = _score_vector(record["display_scores"], f"{label}/{index} display")
        recorded_natural = _score_vector(
            record["natural_scores"], f"{label}/{index} natural"
        )
        natural = remap_display_scores(display, order)
        assert len(natural) == len(recorded_natural), f"{label}/{index} K mismatch"
        for slot, (left, right) in enumerate(zip(natural, recorded_natural)):
            close_scores(left, right, f"{label}/{index} remap[{slot}]")
        natural_rows.append(natural)
        order_keys.append(tuple(order))
    k = len(natural_rows[0])
    assert all(len(row) == k for row in natural_rows), f"{label} inconsistent K"
    assert 0 <= gold < k, f"{label} gold out of range"
    if len(order_keys) > 1:
        assert len(set(order_keys)) == len(order_keys), f"{label} duplicate order"
    log_probs = [_log_softmax(row) for row in natural_rows]
    ce = sum(-value[gold] for value in log_probs) / len(log_probs)
    probs = [[math.exp(value) for value in row] for row in log_probs]
    mean = [sum(row[index] for row in probs) / len(probs) for index in range(k)]
    js = sum(
        sum(
            probability
            * (math.log(max(probability, 1e-12)) - math.log(max(average, 1e-12)))
            for probability, average in zip(row, mean)
        )
        for row in probs
    ) / len(probs)
    loss = ce + float(lam) * js
    close_scores(float(entry["ce"]), ce, f"{label} CE")
    close_scores(float(entry["js"]), js, f"{label} JS")
    close_scores(float(entry["loss"]), loss, f"{label} loss")
    return {"ce": ce, "js": js, "loss": loss, "orders": len(records)}


def check_order_diagnostics(
    diagnostics: list[dict[str, Any]], lam: float, label: str
) -> list[dict[str, Any]]:
    assert isinstance(diagnostics, list) and diagnostics, f"{label} missing diagnostics"
    return [
        recompute_order_entry(entry, lam, f"{label}/{index}")
        for index, entry in enumerate(diagnostics)
    ]


def check_permutation_controls(path: Path):
    payload = json.loads(path.read_text())
    assert payload["schema"] == "krino.qwen35_gdn_functional.permutation_controls/v1"
    lam = float(payload["lam"])
    names = set()
    for case in payload["cases"]:
        name = case["name"]
        assert name not in names, f"duplicate control {name}"
        names.add(name)
        if case["expect"] == "pass":
            result = recompute_order_entry(case["item"], lam, name)
            for field in ("ce", "js", "loss"):
                close_scores(case["expected"][field], result[field], f"{name} {field}")
        else:
            assert case["expect"] == "reject", f"{name} unknown expectation"
            try:
                recompute_order_entry(case["item"], lam, name)
            except AssertionError as error:
                assert case["expected_error"] in str(error), f"{name} wrong rejection"
            else:
                raise AssertionError(f"{name} negative control was accepted")
    assert names == {"nonzero_js", "zero_js_distinct_orders", "duplicate_order"}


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


def check_gradient_stats(stats, label, config, *, require_orders=False):
    legacy_residuals = []
    for arm in ("dense_batched", "functional_gdn"):
        entry = stats[arm]
        ce = entry["ce"]
        assert len(ce) == config["batch_items"], f"{label} {arm} ce length"
        assert all(math.isfinite(v) for v in ce), f"{label} {arm} ce non-finite"
        assert math.isfinite(entry["loss"]), f"{label} {arm} loss non-finite"
        ce_mean = sum(ce) / len(ce)
        if "order_diagnostics" in entry:
            diagnostics = entry["order_diagnostics"]
            assert len(diagnostics) == len(ce), f"{label} {arm} diagnostic count"
            recomputed = check_order_diagnostics(
                diagnostics, config["lam"], f"{label}/{arm}"
            )
            assert len(entry["js"]) == len(ce), f"{label} {arm} js length"
            for index, result in enumerate(recomputed):
                close_scores(ce[index], result["ce"], f"{label} {arm} CE[{index}]")
                close_scores(
                    entry["js"][index], result["js"], f"{label} {arm} JS[{index}]"
                )
            close_scores(
                entry["loss"],
                sum(result["loss"] for result in recomputed) / len(recomputed),
                f"{label} {arm} batch loss",
            )
        else:
            if require_orders:
                raise AssertionError(f"{label} {arm} lacks raw order diagnostics")
            residual = abs(entry["loss"] - ce_mean)
            assert residual <= 1e-6 * max(1.0, abs(ce_mean)), (
                f"{label} {arm} legacy loss/CE residual {residual}"
            )
            legacy_residuals.append(residual)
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
    return max(legacy_residuals, default=0.0)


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


def check_quality(pilot, *, require_orders=False):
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
            if "train_diagnostics" in cell[arm]:
                diagnostics_by_step = cell[arm]["train_diagnostics"]
                assert len(diagnostics_by_step) == steps
                for step, diagnostics in enumerate(diagnostics_by_step):
                    recomputed = check_order_diagnostics(
                        diagnostics,
                        pilot["config"]["lam"],
                        f"{q_type}/{arm}/train[{step}]",
                    )
                    close_scores(
                        losses[step],
                        sum(result["loss"] for result in recomputed) / len(recomputed),
                        f"{q_type}/{arm}/train[{step}] loss",
                    )
            elif require_orders:
                raise AssertionError(f"{q_type}/{arm} lacks train order diagnostics")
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


def check_legacy_review(root: Path, repo: Path, pilot, max_residual: float):
    review_path = root / "permutation_review.json"
    review = json.loads(review_path.read_text())
    assert review["schema"] == "krino.qwen35_gdn_functional.permutation_review/v1"
    assert review["applies_to_schema"] == pilot["schema"]
    assert review["base_commit"] == BASE_COMMIT
    assert review["status"] == LEGACY_PERMUTATION_STATUS
    assert review["claim"] == "no permutation or generalized-JS evidence claim"
    close(
        review["recorded_loss_minus_mean_ce_max_abs"], max_residual, "legacy residual"
    )
    sources = review["executed_sources"]
    assert set(sources) == {
        "pilot.py",
        "train_candidate_local_matched.py",
        "position_bias.py",
    }
    expected = {
        "pilot.py": EXECUTED_PILOT_SHA256,
        "train_candidate_local_matched.py": EXECUTED_NATIVE_TRAINER_SHA256,
        "position_bias.py": EXECUTED_POSITION_BIAS_SHA256,
    }
    for name, meta in sources.items():
        assert meta["sha256"] == expected[name], f"executed source {name} hash"
        path = repo / meta["path"]
        assert path.is_file(), f"executed source {name} missing"
        assert sha256(path) == expected[name], f"executed source {name} content"
    limits = review["summary_evidence_limits"]
    summary = json.loads((root / "summary.json").read_text())
    assert summary["evidence_limits"] == limits


def check_summary(
    summary, pilot, root, *, check_hashes, private_path=None, require_orders=False
):
    assert "verification" not in summary, "self-attested verification block present"
    assert "no claims" in summary["status"]
    assert summary["model"] == pilot["model"]
    assert summary["data"] == pilot["data"]
    assert summary["config"] == pilot["config"]
    assert summary["role_disjointness"] == pilot["role_disjointness"]
    assert pilot["role_disjointness"] == ROLE_DISJOINTNESS
    assert set(summary["quality"]) == set(pilot["quality"])
    assert set(summary["scaling"]) == set(pilot["scaling"])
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
            check_gradient_stats(
                source,
                f"{tag}/{q_type}",
                pilot["config"],
                require_orders=require_orders,
            )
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
        assert set(summary_cell["deltas"]) == set(pilot_cell["deltas"])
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
        "pilot_executed.py": root / "pilot_executed.py",
        "pilot_current.py": repo / "experiments/qwen35_gdn_functional/pilot.py",
        "position_bias_executed.py": root / "position_bias_executed.py",
        "native_trainer_executed.py": repo
        / "results/shared_prefix_native_implementation_32163d50/train_candidate_local_matched.py",
        "permutation_review.json": root / "permutation_review.json",
        "permutation_controls.json": root / "permutation_controls.json",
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
    legacy = pilot["schema"] == "krino.qwen35_gdn_functional.pilot/v1"
    current = pilot["schema"] == "krino.qwen35_gdn_functional.pilot/v2"
    assert legacy or current, f"unsupported pilot schema {pilot['schema']}"
    require_orders = current
    if current:
        assert pilot["order_semantics"] == ORDER_SEMANTICS
    check_cache(pilot)
    residuals = []
    for q_type in Q_TYPES:
        residuals.append(
            check_gradient_stats(
                pilot["gradient_parity"][q_type],
                f"bf16/{q_type}",
                pilot["config"],
                require_orders=require_orders,
            )
        )
        residuals.append(
            check_gradient_stats(
                pilot["gradient_parity_fp32"][q_type],
                f"fp32/{q_type}",
                pilot["config"],
                require_orders=require_orders,
            )
        )
    assert pilot["gradient_parity_fp32"]["choice"]["gdn_only"]["cosine"] > 0.99
    check_quality(pilot, require_orders=require_orders)
    check_scaling(pilot)
    repo = Path(__file__).resolve().parents[2]
    if legacy:
        check_legacy_review(root, repo, pilot, max(residuals))
    check_permutation_controls(root / "permutation_controls.json")
    check_summary(
        summary,
        pilot,
        root,
        check_hashes=check_hashes,
        private_path=private_path,
        require_orders=require_orders,
    )
    return {
        "q_types": len(Q_TYPES),
        "scaling_cells": len(pilot["scaling"]),
        "permutation_status": (
            LEGACY_PERMUTATION_STATUS if legacy else "recomputed_from_raw_scores"
        ),
    }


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
