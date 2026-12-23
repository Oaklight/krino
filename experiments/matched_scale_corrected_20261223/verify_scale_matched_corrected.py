"""Independently recompute matched-run metrics from raw per-item JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def softmax(values: Sequence[float]) -> list[float]:
    top = max(values)
    exps = [math.exp(value - top) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_cell(
    cell: dict[str, Any], seeds: Sequence[int], representations: Sequence[str]
) -> dict[str, Any]:
    items = cell["per_item"]
    report = {"items": len(items), "seeds": {}}
    train_pool_hash = cell.get("train_pool_sha256")
    for item in items:
        required = {
            "texts",
            "base_texts",
            "base_gold",
            "added_texts",
            "orders",
            "order_seed",
            "distractor_pool_sha256",
            "source_content_sha256",
        }
        missing = required - set(item)
        assert not missing, (item["id"], "missing input provenance", missing)
        assert item["texts"][: len(item["base_texts"])] == item["base_texts"]
        assert item["texts"][len(item["base_texts"]) :] == item["added_texts"]
        assert item["K"] == len(item["texts"])
        assert len(set(item["texts"])) == item["K"]
        assert 0 <= item["base_gold"] < len(item["base_texts"])
        assert item["gold"] == item["base_gold"]
        assert item["distractor_pool_sha256"] == train_pool_hash
        assert len(item["source_content_sha256"]) == 64
        actual_orders = item["orders"]
        assert set(actual_orders) == set(item["scores"])
        for name, permutation in actual_orders.items():
            assert sorted(permutation) == list(range(item["K"])), (item["id"], name)
        assert len({tuple(order) for order in actual_orders.values()}) == len(
            actual_orders
        )
        for order_name, permutation in actual_orders.items():
            for arm, scores in item["scores"][order_name].items():
                assert len(scores) == item["K"]
        if train_pool_hash is not None:
            # Added texts must be drawn from the registered train pool. The
            # separate provenance file maps hash to exact pool members.
            pool = cell.get("train_pool")
            assert pool is not None, (item["id"], "missing train pool")
            assert set(item["added_texts"]) <= set(pool)
    for seed in seeds:
        arms = [f"{representation}_s{seed}" for representation in representations] + [
            "native_pointwise"
        ]
        expected = cell["metrics_by_seed"][str(seed)]
        for arm in arms:
            orders = [
                name
                for name in ("canonical", "reverse", "random")
                if any(name in item["scores"] for item in items)
            ]
            correct = {order: 0 for order in orders}
            order_counts = {order: 0 for order in orders}
            item_accuracies = []
            item_flip_rates = []
            item_order_tvs = []
            pairs = 0
            for item in items:
                item_orders = [name for name in orders if name in item["scores"]]
                item_correct = []
                if arm == "native_pointwise":
                    independent = item["native_independent_p_yes"]
                    total = sum(independent)
                    assert total > 0.0
                    normalized = [value / total for value in independent]
                    for order in item_orders:
                        assert item["scores"][order][arm] == normalized
                predictions = {}
                distributions = {}
                for order in item_orders:
                    scores = item["scores"][order][arm]
                    assert len(scores) == item["K"]
                    predictions[order] = argmax(scores)
                    distributions[order] = softmax(scores)
                    value = int(predictions[order] == item["gold"])
                    correct[order] += value
                    order_counts[order] += 1
                    item_correct.append(value)
                item_accuracies.append(sum(item_correct) / len(item_correct))
                item_flips = 0
                item_tv_sum = 0.0
                item_pair_count = 0
                for index, left in enumerate(item_orders):
                    for right in item_orders[index + 1 :]:
                        item_pair_count += 1
                        pairs += 1
                        item_flips += int(predictions[left] != predictions[right])
                        item_tv_sum += 0.5 * sum(
                            abs(a - b)
                            for a, b in zip(distributions[left], distributions[right])
                        )
                item_flip_rates.append(item_flips / item_pair_count)
                item_order_tvs.append(item_tv_sum / item_pair_count)
            n = len(items)
            actual = {
                "order_mean_accuracy": sum(item_accuracies) / n,
                "canonical_accuracy_diagnostic": correct["canonical"] / n,
                "flip_rate": sum(item_flip_rates) / n,
                "order_tv": sum(item_order_tvs) / n,
                "pair_count": pairs,
            }
            for key, value in actual.items():
                assert math.isclose(
                    value, expected[arm][key], rel_tol=0.0, abs_tol=1e-12
                ), (seed, arm, key, value, expected[arm][key])
            report["seeds"].setdefault(str(seed), {})[arm] = actual
        # Recompute every paired order-mean contrast and deterministic CI.
        for index, left in enumerate(arms):
            for right in arms[index + 1 :]:
                differences = []
                for item in items:
                    orders = [
                        name
                        for name in ("canonical", "reverse", "random")
                        if name in item["scores"]
                    ]
                    left_mean = sum(
                        int(argmax(item["scores"][order][left]) == item["gold"])
                        for order in orders
                    ) / len(orders)
                    right_mean = sum(
                        int(argmax(item["scores"][order][right]) == item["gold"])
                        for order in orders
                    ) / len(orders)
                    differences.append(left_mean - right_mean)
                n = len(differences)
                rng = random.Random(f"bootstrap:{left}:{right}")
                bootstraps = sorted(
                    sum(differences[rng.randrange(n)] for _ in range(n)) / n
                    for _ in range(2000)
                )
                key = f"paired_{left}_minus_{right}"
                expected_pair = expected[key]
                assert math.isclose(
                    sum(differences) / n,
                    expected_pair["delta_order_mean_accuracy"],
                    abs_tol=1e-12,
                )
                assert math.isclose(
                    bootstraps[50], expected_pair["ci95"][0], rel_tol=0.0, abs_tol=1e-12
                )
                assert math.isclose(
                    bootstraps[1949],
                    expected_pair["ci95"][1],
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
    return report


def verify_native_pair(left: dict[str, Any], right: dict[str, Any]) -> None:
    """Require identical native-K inputs and scores across distractor modes."""
    if "native" not in left["cells"] or "native" not in right["cells"]:
        return
    left_items = left["cells"]["native"]["per_item"]
    right_items = right["cells"]["native"]["per_item"]
    assert [item["id"] for item in left_items] == [item["id"] for item in right_items]
    for a, b in zip(left_items, right_items, strict=True):
        assert a["texts"] == b["texts"], (a["id"], "native texts differ")
        assert a["gold"] == b["gold"]
        assert a["orders"] == b["orders"], (a["id"], "native orders differ")
        assert a["order_seed"] == b["order_seed"]
        for order in a["orders"]:
            for arm in a["scores"][order]:
                assert a["scores"][order][arm] == b["scores"][order][arm], (
                    a["id"],
                    order,
                    arm,
                )


def verify_native_shared_orders(payloads: list[dict[str, Any]]) -> None:
    """Check every cross-mode pair within each model, including four-input runs."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for payload in payloads:
        meta = payload["meta"]
        key = (
            meta["model"],
            meta["model_revision"],
            meta["train_rows_sha256"],
            meta["val_rows_sha256"],
            tuple(meta["seeds"]),
        )
        groups.setdefault(key, []).append(payload)
    for group in groups.values():
        for index, left in enumerate(group):
            for right in group[index + 1 :]:
                if left["meta"]["distractors"] == right["meta"]["distractors"]:
                    continue
                verify_native_pair(left, right)


def source_content_digest(row: dict[str, Any]) -> str:
    payload = {
        "id": row["id"],
        "state": row["state"],
        "instr": row["instr"],
        "texts": row["texts"],
        "gold": row["gold"],
        "cluster": row.get("cluster"),
        "source": row.get("source"),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--source-rows",
        type=Path,
        help="sanitized source train+val rows for content identity checks",
    )
    parser.add_argument(
        "--require-final",
        action="store_true",
        help="reject smoke/limited artifacts and require all expected rows",
    )
    args = parser.parse_args()
    report = {"inputs": [], "verified": True}
    payloads = []
    for path in args.inputs:
        payload = json.loads(path.read_text())
        payloads.append(payload)
        role = payload["meta"].get("artifact_role")
        if args.require_final:
            assert role == "final", (path, "not a final artifact", role)
            assert payload["meta"].get("limit", 0) == 0
            assert payload["meta"]["n_items"] == payload["meta"]["expected_final_rows"]
            assert "smoke" not in path.name
        else:
            assert role in ("smoke", "final")
        seeds = payload["meta"]["seeds"]
        representations = [
            entry["representation"]
            for entry in payload["meta"]["heads"]
            if entry["seed"] == seeds[0]
        ]
        assert len(representations) == 3
        assert len({entry["cache_sha256"] for entry in payload["meta"]["heads"]}) == 3
        assert payload["meta"]["split"] == "val"
        assert payload["meta"]["native_protocol"].startswith("one unpadded forward")
        cells = {
            k: verify_cell(cell, seeds, representations)
            for k, cell in payload["cells"].items()
        }
        report["inputs"].append(
            {"path": str(path), "sha256": digest(path), "cells": cells}
        )
    verify_native_shared_orders(payloads)
    if args.source_rows:
        source_rows = [
            json.loads(line)
            for line in args.source_rows.read_text().splitlines()
            if line.strip()
        ]
        source_by_id = {row["id"]: row for row in source_rows}
        assert len(source_by_id) == len(source_rows)
        for payload in payloads:
            for cell in payload["cells"].values():
                for item in cell["per_item"]:
                    source = source_by_id[item["id"]]
                    assert item["source_content_sha256"] == source_content_digest(
                        source
                    )
                    assert item["base_texts"] == source["texts"]
                    assert item["base_gold"] == source["gold"]
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("VERIFIED", len(report["inputs"]), "artifacts", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
