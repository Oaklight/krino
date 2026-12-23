"""Derive unique scale comparisons without double-counting native seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def accuracy(item: dict[str, Any], arm: str) -> float:
    orders = [
        name for name in ("canonical", "reverse", "random") if name in item["scores"]
    ]
    return sum(
        int(
            max(
                range(len(item["scores"][order][arm])),
                key=item["scores"][order][arm].__getitem__,
            )
            == item["gold"]
        )
        for order in orders
    ) / len(orders)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.check == args.write:
        parser.error("choose exactly one of --check or --write")
    root = args.root.resolve()
    results = root / "results"
    raw = {
        name: json.loads((results / f"final_{name}.json").read_text())
        for name in ("4b_random", "4b_hard", "06b_random", "06b_hard")
    }
    comparisons = []
    for mode in ("random", "hard"):
        small = raw[f"06b_{mode}"]
        large = raw[f"4b_{mode}"]
        for k in ("native", "32", "256"):
            left = small["cells"][k]["per_item"]
            right = large["cells"][k]["per_item"]
            arms = [
                (f"{representation}_s{seed}", seed)
                for seed in ("42", "43")
                for representation in ("marker_local", "marker_causal", "tree")
            ]
            arms.append(("native_pointwise", "shared"))
            for arm, seed in arms:
                differences = [
                    accuracy(b, arm) - accuracy(a, arm)
                    for a, b in zip(left, right, strict=True)
                ]
                n = len(differences)
                rng = random.Random(f"scale-bootstrap:v2:{k}:{seed}:{arm}")
                bootstraps = sorted(
                    sum(differences[rng.randrange(n)] for _ in range(n)) / n
                    for _ in range(5000)
                )
                metric_seed = "42" if seed == "shared" else seed
                comparisons.append(
                    {
                        "distractors": mode,
                        "K": k,
                        "seed": seed,
                        "arm": arm,
                        "seed_dimension": "shared_native"
                        if seed == "shared"
                        else "trained_head",
                        "n": n,
                        "accuracy_small": sum(accuracy(item, arm) for item in left) / n,
                        "accuracy_large": sum(accuracy(item, arm) for item in right)
                        / n,
                        "delta_large_minus_small": sum(differences) / n,
                        "ci95": [bootstraps[125], bootstraps[4874]],
                        "resamples": 5000,
                        "positive_items": sum(value > 0 for value in differences),
                        "negative_items": sum(value < 0 for value in differences),
                        "zero_items": sum(value == 0 for value in differences),
                        "metric_source_seed": metric_seed,
                    }
                )
    assert len(comparisons) == 42
    assert sum(row["arm"] == "native_pointwise" for row in comparisons) == 6
    output = {
        "schema": "krino.matched_scale_unique_views/v1",
        "status": "PASS",
        "scope": "36 trained-head contrasts plus 6 native comparisons; native scores are shared across seeds and counted once per mode/K.",
        "comparisons": comparisons,
        "trained_head_comparisons": 36,
        "native_comparisons": 6,
        "native_intervals_including_zero": sum(
            row["arm"] == "native_pointwise" and row["ci95"][0] <= 0 <= row["ci95"][1]
            for row in comparisons
        ),
        "trained_intervals_including_zero": sum(
            row["arm"] != "native_pointwise" and row["ci95"][0] <= 0 <= row["ci95"][1]
            for row in comparisons
        ),
        "input_sha256": {name: digest(results / f"final_{name}.json") for name in raw},
    }
    path = results / "final_matched_scale_unique_views.json"
    serialized = json.dumps(output, indent=2) + "\n"
    if args.check:
        assert path.is_file(), (path, "missing unique-view report")
        committed = json.loads(path.read_text())
        assert committed.keys() == output.keys()
        for key, output_value in output.items():
            if key == "comparisons":
                assert len(committed[key]) == len(output_value)
                for actual_row, expected_row in zip(
                    committed[key], output_value, strict=True
                ):
                    assert actual_row.keys() == expected_row.keys()
                    for field, value in expected_row.items():
                        if isinstance(value, float):
                            assert math.isclose(
                                actual_row[field], value, rel_tol=0.0, abs_tol=1e-12
                            ), (field, actual_row[field], value)
                        elif isinstance(value, list) and field == "ci95":
                            assert all(
                                math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)
                                for a, b in zip(actual_row[field], value, strict=True)
                            )
                        else:
                            assert actual_row[field] == value, (
                                field,
                                actual_row[field],
                                value,
                            )
            elif isinstance(output_value, float):
                assert math.isclose(
                    committed[key], output_value, rel_tol=0.0, abs_tol=1e-12
                )
            elif key == "input_sha256":
                assert committed[key] == output_value
            else:
                assert committed[key] == output_value, (
                    key,
                    committed[key],
                    output_value,
                )
    else:
        path.write_text(serialized)
    print("UNIQUE_VIEWS_PASS", len(comparisons))
    print("NATIVE_INTERVALS_INCLUDING_ZERO", output["native_intervals_including_zero"])
    print(
        "TRAINED_INTERVALS_INCLUDING_ZERO", output["trained_intervals_including_zero"]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
