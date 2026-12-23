"""Generate matched 0.6B/4B comparisons from corrected raw artifacts.

Requires identical row IDs, gold, K, texts, actual orders, and source content
hashes at every cell. Computes per-item paired scale deltas and deterministic
bootstrap intervals. Does not read older or quarantined artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Sequence


def argmax(values: Sequence[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item_accuracy(item: dict[str, Any], arm: str) -> float:
    orders = [
        name for name in ("canonical", "reverse", "random") if name in item["scores"]
    ]
    return sum(
        int(argmax(item["scores"][order][arm]) == item["gold"]) for order in orders
    ) / len(orders)


def compare_pair(
    small: dict[str, Any], large: dict[str, Any], resamples: int
) -> list[dict[str, Any]]:
    assert small["meta"]["train_rows_sha256"] == large["meta"]["train_rows_sha256"]
    assert small["meta"]["val_rows_sha256"] == large["meta"]["val_rows_sha256"]
    assert small["meta"]["seeds"] == large["meta"]["seeds"] == [42, 43]
    assert small["meta"]["artifact_role"] == large["meta"]["artifact_role"] == "final"
    assert set(small["cells"]) == set(large["cells"]) == {"native", "32", "256"}
    output = []
    for k in ("native", "32", "256"):
        left = small["cells"][k]
        right = large["cells"][k]
        assert left["train_pool_sha256"] == right["train_pool_sha256"]
        assert left["train_pool"] == right["train_pool"]
        for a, b in zip(left["per_item"], right["per_item"], strict=True):
            assert a["id"] == b["id"]
            assert a["gold"] == b["gold"]
            assert a["K"] == b["K"]
            assert a["texts"] == b["texts"]
            assert a["orders"] == b["orders"]
            assert a["source_content_sha256"] == b["source_content_sha256"]
        for seed in ("42", "43"):
            for representation in (
                "marker_local",
                "marker_causal",
                "tree",
                "native_pointwise",
            ):
                arm = (
                    representation
                    if representation == "native_pointwise"
                    else f"{representation}_s{seed}"
                )
                differences = [
                    item_accuracy(b, arm) - item_accuracy(a, arm)
                    for a, b in zip(left["per_item"], right["per_item"], strict=True)
                ]
                n = len(differences)
                rng = random.Random(f"scale-bootstrap:v2:{k}:{seed}:{arm}")
                bootstraps = sorted(
                    sum(differences[rng.randrange(n)] for _ in range(n)) / n
                    for _ in range(resamples)
                )
                output.append(
                    {
                        "K": k,
                        "seed": seed,
                        "arm": arm,
                        "n": n,
                        "accuracy_small": left["metrics_by_seed"][seed][arm][
                            "order_mean_accuracy"
                        ],
                        "accuracy_large": right["metrics_by_seed"][seed][arm][
                            "order_mean_accuracy"
                        ],
                        "delta_large_minus_small": sum(differences) / n,
                        "ci95": [
                            bootstraps[int(0.025 * resamples)],
                            bootstraps[int(0.975 * resamples) - 1],
                        ],
                        "resamples": resamples,
                        "positive_items": sum(value > 0 for value in differences),
                        "negative_items": sum(value < 0 for value in differences),
                        "zero_items": sum(value == 0 for value in differences),
                    }
                )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--small-random", required=True, type=Path)
    parser.add_argument("--small-hard", required=True, type=Path)
    parser.add_argument("--large-random", required=True, type=Path)
    parser.add_argument("--large-hard", required=True, type=Path)
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = {
        "protocol": "corrected matched final artifacts only",
        "comparisons": [],
        "inputs": {},
    }
    for label, small_path, large_path in (
        ("random", args.small_random, args.large_random),
        ("hard", args.small_hard, args.large_hard),
    ):
        small = json.loads(small_path.read_text())
        large = json.loads(large_path.read_text())
        rows = compare_pair(small, large, args.resamples)
        for row in rows:
            row["distractors"] = label
        report["comparisons"].extend(rows)
        report["inputs"][label] = {
            "small": {
                "path": str(small_path),
                "sha256": digest(small_path),
                "model": small["meta"]["model"],
                "revision": small["meta"]["model_revision"],
            },
            "large": {
                "path": str(large_path),
                "sha256": digest(large_path),
                "model": large["meta"]["model"],
                "revision": large["meta"]["model_revision"],
            },
        }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("WROTE", args.out, "comparisons", len(report["comparisons"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
