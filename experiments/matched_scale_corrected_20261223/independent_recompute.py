"""Independently recompute matched-scale metrics and protected overlap."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

EXPECTED_RAW_SHA256 = {
    "4b_random": "f02d4570aad88b4017da93bf4e725f3e8d1353a97591218a09d08ec1f6caec49",
    "4b_hard": "c4510f93d4584d5c3d26180f67f51a86252820d9e9c87d3d7917e030c6c719f8",
    "06b_random": "ef29f0f8a0c8cb98d86141bf1367841a0e26d7f22bc1390abcb875218e33c425",
    "06b_hard": "9ebc4d0bd5f480226cbbe01a1a40c864f2706108aaccd75c0fe880f16904598f",
}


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


def recompute_comparisons(
    root: Path, payloads: dict[str, Any]
) -> tuple[dict[str, Any], Path]:
    results = root / "results"
    comparison_path = results / "final_matched_scale_comparison.json"
    report = json.loads(comparison_path.read_text())
    expected = {
        (row["distractors"], row["K"], str(row["seed"]), row["arm"]): row
        for row in report["comparisons"]
    }
    assert len(expected) == 48
    checks = []
    for mode in ("random", "hard"):
        small = payloads[f"06b_{mode}"]
        large = payloads[f"4b_{mode}"]
        assert small["meta"]["train_rows_sha256"] == large["meta"]["train_rows_sha256"]
        assert small["meta"]["val_rows_sha256"] == large["meta"]["val_rows_sha256"]
        for k in ("native", "32", "256"):
            left = small["cells"][k]
            right = large["cells"][k]
            assert len(left["per_item"]) == len(right["per_item"]) == 46
            assert left["train_pool_sha256"] == right["train_pool_sha256"]
            assert left["train_pool"] == right["train_pool"]
            for a, b in zip(left["per_item"], right["per_item"], strict=True):
                assert (
                    a["id"],
                    a["gold"],
                    a["K"],
                    a["texts"],
                    a["orders"],
                    a["source_content_sha256"],
                ) == (
                    b["id"],
                    b["gold"],
                    b["K"],
                    b["texts"],
                    b["orders"],
                    b["source_content_sha256"],
                )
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
                        accuracy(b, arm) - accuracy(a, arm)
                        for a, b in zip(
                            left["per_item"], right["per_item"], strict=True
                        )
                    ]
                    n = len(differences)
                    rng = random.Random(f"scale-bootstrap:v2:{k}:{seed}:{arm}")
                    bootstraps = sorted(
                        sum(differences[rng.randrange(n)] for _ in range(n)) / n
                        for _ in range(5000)
                    )
                    actual = expected[(mode, k, seed, arm)]
                    values = {
                        "accuracy_small": sum(
                            accuracy(item, arm) for item in left["per_item"]
                        )
                        / n,
                        "accuracy_large": sum(
                            accuracy(item, arm) for item in right["per_item"]
                        )
                        / n,
                        "delta_large_minus_small": sum(differences) / n,
                        "ci95": [bootstraps[125], bootstraps[4874]],
                        "positive_items": sum(value > 0 for value in differences),
                        "negative_items": sum(value < 0 for value in differences),
                        "zero_items": sum(value == 0 for value in differences),
                    }
                    for field, value in values.items():
                        if isinstance(value, list):
                            assert len(value) == len(actual[field])
                            assert all(
                                math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12)
                                for left, right in zip(
                                    value, actual[field], strict=True
                                )
                            ), (mode, k, seed, arm, field, value, actual[field])
                        elif isinstance(value, float):
                            assert math.isclose(
                                value, actual[field], rel_tol=0.0, abs_tol=1e-12
                            ), (mode, k, seed, arm, field, value, actual[field])
                        else:
                            assert value == actual[field]
                    assert actual["n"] == n and actual["resamples"] == 5000
                    checks.append(
                        {
                            "distractors": mode,
                            "K": k,
                            "seed": seed,
                            "arm": arm,
                            "status": "PASS",
                        }
                    )
    output = {
        "schema": "krino.matched_scale_independent_recompute/v1",
        "status": "PASS",
        "method": "Separate raw-JSON implementation; no import of compare_matched_scales.py",
        "comparisons_checked": len(checks),
        "resamples": 5000,
        "inputs": {
            name: {
                "path": f"experiments/matched_scale_corrected_20261223/results/final_{name}.json",
                "sha256": EXPECTED_RAW_SHA256[name],
            }
            for name in EXPECTED_RAW_SHA256
        },
        "comparison_path": "experiments/matched_scale_corrected_20261223/results/final_matched_scale_comparison.json",
        "comparison_sha256": digest(comparison_path),
        "checks": checks,
    }
    path = results / "final_matched_scale_independent_recompute.json"
    return output, path


def recompute_protected_overlap(
    root: Path, payloads: dict[str, Any], source_rows: list[dict[str, Any]]
) -> tuple[dict[str, Any], Path]:
    results = root / "results"
    manifest_path = root / "data" / "source_identity_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    test_ids = {
        key for key, value in manifest["rows"].items() if value["split_label"] == "test"
    }
    test_hashes = {
        value["source_content_sha256"]
        for value in manifest["rows"].values()
        if value["split_label"] == "test"
    }
    assert len(test_ids) == len(test_hashes) == 139
    artifacts = []
    for name, expected_sha256 in EXPECTED_RAW_SHA256.items():
        payload = payloads[name]
        path = results / f"final_{name}.json"
        source_ids = {
            item["id"]
            for cell in payload["cells"].values()
            for item in cell["per_item"]
        }
        assert len(source_ids) == 46 and not source_ids & test_ids
        cells = {}
        for k, cell in payload["cells"].items():
            ids = {item["id"] for item in cell["per_item"]}
            hashes = {item["source_content_sha256"] for item in cell["per_item"]}
            id_overlap = sorted(ids & test_ids)
            content_overlap = sorted(hashes & test_hashes)
            assert not id_overlap and not content_overlap
            cells[k] = {
                "items": len(cell["per_item"]),
                "test_id_overlap": id_overlap,
                "test_content_overlap_count": len(content_overlap),
            }
        artifacts.append(
            {
                "artifact": path.name,
                "path": f"experiments/matched_scale_corrected_20261223/results/{path.name}",
                "sha256": expected_sha256,
                "unique_source_ids": len(source_ids),
                "test_id_overlap": [],
                "test_content_overlap_count": 0,
                "cells": cells,
                "status": "PASS",
            }
        )
    test_gold = {
        row["texts"][row["gold"]] for row in source_rows if row["split"] == "test"
    }
    test_options = {
        text for row in source_rows if row["split"] == "test" for text in row["texts"]
    }
    assert len(source_rows) == 448
    assert len(test_gold) <= 139
    for artifact, name in zip(artifacts, EXPECTED_RAW_SHA256, strict=True):
        payload = payloads[name]
        for k, cell in payload["cells"].items():
            added = {text for item in cell["per_item"] for text in item["added_texts"]}
            gold_overlap = sorted(added & test_gold)
            option_overlap = sorted(added & test_options)
            artifact["cells"][k]["protected_gold_text_overlap_count"] = len(
                gold_overlap
            )
            artifact["cells"][k]["protected_gold_text_overlap"] = gold_overlap
            artifact["cells"][k]["protected_any_option_text_overlap_count"] = len(
                option_overlap
            )
            artifact["cells"][k]["scope"] = (
                "whole-row ID/content separation PASS; candidate-text overlap reported separately, not a leakage-free claim"
            )
    output = {
        "schema": "krino.matched_scale_protected_overlap_independent/v2",
        "status": "PASS_WITH_CANDIDATE_TEXT_OVERLAP_DISCLOSED",
        "scope": "Whole-row ID/content separation passes. Expanded distractors can repeat protected-test answer strings; no candidate-level separation or contamination-free claim.",
        "manifest_path": "experiments/matched_scale_corrected_20261223/data/source_identity_manifest.json",
        "manifest_sha256": digest(manifest_path),
        "source_rows_path": "results/p0c_isolated_set/rows_split4.jsonl",
        "source_rows_sha256": "5bf8ed0ddb015e4d8ca9ae4a8e29be59ef0b8b3987e42a0f442b583e591842ce",
        "test_rows": len(test_ids),
        "artifacts": artifacts,
    }
    path = results / "final_protected_overlap_independent.verify.json"
    return output, path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare without writing; fail on missing or stale reports",
    )
    parser.add_argument(
        "--write", action="store_true", help="explicitly regenerate derived reports"
    )
    args = parser.parse_args()
    if args.check == args.write:
        parser.error("choose exactly one of --check or --write")
    root = args.root.resolve()
    repository = root.parents[1]
    results = root / "results"
    payloads = {}
    for name, expected in EXPECTED_RAW_SHA256.items():
        path = results / f"final_{name}.json"
        assert digest(path) == expected, (path, "raw artifact hash mismatch")
        payloads[name] = json.loads(path.read_text())
    source_path = repository / "results" / "p0c_isolated_set" / "rows_split4.jsonl"
    assert (
        digest(source_path)
        == "5bf8ed0ddb015e4d8ca9ae4a8e29be59ef0b8b3987e42a0f442b583e591842ce"
    )
    source_rows = [
        json.loads(line)
        for line in source_path.read_text().splitlines()
        if line.strip()
    ]
    outputs = [
        recompute_comparisons(root, payloads),
        recompute_protected_overlap(root, payloads, source_rows),
    ]
    for output, path in outputs:
        serialized = json.dumps(output, indent=2) + "\n"
        if args.check:
            assert path.is_file(), (path, "missing derived report")
            assert path.read_text() == serialized, (path, "stale derived report")
        else:
            path.write_text(serialized)
    print("INDEPENDENT_RECOMPUTE_PASS", outputs[0][0]["comparisons_checked"])
    print(
        "PROTECTED_OVERLAP_PASS_WITH_CANDIDATE_DISCLOSURE",
        len(outputs[1][0]["artifacts"]),
    )
    print("MODE", "check" if args.check else "write")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
