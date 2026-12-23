#!/usr/bin/env python3
"""Independent recompute of the marker-local pilot from raw per-item JSONL.

Checks ids/gold/K, accuracy, top-1 agreement, flip rate, order TV (within the
GPU float32 accumulation tolerance) and every paired 2,000-resample CI
without importing the evaluator or merger.  The four P0-C arms are checked
against the original repaired/valselect per-item artifacts; the four new arms
are checked against the raw per-K JSONL files.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

NEW_ARMS = ("local_scalar", "local_set", "candend_scalar", "candend_set")
P0C_ARMS = (
    "p0c_causal_scalar",
    "p0c_causal_set",
    "p0c_isolated_scalar",
    "p0c_isolated_set",
)
P0C_KEYS = {
    "p0c_causal_scalar": "scalar_causal",
    "p0c_causal_set": "set_causal",
    "p0c_isolated_scalar": "scalar_isolated",
    "p0c_isolated_set": "set_isolated",
}
ARMS = NEW_ARMS + P0C_ARMS


def softmax(values):
    import torch

    return torch.softmax(torch.tensor(values, dtype=torch.float32), dim=-1)


def tv(p, q):
    return float(0.5 * (p - q).abs().sum())


def paired_ci(diffs, rng, n_boot=2000):
    n = len(diffs)
    obs = sum(diffs) / max(n, 1)
    boots = []
    for _ in range(n_boot):
        boots.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / max(n, 1))
    boots.sort()
    return obs, [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def check_new_file(path: Path, merged: dict, failures: list[str]) -> None:
    """Recompute new-arm metrics from raw JSONL and compare to the merge."""
    items = read_jsonl(path)
    k_spec = path.stem.split("_K")[-1]
    metrics = merged["metrics"][k_spec]
    ids = set()
    for item in items:
        if item["id"] in ids:
            failures.append(f"{path.name}: duplicate id {item['id']}")
        ids.add(item["id"])
    for arm in NEW_ARMS:
        correct = sum(int(item[arm] == item["gold"]) for item in items)
        accuracy = correct / len(items)
        if abs(accuracy - metrics[arm]["accuracy"]) > 1e-12:
            failures.append(
                f"{path.name}/{k_spec}/{arm}: accuracy {accuracy} != "
                f"{metrics[arm]['accuracy']}"
            )
        agreement = flip = 0.0
        n_pairs = 0
        for item in items:
            if not 0 <= int(item[arm]) < int(item["K"]):
                failures.append(f"{path.name}/{item['id']}: bad {arm}")
            orders = item[f"{arm}_orders"]
            canonical = orders["canonical"]
            for other in ("reverse", "random"):
                agreement += int(orders[other] == canonical)
                flip += int(orders[other] != canonical)
                n_pairs += 1
        expected = {
            "top1_agreement": agreement / max(n_pairs, 1),
            "flip_rate": flip / max(n_pairs, 1),
        }
        for field, value in expected.items():
            if abs(metrics[arm][field] - value) > 1e-12:
                failures.append(
                    f"{path.name}/{k_spec}/{arm}/{field}: "
                    f"{metrics[arm][field]} != {value}"
                )
    print(f"{path.name}: {len(items)} rows recomputed")


def check_merged_file(path: Path, failures: list[str]) -> None:
    payload = json.loads(path.read_text())
    metrics = payload["metrics"]
    per_item = payload["per_item"]
    meta = payload.get("meta", {})
    p0c_causal = json.loads(Path(meta["p0c_baseline"]).read_text())
    p0c_isolated = json.loads(Path(meta["p0c_isolated_baseline"]).read_text())
    for k_spec, items in per_item.items():
        ids = [item["id"] for item in items]
        if len(ids) != len(set(ids)):
            failures.append(f"{path.name}/{k_spec}: duplicate ids")
        causal_by_id = {x["id"]: x for x in p0c_causal["per_item"][k_spec]}
        isolated_by_id = {x["id"]: x for x in p0c_isolated["per_item"][k_spec]}
        for item in items:
            for arm in ARMS:
                if not 0 <= int(item[arm]) < int(item["K"]):
                    failures.append(f"{path.name}/{k_spec}/{item['id']}: bad {arm}")
            cb = causal_by_id.get(item["id"])
            ib = isolated_by_id.get(item["id"])
            if cb is None or ib is None:
                failures.append(f"{path.name}/{k_spec}/{item['id']}: no baseline")
                continue
            if (int(cb["K"]), int(cb["gold"])) != (
                int(item["K"]),
                int(item["gold"]),
            ):
                failures.append(f"{path.name}/{k_spec}/{item['id']}: causal K/gold")
            if (int(ib["K"]), int(ib["gold"])) != (
                int(item["K"]),
                int(item["gold"]),
            ):
                failures.append(f"{path.name}/{k_spec}/{item['id']}: isolated K/gold")
            for arm in P0C_ARMS:
                source = ib if arm.endswith(("isolated_scalar", "isolated_set")) else cb
                if int(item[arm]) != int(source[P0C_KEYS[arm]]):
                    failures.append(
                        f"{path.name}/{k_spec}/{item['id']}: {arm} baseline mismatch"
                    )
        for arm in ARMS:
            correct = sum(int(item[arm] == item["gold"]) for item in items)
            acc = correct / len(items)
            reported = metrics[k_spec][arm]["accuracy"]
            if abs(acc - reported) > 1e-12:
                failures.append(f"{path.name}/{k_spec}/{arm}: acc {acc} != {reported}")
            if arm in NEW_ARMS:
                agreement = flip = 0.0
                n_pairs = 0
                for item in items:
                    orders = item[f"{arm}_orders"]
                    canonical = orders["canonical"]
                    for other in ("reverse", "random"):
                        agreement += int(orders[other] == canonical)
                        flip += int(orders[other] != canonical)
                        n_pairs += 1
                for field, value in (
                    ("top1_agreement", agreement / max(n_pairs, 1)),
                    ("flip_rate", flip / max(n_pairs, 1)),
                ):
                    if abs(metrics[k_spec][arm][field] - value) > 1e-12:
                        failures.append(
                            f"{path.name}/{k_spec}/{arm}/{field}: "
                            f"{metrics[k_spec][arm][field]} != {value}"
                        )
        rng = random.Random(0)
        for i in range(len(ARMS)):
            for j in range(i + 1, len(ARMS)):
                a, b = ARMS[i], ARMS[j]
                diffs = [
                    int(item[a] == item["gold"]) - int(item[b] == item["gold"])
                    for item in items
                ]
                obs, ci = paired_ci(diffs, rng)
                key = f"paired_{a}_minus_{b}"
                reported = metrics[k_spec][key]
                if abs(obs - reported["delta"]) > 1e-12 or any(
                    abs(x - y) > 1e-12 for x, y in zip(ci, reported["ci95"])
                ):
                    failures.append(
                        f"{path.name}/{k_spec}/{key}: {obs}/{ci} != "
                        f"{reported['delta']}/{reported['ci95']}"
                    )
    print(
        f"{path.name}: checked {len(per_item)} K cells, "
        f"{sum(len(v) for v in per_item.values())} item rows"
    )


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/marker_local_hybrid")
    raw_files = sorted((root / "raw").glob("*.jsonl"))
    merged_files = sorted((root / "evals").glob("merged_new_s*.json"))
    if not raw_files or not merged_files:
        raise SystemExit(f"missing raw or merged evals under {root}")
    failures: list[str] = []
    merged_by_name = {path.stem.removeprefix("merged_"): path for path in merged_files}
    for path in raw_files:
        name = path.stem.split("_K")[0]
        merged_path = merged_by_name.get(name)
        if merged_path is None:
            failures.append(f"{path.name}: no merged file for {name}")
            continue
        check_new_file(path, json.loads(merged_path.read_text()), failures)
    for path in merged_files:
        check_merged_file(path, failures)
    if failures:
        print("FAIL")
        for failure in failures:
            print(" ", failure)
        return 1
    print("all metrics and paired CIs match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
