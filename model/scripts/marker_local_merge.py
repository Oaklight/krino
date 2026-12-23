#!/usr/bin/env python3
"""Merge new candidate-end evals with the repaired P0-C baselines.

The baseline arms are read from the repaired P0-C artifacts (or an
independent rerun), never recomputed by the new-arm evaluator.  The merge
requires identical (id, K, gold) triples and then computes the same
order-agreement, flip, TV and paired bootstrap statistics as the combined
evaluator.  If ``--p0c-baseline`` is a directory, its per-item records are
used; if it is a fresh P0-C eval JSON, that file is used for all arms.
"""

from __future__ import annotations

import argparse
import json
import random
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
ALL_ARMS = NEW_ARMS + P0C_ARMS


def softmax(values):
    import math

    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [v / total for v in exps]


def sanitize(value):
    """Replace absolute home paths before committing public evidence."""
    if isinstance(value, str):
        return value.replace("/home/pding", "<host>")
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    return value


def load_p0c(path: Path) -> dict[str, dict[str, dict]]:
    payload = json.loads(path.read_text())
    out = {}
    for k_spec, items in payload["per_item"].items():
        out[k_spec] = {item["id"]: item for item in items}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new", required=True)
    ap.add_argument("--p0c", required=True, help="repaired causal eval dir")
    ap.add_argument(
        "--p0c-isolated",
        default="",
        help="P0-C isolated eval dir (defaults to --p0c)",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    new = json.loads(Path(args.new).read_text())
    seed = new["meta"]["heads"]["local_scalar"]["path"].split("_s")[-1].split(".")[0]
    dist = new["meta"]["distractors"]

    def resolve(value: str) -> Path:
        path = Path(value)
        if path.is_dir():
            path = path / f"eval_s{seed}_{dist}.json"
        return path

    p0c_path = resolve(args.p0c)
    isolated_path = resolve(args.p0c_isolated or args.p0c)
    p0c = json.loads(p0c_path.read_text())
    isolated = json.loads(isolated_path.read_text())
    results = {}
    merged_raw = {}
    for k_spec, new_items in new["per_item"].items():
        base_items = p0c["per_item"][k_spec]
        isolated_items = isolated["per_item"][k_spec]
        if len(new_items) != len(base_items):
            raise SystemExit(f"{k_spec}: item count mismatch")
        by_id = {item["id"]: item for item in base_items}
        isolated_by_id = {item["id"]: item for item in isolated_items}
        if len(by_id) != len(base_items) or len(isolated_by_id) != len(isolated_items):
            raise SystemExit(f"{k_spec}: duplicate baseline ids")
        items = []
        for item in new_items:
            base = by_id.get(item["id"])
            isolated_base = isolated_by_id.get(item["id"])
            if base is None or isolated_base is None:
                raise SystemExit(f"{k_spec}/{item['id']}: missing baseline")
            if int(base["K"]) != int(item["K"]) or int(base["gold"]) != int(
                item["gold"]
            ):
                raise SystemExit(f"{k_spec}/{item['id']}: K/gold mismatch")
            if int(isolated_base["K"]) != int(item["K"]) or int(
                isolated_base["gold"]
            ) != int(item["gold"]):
                raise SystemExit(f"{k_spec}/{item['id']}: isolated K/gold mismatch")
            rec = {"id": item["id"], "K": item["K"], "gold": item["gold"]}
            for arm in NEW_ARMS:
                rec[arm] = int(item[arm])
                if f"{arm}_orders" in item:
                    rec[f"{arm}_orders"] = item[f"{arm}_orders"]
                if f"{arm}_scores" in item:
                    rec[f"{arm}_scores"] = item[f"{arm}_scores"]
            for arm in P0C_ARMS:
                source = (
                    isolated_base
                    if arm.endswith(("isolated_scalar", "isolated_set"))
                    else base
                )
                rec[arm] = int(source[P0C_KEYS[arm]])
            items.append(rec)
        merged_raw[k_spec] = items
        per = {}
        new_metrics = new["metrics"][k_spec]
        p0c_metrics = p0c["metrics"][k_spec]
        isolated_metrics = isolated["metrics"][k_spec]
        for arm in ALL_ARMS:
            correct = sum(int(item[arm] == item["gold"]) for item in items)
            per[arm] = {
                "correct": correct,
                "n": len(items),
                "accuracy": correct / len(items),
            }
            if arm in NEW_ARMS:
                # New arms carry per-order predictions/scores in the merged
                # raw rows, so every order metric is recomputed uniformly.
                agreement = flip = tv_sum = 0.0
                tv_n = 0
                for item in items:
                    orders = item[f"{arm}_orders"]
                    scores = item[f"{arm}_scores"]
                    canonical = orders["canonical"]
                    for other in ("reverse", "random"):
                        agreement += int(orders[other] == canonical)
                        flip += int(orders[other] != canonical)
                        p = [float(v) for v in scores["canonical"]]
                        q = [float(v) for v in scores[other]]
                        p = softmax(p)
                        q = softmax(q)
                        tv_sum += 0.5 * sum(abs(a - b) for a, b in zip(p, q))
                        tv_n += 1
                per[arm]["top1_agreement"] = agreement / max(tv_n, 1)
                per[arm]["flip_rate"] = flip / max(tv_n, 1)
                per[arm]["order_tv"] = tv_sum / max(tv_n, 1)
                source = new_metrics[arm]
                for field in ("nll", "brier", "margin"):
                    if field in source:
                        per[arm][field] = source[field]
            else:
                source = (
                    isolated_metrics
                    if arm.endswith(("isolated_scalar", "isolated_set"))
                    else p0c_metrics
                )
                key = P0C_KEYS[arm]
                for field in (
                    "top1_agreement",
                    "nll",
                    "brier",
                    "margin",
                    "max_logit_diff_mean",
                ):
                    if field in source.get(key, {}):
                        per[arm][field] = source[key][field]
        rng = random.Random(0)
        for i in range(len(ALL_ARMS)):
            for j in range(i + 1, len(ALL_ARMS)):
                a, b = ALL_ARMS[i], ALL_ARMS[j]
                diffs = [
                    int(item[a] == item["gold"]) - int(item[b] == item["gold"])
                    for item in items
                ]
                n = len(diffs)
                obs = sum(diffs) / max(n, 1)
                boots = []
                for _ in range(2000):
                    boots.append(
                        sum(diffs[rng.randrange(n)] for _ in range(n)) / max(n, 1)
                    )
                boots.sort()
                per[f"paired_{a}_minus_{b}"] = {
                    "delta": obs,
                    "ci95": [
                        boots[int(0.025 * len(boots))],
                        boots[int(0.975 * len(boots))],
                    ],
                    "n": n,
                }
        results[k_spec] = per
    meta = {
        **new.get("meta", {}),
        "p0c_baseline": str(p0c_path),
        "p0c_isolated_baseline": str(isolated_path),
        "merge": "id/K/gold matched; P0-C arms are not recomputed",
    }
    payload = {
        "meta": sanitize(meta),
        "metrics": results,
        "per_item": merged_raw,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n")
    print("merged", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
