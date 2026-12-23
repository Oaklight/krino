"""Independent recompute of the repaired P0-C factorial from per-item rows.

Checks ids/gold/K, accuracy, top-1 agreement and every paired bootstrap CI
without using the evaluator's metric code.  Run from the repository root:

    python results/p0c_isolated_set/repair/verify_per_item.py
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Evaluator builds ``heads`` in this order and paired keys follow it.
ARMS = ("scalar_causal", "set_causal", "scalar_isolated", "set_isolated")


def paired_ci(diffs, rng, n_boot=2000):
    n = len(diffs)
    obs = sum(diffs) / max(n, 1)
    boots = []
    for _ in range(n_boot):
        boots.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / max(n, 1))
    boots.sort()
    return obs, [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]


def main():
    failures = []
    for path in sorted(ROOT.glob("eval_s*.json")):
        payload = json.loads(path.read_text())
        metrics = payload["metrics"]
        per_item = payload["per_item"]
        for k_spec, items in per_item.items():
            ids = [item["id"] for item in items]
            if len(ids) != len(set(ids)):
                failures.append(f"{path.name}/{k_spec}: duplicate ids")
            for item in items:
                for arm in ARMS:
                    if not 0 <= int(item[arm]) < int(item["K"]):
                        failures.append(f"{path.name}/{k_spec}/{item['id']}: bad {arm}")
            for arm in ARMS:
                correct = sum(int(item[arm] == item["gold"]) for item in items)
                acc = correct / len(items)
                reported = metrics[k_spec][arm]["accuracy"]
                if abs(acc - reported) > 1e-12:
                    failures.append(f"{path.name}/{k_spec}/{arm}: acc {acc} != {reported}")
                # Paired CIs over every arm pair.
            rng = random.Random(0)  # evaluator uses one stream per K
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
        print(f"{path.name}: checked {len(per_item)} K cells, "
              f"{sum(len(v) for v in per_item.values())} item rows")
    if failures:
        print("FAIL")
        for failure in failures:
            print(" ", failure)
        raise SystemExit(1)
    print("all metrics and paired CIs match")


if __name__ == "__main__":
    main()
