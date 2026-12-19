"""Compare paired arms from ``train_panel2_lora`` shard results.

Reads ``<run>/result.json/shard_0.json`` (or a shard file path) per arm and
reports accuracy, ECE, position bias and JevBench order sensitivity, plus
paired bootstrap deltas against a reference arm.  The arms must share one
dev set; the script refuses otherwise.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path


def load(path: Path) -> dict:
    path = Path(path)
    if path.is_dir():
        path = path / "shard_0.json"
    return json.loads(path.read_text())


def ece_from_bins(bins: dict) -> dict:
    """Overall and per-type ECE from ``{"type|K": {decile: [n, correct]}}``."""
    total = err = 0.0
    by_type: dict[str, list[float]] = {}
    for cell, deciles in bins.items():
        q_type = cell.split("|")[0]
        slot = by_type.setdefault(q_type, [0.0, 0.0])
        for decile, (n, correct) in deciles.items():
            conf = (int(decile) + 0.5) / 10
            gap = abs(correct / n - conf) * n if n else 0.0
            total += n
            err += gap
            slot[0] += n
            slot[1] += gap
    out = {"all": err / total if total else None}
    out.update({k: (v[1] / v[0] if v[0] else None) for k, v in by_type.items()})
    return out


def position_bias(counts: dict) -> dict:
    """Gold-slot accuracy spread and predicted-slot skew, per type."""
    out = {}
    for q_type in ("choice", "score"):
        gold = {int(k.rsplit(":", 1)[1]): v for k, v in counts.items()
                if k.startswith(f"goldslot:{q_type}:")}
        pred = {int(k.rsplit(":", 1)[1]): v for k, v in counts.items()
                if k.startswith(f"predslot:{q_type}:")}
        if not gold:
            continue
        accs = [v[0] / v[1] for v in gold.values() if v[1] >= 20]
        n_gold = sum(v[1] for v in gold.values())
        n_pred = sum(v[1] for v in pred.values())
        slots = sorted(set(gold) | set(pred))
        tv = 0.5 * sum(abs(gold.get(s, [0, 0])[1] / n_gold - pred.get(s, [0, 0])[1] / n_pred)
                       for s in slots) if n_gold and n_pred else None
        out[q_type] = {
            "gold_slot_acc_spread": (max(accs) - min(accs)) if accs else None,
            "pred_vs_gold_slot_tv": tv,
        }
    return out


def jevbench_summary(block: dict | None) -> dict | None:
    if not block:
        return None
    items = block.get("items", [])
    by_order = {"natural": [0, 0], "reversed": [0, 0]}
    chosen = {}
    for it in items:
        cell = by_order[it["order"]]
        cell[0] += int(it["correct"])
        cell[1] += 1
        # the chosen option index, so a flip is the same item choosing differently
        chosen.setdefault(it["id"], {})[it["order"]] = it["chosen"]
    pairs = [v for v in chosen.values() if len(v) == 2]
    flips = sum(1 for v in pairs if v["natural"] != v["reversed"])
    nat = by_order["natural"][0] / max(1, by_order["natural"][1])
    rev = by_order["reversed"][0] / max(1, by_order["reversed"][1])
    return {"natural_acc": nat, "reversed_acc": rev, "order_gap": nat - rev,
            "flip_rate": flips / max(1, len(pairs)), "items": len(pairs)}


def summarise(result: dict) -> dict:
    counts = result["val_counts"]
    acc = lambda key: (counts[key][0] / counts[key][1]) if key in counts else None
    return {
        "acc_all": acc("all"),
        "acc_choice": acc("type:choice"),
        "acc_noul": acc("type:noul"),
        "acc_score": acc("type:score"),
        "n": counts["all"][1],
        "ece": ece_from_bins(result.get("ece_bins", {})),
        "position_bias": position_bias(counts),
        "jevbench": jevbench_summary(result.get("jevbench")),
        "steps_run": result.get("steps_run"),
        "loss_mode": result.get("loss_mode"),
        "plan_sha256": result.get("plan_sha256"),
        "teacher_targets_sha256": result.get("teacher_targets_sha256"),
        "epoch_mean_loss": result.get("epoch_mean_loss"),
        "max_memory_gib": result.get("max_memory_gib"),
        "weights_sha256": result.get("weights_sha256"),
    }


def paired_delta(a: dict, b: dict, draws: int = 2000, seed: int = 0) -> dict:
    """Bootstrap of mean(b - a) over val rows, plus per-type deltas."""
    left = {r[0]: r for r in a["val_items"]}
    right = {r[0]: r for r in b["val_items"]}
    if set(left) != set(right):
        raise SystemExit("arms were evaluated on different dev rows")
    ids = sorted(left)
    out = {}
    for name, keep in (("all", lambda r: True), ("choice", lambda r: r[2] == "choice"),
                       ("noul", lambda r: r[2] == "noul"), ("score", lambda r: r[2] == "score")):
        pool = [i for i in ids if keep(left[i])]
        diffs = [right[i][1] - left[i][1] for i in pool]
        rng = random.Random(seed)
        means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(draws))
        out[name] = {"delta_pp": 100 * sum(diffs) / len(diffs),
                     "ci95_pp": [100 * means[int(0.025 * draws)], 100 * means[int(0.975 * draws)]],
                     "n": len(diffs)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True, help="NAME=PATH of the reference arm")
    parser.add_argument("--arm", action="append", default=[], help="NAME=PATH")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    ref_name, _, ref_path = args.reference.partition("=")
    ref = load(Path(ref_path))
    report = {"reference": ref_name, "arms": {ref_name: summarise(ref)}, "paired_vs_reference": {}}
    for spec in args.arm:
        name, _, path = spec.partition("=")
        result = load(Path(path))
        report["arms"][name] = summarise(result)
        report["paired_vs_reference"][name] = paired_delta(ref, result)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
