"""Summarise R1-R3 arm results; withhold the accuracy comparison unless every arm is gated clean.

Comparative columns (accuracy, NLL, ECE, order metrics) are printed only when
all arms report ``comparative_conclusions_allowed`` with the same whitelist
digest, the same split manifest and the same budget. Otherwise only functional
columns (trainable size, loss trajectory, checkpoint digest) are shown.

    python -m model.scripts.summarize_joint_r1r3 OUT_ROOT
"""

from __future__ import annotations

import json
import os
import random
import sys


def load_results(root: str) -> dict[str, dict]:
    out = {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, "result.json")
        if os.path.isfile(path):
            with open(path) as f:
                out[name] = json.load(f)
    return out


def comparison_blockers(results: dict[str, dict]) -> list[str]:
    """Reasons the arms may not be compared on accuracy; empty means comparable."""
    if len(results) < 2:
        return ["fewer than two arms"]
    blockers = []
    gates = [r["gate"] for r in results.values()]
    if not all(g["comparative_conclusions_allowed"] for g in gates):
        blockers.append("gate: " + "; ".join(sorted({g["reason"] for g in gates})))
    if len({g.get("whitelist_sha256") for g in gates}) != 1:
        blockers.append("arms used different whitelists")
    if len({(g.get("scope"), g.get("whitelist", {}).get("set_name")) for g in gates}) != 1:
        blockers.append("arms used different evidence scopes or eval sets")
    for key, label in (
        ("data", "split manifests"),
        ("config.budget", "budgets"),
        ("config.train_markers", "marker settings"),
    ):
        vals = set()
        for r in results.values():
            v = r
            for part in key.split("."):
                v = v[part]
            vals.add(json.dumps(v, sort_keys=True))
        if len(vals) != 1:
            blockers.append(f"arms differ in {label}")
    return blockers


PAIRS = (("r2", "r1"), ("r3", "r2"), ("r2_kl", "r2"))


def load_predictions(root: str, arm: str) -> list[dict]:
    with open(os.path.join(root, arm, "eval_predictions.jsonl")) as f:
        return [json.loads(line) for line in f]


def paired_accuracy_diff(a: list[dict], b: list[dict], *, resamples: int = 2000, seed: int = 0) -> dict:
    """Accuracy(a) - accuracy(b) on the same items, with a bootstrap CI over items.

    The interval covers eval-item sampling only. It does not cover training-seed
    variance, which this matrix has not measured.
    """
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("arms were not scored on the same items in the same order")
    ok_a = [max(range(len(r["probs"])), key=r["probs"].__getitem__) == r["gold"] for r in a]
    ok_b = [max(range(len(r["probs"])), key=r["probs"].__getitem__) == r["gold"] for r in b]
    n = len(a)
    d = [int(x) - int(y) for x, y in zip(ok_a, ok_b)]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return {
        "n": n,
        "diff": sum(d) / n,
        "ci95": [boots[int(0.025 * resamples)], boots[int(0.975 * resamples) - 1]],
        "a_only_correct": sum(1 for x in d if x == 1),
        "b_only_correct": sum(1 for x in d if x == -1),
    }


def render(results: dict[str, dict], root: str | None = None) -> str:
    blockers = comparison_blockers(results)
    lines = ["arm      trainable  loss first->last      checkpoint"]
    for name, r in results.items():
        t = r["train"]
        lines.append(
            f"{name:<8} {r['config']['trainable']['total_trainable']:>9}  {t['first_loss']:.4f} -> {t['last_loss']:.4f}   {r['checkpoint_sha256'][:12]}"
        )
    if blockers:
        lines.append("")
        lines.append("ACCURACY COMPARISON WITHHELD: " + " | ".join(blockers))
        return "\n".join(lines)
    gate = next(iter(results.values()))["gate"]
    wl = gate.get("whitelist", {})
    lines += [
        "",
        f"{gate['scope'].upper()}: set={wl.get('set_name')} rows={wl.get('val_rows')} "
        f"cluster_disjoint_from_training={wl.get('cluster_disjoint_from_training')}; "
        "compare arms inside this population only; not a formal P2 result",
        "",
        "arm      acc     chance-corr  nll     ece10   order-avg-acc  flip(rev)",
    ]
    for name, r in results.items():
        m = r["metrics"]
        lines.append(
            f"{name:<8} {m['accuracy']:.4f}  {m['chance_corrected_accuracy']:.4f}      {m['nll']:.4f}  {m['ece_10bin']:.4f}  "
            f"{m['order_averaged_accuracy']:.4f}         {m['order']['reversed']['argmax_flip_rate']:.4f}"
        )
    types = sorted({t for r in results.values() for t in r["metrics"].get("by_type", {})})
    if types:
        lines += ["", "accuracy by corpus type (n, acc, chance):"]
        for name, r in results.items():
            cells = []
            for t in types:
                d = r["metrics"]["by_type"].get(t)
                cells.append(
                    f"{t}: n={d['n']} {d['accuracy']:.4f} (chance {d['chance_accuracy']:.4f})" if d else f"{t}: -"
                )
            lines.append(f"{name:<8} " + "  ".join(cells))
    if root is not None:
        lines += ["", "paired accuracy difference (a - b), 95% bootstrap CI over eval items only; no seed band:"]
        for a, b in PAIRS:
            if a in results and b in results:
                try:
                    p = paired_accuracy_diff(load_predictions(root, a), load_predictions(root, b))
                except (OSError, ValueError) as e:
                    lines.append(f"{a} - {b}: unavailable ({e})")
                    continue
                lines.append(
                    f"{a} - {b}: {p['diff']:+.4f}  [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]  "
                    f"n={p['n']}  only-{a}={p['a_only_correct']} only-{b}={p['b_only_correct']}"
                )
    return "\n".join(lines)


def subset_report(root: str, results: dict[str, dict], whitelist_path: str, sha256: str, set_name: str) -> str:
    """Re-score every arm on the part of its saved predictions that a second pinned whitelist keeps.

    No retraining and no new forward pass: the subset must lie inside the evaluated rows.
    """
    from data.decision_v1_split import load_clean_whitelist

    wl = load_clean_whitelist(whitelist_path, set_name=set_name, expect_sha256=sha256, require_cluster_disjoint=False)
    preds = {a: load_predictions(root, a) for a in results}
    first = next(iter(preds.values()))
    keep = [i for i, r in enumerate(first) if r["id"] in wl.ids]
    lines = [
        "",
        f"SUBSET (second whitelist {wl.sha256[:12]}, set={set_name}, "
        f"cluster_disjoint_from_training={wl.meta.get('cluster_disjoint_from_training')}): "
        f"{len(keep)} of {len(first)} evaluated rows are in it; {len(wl.ids) - len(keep)} whitelist ids were not evaluated "
        "(score rows, token-fit drops, duplicate-candidate rows)",
    ]
    sub = {a: [p[i] for i in keep] for a, p in preds.items()}
    for a, rows in sub.items():
        acc = sum(max(range(len(r["probs"])), key=r["probs"].__getitem__) == r["gold"] for r in rows) / len(rows)
        chance = sum(1 / len(r["probs"]) for r in rows) / len(rows)
        lines.append(f"{a:<8} n={len(rows)} acc={acc:.4f} chance={chance:.4f}")
    for a, b in PAIRS:
        if a in sub and b in sub:
            p = paired_accuracy_diff(sub[a], sub[b])
            lines.append(f"{a} - {b}: {p['diff']:+.4f}  [{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]  n={p['n']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root, extra = (argv[0], argv[1:]) if argv else (None, [])
    if root is None or len(extra) not in (0, 3):
        print(__doc__ + "\nOptional subset: OUT_ROOT WHITELIST SHA256 SET_NAME", file=sys.stderr)
        return 2
    results = load_results(root)
    text = render(results, root)
    if extra and not comparison_blockers(results):
        text += subset_report(root, results, *extra)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
