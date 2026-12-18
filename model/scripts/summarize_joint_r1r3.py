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


def render(results: dict[str, dict]) -> str:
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
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    print(render(load_results(argv[0])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
