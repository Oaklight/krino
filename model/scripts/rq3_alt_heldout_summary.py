"""Summarize the RQ3 secondary held-out exploratory eval (plan_gold_only_all val, 1500 items).

Reads <root>/<tag>/{eval/summary.json,eval/predictions.jsonl}, where tag is
<readout>_<strategy>_s<seed> or ext1800_<readout>_<strategy>_s<seed>, and writes
per-arm metrics plus paired contrasts. Exploratory only, V2-derived, not calibrated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from model.scripts.rq2_learning_summary import READOUTS, mcnemar
from model.scripts.rq3_learning_full_summary import pooled_acc

SCOPE = "V2-derived exploratory; secondary held-out plan_gold_only_all val (1500 items); not calibrated"


def parse_tag(tag: str) -> dict:
    ext = tag.startswith("ext1800_")
    core = tag[len("ext1800_"):] if ext else tag
    base, seed = core.rsplit("_s", 1)
    for ro in READOUTS:
        if base.startswith(ro + "_"):
            return {"tag": tag, "readout": ro, "strategy": base[len(ro) + 1:], "seed": int(seed), "steps": 1800 if ext else 900}
    raise ValueError(tag)


def _correct(r: dict) -> int:
    return int(max(range(r["k"]), key=lambda i: r["scores"][i]) == r["gold"])


def load_arm(d: Path) -> dict:
    s = json.loads((d / "eval/summary.json").read_text())
    preds = [json.loads(x) for x in (d / "eval/predictions.jsonl").read_text().splitlines() if x.strip()]
    return {"summary": s, "ids": [r["id"] for r in preds], "correct": [_correct(r) for r in preds]}


def summarize(root: Path) -> dict:
    arms = {}
    for p in sorted(root.iterdir()):
        if (p / "eval/summary.json").exists() and (p / "eval/predictions.jsonl").exists():
            arms[p.name] = load_arm(p)
    out = {"scope": SCOPE, "arms": {}, "paired": []}
    ids_ref = None
    for tag, a in arms.items():
        s = a["summary"]; pt = s["per_task"]; meta = parse_tag(tag)
        ids_ref = a["ids"] if ids_ref is None else ids_ref
        out["arms"][tag] = {**meta, "n_items": s["n_items"], "n_primary_items": s["n_primary_items"], "ids_identical": a["ids"] == ids_ref,
                            "acc": pooled_acc(s),
                            "choice_acc": pt["choice"]["acc"], "choice_flip": pt["choice"]["flip_canon_vs_rev"], "choice_ece": pt["choice"]["ece_top1"],
                            "noul_acc": pt["noul"]["acc"], "noul_ece": pt["noul"]["ece_bernoulli"],
                            "score_rps": pt["score"]["rps"], "score_level_mae": pt["score"]["level_mae"], "score_top1_secondary": pt["score"]["top1_level_acc_secondary"]}
    tags = list(arms)
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            pa, pb = parse_tag(tags[i]), parse_tag(tags[j])
            # Only informative pairs: same readout, same seed (strategy contrast, incl. 900 vs 1800 at seed 42).
            if pa["readout"] != pb["readout"] or pa["seed"] != pb["seed"]:
                continue
            a, b = arms[tags[i]], arms[tags[j]]
            if a["ids"] != b["ids"]:
                continue
            diff = np.array([x - y for x, y in zip(a["correct"], b["correct"])], dtype=float)
            mx = mcnemar(a["correct"], b["correct"])
            rng = np.random.default_rng(0)
            boots = diff[rng.integers(0, len(diff), size=(1000, len(diff)))].mean(axis=1) * 100
            ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
            out["paired"].append({"a": tags[i], "b": tags[j], "n": int(len(diff)), "delta_acc_pp": 100 * float(diff.mean()),
                                  "delta_acc_ci95_pp": ci, "mcnemar_p": mx[0]})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(json.dumps(summarize(a.root), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
