"""Independent paired-effect recomputation for RQ3 (by seed and by item).

Reads per-item predictions written by the RQ3 runs/evaluations and recomputes
paired accuracy / score-RPS contrasts with item-bootstrap CIs, within each seed
and summarised across seeds. It does not read the summary JSONs or the scripts'
own paired blocks. V2-derived exploratory only.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

READOUTS = ("marker_causal", "panel2")
STRATEGIES = ("frozen_head", "joint", "lora")
TASKS = ("all", "choice", "noul", "score")


def load_preds(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[r["id"]] = r
    return out


def item_metrics(recs: dict[str, dict]) -> dict[str, dict[str, tuple[float, float]]]:
    """Per item id -> {task: (correct_top1, rps)}; rps only defined for score rows."""
    per = defaultdict(dict)
    for iid, r in recs.items():
        k = r["k"]
        sc = r["scores"]
        pred = max(range(k), key=lambda i: sc[i])
        rec = per[iid]
        rec[r["q_type"]] = (float(pred == r["gold"]), float(score_rps(sc, r["gold"])))
    return per


def score_rps(scores: list[float], gold: int) -> float:
    k = len(scores)
    if k < 2:
        return 0.0
    m = max(scores)
    ex = [math.exp(s - m) for s in scores]
    tot = sum(ex)
    p = [e / tot for e in ex]
    cum = 0.0
    total = 0.0
    for i in range(k - 1):
        cum += p[i]
        cdf_gold = 1.0 if i >= gold else 0.0
        total += (cum - cdf_gold) ** 2
    return total / (k - 1)


def paired_block(a: dict[str, dict], b: dict[str, dict], qfilter: str | None) -> dict:
    ids = sorted(set(a) & set(b))
    if qfilter:
        ids = [i for i in ids if a[i]["q_type"] == qfilter and b[i]["q_type"] == qfilter]
    if not ids:
        return {"n": 0}
    ca = np.array([a[i]["correct"] for i in ids], dtype=float)
    cb = np.array([b[i]["correct"] for i in ids], dtype=float)
    d = ca - cb
    rng = np.random.default_rng(0)
    boots = d[rng.integers(0, len(d), size=(4000, len(d)))].mean(axis=1) * 100
    out = {"n": len(ids), "delta_acc_pp": float(100 * d.mean()),
           "delta_acc_ci95_pp": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
           "n_pos_items": int((d > 0).sum()), "n_neg_items": int((d < 0).sum())}
    dis = [i for i in ids if a[i]["q_type"] == "score"]
    if dis:
        da = np.array([a[i]["rps"] for i in dis]) - np.array([b[i]["rps"] for i in dis])
        bs = da[rng.integers(0, len(da), size=(4000, len(da)))].mean(axis=1)
        out["n_score"] = len(dis)
        out["delta_rps"] = float(da.mean())
        out["delta_rps_ci95"] = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    return out


def _correct_recs(recs: dict[str, dict]) -> dict[str, dict]:
    out = {}
    for iid, r in recs.items():
        sc = r["scores"]
        out[iid] = {**r, "correct": float(max(range(r["k"]), key=lambda i: sc[i]) == r["gold"]), "rps": score_rps(sc, r["gold"])}
    return out


def collect_arms(root_plan900: Path, root_ext42: Path, root_ext4344: Path, root_alt: Path) -> dict[str, dict]:
    """Return key -> (dataset, budget, readout, strategy, seed, predictions file)."""
    arms = {}
    for ro in READOUTS:
        for st in STRATEGIES:
            for seed in (42, 43, 44):
                tag = f"{ro}_{st}_s{seed}"
                arms[f"plan_indep|900|{tag}"] = root_plan900 / tag / "eval/predictions.jsonl"
                ext_root = root_ext42 if seed == 42 else root_ext4344
                arms[f"plan_indep|1800|ext1800_{tag}"] = ext_root / tag / "eval/predictions.jsonl"
            for seed in (42, 43, 44):
                tag = f"{ro}_{st}_s{seed}"
                arms[f"alt_val|900|{tag}"] = root_alt / tag / "eval/predictions.jsonl"
                arms[f"alt_val|1800|ext1800_{tag}"] = root_alt / f"ext1800_{tag}" / "eval/predictions.jsonl"
    return {k: v for k, v in arms.items() if v.exists()}


def parse_key(key: str):
    ds, budget, tag = key.split("|")
    core = tag[len("ext1800_"):] if tag.startswith("ext1800_") else tag
    base, seed = core.rsplit("_s", 1)
    ro = "panel2" if base.startswith("panel2_") else "marker_causal"
    st = base[len(ro) + 1:]
    return ds, int(budget), ro, st, int(seed)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan900-root", type=Path, required=True)
    p.add_argument("--ext42-root", type=Path, required=True)
    p.add_argument("--ext4344-root", type=Path, required=True)
    p.add_argument("--alt-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    files = collect_arms(a.plan900_root, a.ext42_root, a.ext4344_root, a.alt_root)
    recs = {k: _correct_recs(load_preds(v)) for k, v in files.items()}
    meta = {k: parse_key(k) for k in recs}
    out = {"schema": "krino.rq3_independent_paired_effects/v1", "scope": "V2-derived exploratory; not calibrated", "arms": {}, "contrasts": []}
    for k, r in recs.items():
        ds, budget, ro, st, seed = meta[k]
        ids = sorted(r)
        acc = float(np.mean([r[i]["correct"] for i in ids]))
        out["arms"][k] = {"dataset": ds, "budget": budget, "readout": ro, "strategy": st, "seed": seed, "n": len(ids), "acc": acc}

    # Strategy contrasts within readout x budget x seed.
    for ds in ("plan_indep", "alt_val"):
        for budget in (900, 1800):
            for ro in READOUTS:
                for seed in (42, 43, 44):
                    for sa, sb in (("joint", "frozen_head"), ("lora", "frozen_head"), ("joint", "lora")):
                        ka = next((k for k, m in meta.items() if m == (ds, budget, ro, sa, seed)), None)
                        kb = next((k for k, m in meta.items() if m == (ds, budget, ro, sb, seed)), None)
                        if ka and kb:
                            for task in TASKS:
                                q = None if task == "all" else task
                                pb = paired_block(recs[ka], recs[kb], q)
                                if pb.get("n"):
                                    out["contrasts"].append({"kind": "strategy", "dataset": ds, "budget": budget, "readout": ro, "seed": seed,
                                                             "a": sa, "b": sb, "task": task, **pb})
        # budget contrast: 1800 vs 900, same arm/seed
        for ro in READOUTS:
            for st in STRATEGIES:
                for seed in (42, 43, 44):
                    ka = next((k for k, m in meta.items() if m == (ds, 1800, ro, st, seed)), None)
                    kb = next((k for k, m in meta.items() if m == (ds, 900, ro, st, seed)), None)
                    if ka and kb:
                        for task in TASKS:
                            q = None if task == "all" else task
                            pb = paired_block(recs[ka], recs[kb], q)
                            if pb.get("n"):
                                out["contrasts"].append({"kind": "budget", "dataset": ds, "readout": ro, "strategy": st, "seed": seed,
                                                         "a": 1800, "b": 900, "task": task, **pb})
    # Across-seed summaries per contrast definition.
    groups = defaultdict(list)
    for c in out["contrasts"]:
        key = (c["kind"], c["dataset"], c.get("budget"), c["readout"], c.get("strategy", ""), str(c["a"]), str(c["b"]), c["task"])
        groups[key].append(c)
    acr = []
    for key, cs in groups.items():
        d = [c["delta_acc_pp"] for c in cs]
        row = {"kind": key[0], "dataset": key[1], "budget": key[2], "readout": key[3], "strategy": key[4] or None, "a": key[5], "b": key[6], "task": key[7],
               "n_seeds": len(cs), "mean_delta_acc_pp": float(np.mean(d)), "sd_delta_acc_pp": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
               "min_delta_acc_pp": float(np.min(d)), "max_delta_acc_pp": float(np.max(d)), "n_seeds_positive": int(sum(x > 0 for x in d)),
               "per_seed": {str(c["seed"]): {"delta_acc_pp": c["delta_acc_pp"], "ci95_pp": c["delta_acc_ci95_pp"], "n": c["n"]} for c in cs}}
        if "delta_rps" in cs[0]:
            rr = [c["delta_rps"] for c in cs]
            row["mean_delta_rps"] = float(np.mean(rr))
            row["sd_delta_rps"] = float(np.std(rr, ddof=1)) if len(rr) > 1 else 0.0
            row["per_seed_rps"] = {str(c["seed"]): {"delta_rps": c["delta_rps"], "ci95": c["delta_rps_ci95"]} for c in cs}
        acr.append(row)
    acr.sort(key=lambda r: (r["kind"], r["dataset"], str(r["budget"]), r["readout"], str(r["strategy"]), str(r["a"]), str(r["b"]), r["task"]))
    out["across_seeds"] = acr
    a.out.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"arms": len(out["arms"]), "contrasts": len(out["contrasts"]), "across_seed_rows": len(acr)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
