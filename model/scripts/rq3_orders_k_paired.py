"""Paired cross-K / multi-order contrasts for the RQ3 36-checkpoint evaluation.

Recomputes item-level paired differences (same eval items) for order accuracy,
order variability and cross-K invariance between arms, with item-bootstrap CIs,
per seed and summarised across seeds. V2-derived exploratory only.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from model.scripts.rq3_orders_k_analysis import ORDER_NAMES, load_order, rps, softmax, tv

STRATEGIES = ("frozen_head", "joint", "lora")


def parse_tag(tag: str) -> dict:
    ext = tag.startswith("ext1800_")
    core = tag[len("ext1800_"):] if ext else tag
    base, seed = core.rsplit("_s", 1)
    ro = "panel2" if base.startswith("panel2_") else "marker_causal"
    st = base[len(ro) + 1:]
    return {"tag": tag, "readout": ro, "strategy": st, "seed": int(seed), "budget": 1800 if ext else 900}


def arm_items(arm_dir: Path) -> dict:
    """Per-item metrics keyed by item id for one evaluated checkpoint."""
    orders = {}
    for o in ORDER_NAMES:
        p = arm_dir / f"predictions.{o}.jsonl"
        if p.exists():
            orders[o] = {r["id"]: r for r in load_order(p)}
    base = next(iter(orders.values()))
    primary = [i for i, r in base.items() if not r.get("dup_option_text")]
    names = [o for o in ORDER_NAMES if o in orders]
    out = {"items": {}, "cross_k": defaultdict(dict)}
    for i in primary:
        gold = base[i]["gold"]
        corr = {o: float(int(np.argmax(orders[o][i]["scores"])) == gold) for o in names}
        preds = {o: int(np.argmax(orders[o][i]["scores"])) for o in names}
        probs = {o: softmax(orders[o][i]["scores"]) for o in names}
        tvs = [tv(probs[names[a]], probs[names[b]]) for a in range(len(names)) for b in range(a + 1, len(names))]
        out["items"][i] = {
            "q_type": base[i]["q_type"],
            "order_acc_mean": float(np.mean(list(corr.values()))),
            "order_agreement": float(len(set(preds.values())) == 1),
            "order_tv_mean": float(np.mean(tvs)) if tvs else 0.0,
            "canonical_acc": corr.get("canonical", 0.0),
            "canonical_rps": rps(orders["canonical"][i]["scores"], gold) if "canonical" in orders else None,
        }
    ck = arm_dir / "cross_k.jsonl"
    if ck.exists() and "canonical" in orders:
        for line in ck.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            full = softmax(orders["canonical"][r["id"]]["scores"])
            fr = [full[j] for j in r["indices"]]
            s = sum(fr)
            fr = [v / s for v in fr]
            sub = softmax(r["scores"])
            out["cross_k"][r["id"]][str(r["k_sub"])] = {
                "tv": tv(fr, sub), "acc_subset": float(np.argmax(r["scores"]) == r["gold_in_subset"]),
                "acc_full_restricted": float(np.argmax(fr) == r["gold_in_subset"]),
            }
    return out


def boot_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    b = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def paired(a: dict, b: dict, ids: list[str], key: str, scale: float = 1.0) -> dict:
    x = np.array([a["items"][i][key] for i in ids], dtype=float)
    y = np.array([b["items"][i][key] for i in ids], dtype=float)
    d = (x - y) * scale
    return {"n": len(ids), "delta": float(d.mean()), "ci95": boot_ci(d), "n_pos_items": int((d > 0).sum()), "n_neg_items": int((d < 0).sum())}


def paired_ck(a: dict, b: dict, ids: list[str], k_sub: str, key: str) -> dict:
    xs, ys = [], []
    for i in ids:
        ra = a["cross_k"].get(i, {}).get(k_sub)
        rb = b["cross_k"].get(i, {}).get(k_sub)
        if ra is None or rb is None:
            continue
        xs.append(ra[key]); ys.append(rb[key])
    if not xs:
        return {"n": 0}
    d = np.array(xs) - np.array(ys)
    return {"n": len(d), "delta": float(d.mean()), "ci95": boot_ci(d)}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    arms = {}
    for d in sorted(a.root.iterdir()):
        if (d / "meta.json").exists():
            arms[d.name] = arm_items(d)
    meta = {t: parse_tag(t) for t in arms}
    contrasts = []
    for seed in (42, 43, 44):
        for budget in (900, 1800):
            for ro in ("marker_causal", "panel2"):
                def tag_of(st):
                    t = f"{ro}_{st}_s{seed}"
                    return f"ext1800_{t}" if budget == 1800 else t
                for sa, sb in (("joint", "frozen_head"), ("lora", "frozen_head"), ("joint", "lora")):
                    ta, tb = tag_of(sa), tag_of(sb)
                    if ta not in arms or tb not in arms:
                        continue
                    ids = sorted(set(arms[ta]["items"]) & set(arms[tb]["items"]))
                    for key, scale in (("order_acc_mean", 100.0), ("order_tv_mean", 1.0), ("order_agreement", 100.0), ("canonical_acc", 100.0)):
                        pb = paired(arms[ta], arms[tb], ids, key, scale)
                        contrasts.append({"kind": "strategy", "budget": budget, "readout": ro, "seed": seed, "a": sa, "b": sb, "metric": key, **pb})
                    for k_sub in ("2", "3", "4"):
                        for key in ("tv", "acc_subset", "acc_full_restricted"):
                            pb = paired_ck(arms[ta], arms[tb], ids, k_sub, key)
                            if pb.get("n"):
                                contrasts.append({"kind": "strategy", "budget": budget, "readout": ro, "seed": seed, "a": sa, "b": sb,
                                                  "metric": f"cross_k_{key}", "k_sub": k_sub, **pb})
        for ro in ("marker_causal", "panel2"):
            for st in STRATEGIES:
                t900, t1800 = f"{ro}_{st}_s{seed}", f"ext1800_{ro}_{st}_s{seed}"
                if t900 not in arms or t1800 not in arms:
                    continue
                ids = sorted(set(arms[t900]["items"]) & set(arms[t1800]["items"]))
                for key, scale in (("order_acc_mean", 100.0), ("order_tv_mean", 1.0), ("order_agreement", 100.0), ("canonical_acc", 100.0)):
                    pb = paired(arms[t1800], arms[t900], ids, key, scale)
                    contrasts.append({"kind": "budget", "readout": ro, "strategy": st, "seed": seed, "a": 1800, "b": 900, "metric": key, **pb})
                for k_sub in ("2", "3", "4"):
                    for key in ("tv", "acc_subset", "acc_full_restricted"):
                        pb = paired_ck(arms[t1800], arms[t900], ids, k_sub, key)
                        if pb.get("n"):
                            contrasts.append({"kind": "budget", "readout": ro, "strategy": st, "seed": seed, "a": 1800, "b": 900,
                                              "metric": f"cross_k_{key}", "k_sub": k_sub, **pb})
    groups = defaultdict(list)
    for c in contrasts:
        key = (c["kind"], c.get("budget"), c["readout"], c.get("strategy", ""), c["a"], c["b"], c["metric"], c.get("k_sub", ""))
        groups[key].append(c)
    rows = []
    for key, cs in groups.items():
        d = [c["delta"] for c in cs]
        rows.append({"kind": key[0], "budget": key[1], "readout": key[2], "strategy": key[3] or None, "a": key[4], "b": key[5],
                     "metric": key[6], "k_sub": key[7] or None, "n_seeds": len(cs), "mean_delta": float(np.mean(d)),
                     "sd_delta": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0, "min_delta": float(np.min(d)), "max_delta": float(np.max(d)),
                     "n_seeds_positive": int(sum(v > 0 for v in d)),
                     "per_seed": {str(c["seed"]): {"delta": c["delta"], "ci95": c["ci95"], "n": c["n"]} for c in cs}})
    rows.sort(key=lambda r: (r["kind"], str(r["budget"]), r["readout"], str(r["strategy"]), str(r["a"]), str(r["b"]), r["metric"], str(r["k_sub"])))
    a.out.write_text(json.dumps({"schema": "krino.rq3_orders_k_paired/v1", "scope": "V2-derived exploratory; not calibrated", "across_seeds": rows}, indent=1, default=float))
    print(json.dumps({"arms": len(arms), "contrasts": len(contrasts), "rows": len(rows)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
