"""Merge verified natural-K and probe-battery RQ2 results into one JSON report."""

import json
import math
import random
import hashlib
from pathlib import Path
from collections import defaultdict

V2A = Path.home() / "scratch/v2arch"
V2B = Path.home() / "scratch/v2bench"
ARMS = ["panel2", "marker_causal", "list_score_chain", "list_score_cand_tree"]
K_STRATA = ("natural", "8", "32", "64", "128", "256")


def load_cell_items(path):
    lines = Path(path).read_text().splitlines()
    rows = [json.loads(line) for line in lines[1:] if line.strip()]
    by = defaultdict(list)
    for r in rows:
        by[r["sample_id"]].append(r)
    out = {}
    for sid, rs in by.items():
        rs = sorted(rs, key=lambda r: r["run_index"])
        gold = rs[0]["gold"]
        preds = [
            max(range(len(r["scores"])), key=lambda i: (r["scores"][i], -i)) for r in rs
        ]
        acc = sum(p == gold for p in preds) / len(preds)
        npair = len(preds) * (len(preds) - 1) // 2
        flip = (
            sum(
                preds[i] != preds[j]
                for i in range(len(preds))
                for j in range(i + 1, len(preds))
            )
            / npair
        )
        canon = next(r for r in rs if r["order_family"] == "canonical")
        out[sid] = {"acc": acc, "flip": flip, "canon": int(canon["top1"] == gold)}
    return out


def boot_ci(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        vals.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs))
    vals.sort()
    return [vals[int(0.025 * (n - 1))], vals[int(0.975 * (n - 1))]]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    global V2A, V2B
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2arch-root", type=Path, default=V2A)
    p.add_argument("--v2bench-root", type=Path, default=V2B)
    args = p.parse_args()
    V2A, V2B = args.v2arch_root, args.v2bench_root
    v = json.load(open(V2A / "rq2/rq2_verify.json"))
    cells_exp = json.load(open(V2B / "export/cells_v2archplan.json"))
    lat = json.load(open(V2B / "export/latency_raw.json"))
    st = json.load(open(V2A / "results/summary_table.json"))
    merged = {
        "scope": "V2-derived exploratory, not independent; V2 leakage FAIL recorded. RQ2 primary, RQ1 secondary, RQ4 removed.",
        "inputs": {
            "natural_full_3000": {
                "path": "~/scratch/v2arch/results/summary_table.json",
                "sha256": sha(V2A / "results/summary_table.json"),
            },
            "probe_export": {
                "path": "~/scratch/v2bench/export/cells_v2archplan.json",
                "sha256": sha(V2B / "export/cells_v2archplan.json"),
            },
            "probe_paired": {
                "path": "~/scratch/v2bench/export/paired_v2archplan.json",
                "sha256": sha(V2B / "export/paired_v2archplan.json"),
            },
            "latency_raw": {
                "path": "~/scratch/v2bench/export/latency_raw.json",
                "sha256": sha(V2B / "export/latency_raw.json"),
            },
            "flat_rows": {
                "path": "~/scratch/v2bench/data/v2_plan_indep_val_planorder_flat.jsonl",
                "sha256": v["flat"]["sha256"],
            },
            "plan_indep": {
                "sha256": "86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da"
            },
            "train_plan": {
                "sha256": "cbc3dbda6fa3865a0e25768bf583d03c8a71ada1db897db5c236708631896cb7"
            },
        },
        "provenance": {
            "model": "Qwen/Qwen3-Reranker-0.6B",
            "model_revision": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
            "probe_code_commit": "97dd61b",
            "probe_code_sha256": v["code_probe_sha256"],
            "eval_code_commit": "103ea0f",
            "latency_code_commit": "80ae69a",
            "adapters": {
                c["cell"]: c["adapter_sha256"]
                for c in v["cells"]
                if c["k"] == "natural"
            },
        },
        "verification": {
            "problems": v["problems"],
            "item_identity": v["item_identity"],
            "items_vs_plan": v["items_vs_plan"],
            "paired_vs_export": v["paired_vs_export"],
            "natural_probe_vs_v2arch_eval": v["natural_probe_vs_v2arch_eval"],
        },
    }
    probe = []
    for c in cells_exp:
        arm = c["arm"]
        name = c["cell"].split("/")[0]
        seed = int(name.rsplit("_s", 1)[1])
        k = c["k"]
        p = c["point"]
        probe.append(
            {
                "arm": arm,
                "seed": seed,
                "k": k,
                "n_items": c["n_items"],
                "n_rows": c["per_item_rows"],
                "accuracy": p["accuracy"],
                "family_acc_bal": p["family_acc_bal"],
                "family_acc_canonical": p["family_acc_canonical"],
                "family_acc_reverse": p["family_acc_reverse"],
                "debiased_accuracy": p["debiased_accuracy"],
                "top1_flip": p["top1_flip"],
                "primacy_gap": p["primacy_gap"],
                "slot_tv": p["slot_tv"],
                "gold_rank": p["gold_rank"],
                "ece": p["ece"],
                "modal_agreement": p["modal_agreement"],
                "wall_s": c["wall_s"],
                "peak_vram_gib": c["peak_vram_gib"],
                "ci95_accuracy": c["ci95"].get("accuracy"),
                "ci95_top1_flip": c["ci95"].get("top1_flip"),
                "by_tier": c.get("by_tier"),
            }
        )
    merged["probe_battery_100"] = probe
    data = {}
    for seed in (42, 43):
        for arm in ARMS:
            name = arm + f"_s{seed}"
            for k in K_STRATA:
                data[(seed, arm, k)] = load_cell_items(
                    V2B / "runs/v2archplan" / name / f"k{k}/probe_k{k}.per_item.jsonl"
                )
    paired_bat = []
    for k in K_STRATA:
        ids = sorted(data[(42, ARMS[0], k)])
        for seed in (42, 43):
            for i in range(len(ARMS)):
                for j in range(i + 1, len(ARMS)):
                    a, b = ARMS[i], ARMS[j]
                    da = [data[(seed, a, k)][x]["acc"] for x in ids]
                    db = [data[(seed, b, k)][x]["acc"] for x in ids]
                    fa = [data[(seed, a, k)][x]["flip"] for x in ids]
                    fb = [data[(seed, b, k)][x]["flip"] for x in ids]
                    diffs = [x - y for x, y in zip(da, db)]
                    fdiffs = [x - y for x, y in zip(fa, fb)]
                    ca = [data[(seed, a, k)][x]["canon"] for x in ids]
                    cb = [data[(seed, b, k)][x]["canon"] for x in ids]
                    a_only = sum(1 for x, y in zip(ca, cb) if x and not y)
                    b_only = sum(1 for x, y in zip(ca, cb) if y and not x)
                    n = a_only + b_only
                    p = (
                        1.0
                        if n == 0
                        else min(
                            1.0,
                            2
                            * sum(
                                math.comb(n, t)
                                for t in range(0, min(a_only, b_only) + 1)
                            )
                            / 2**n,
                        )
                    )
                    paired_bat.append(
                        {
                            "k": k,
                            "seed": seed,
                            "a": a,
                            "b": b,
                            "n_items": len(ids),
                            "delta_acc_battery_pp": 100 * sum(diffs) / len(diffs),
                            "ci95_pp": [100 * x for x in boot_ci(diffs)],
                            "delta_flip_battery_pp": 100 * sum(fdiffs) / len(fdiffs),
                            "flip_ci95_pp": [100 * x for x in boot_ci(fdiffs)],
                            "canonical_acc_a": sum(ca) / len(ca),
                            "canonical_acc_b": sum(cb) / len(cb),
                            "canonical_mcnemar_p": p,
                            "canonical_a_only": a_only,
                            "canonical_b_only": b_only,
                        }
                    )
    merged["paired_battery_100"] = paired_bat
    merged["natural_full_3000"] = st
    merged["latency"] = {
        "path_C_latency_matrix_80ae69a": [r for r in lat["v2arch"]],
        "path_B_probe_cell": {
            c["cell"]: {"wall_s": c["wall_s"], "peak_vram_gib": c["peak_vram_gib"]}
            for c in cells_exp
        },
        "path_A_eval_per_item": v["latency_paths"]["A_v2arch_eval_per_item"],
    }
    merged["caveats"] = [
        "V2-derived exploratory rows (canonical V2); V2 leakage FAIL recorded. Not independent benchmarks, not V3 inputs.",
        "Probe battery (path B) uses 100 items sampled as flat[::29][:100] from 2999 flat rows (same items at natural/K32/K256); the 2999 flat rows equal plan_indep val (3000 items) minus apigen-next-00183 (14 option rows, one duplicated option text); 0 field diffs on the 2999.",
        "K=8 probe cells have 36 items (12 per tier, a prefix of the fixed 100-item list) because the probe growth refuses items with more than 8 natural options; K=32/64/128/256 cells have the 100 items. K=8 paired comparisons use the 36 common items.",
        "At K32/256 build_k_item keeps base options in front and appends distractors, so canonical order places gold at its original small index; canonical-order accuracy and canonical McNemar are slot-confounded. Battery-averaged accuracy and family_acc_bal are the primary K32/256 accuracy measures.",
        "Natural-K full table (path A) is canonical-order only over 3000 items (flip = canonical vs reverse, 2 orders). Probe natural-K cell (path B) is the 100-item subset with the full battery; its canonical accuracy is comparable to path A on the same items.",
        "Latency path C times merged adapters with bench_latency_matrix.py commit 80ae69a at ctx 1024/4096, 64 tokens per option; the tree adapter (list_score_cand_tree weights) was timed under the list_score_tree layout arm because list_score_cand_tree is not an arm of that harness (empty matrix_list_score_cand_tree_s42.jsonl from a failed run). Tree path C numbers are therefore not a like-for-like timing of the cand_tree readout.",
        "Latency path A is a single forward per item inside v2arch_eval: panel2 uses the unpadded CausalLM path, tree/chain/marker a 256-token bucketed path; not comparable across arms.",
        "Latency path B wall_s is whole-cell wall clock (model load + 100 items x battery orders + tokenisation) and peak_vram_gib is cell peak; not per-forward latency.",
        "No RQ4 threshold: latency and memory are scaling evidence only.",
    ]
    (V2A / "rq2/rq2_merged.json").write_text(
        json.dumps(merged, indent=1, default=float)
    )
    print(
        "wrote merged", len(probe), "probe rows", len(paired_bat), "paired battery rows"
    )


if __name__ == "__main__":
    main()
