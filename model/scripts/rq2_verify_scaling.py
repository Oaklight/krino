"""Independent verification and merge for RQ2 architecture scaling (V2-derived exploratory).

Reads the raw probe per-item logs and summaries, the v2bench export files, and the
v2arch natural-K table; recomputes metrics from per-item rows with its own code;
checks provenance and item identity; writes rq2_verify.json and rq2_merged.json.
"""

import hashlib
import json
import math
import random
from pathlib import Path
from collections import defaultdict

V2A = Path.home() / "scratch/v2arch"
V2B = Path.home() / "scratch/v2bench"
PLAN = Path.home() / "gold-arm-data/plan_indep/plan.jsonl"
FLAT = V2B / "data/v2_plan_indep_val_planorder_flat.jsonl"
ARMS = ["panel2", "marker_causal", "list_score_chain", "list_score_cand_tree"]
CELL_NAMES = {a: a for a in ARMS}
NAME_OF = {
    "panel2": "panel2",
    "marker_causal": "marker_causal",
    "list_score_chain": "list_score_chain",
    "list_score_cand_tree": "list_score_cand_tree",
}
SHORT = {
    "panel2": "panel2",
    "marker_causal": "marker",
    "list_score_chain": "chain",
    "list_score_cand_tree": "tree",
}
SLOT_BINS = 8
K_STRATA = ("natural", "8", "32", "64", "128", "256")
problems = []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(cond, msg):
    if not cond:
        problems.append(msg)
    return cond


def slot_of(d2n):
    inv = [0] * len(d2n)
    for slot, nat in enumerate(d2n):
        inv[nat] = slot
    return inv


def slot_bin(slot, k):
    return min(SLOT_BINS - 1, slot * SLOT_BINS // k)


def argmax_first(v):
    best = 0
    for i in range(1, len(v)):
        if v[i] > v[best]:
            best = i
    return best


def load_per_item(path):
    lines = Path(path).read_text().splitlines()
    meta = json.loads(lines[0])
    rows = [json.loads(line) for line in lines[1:] if line.strip()]
    return meta, rows


def recompute(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["sample_id"]].append(r)
    n_items = len(by)
    acc_avg = 0.0
    flip = 0.0
    canon = 0.0
    rev = 0.0
    fam_c = defaultdict(lambda: [0.0, 0])
    g0 = [0.0, 0.0]
    gn = [0.0, 0.0]
    pred_bins = [0.0] * SLOT_BINS
    exp_bins = [0.0] * SLOT_BINS
    for sid, rs in by.items():
        rs = sorted(rs, key=lambda r: r["run_index"])
        k = rs[0]["item_k"]
        gold = rs[0]["gold"]
        preds = []
        for r in rs:
            check(len(r["scores"]) == k, f"{sid}: score len")
            check(
                sorted(r["display_to_natural"]) == list(range(k)), f"{sid}: bad order"
            )
            pred = argmax_first(r["scores"])
            preds.append(pred)
            ok = int(pred == gold)
            inv = slot_of(r["display_to_natural"])
            pred_bins[slot_bin(inv[pred], k)] += 1
            mass = [0.0] * SLOT_BINS
            for slot in range(k):
                mass[slot_bin(slot, k)] += 1 / k
            for b in range(SLOT_BINS):
                exp_bins[b] += mass[b]
            if inv[gold] == 0:
                g0[0] += ok
                g0[1] += 1
            else:
                gn[0] += ok
                gn[1] += 1
            f = fam_c[r["order_family"]]
            f[0] += ok
            f[1] += 1
        acc_avg += sum(int(p == gold) for p in preds) / len(preds)
        npair = len(preds) * (len(preds) - 1) // 2
        flip += (
            sum(
                preds[i] != preds[j]
                for i in range(len(preds))
                for j in range(i + 1, len(preds))
            )
            / npair
        )
        canon += int(preds[0] == gold)
        fam = {r["order_family"] for r in rs}
        if "reverse" in fam:
            rv = [r for r in rs if r["order_family"] == "reverse"][0]
            rev += int(argmax_first(rv["scores"]) == gold)
    total = sum(pred_bins)
    out = {
        "n_items": n_items,
        "n_rows": len(rows),
        "accuracy": acc_avg / n_items,
        "top1_flip": flip / n_items,
        "primacy_gap": (g0[0] / g0[1] if g0[1] else float("nan"))
        - (gn[0] / gn[1] if gn[1] else float("nan")),
        "slot_tv": 0.5 * sum(abs(a - b) for a, b in zip(pred_bins, exp_bins)) / total,
        "family_acc_canonical": canon / n_items,
        "family_acc_reverse": rev / n_items,
    }
    for f in ("canonical", "reverse", "rot", "bal", "rand"):
        if fam_c[f][1]:
            out["family_acc_" + f] = fam_c[f][0] / fam_c[f][1]
    return out


def mcnemar(a_correct, b_correct):
    b01 = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    b10 = sum(1 for x, y in zip(a_correct, b_correct) if (not x) and y)
    n = b01 + b10
    if n == 0:
        return 1.0, b01, b10
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(b01, b10) + 1)) / 2**n)
    return p, b01, b10


def boot_ci(diffs, n=2000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        vals.append(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs))
    vals.sort()
    return [vals[int(0.025 * (n - 1))], vals[int(0.975 * (n - 1))]]


def main():
    global V2A, V2B, PLAN, FLAT
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2arch-root", type=Path, default=V2A)
    p.add_argument("--v2bench-root", type=Path, default=V2B)
    p.add_argument("--plan", type=Path, default=PLAN)
    args = p.parse_args()
    V2A, V2B, PLAN = args.v2arch_root, args.v2bench_root, args.plan
    FLAT = V2B / "data/v2_plan_indep_val_planorder_flat.jsonl"
    out = {"problems": problems}
    # ---- provenance: code hashes
    code_probe = V2B / "krino/model/scripts/position_bias_probe.py"
    out["code_probe_sha256"] = sha(code_probe)
    # ---- flat rows vs plan_indep val
    flat = [json.loads(line) for line in FLAT.open()]
    out["flat"] = {
        "sha256": sha(FLAT),
        "n": len(flat),
        "types": dict(
            sorted(
                (t, sum(1 for r in flat if r["q_type"] == t))
                for t in ("choice", "noul", "score")
            )
        ),
    }
    from model.scripts.train_panel2_lora import build_rows

    rows, _, _ = build_rows(PLAN.read_bytes(), noul_gold="role")
    val = {r.row_id.split(":", 1)[1]: r for r in rows if r.split == "val"}
    fid = {r["id"] for r in flat}
    missing = sorted(set(val) - fid)
    diffs = []
    for r in flat:
        v = val[r["id"]]
        if (
            [str(x) for x in v.texts] != [str(x) for x in r["texts"]]
            or int(v.gold) != int(r["gold"])
            or v.q_type != r["q_type"]
            or v.state != r["state"]
            or v.instructions != r["instr"]
        ):
            diffs.append(r["id"])
    out["items_vs_plan"] = {
        "plan_val_items": len(val),
        "flat_items": len(flat),
        "missing_from_flat": missing,
        "field_diffs": len(diffs),
        "field_diff_examples": diffs[:5],
    }
    # why missing: duplicate candidate texts in the plan item?
    if missing:
        m = missing[0]
        recs = [
            json.loads(line)
            for line in PLAN.read_text().splitlines()
            if json.loads(line)["row_id"] == "corpus:" + m
        ]
        out["items_vs_plan"]["missing_reason"] = {
            "id": m,
            "n_option_rows": len(recs),
            "q_type": recs[0]["q_type"] if recs else None,
            "suffix_texts": [
                r["suffix"].split("\nDoes this option", 1)[0][:60] for r in recs[:6]
            ],
        }
    # ---- load export
    cells_exp = {
        c["cell"]: c for c in json.load(open(V2B / "export/cells_v2archplan.json"))
    }
    paired_exp = json.load(open(V2B / "export/paired_v2archplan.json"))
    lat = json.load(open(V2B / "export/latency_raw.json"))
    # ---- per-cell raw verification
    cells = []
    all_items_by_k = {}
    for seed in (42, 43):
        for arm in ARMS:
            name = NAME_OF[arm] + f"_s{seed}"
            for k in K_STRATA:
                base = V2B / "runs/v2archplan" / name / f"k{k}"
                pj = json.load(open(base / f"probe_k{k}.json"))
                meta, rows = load_per_item(base / f"probe_k{k}.per_item.jsonl")
                rec = recompute(rows)
                c = pj["cells"][0]
                pt = c["report"]["point"]
                tag = f"{name}/k{k}"
                e = cells_exp.get(tag)
                check(e is not None, f"{tag}: missing in export")
                # provenance consistency
                check(
                    pj["adapter_sha256"] == meta["adapter_sha256"],
                    f"{tag}: adapter sha json/meta",
                )
                check(
                    pj["data"]["rows_sha256"]
                    == meta["data"]["rows_sha256"]
                    == out["flat"]["sha256"],
                    f"{tag}: rows sha",
                )
                check(
                    meta["code_sha256"]["model/scripts/position_bias_probe.py"]
                    == out["code_probe_sha256"],
                    f"{tag}: probe code sha",
                )
                check(
                    meta["model_revision"]
                    == "e61197ed45024b0ed8a2d74b80b4d909f1255473",
                    f"{tag}: model revision",
                )
                check(
                    meta["probe_seed"] == 0
                    and meta["battery"]["n_random"] == 10
                    and meta["battery"]["n_balanced"] == 8
                    and meta["battery"]["n_rotations"] == 4,
                    f"{tag}: battery",
                )
                check(
                    pj.get("per_item", {}).get("config_sha256")
                    == meta["config_sha256"],
                    f"{tag}: config sha",
                )
                want_n = 36 if k == "8" else 100
                check(
                    c["status"] == "ok" and rec["n_items"] == want_n,
                    f"{tag}: status/n",
                )
                check(
                    c["report"]["n_items"] == rec["n_items"],
                    f"{tag}: raw n_items",
                )
                if e is not None:
                    check(e["n_items"] == rec["n_items"], f"{tag}: export n_items")
                if e is not None:
                    for key in (
                        "accuracy",
                        "top1_flip",
                        "primacy_gap",
                        "slot_tv",
                        "family_acc_canonical",
                        "family_acc_reverse",
                    ):
                        check(
                            abs(rec[key] - e["point"][key]) < 1e-9,
                            "%s: export %s %r vs recomputed %r"
                            % (tag, key, e["point"][key], rec[key]),
                        )
                    for key in ("accuracy", "top1_flip", "primacy_gap", "slot_tv"):
                        check(
                            abs(rec[key] - pt[key]) < 1e-9,
                            "%s: raw json %s" % (tag, key),
                        )
                ids = sorted({r["sample_id"] for r in rows})
                all_items_by_k.setdefault(k, ids)
                # canonical row check: d2n == identity
                canon_rows = [r for r in rows if r["order_family"] == "canonical"]
                check(
                    len(canon_rows) == rec["n_items"]
                    and all(
                        r["display_to_natural"] == list(range(r["item_k"]))
                        for r in canon_rows
                    ),
                    f"{tag}: canonical order",
                )
                cells.append(
                    {
                        "cell": tag,
                        "arm": arm,
                        "seed": seed,
                        "k": k,
                        "adapter_sha256": pj["adapter_sha256"],
                        "n_items": rec["n_items"],
                        "n_rows": rec["n_rows"],
                        "accuracy_order_avg": rec["accuracy"],
                        "accuracy_canonical": rec["family_acc_canonical"],
                        "accuracy_reverse": rec["family_acc_reverse"],
                        "top1_flip": rec["top1_flip"],
                        "primacy_gap": rec["primacy_gap"],
                        "slot_tv": rec["slot_tv"],
                        "by_tier": {
                            t: {
                                "accuracy": v["accuracy"],
                                "top1_flip": v["top1_flip"],
                                "primacy_gap": v["primacy_gap"],
                                "slot_tv": v["slot_tv"],
                                "n_items": v["n_items"],
                            }
                            for t, v in (c.get("by_tier") or {}).items()
                        },
                        "wall_s": c.get("wall_s"),
                        "peak_vram_gib": c.get("peak_vram_gib"),
                        "ci95_accuracy": c["report"]["ci95"].get("accuracy"),
                        "ci95_top1_flip": c["report"]["ci95"].get("top1_flip"),
                    }
                )
    out["cells"] = cells
    # same items across K?  K=8 is a 36-item prefix (12 per tier); other Ks are the 100.
    nat_ids = set(all_items_by_k["natural"])
    ident = {"n_natural": len(nat_ids)}
    for k in K_STRATA:
        ids = set(all_items_by_k[k])
        ident[f"k{k}_n"] = len(ids)
        ident[f"k{k}_equal_natural"] = ids == nat_ids
        ident[f"k{k}_subset_natural"] = ids <= nat_ids
        if k == "8":
            ident["k8_is_subset"] = ids <= nat_ids
        else:
            check(ids == nat_ids, f"item set at k={k} differs from natural")
    out["item_identity"] = ident
    check(ident["k8_is_subset"], "k8 item set is not a subset of natural")
    # ---- natural-K probe vs my v2arch_eval predictions
    mine = {}
    for seed in (42, 43):
        for arm in ARMS:
            p = V2A / "eval" / f"{SHORT[arm]}_s{seed}" / "predictions.jsonl"
            d = {}
            for line in p.open():
                r = json.loads(line)
                d[r["id"]] = r
            mine[f"{NAME_OF[arm]}_s{seed}"] = d
    agree = {}
    for seed in (42, 43):
        for arm in ARMS:
            name = NAME_OF[arm] + f"_s{seed}"
            base = V2B / "runs/v2archplan" / name / "knatural"
            meta, rows = load_per_item(base / "probe_knatural.per_item.jsonl")
            by = defaultdict(list)
            for r in rows:
                by[r["sample_id"]].append(r)
            c_ok = r_ok = c_n = r_n = gold_ok = 0
            maxdiff = 0.0
            for sid, rs in by.items():
                rs = sorted(rs, key=lambda r: r["run_index"])
                m = mine[name].get("corpus:" + sid) or mine[name].get(sid)
                check(
                    m is not None, f"{name}: probe item {sid} missing in my predictions"
                )
                if m is None:
                    continue
                if m["gold"] == rs[0]["gold"] and m["k"] == rs[0]["item_k"]:
                    gold_ok += 1
                cr = [r for r in rs if r["order_family"] == "canonical"][0]
                rr = [r for r in rs if r["order_family"] == "reverse"][0]
                c_n += 1
                r_n += 1
                c_ok += int(argmax_first(cr["scores"]) == argmax_first(m["scores"]))
                r_ok += int(argmax_first(rr["scores"]) == argmax_first(m["scores_rev"]))
                maxdiff = max(
                    maxdiff, max(abs(a - b) for a, b in zip(cr["scores"], m["scores"]))
                )
            agree[name] = {
                "items": c_n,
                "gold_k_match": gold_ok,
                "canonical_agree": c_ok,
                "reverse_agree": r_ok,
                "max_abs_score_diff_canonical": maxdiff,
            }
    out["natural_probe_vs_v2arch_eval"] = agree

    # ---- paired comparisons from per-item canonical correctness (K32/256/natural) + battery-avg
    def per_item_correct(path):
        meta, rows = load_per_item(path)
        d = {}
        for r in rows:
            if r["order_family"] == "canonical":
                d[r["sample_id"]] = int(r["top1"] == r["gold"])
        return d

    paired = []
    for k in K_STRATA:
        data = {}
        for seed in (42, 43):
            for arm in ARMS:
                name = NAME_OF[arm] + f"_s{seed}"
                data[(seed, arm)] = per_item_correct(
                    V2B / "runs/v2archplan" / name / f"k{k}/probe_k{k}.per_item.jsonl"
                )
        ids = sorted(next(iter(data.values())).keys())
        for seed in (42, 43):
            for i in range(len(ARMS)):
                for j in range(i + 1, len(ARMS)):
                    a, b = ARMS[i], ARMS[j]
                    ca = [data[(seed, a)][x] for x in ids]
                    cb = [data[(seed, b)][x] for x in ids]
                    p, b01, b10 = mcnemar(ca, cb)
                    diffs = [x - y for x, y in zip(ca, cb)]
                    paired.append(
                        {
                            "k": k,
                            "seed": seed,
                            "a": a,
                            "b": b,
                            "n_items": len(ids),
                            "acc_a": sum(ca) / len(ca),
                            "acc_b": sum(cb) / len(cb),
                            "delta_acc_pp": 100 * sum(diffs) / len(diffs),
                            "ci95_pp": [100 * v for v in boot_ci(diffs)],
                            "mcnemar_p": p,
                            "a_only": b01,
                            "b_only": b10,
                        }
                    )
    out["paired_probe_canonical"] = paired
    # compare with export paired file
    exp_pairs = {}
    for s in paired_exp["strata"]:
        k = s["stratum"]["k"]
        for c in s["comparisons"]:
            a, b = c["a"].split("@")
            bname = c["b"].split("@")
            exp_pairs[
                (k, a, bname[0], c["a"].split("@")[1][:8], c["b"].split("@")[1][:8])
            ] = c
    mismatch = 0
    for p in paired:
        # find matching export comparison by arm names and k
        cands = [c for c in paired_exp["strata"] if c["stratum"]["k"] == p["k"]]
        if not cands:
            mismatch += 1
            continue
        comps = cands[0]["comparisons"]
        # export pairs by adapter sha prefix: match via seed adapter shas
        shas = {}
        for c in cells:
            if c["k"] == p["k"] and c["seed"] == p["seed"]:
                shas[c["arm"]] = c["adapter_sha256"][:8]
        hit = [
            c
            for c in comps
            if c["a"].endswith(shas[p["a"]]) and c["b"].endswith(shas[p["b"]])
        ]
        if not hit:
            hit = [
                c
                for c in comps
                if c["a"].endswith(shas[p["b"]]) and c["b"].endswith(shas[p["a"]])
            ]
            if hit:
                c = hit[0]
                ok = (
                    abs(c["delta_acc"] * 100 + p["delta_acc_pp"]) < 1e-6
                    and abs(c["mcnemar_p"] - p["mcnemar_p"]) < 1e-9
                )
            else:
                ok = False
        else:
            c = hit[0]
            ok = (
                abs(c["delta_acc"] * 100 - p["delta_acc_pp"]) < 1e-6
                and abs(c["mcnemar_p"] - p["mcnemar_p"]) < 1e-9
            )
        if not ok:
            mismatch += 1
    out["paired_vs_export"] = {
        "n_recomputed": len(paired),
        "n_export_comparisons": sum(
            len(s["comparisons"]) for s in paired_exp["strata"]
        ),
        "mismatches": mismatch,
    }
    check(mismatch == 0, f"paired mismatches {mismatch}")
    # ---- latency/memory paths
    out["latency_paths"] = {
        "A_v2arch_eval_per_item": {
            c: {
                "p50_ms": s["ms_p50"],
                "mean_ms": s["ms_mean"],
                "peak_gb": s["peak_gb"],
                "path": s["adapter"],
            }
            for c in [f"{SHORT[a]}_s{sd}" for sd in (42, 43) for a in ARMS]
            for s in [json.load(open(V2A / "eval" / c / "summary.json"))]
        },
        "B_probe_cell_wall_peak": {
            c["cell"]: {"wall_s": c["wall_s"], "peak_vram_gib": c["peak_vram_gib"]}
            for c in cells
        },
        "C_latency_matrix": lat.get("v2arch"),
    }
    # ---- merge natural-K full (my summary_table.json)
    st = json.load(open(V2A / "results/summary_table.json"))
    out["natural_full_3000"] = st
    (V2A / "rq2").mkdir(parents=True, exist_ok=True)
    (V2A / "rq2/rq2_verify.json").write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                "problems": problems,
                "cells": len(cells),
                "item_identity": out["item_identity"],
                "items_vs_plan": out["items_vs_plan"],
                "paired_vs_export": out["paired_vs_export"],
                "natural_probe_vs_v2arch_eval": agree,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
