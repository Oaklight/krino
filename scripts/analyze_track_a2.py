#!/usr/bin/env python3
"""Independent paired evaluation of frozen base vs Track A2 0.6B LoRA on V.

Scores the predeclared V = first 4,096 logical val rows of the frozen eval
plan with the panel-2 K-code readout, using the same chunked power-of-two
forward as the exploratory training run. Saves per-row readout records and
paired exploratory statistics with bootstrap intervals. No dataset text is
written; only row ids, labels, sources, predictions and scalar/probability
metrics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from model.evaluation.panel2 import CODES, code_token_ids
from model.scripts.train_panel2_lora import (
    build_rows,
    chunk_code_logits,
    chunk_inputs,
    inject_lora,
    next_power_of_two_width,
    prompt_of,
)
from model.src.backbone import load_causal_lm

BASE_URL = "/home/pding/data/krino-data/objects/sha256/"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load_val_rows(eval_path: str, eval_sha: str, limit: int):
    path = Path(eval_path)
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != eval_sha:
        raise SystemExit(f"eval plan sha256 mismatch: {actual} != {eval_sha}")
    rows, split_field, masked = build_rows(
        data, noul_gold="role", plan_unpermuted_noul=False)
    val = [r for r in rows if r.split == "val"]
    return val[:limit], len(val), split_field, masked


def score_model(model, tokenizer, rows, device, chunk_rows: int):
    code_ids, multi = code_token_ids(tokenizer, CODES, "space")
    if len(code_ids) < 26 or multi:
        raise SystemExit("code ids unusable")
    out = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), chunk_rows):
            chunk = rows[start:start + chunk_rows]
            prompts = [prompt_of(r) for r in chunk]
            enc = tokenizer(prompts, return_tensors="pt", padding=True,
                            add_special_tokens=False)
            max_len = int(enc["input_ids"].shape[1])
            width = next_power_of_two_width(max_len, minimum=16)
            inputs = chunk_inputs(tokenizer, chunk, device, width=width, encoded=enc)
            values = chunk_code_logits(model, tokenizer, chunk, code_ids,
                                       device, encoded=inputs)
            for row, value in zip(chunk, values):
                logits = value.detach().float().cpu()
                probs = torch.softmax(logits, dim=0).tolist()
                pred = int(max(range(len(probs)), key=lambda i: probs[i]))
                k = len(probs)
                sorted_p = sorted(probs, reverse=True)
                confidence = sorted_p[0]
                margin = sorted_p[0] - sorted_p[1] if k > 1 else 0.0
                gold = int(row.gold)
                p_gold = max(float(probs[gold]), 1e-30)
                nll = -math.log(p_gold)
                brier = sum((p - (1.0 if i == gold else 0.0)) ** 2
                            for i, p in enumerate(probs))
                entropy = -sum(p * math.log(max(p, 1e-30)) for p in probs)
                rps = None
                if row.q_type == "score":
                    cp = np.cumsum(np.asarray(probs, dtype=np.float64))[:-1]
                    cy = np.cumsum(np.asarray(
                        [1.0 if i == gold else 0.0 for i in range(k)],
                        dtype=np.float64))[:-1]
                    rps = float(np.mean((cp - cy) ** 2))
                p1 = float(probs[1]) if k == 2 else None
                out.append({
                    "row_id": row.row_id, "q_type": row.q_type,
                    "source": row.source, "k": k, "gold": gold,
                    "pred": pred, "correct": int(pred == gold),
                    "confidence": confidence, "margin": margin,
                    "p_gold": p_gold, "nll": nll, "brier": brier,
                    "entropy": entropy, "rps": rps, "p1": p1,
                    "probs": [float(p) for p in probs],
                    "logits": [float(x) for x in logits.tolist()],
                })
    return out


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_delta(base, trained, mask=None, reps=10000, seed=42):
    a = np.asarray([r["correct"] for r in base], dtype=np.int8)
    b = np.asarray([r["correct"] for r in trained], dtype=np.int8)
    if mask is not None:
        a = a[mask]; b = b[mask]
    if len(a) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    deltas = (b[idx] - a[idx]).mean(axis=1)
    return {
        "n": int(len(a)),
        "base_acc": float(a.mean()),
        "trained_acc": float(b.mean()),
        "delta": float(b.mean() - a.mean()),
        "ci95": [float(np.quantile(deltas, 0.025)),
                 float(np.quantile(deltas, 0.975))],
        "base_correct": int(a.sum()), "trained_correct": int(b.sum()),
    }


def mcnemar_counts(base, trained, mask=None):
    b = c = both = neither = 0
    for x, y in zip(base, trained):
        if mask is not None and not mask:
            continue
        if x["correct"] and y["correct"]: both += 1
        elif x["correct"] and not y["correct"]: b += 1
        elif not x["correct"] and y["correct"]: c += 1
        else: neither += 1
    return {"both": both, "base_only": b, "trained_only": c, "neither": neither,
            "mcnemar_p_two_sided": mcnemar_exact(b, c)}


def ece_15(records, conf_key="confidence"):
    bins = [[0, 0.0, 0.0] for _ in range(15)]
    for r in records:
        c = float(r[conf_key])
        idx = min(14, int(c * 15))
        bins[idx][0] += 1
        bins[idx][1] += c
        bins[idx][2] += r["correct"]
    n = len(records)
    if n == 0:
        return float("nan"), []
    ece = 0.0
    detail = []
    for i, (count, conf_sum, corr_sum) in enumerate(bins):
        if count:
            acc = corr_sum / count
            conf = conf_sum / count
            ece += count / n * abs(acc - conf)
            detail.append({"bin": i, "n": count, "conf": conf, "acc": acc})
    return ece, detail


def auroc(conf, correct):
    """Mann-Whitney AUROC of confidence for correctness."""
    y = np.asarray(correct, dtype=np.int8)
    s = np.asarray(conf, dtype=np.float64)
    n1 = int(y.sum()); n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg_rank
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n0 * n1))


def bootstrap_metric_diff(base, trained, key, mask=None, reps=10000, seed=42):
    a = np.asarray([r[key] for r in base], dtype=np.float64)
    b = np.asarray([r[key] for r in trained], dtype=np.float64)
    if mask is not None:
        a = a[mask]; b = b[mask]
    if len(a) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(reps, len(a)))
    diffs = (b[idx] - a[idx]).mean(axis=1)
    return {
        "n": int(len(a)), "base": float(a.mean()), "trained": float(b.mean()),
        "delta_trained_minus_base": float(b.mean() - a.mean()),
        "ci95": [float(np.quantile(diffs, 0.025)),
                 float(np.quantile(diffs, 0.975))],
    }


def paired_bootstrap_ratio_metric(base, trained, predicate_base, predicate_trained,
                                  covered_base, covered_trained, reps=2000, seed=42):
    """Bootstrap difference of conditional accuracy/coverage-like ratios."""
    n = len(base)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        vals = []
        for recs, pred, cov in ((base, predicate_base, covered_base),
                                (trained, predicate_trained, covered_trained)):
            p = np.asarray([pred(r) for r in recs])[idx]
            c = np.asarray([cov(r) for r in recs])[idx]
            vals.append(float(p.sum() / max(1, c.sum())))
        deltas.append(vals[1] - vals[0])
    return float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))


def analyze(base, trained, out_path: Path):
    if len(base) != len(trained):
        raise SystemExit("prediction counts differ")
    for x, y in zip(base, trained):
        if (x["row_id"], x["gold"], x["q_type"], x["source"]) != (
                y["row_id"], y["gold"], y["q_type"], y["source"]):
            raise SystemExit("paired row mismatch")
    summary = {
        "n": len(base),
        "data_claim": "canonical v2 benchmark-contaminated; exploratory only; no generalization claim",
        "note": "probabilities are K-code softmax at final prompt position; base/trained same chunked eval",
    }
    overall_mask = None
    overall = bootstrap_delta(base, trained, overall_mask, seed=42)
    overall.update(mcnemar_counts(base, trained, overall_mask))
    overall["base_wilson95"] = wilson(overall["base_correct"], overall["n"])
    overall["trained_wilson95"] = wilson(overall["trained_correct"], overall["n"])
    summary["overall"] = overall

    by_type = {}
    for q in ("choice", "noul", "score"):
        mask = [r["q_type"] == q for r in base]
        if sum(mask) == 0:
            continue
        item = bootstrap_delta(base, trained, mask, seed=42)
        item.update(mcnemar_counts(base, trained, mask))
        by_type[q] = item
    summary["by_type"] = by_type

    # Score metrics: exact accuracy already above; RPS/MAE descriptive
    score_pairs = [(x, y) for x, y in zip(base, trained) if x["q_type"] == "score"]
    if score_pairs:
        summary["score"] = {
            "n": len(score_pairs),
            "base_rps_mean": float(np.mean([x["rps"] for x, _ in score_pairs])),
            "trained_rps_mean": float(np.mean([y["rps"] for _, y in score_pairs])),
            "base_mae": float(np.mean([abs(x["pred"] - x["gold"]) for x, _ in score_pairs])),
            "trained_mae": float(np.mean([abs(y["pred"] - y["gold"]) for _, y in score_pairs])),
        }

    # Calibration on choice+noul
    cn_mask = [r["q_type"] in ("choice", "noul") for r in base]
    b_cn = [r for r, m in zip(base, cn_mask) if m]
    t_cn = [r for r, m in zip(trained, cn_mask) if m]
    ece_b, bins_b = ece_15(b_cn)
    ece_t, bins_t = ece_15(t_cn)
    summary["calibration_choice_noul"] = {
        "n": len(b_cn),
        "base_ece15": ece_b, "trained_ece15": ece_t,
        "brier": bootstrap_metric_diff(base, trained, "brier", cn_mask, seed=42),
        "nll": bootstrap_metric_diff(base, trained, "nll", cn_mask, seed=42),
        "base_bins": bins_b, "trained_bins": bins_t,
    }

    # Selective prediction at thresholds
    selective = {}
    for tau in (0.5, 0.7, 0.9):
        for label, recs in (("base", b_cn), ("trained", t_cn)):
            cov = [r for r in recs if r["confidence"] >= tau]
            acc = (sum(r["correct"] for r in cov) / len(cov)) if cov else float("nan")
            selective[f"{label}_tau{tau}"] = {
                "covered": len(cov), "coverage": len(cov) / len(recs),
                "selective_acc": acc,
            }
    for label, recs in (("base", b_cn), ("trained", t_cn)):
        selective[f"{label}_auroc_conf_correct"] = auroc(
            [r["confidence"] for r in recs], [r["correct"] for r in recs])
    # paired bootstrap on selective accuracy at tau=0.7 (restricted to rows
    # covered by both, plus coverage difference); point estimate on each arm
    summary["selective_choice_noul"] = selective

    # Decision-boundary stability on noul
    noul_pairs = [(x, y) for x, y in zip(base, trained) if x["q_type"] == "noul"]
    if noul_pairs:
        near = [(x, y) for x, y in noul_pairs if abs(x["p1"] - 0.5) <= 0.1]
        flips_near = sum(1 for x, y in near if x["pred"] != y["pred"])
        flips_all = sum(1 for x, y in noul_pairs if x["pred"] != y["pred"])
        summary["noul_boundary"] = {
            "n": len(noul_pairs),
            "base_positive_rate": float(np.mean([x["pred"] == 1 for x, _ in noul_pairs])),
            "trained_positive_rate": float(np.mean([y["pred"] == 1 for _, y in noul_pairs])),
            "near_boundary_n": len(near),
            "near_boundary_fraction": len(near) / len(noul_pairs),
            "near_boundary_flip_rate": flips_near / len(near) if near else None,
            "near_boundary_flips": flips_near,
            "all_flip_rate": flips_all / len(noul_pairs),
            "all_flips": flips_all,
            "mean_p1_base": float(np.mean([x["p1"] for x, _ in noul_pairs])),
            "mean_p1_trained": float(np.mean([y["p1"] for _, y in noul_pairs])),
        }

    # prediction flip and probability shift across all/qtypes
    def tv_shift(x, y):
        return 0.5 * sum(abs(a - b) for a, b in zip(x["probs"], y["probs"]))
    shifts = [tv_shift(x, y) for x, y in zip(base, trained)]
    flips = [x["pred"] != y["pred"] for x, y in zip(base, trained)]
    summary["stability_all"] = {
        "flip_rate": float(np.mean(flips)),
        "flip_count": int(np.sum(flips)),
        "mean_total_variation_distance": float(np.mean(shifts)),
        "mean_abs_confidence_shift": float(np.mean(
            [abs(y["confidence"] - x["confidence"]) for x, y in zip(base, trained)])),
    }
    for q in ("choice", "noul", "score"):
        idx = [i for i, r in enumerate(base) if r["q_type"] == q]
        if not idx:
            continue
        summary["stability_all"][f"flip_rate_{q}"] = float(np.mean([flips[i] for i in idx]))
        summary["stability_all"][f"mean_tv_{q}"] = float(np.mean([shifts[i] for i in idx]))

    # Cross-domain cells
    cells = {}
    keys = sorted({(r["q_type"], r["source"]) for r in base})
    for q, s in keys:
        mask = [r["q_type"] == q and r["source"] == s for r in base]
        n = sum(mask)
        if n >= 30:
            item = bootstrap_delta(base, trained, mask, reps=5000, seed=42)
            if item:
                cells[f"{q}|{s}"] = item
    summary["cross_domain_cells_ge30"] = cells
    synth_mask = [r["source"] == "synthetic" for r in base]
    summary["synthetic_vs_nonsynthetic"] = {
        "synthetic": bootstrap_delta(base, trained, synth_mask, seed=42),
        "non_synthetic": bootstrap_delta(base, trained,
                                         [not m for m in synth_mask], seed=42),
    }
    source_totals = {}
    for s in sorted({r["source"] for r in base}):
        mask = [r["source"] == s for r in base]
        n = sum(mask)
        if n >= 100:
            source_totals[s] = bootstrap_delta(base, trained, mask, reps=5000, seed=42)
    summary["sources_ge100"] = source_totals
    summary["source_counts"] = {
        s: sum(1 for r in base if r["source"] == s)
        for s in sorted({r["source"] for r in base})
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    ap.add_argument("--eval-plan", default=BASE_URL + "6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334")
    ap.add_argument("--eval-plan-sha256", default="6388641e49a6d034e06b52d9fb4feac4e2c0fdaacbcdfa0e055bdfae02c0f334")
    ap.add_argument("--eval-limit", type=int, default=4096)
    ap.add_argument("--chunk-rows", type=int, default=8)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--base-out", type=Path, required=True)
    ap.add_argument("--trained-out", type=Path, required=True)
    ap.add_argument("--summary-out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-layers", type=int, default=8)
    ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--skip-trained", action="store_true")
    args = ap.parse_args()
    rows, total_val, split_field, masked = load_val_rows(
        args.eval_plan, args.eval_plan_sha256, args.eval_limit)
    print(json.dumps({"eval_rows_total": total_val, "eval_limit": len(rows),
                      "split_field": split_field, "masked": masked}))
    model, tokenizer = load_causal_lm(
        args.model, device=args.device, dtype=torch.bfloat16,
        freeze=True, flash_attention=False)
    if not args.skip_base:
        base = score_model(model, tokenizer, rows, args.device, args.chunk_rows)
        args.base_out.parent.mkdir(parents=True, exist_ok=True)
        with args.base_out.open("w", encoding="utf-8") as fh:
            for rec in base:
                fh.write(json.dumps(rec) + "\n")
        print("wrote", args.base_out, len(base), flush=True)
    targets = tuple(t for t in args.lora_targets.split(",") if t.strip())
    inject_lora(model, targets=targets, rank=args.lora_rank,
                alpha=args.lora_alpha, last_n_layers=args.lora_layers)
    ckpt = torch.load(args.lora, map_location="cpu", weights_only=True)
    lora_state = ckpt["lora"] if isinstance(ckpt, dict) and "lora" in ckpt else ckpt
    result = model.load_state_dict(lora_state, strict=False)
    unexpected = list(result.unexpected_keys)
    if unexpected:
        raise SystemExit(f"unexpected LoRA keys: {unexpected[:5]}")
    loaded_lora = sum(1 for k in lora_state if k in model.state_dict())
    print("loaded_lora_keys", loaded_lora, "of", len(lora_state), flush=True)
    if loaded_lora != len(lora_state):
        raise SystemExit("not all LoRA keys matched the injected model")
    model.eval()
    if not args.skip_trained:
        trained = score_model(model, tokenizer, rows, args.device, args.chunk_rows)
        args.trained_out.parent.mkdir(parents=True, exist_ok=True)
        with args.trained_out.open("w", encoding="utf-8") as fh:
            for rec in trained:
                fh.write(json.dumps(rec) + "\n")
        print("wrote", args.trained_out, len(trained), flush=True)
    # analysis uses saved/loaded records so it can also be rerun offline
    base = [json.loads(l) for l in args.base_out.read_text().splitlines()] if args.base_out.exists() else []
    trained = [json.loads(l) for l in args.trained_out.read_text().splitlines()] if args.trained_out.exists() else []
    if base and trained:
        summary = analyze(base, trained, args.summary_out)
        print(json.dumps({
            "overall": summary["overall"],
            "by_type": summary["by_type"],
            "calibration_choice_noul": {
                k: summary["calibration_choice_noul"][k]
                for k in ("base_ece15", "trained_ece15", "brier", "nll")},
            "noul_boundary": summary.get("noul_boundary"),
        }, indent=2))


if __name__ == "__main__":
    main()
