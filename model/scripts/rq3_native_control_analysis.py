#!/usr/bin/env python3
"""Matched analysis of pretrained native-readout controls for RQ3.

The native control is the frozen backbone's own LM-head readout (Marker
yes/no margin, Panel-2 code-token logits) with no trained head and no LoRA
state.  It is scored by the same ``rq3_eval_orders_k`` instrument as the 36
learning-strategy checkpoints: all 3,000 ``plan_indep`` val items, four
matched orders, and the same deterministic cross-K subsets.

This script verifies ids and task-wise metrics, reports per-task arm metrics,
and computes paired item-bootstrap contrasts.  The primary control contrast is
``native - frozen_head``; ``frozen_head`` is the existing 900-step linear-head
arm on the same readout and seed, not a new sample.  Existing trained arms are
also contrasted with native.  Score metrics use parsed ordinal levels, never
option indices.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from model.scripts.rq3_native_common import ORDERS as ORDER_NAMES
from model.scripts.rq3_native_common import (
    level_distribution,
    level_mae,
    parse_plan,
    parse_score_levels,
    rps_level,
    sha256_file,
    softmax,
)

ORDERS = ORDER_NAMES
READOUTS = ("marker_causal", "panel2")
SEEDS = (42, 43)
TASKS = ("choice", "noul", "score")
SCHEMA = "krino.rq3.native_control_analysis/1"
SCOPE = "V2-derived exploratory; not calibrated; no new training"


def task_item_metrics(
    arm_dir: Path, plan_items: dict[str, dict[str, Any]]
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, Any]]:
    """Per-item task metrics for every primary item of one arm.

    Returns ``({task: {id: {metric: value}}}, verification)``.  Accuracy and
    NLL use each order as well as the four-order mean; score RPS/MAE use the
    rubric level parsed from the option text, not its display index.
    """
    by_order = {
        o: {r["id"]: r for r in load_order(arm_dir / f"predictions.{o}.jsonl")}
        for o in ORDERS
    }
    first = by_order["canonical"]
    out: dict[str, dict[str, dict[str, float]]] = {t: {} for t in TASKS}
    id_order = [r["id"] for r in load_order(arm_dir / "predictions.canonical.jsonl")]
    mismatches = []
    for order in ORDERS:
        other = [r["id"] for r in load_order(arm_dir / f"predictions.{order}.jsonl")]
        if other != id_order:
            mismatches.append(f"{order}: id order/set differs from canonical")
    for iid in id_order:
        rec = first[iid]
        if rec.get("dup_option_text"):
            continue
        item = plan_items[iid]
        task = rec["q_type"]
        gold = int(rec["gold"])
        per_order_acc = []
        per_order_option_nll = []
        per_order_level_nll = []
        levels = parse_score_levels(item["texts"]) if task == "score" else None
        gold_level = levels[gold] if levels is not None else None
        for order in ORDERS:
            scores = [float(x) for x in by_order[order][iid]["scores"]]
            option_probs = softmax(scores)
            per_order_option_nll.append(-math.log(max(option_probs[gold], 1e-12)))
            if levels is not None:
                level_probs = level_distribution(scores, levels)
                per_order_level_nll.append(
                    -math.log(max(level_probs[gold_level], 1e-12))
                )
            per_order_acc.append(
                float(int(max(range(len(scores)), key=scores.__getitem__)) == gold)
            )
        entry = {
            "order_acc_mean": float(np.mean(per_order_acc)),
            # Option-index and level NLL are mathematically identical under a
            # softmax permutation.  Both are computed explicitly; the
            # contract's score metric is the level form below.
            "order_option_nll_mean": float(np.mean(per_order_option_nll)),
            "canonical_acc": per_order_acc[0],
            "canonical_option_nll": per_order_option_nll[0],
            "order_nll_mean": float(np.mean(per_order_option_nll)),
            "canonical_nll": per_order_option_nll[0],
        }
        if task == "score":
            canon_probs = level_distribution(
                by_order["canonical"][iid]["scores"], levels
            )
            pred_level = max(range(len(canon_probs)), key=canon_probs.__getitem__)
            entry.update(
                {
                    "order_level_nll_mean": float(np.mean(per_order_level_nll)),
                    "canonical_level_nll": per_order_level_nll[0],
                    "rps": rps_level(canon_probs, gold_level),
                    "level_mae": level_mae(canon_probs, gold_level),
                    "level_top1_acc": float(pred_level == gold_level),
                    "gold_level": float(gold_level),
                }
            )
        out[task][iid] = entry
    verification = {
        "n_primary": sum(len(v) for v in out.values()),
        "id_mismatches": mismatches,
        "duplicate_option_rows_excluded": sum(
            1 for r in first.values() if r.get("dup_option_text")
        ),
    }
    return out, verification


def aggregate_task_metrics(
    per_task: dict[str, dict[str, dict[str, float]]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for task, items in per_task.items():
        if not items:
            continue
        keys = [k for k in next(iter(items.values())) if k != "gold_level"]
        out[task] = {"n": len(items)}
        for key in keys:
            out[task][key] = float(np.mean([v[key] for v in items.values()]))
    return out


def boot_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = vals[rng.integers(0, len(vals), size=(n_boot, len(vals)))].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def load_order(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def order_metrics(
    arm_dir: Path, plan_items: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Order accuracy, TV, agreement, cross-K, matching rq3_orders_k_analysis."""
    per_order = {
        o: {r["id"]: r for r in load_order(arm_dir / f"predictions.{o}.jsonl")}
        for o in ORDER_NAMES
    }
    base = per_order["canonical"]
    primary = [iid for iid, rec in base.items() if not rec.get("dup_option_text")]
    acc_by_order = {}
    task_by_order = {}
    for order in ORDER_NAMES:
        corr = {
            iid: float(
                int(
                    max(
                        range(len(per_order[order][iid]["scores"])),
                        key=per_order[order][iid]["scores"].__getitem__,
                    )
                )
                == int(base[iid]["gold"])
            )
            for iid in primary
        }
        acc_by_order[order] = float(np.mean(list(corr.values())))
        task_by_order[order] = {
            task: float(
                np.mean([corr[iid] for iid in primary if base[iid]["q_type"] == task])
            )
            for task in TASKS
            if any(base[iid]["q_type"] == task for iid in primary)
        }
    probs = {
        order: {iid: softmax(per_order[order][iid]["scores"]) for iid in primary}
        for order in ORDER_NAMES
    }
    tv_values = []
    for x in range(len(ORDER_NAMES)):
        for y in range(x + 1, len(ORDER_NAMES)):
            a, b = ORDER_NAMES[x], ORDER_NAMES[y]
            tv_values.append(
                float(np.mean([tv(probs[a][iid], probs[b][iid]) for iid in primary]))
            )
    agreement = float(
        np.mean(
            [
                len(
                    {
                        int(
                            max(
                                range(len(per_order[o][iid]["scores"])),
                                key=per_order[o][iid]["scores"].__getitem__,
                            )
                        )
                        for o in ORDER_NAMES
                    }
                )
                == 1
                for iid in primary
            ]
        )
    )
    sc_ids = [iid for iid in primary if base[iid]["q_type"] == "score"]
    score_rps = None
    score_mae = None
    if sc_ids and plan_items is not None:
        score_rps_values = []
        score_mae_values = []
        for iid in sc_ids:
            levels = parse_score_levels(plan_items[iid]["texts"])
            gold_level = levels[int(base[iid]["gold"])]
            dist = level_distribution(base[iid]["scores"], levels)
            score_rps_values.append(rps_level(dist, gold_level))
            score_mae_values.append(level_mae(dist, gold_level))
        if score_rps_values:
            score_rps = float(np.mean(score_rps_values))
            score_mae = float(np.mean(score_mae_values))
    return {
        "n_items": len(base),
        "n_primary": len(primary),
        "orders": list(ORDER_NAMES),
        "acc_mean_across_orders": float(np.mean(list(acc_by_order.values()))),
        "acc_by_order": acc_by_order,
        "task_acc_by_order": task_by_order,
        "order_tv_mean": float(np.mean(tv_values)) if tv_values else None,
        "order_prediction_agreement": agreement,
        "canonical_score_rps": score_rps,
        "canonical_score_level_mae": score_mae,
    }


def tv(p: Sequence[float], q: Sequence[float]) -> float:
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def paired_metric(
    a: dict[str, dict[str, float]],
    b: dict[str, dict[str, float]],
    ids: Sequence[str],
    key: str,
) -> dict[str, Any]:
    x = np.array([a[i][key] for i in ids], dtype=float)
    y = np.array([b[i][key] for i in ids], dtype=float)
    d = x - y
    return {
        "n": len(ids),
        "delta": float(d.mean()),
        "ci95": boot_ci(d),
        "n_pos_items": int((d > 0).sum()),
        "n_neg_items": int((d < 0).sum()),
    }


def paired_cross_k(
    a: dict[str, dict[str, dict[str, float]]],
    b: dict[str, dict[str, dict[str, float]]],
    ids: Sequence[str],
) -> list[dict[str, Any]]:
    out = []
    for k_sub in ("2", "3", "4"):
        for key in ("tv", "acc_subset", "acc_full_restricted"):
            xs, ys = [], []
            for iid in ids:
                ra = a.get(iid, {}).get(k_sub)
                rb = b.get(iid, {}).get(k_sub)
                if ra is not None and rb is not None:
                    xs.append(ra[key])
                    ys.append(rb[key])
            if not xs:
                continue
            d = np.array(xs) - np.array(ys)
            out.append(
                {
                    "k_sub": int(k_sub),
                    "metric": key,
                    "n": len(d),
                    "delta": float(d.mean()),
                    "ci95": boot_ci(d),
                }
            )
    return out


def verify_arm_dir(
    arm_dir: Path,
    plan_sha: str,
    expected_items: int = 3000,
    expected_cross_k: int = 3616,
) -> tuple[dict[str, Any], list[str]]:
    meta = json.loads((arm_dir / "meta.json").read_text())
    problems = []
    if meta.get("schema") != "krino.rq3_native_control/v1":
        problems.append(f"{arm_dir.name}: schema {meta.get('schema')!r}")
    if meta.get("eval_plan_sha256") != plan_sha:
        problems.append(f"{arm_dir.name}: plan sha mismatch")
    if meta.get("n_items") != expected_items:
        problems.append(
            f"{arm_dir.name}: n_items {meta.get('n_items')} != {expected_items}"
        )
    if meta.get("orders") != list(ORDERS):
        problems.append(f"{arm_dir.name}: orders {meta.get('orders')}")
    if meta.get("n_cross_k_rows") != expected_cross_k:
        problems.append(
            f"{arm_dir.name}: cross-K rows {meta.get('n_cross_k_rows')} != {expected_cross_k}"
        )
    init = meta.get("control_init") or {}
    if init.get("kind") != "pretrained_native_lm_head":
        problems.append(f"{arm_dir.name}: control_init {init.get('kind')!r}")
    for name, digest in (meta.get("file_sha256") or {}).items():
        path = arm_dir / name
        if not path.exists() or sha256_file(path) != digest:
            problems.append(f"{arm_dir.name}: sha mismatch {name}")
    source = meta.get("source_arm") or {}
    if source.get("strategy") != "frozen_head":
        problems.append(
            f"{arm_dir.name}: source strategy {source.get('strategy')!r} != frozen_head"
        )
    source_meta = meta.get("source_meta") or {}
    if source_meta and source_meta.get("checkpoint_sha256") != meta.get(
        "checkpoint_sha256"
    ):
        problems.append(f"{arm_dir.name}: source_meta checkpoint sha mismatch")
    return meta, problems


def contract_metrics_for(
    arm_dir: Path, plan_items: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Per-task canonical/reverse metrics used by the RQ3 summary.

    Task semantics match ``output_semantics``: noul is Bernoulli,
    choice is categorical, score is ordinal over parsed levels.  No metric
    pools tasks.  Score RPS/MAE are level-based.
    """
    canon = {r["id"]: r for r in load_order(arm_dir / "predictions.canonical.jsonl")}
    rev = {r["id"]: r for r in load_order(arm_dir / "predictions.reversed.jsonl")}
    out: dict[str, Any] = {}
    for task in TASKS:
        ids = [
            iid
            for iid, rec in canon.items()
            if rec["q_type"] == task and not rec.get("dup_option_text")
        ]
        if not ids:
            continue
        acc = []
        acc_rev = []
        flip = []
        nll = []
        ece_conf = []
        ece_ok = []
        rps_values = []
        mae_values = []
        top1_levels = []
        for iid in ids:
            rec = canon[iid]
            gold = int(rec["gold"])
            scores = [float(x) for x in rec["scores"]]
            scores_rev = [float(x) for x in rev[iid]["scores"]]
            probs = softmax(scores)
            probs_rev = softmax(scores_rev)
            pred = max(range(len(scores)), key=scores.__getitem__)
            pred_rev = max(range(len(scores_rev)), key=scores_rev.__getitem__)
            acc.append(float(pred == gold))
            acc_rev.append(float(pred_rev == gold))
            flip.append(float(pred != pred_rev))
            nll.append(
                0.5
                * (
                    -math.log(max(probs[gold], 1e-12))
                    - math.log(max(probs_rev[gold], 1e-12))
                )
            )
            if task == "noul":
                conf = max(probs[1], 1.0 - probs[1])
            else:
                conf = max(probs)
            ece_conf.append(conf)
            ece_ok.append(float(pred == gold))
            if task == "score":
                levels = parse_score_levels(plan_items[iid]["texts"])
                gold_level = levels[gold]
                level_probs = level_distribution(scores, levels)
                rps_values.append(rps_level(level_probs, gold_level))
                mae_values.append(level_mae(level_probs, gold_level))
                top1_levels.append(level_probs)
        entry = {
            "n": len(ids),
            "acc": float(np.mean(acc)),
            "acc_reverse": float(np.mean(acc_rev)),
            "flip_canon_vs_rev": float(np.mean(flip)),
            "ece_top1": _ece(ece_conf, ece_ok),
        }
        if task == "noul":
            entry["nll_bernoulli"] = float(np.mean(nll))
        else:
            entry["nll_categorical"] = float(np.mean(nll))
        if task == "score":
            entry["nll_level"] = entry.pop("nll_categorical")
            # The generic loop used option probability; recompute from the
            # ordinal level distribution for the contract's score NLL.
            level_nll = []
            for iid in ids:
                levels = parse_score_levels(plan_items[iid]["texts"])
                gold_level = levels[int(canon[iid]["gold"])]
                p = level_distribution(canon[iid]["scores"], levels)
                pr = level_distribution(rev[iid]["scores"], levels)
                level_nll.append(
                    0.5
                    * (
                        -math.log(max(p[gold_level], 1e-12))
                        - math.log(max(pr[gold_level], 1e-12))
                    )
                )
            entry["nll_level"] = float(np.mean(level_nll))
            entry["rps"] = float(np.mean(rps_values))
            entry["level_mae"] = float(np.mean(mae_values))
            entry["top1_level_acc_secondary"] = float(
                np.mean(
                    [
                        float(
                            max(range(len(p)), key=p.__getitem__)
                            == parse_score_levels(plan_items[iid]["texts"])[
                                int(canon[iid]["gold"])
                            ]
                        )
                        for iid, p in zip(ids, top1_levels)
                    ]
                )
            )
        out[task] = entry
    return out


def _ece(conf: Sequence[float], correct: Sequence[float], bins: int = 10) -> float:
    total = len(conf)
    value = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [
            i
            for i, c in enumerate(conf)
            if (lo <= c < hi) or (b == bins - 1 and c >= hi)
        ]
        if not idx:
            continue
        mean_conf = sum(conf[i] for i in idx) / len(idx)
        mean_acc = sum(correct[i] for i in idx) / len(idx)
        value += len(idx) / total * abs(mean_conf - mean_acc)
    return float(value)


def discover_native_dirs(
    native_root: Path, pattern: str = "*"
) -> tuple[dict[str, Path], list[str]]:
    """Map native tag -> directory from meta, not from directory names.

    ``pattern`` is matched against the directory path relative to
    ``native_root`` at any depth, so ``full_*`` finds both a top-level
    ``full_<tag>`` and a nested ``controls/full_<tag>``.  A tag that appears
    in two directories is a provenance error: the analysis must not silently
    pick one of two runs.
    """
    out: dict[str, Path] = {}
    problems: list[str] = []
    for meta_path in sorted(native_root.rglob("meta.json")):
        rel = meta_path.parent.relative_to(native_root).as_posix()
        if not (fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, f"*/{pattern}")):
            continue
        meta = json.loads(meta_path.read_text())
        tag = meta.get("tag")
        if not tag:
            continue
        if tag in out:
            problems.append(
                f"duplicate native tag {tag}: {out[tag].name} and {meta_path.parent.name}"
            )
            continue
        out[tag] = meta_path.parent
    return out, problems


def build_analysis(
    native_root: Path,
    orders_root: Path,
    plan: Path,
    plan_sha: str,
    runs_root: Path | None = None,
    native_glob: str = "*",
) -> dict[str, Any]:
    items, plan_report = parse_plan(plan, plan_sha)
    plan_items = {it["id"]: it for it in items if it["split"] == "val"}
    problems: list[str] = []
    arms: dict[str, Any] = {}
    per_item: dict[str, Any] = {}
    native_dirs, duplicate_problems = discover_native_dirs(native_root, native_glob)
    problems += duplicate_problems

    for readout in READOUTS:
        for seed in SEEDS:
            tag = f"native_{readout}_s{seed}"
            if tag not in native_dirs:
                problems.append(f"missing native control {tag}")
                continue
            arm_dir = native_dirs[tag]
            meta, probs = verify_arm_dir(arm_dir, plan_report["plan_sha256"])
            source_tag = (meta.get("source_arm") or {}).get("tag")
            source_meta_path = orders_root / str(source_tag) / "meta.json"
            source_meta = None
            if source_tag and source_meta_path.exists():
                source_meta = json.loads(source_meta_path.read_text())
                if source_meta.get("checkpoint_sha256") != meta.get(
                    "checkpoint_sha256"
                ):
                    problems.append(
                        f"{tag}: source checkpoint sha does not match {source_tag}"
                    )
                if source_meta.get("eval_plan_sha256") != meta.get("eval_plan_sha256"):
                    problems.append(
                        f"{tag}: source plan sha does not match {source_tag}"
                    )
                if (source_meta.get("arm") or {}).get("tag") != source_tag:
                    problems.append(f"{tag}: source arm tag mismatch in {source_tag}")
                if (source_meta.get("arm") or {}).get("strategy") != "frozen_head":
                    problems.append(f"{tag}: source {source_tag} is not frozen_head")
            else:
                problems.append(f"{tag}: missing source meta for {source_tag}")
            meta["source_meta"] = source_meta
            problems += probs
            metrics, item_check = task_item_metrics(arm_dir, plan_items)
            if item_check["id_mismatches"]:
                problems += [f"{tag}: {x}" for x in item_check["id_mismatches"]]
            if item_check["n_primary"] != 2999:
                problems.append(f"{tag}: primary n {item_check['n_primary']} != 2999")
            per_item[tag] = metrics
            arms[tag] = {
                "meta": {
                    "readout": readout,
                    "strategy": "native_pretrained",
                    "seed": seed,
                    "budget": 0,
                    "source_arm": {
                        k: (meta.get("source_arm") or {}).get(k)
                        for k in ("tag", "readout", "strategy", "seed", "budget")
                    },
                    "source_meta": {
                        "checkpoint_sha256": (meta.get("source_meta") or {}).get(
                            "checkpoint_sha256"
                        ),
                        "eval_plan_sha256": (meta.get("source_meta") or {}).get(
                            "eval_plan_sha256"
                        ),
                        "arm": {
                            k: ((meta.get("source_meta") or {}).get("arm") or {}).get(k)
                            for k in (
                                "tag",
                                "readout",
                                "strategy",
                                "seed",
                                "budget",
                            )
                        },
                    },
                },
                "order_metrics": order_metrics(arm_dir, plan_items),
                "task_metrics": aggregate_task_metrics(metrics),
                "contract_metrics": contract_metrics_for(arm_dir, plan_items),
            }

            frozen_tag = f"{readout}_frozen_head_s{seed}"
            frozen_dir = orders_root / frozen_tag
            if not (frozen_dir / "meta.json").exists():
                problems.append(f"missing existing frozen-head control {frozen_tag}")
                continue
            frozen_metrics, frozen_check = task_item_metrics(frozen_dir, plan_items)
            if frozen_check["n_primary"] != 2999:
                problems.append(
                    f"{frozen_tag}: primary n {frozen_check['n_primary']} != 2999"
                )
            per_item[frozen_tag] = frozen_metrics
            arms[frozen_tag] = {
                "meta": {
                    "readout": readout,
                    "strategy": "frozen_head",
                    "seed": seed,
                    "budget": 900,
                },
                "order_metrics": order_metrics(frozen_dir, plan_items),
                "task_metrics": aggregate_task_metrics(frozen_metrics),
                "contract_metrics": contract_metrics_for(frozen_dir, plan_items),
            }
            if runs_root is not None:
                summary_path = runs_root / frozen_tag / "eval/summary.json"
                if summary_path.exists():
                    stored = json.loads(summary_path.read_text())
                    arms[frozen_tag]["stored_eval_summary_tag"] = frozen_tag
                    for task in TASKS:
                        for key in (
                            "acc",
                            "rps",
                            "level_mae",
                            "nll_categorical",
                            "nll_bernoulli",
                            "nll_level",
                        ):
                            got = (
                                arms[frozen_tag]["contract_metrics"]
                                .get(task, {})
                                .get(key)
                            )
                            want = stored.get("per_task", {}).get(task, {}).get(key)
                            if (
                                got is not None
                                and want is not None
                                and abs(got - want) > 1e-12
                            ):
                                problems.append(
                                    f"{frozen_tag}: recomputed {task}.{key}={got} != stored {want}"
                                )

    contrasts = []
    for readout in READOUTS:
        for seed in SEEDS:
            native_tag = f"native_{readout}_s{seed}"
            frozen_tag = f"{readout}_frozen_head_s{seed}"
            if native_tag not in per_item or frozen_tag not in per_item:
                continue
            for task in TASKS:
                a = per_item[native_tag][task]
                b = per_item[frozen_tag][task]
                ids = sorted(set(a) & set(b))
                metrics = [
                    "order_acc_mean",
                    "order_nll_mean",
                    "canonical_acc",
                    "canonical_nll",
                ]
                if task == "score":
                    metrics += [
                        "order_level_nll_mean",
                        "canonical_level_nll",
                        "rps",
                        "level_mae",
                        "level_top1_acc",
                    ]
                for metric in metrics:
                    contrasts.append(
                        {
                            "readout": readout,
                            "seed": seed,
                            "a": "native",
                            "b": "frozen_head",
                            "task": task,
                            "metric": metric,
                            **paired_metric(a, b, ids, metric),
                        }
                    )
            native_dir = native_dirs[native_tag]
            frozen_dir = orders_root / frozen_tag
            native_ck = _cross_k_items(native_dir)
            frozen_ck = _cross_k_items(frozen_dir)
            choice_ids = sorted(
                set(per_item[native_tag]["choice"])
                & set(per_item[frozen_tag]["choice"])
            )
            for entry in paired_cross_k(native_ck, frozen_ck, choice_ids):
                contrasts.append(
                    {
                        "readout": readout,
                        "seed": seed,
                        "a": "native",
                        "b": "frozen_head",
                        "task": "choice",
                        **entry,
                    }
                )

    # Existing trained strategies vs native, on the same four-order instrument.
    for readout in READOUTS:
        for seed in SEEDS:
            native_tag = f"native_{readout}_s{seed}"
            if native_tag not in per_item:
                continue
            for strategy in ("frozen_head", "joint", "lora"):
                tag = f"{readout}_{strategy}_s{seed}"
                if tag == f"{readout}_frozen_head_s{seed}" or tag not in per_item:
                    if not (orders_root / tag / "meta.json").exists():
                        continue
                    metrics, _check = task_item_metrics(orders_root / tag, plan_items)
                    per_item[tag] = metrics
                    arms.setdefault(
                        tag,
                        {
                            "meta": {
                                "readout": readout,
                                "strategy": strategy,
                                "seed": seed,
                            },
                            "order_metrics": order_metrics(
                                orders_root / tag, plan_items
                            ),
                            "task_metrics": aggregate_task_metrics(metrics),
                        },
                    )
                for task in TASKS:
                    a = per_item[tag][task]
                    b = per_item[native_tag][task]
                    ids = sorted(set(a) & set(b))
                    for metric in (
                        "order_acc_mean",
                        "order_nll_mean",
                        "canonical_acc",
                        "canonical_nll",
                    ) + (
                        (
                            "order_level_nll_mean",
                            "canonical_level_nll",
                        )
                        if task == "score"
                        else ()
                    ):
                        contrasts.append(
                            {
                                "readout": readout,
                                "seed": seed,
                                "a": strategy,
                                "b": "native",
                                "task": task,
                                "metric": metric,
                                **paired_metric(a, b, ids, metric),
                            }
                        )

    return {
        "schema": SCHEMA,
        "scope": SCOPE,
        "design": {
            "native": "pretrained Qwen3-Reranker-0.6B native LM-head readout; no head, no LoRA state, no checkpoint load",
            "frozen_head": "existing 900-step linear head on the frozen backbone (same readout and seed)",
            "eval_plan_sha256": plan_report["plan_sha256"],
            "orders": list(ORDERS),
            "cross_k_subsets": [2, 3, 4],
            "n_items": 3000,
            "n_primary": 2999,
            "id_matching": "exact per-item ids shared across native, frozen-head and adapted arms",
            "score_metrics": "level-based RPS/MAE parsed from option texts",
        },
        "verification": {"ok": not problems, "problems": problems},
        "arms": arms,
        "paired_contrasts": contrasts,
    }


def _cross_k_items(arm_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Per-item cross-K metrics for paired contrasts (choice only)."""
    canon = {r["id"]: r for r in load_order(arm_dir / "predictions.canonical.jsonl")}
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for line in (arm_dir / "cross_k.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        full = softmax(canon[rec["id"]]["scores"])
        restricted = [full[j] for j in rec["indices"]]
        total = sum(restricted)
        restricted = [v / total for v in restricted]
        sub = softmax(rec["scores"])
        out[rec["id"]][str(rec["k_sub"])] = {
            "tv": tv(restricted, sub),
            "acc_subset": float(
                int(max(range(len(sub)), key=sub.__getitem__)) == rec["gold_in_subset"]
            ),
            "acc_full_restricted": float(
                int(max(range(len(restricted)), key=restricted.__getitem__))
                == rec["gold_in_subset"]
            ),
        }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native-root", type=Path, required=True)
    p.add_argument("--orders-root", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="existing runs with eval/summary.json",
    )
    p.add_argument(
        "--native-glob",
        default="*",
        help="directory glob under --native-root for full controls; use 'full_*' when smoke/repro dirs share tags",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = build_analysis(
        a.native_root, a.orders_root, a.plan, a.plan_sha256, a.runs_root, a.native_glob
    )
    a.out.write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {
                "ok": result["verification"]["ok"],
                "arms": len(result["arms"]),
                "contrasts": len(result["paired_contrasts"]),
                "out": str(a.out),
            }
        )
    )
    return 0 if result["verification"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
