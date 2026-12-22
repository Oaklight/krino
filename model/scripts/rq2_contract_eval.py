"""Torch-free contract checks wired into the full-study evaluator.

Implements the output-semantics/1.0 companion checks on top of the canonical
module ``model/evaluation/output_semantics.py`` and ``model/scripts/contract_checks.py``:

* per-task abstention risk-coverage curves and AURC from canonical-order
  probabilities (noul: label error; choice: label error; score: label error and
  expected-level MAE);
* per-rubric and per-level-count ordinal reliability for score (threshold
  averaged cumulative reliability, expected-level reliability);
* choice cross-K candidate-set invariance: deterministic natural-option subsets
  of each choice item, re-scored on the subset, compared with the full-set
  distribution restricted to the subset and renormalised;
* explicit masked (``answerable:false``) and excluded (duplicate option texts,
  explicit ids) counts, plus an included-sensitivity block for excluded rows.

Everything here is pure Python/NumPy so the wiring can be tested on CPU
without torch or model weights.  The study script only supplies per-item score
vectors and calls ``summarize_evaluation`` / ``evaluate_choice_cross_k``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from model.evaluation import output_semantics as osem
from model.scripts import contract_checks as checks
from model.scripts import rq2_calibration_gate as cal_gate

DEFAULT_COVERAGES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def has_duplicate_option_texts(texts: Sequence[Any]) -> bool:
    """Option duplication uses the gate's lowercase/whitespace normalisation."""
    return cal_gate.has_duplicate_option_texts(texts)


# ---------------------------------------------------------------------------
# Per-item canonical probabilities
# ---------------------------------------------------------------------------


def _order_scores(rec: dict[str, Any], order: str) -> list[float]:
    if order == "canonical":
        return list(rec["scores"])
    if order == "reverse":
        return list(rec["scores_rev"])
    raise ValueError(f"order must be 'canonical' or 'reverse', got {order!r}")


def probabilities_for_record(
    rec: dict[str, Any], item: dict[str, Any], order: str = "canonical"
) -> dict[str, Any]:
    """Canonical natural-order probabilities for one prediction record."""
    scores = _order_scores(rec, order)
    texts = list(item["texts"])
    q = rec["q_type"]
    if q == "noul":
        if len(scores) != 2:
            raise ValueError(f"noul needs two logits, got {len(scores)}")
        if texts != ["no", "yes"]:
            raise ValueError(f"noul natural order must be ['no','yes'], got {texts!r}")
        return {"p_yes": float(osem.softmax(scores)[1])}
    if q == "choice":
        if len(scores) != len(texts):
            raise ValueError("choice scores and texts must have the same length")
        return {"probs": [float(x) for x in osem.softmax(scores)]}
    if q == "score":
        levels = osem.parse_score_levels(texts)
        if len(scores) != len(levels):
            raise ValueError("score scores and levels must have the same length")
        return {
            "probs_by_level": [float(x) for x in osem.level_distribution(scores, levels)],
            "levels": list(range(len(levels))),
            "option_levels": levels,
        }
    raise ValueError(f"unknown q_type {q!r}")


def score_gold_level(rec: dict[str, Any], item: dict[str, Any]) -> int:
    levels = osem.parse_score_levels(item["texts"])
    gold_index = int(rec["gold"])
    if not (0 <= gold_index < len(levels)):
        raise ValueError("score gold option index out of range")
    return levels[gold_index]


# ---------------------------------------------------------------------------
# Risk-coverage / AURC
# ---------------------------------------------------------------------------


def risk_coverage_report(
    recs: Sequence[dict[str, Any]],
    plan_items: dict[str, dict[str, Any]],
    order: str = "canonical",
    coverages: Sequence[float] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    """Per-task risk-coverage curves and AURC on raw canonical probabilities.

    Confidence = max probability of the reported item distribution
    (max(p_yes, 1-p_yes) for noul; max option probability for choice;
    max level probability for score).  Losses are 0/1 top-1 error for every
    task, plus |E[L] - L_gold| for score.
    """
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by[r["q_type"]].append(r)
    out: dict[str, Any] = {}
    for task in ("noul", "choice", "score"):
        rows = by.get(task, [])
        if not rows:
            continue
        conf: list[float] = []
        err: list[float] = []
        mae: list[float] = []
        for rec in rows:
            item = plan_items[rec["id"]]
            pr = probabilities_for_record(rec, item, order=order)
            if task == "noul":
                p_yes = pr["p_yes"]
                pred = 1 if p_yes >= 0.5 else 0
                conf.append(max(p_yes, 1.0 - p_yes))
                err.append(float(int(pred != int(rec["gold"]))))
            elif task == "choice":
                probs = pr["probs"]
                pred = max(range(len(probs)), key=lambda i: probs[i])
                conf.append(max(probs))
                err.append(float(int(pred != int(rec["gold"]))))
            else:
                probs = pr["probs_by_level"]
                levels = pr["levels"]
                gold_level = score_gold_level(rec, item)
                pred_level = max(range(len(probs)), key=lambda i: probs[i])
                exp_level = float(osem.expected_level(probs))
                conf.append(max(probs))
                err.append(float(int(pred_level != gold_level)))
                mae.append(abs(exp_level - gold_level))
        entry: dict[str, Any] = {
            "n": len(rows),
            "order": order,
            "confidence": "max_probability",
            "label_error": checks.risk_coverage(conf, err, coverages=coverages),
        }
        if task == "score":
            entry["expected_level_mae"] = checks.risk_coverage(conf, mae, coverages=coverages)
        out[task] = entry
    return out


# ---------------------------------------------------------------------------
# Per-rubric ordinal reliability for score
# ---------------------------------------------------------------------------


def _normalised_rubric(texts: Sequence[str]) -> tuple[int, tuple[str, ...]]:
    levels = osem.parse_score_levels(texts)
    ordered = [
        " ".join(str(t).strip().split())
        for _, t in sorted(zip(levels, texts), key=lambda p: p[0])
    ]
    return len(levels), tuple(ordered)


def rubric_id(texts: Sequence[str]) -> str:
    """Stable id for one exact rubric (normalised level-ordered texts)."""
    lvl, norm = _normalised_rubric(texts)
    digest = hashlib.sha256("\n".join(norm).encode("utf-8")).hexdigest()[:12]
    return f"L{lvl}-{digest}"


def _reliability_entry(
    probs_rows: Sequence[Sequence[float]],
    gold_levels: Sequence[int],
    bins: int,
) -> dict[str, Any]:
    tr = checks.ordinal_threshold_reliability(probs_rows, gold_levels, bins=bins)
    er = checks.expected_level_reliability(probs_rows, gold_levels)
    return {
        "n": len(gold_levels),
        "threshold_avg_ece": tr["threshold_avg_ece"],
        "threshold_avg_reliability": tr["threshold_avg_reliability"],
        "per_threshold": tr["per_threshold"],
        "expected_level_reliability": er,
    }


def per_rubric_ordinal_reliability(
    recs: Sequence[dict[str, Any]],
    plan_items: dict[str, dict[str, Any]],
    order: str = "canonical",
    bins: int = 10,
) -> dict[str, Any]:
    """Ordinal reliability of score rows, grouped by exact rubric and by L."""
    rows = [r for r in recs if r["q_type"] == "score"]
    if not rows:
        return {
            "n": 0,
            "order": order,
            "bins": bins,
            "by_rubric": {},
            "by_level_count": {},
            "note": "no score rows",
        }
    by_rubric: dict[str, list[tuple[list[float], int, str]]] = defaultdict(list)
    by_level: dict[int, list[tuple[list[float], int]]] = defaultdict(list)
    for rec in rows:
        item = plan_items[rec["id"]]
        texts = item["texts"]
        lvl, _ = _normalised_rubric(texts)
        rid = rubric_id(texts)
        pr = probabilities_for_record(rec, item, order=order)
        gold_level = score_gold_level(rec, item)
        source = str(rec.get("source", item.get("source", "?")))
        by_rubric[rid].append((pr["probs_by_level"], gold_level, source))
        by_level[lvl].append((pr["probs_by_level"], gold_level))

    out_rubric: dict[str, Any] = {}
    for rid, entries in sorted(by_rubric.items()):
        probs = [e[0] for e in entries]
        golds = [e[1] for e in entries]
        sources = sorted({e[2] for e in entries})
        item_out = _reliability_entry(probs, golds, bins)
        item_out["level_count"] = len(probs[0])
        item_out["sources"] = sources
        item_out["descriptive_only"] = len(entries) < 2
        out_rubric[rid] = item_out
    out_level: dict[str, Any] = {}
    for lvl, entries in sorted(by_level.items()):
        probs = [e[0] for e in entries]
        golds = [e[1] for e in entries]
        item_out = _reliability_entry(probs, golds, bins)
        item_out["level_count"] = lvl
        out_level[str(lvl)] = item_out
    return {
        "n": len(rows),
        "order": order,
        "bins": bins,
        "by_rubric": out_rubric,
        "by_level_count": out_level,
        "n_rubric_groups": len(out_rubric),
        "n_singleton_rubric_groups": sum(
            1 for v in out_rubric.values() if v["n"] == 1
        ),
        "note": (
            "exact normalised level-ordered rubric texts; groups with n<2 are "
            "descriptive only; by_level_count aggregates across rubric wording"
        ),
    }


# ---------------------------------------------------------------------------
# Choice cross-K candidate-set invariance
# ---------------------------------------------------------------------------


def subset_spec(
    item: dict[str, Any], k_sub: int, seed: int = 0
) -> dict[str, Any] | None:
    """Deterministic natural-option subset of size ``k_sub`` containing gold.

    Returns None when the item has natural K <= ``k_sub`` (no proper subset).
    Option order in the subset item stays natural (ascending full-set index).
    """
    if k_sub < 2:
        raise ValueError("k_sub must be at least 2")
    texts = list(item["texts"])
    k = len(texts)
    if k_sub >= k:
        return None
    gold = int(item["gold"])
    if not (0 <= gold < k):
        raise ValueError("gold out of range")
    rng = random.Random(f"rq2-subset:{seed}:{item['id']}:{k_sub}:{k}")
    others = [i for i in range(k) if i != gold]
    chosen = set(rng.sample(others, k_sub - 1))
    chosen.add(gold)
    indices = sorted(chosen)
    gold_in_subset = indices.index(gold)
    sub = dict(item)
    sub["texts"] = [texts[i] for i in indices]
    sub["gold"] = gold_in_subset
    sub["k"] = k_sub
    return {
        "indices": indices,
        "gold_in_subset": gold_in_subset,
        "item": sub,
    }


def _scorer_scores(scorer: Any, item: dict[str, Any], order: list[int]) -> list[float]:
    if callable(scorer):
        return [float(x) for x in scorer(item, order)]
    if not hasattr(scorer, "scores"):
        raise TypeError("scorer must be callable or expose .scores(item, order, grad=False)")
    val = scorer.scores(item, order, grad=False)
    for attr in ("detach", "float", "cpu", "tolist"):
        if hasattr(val, attr):
            val = getattr(val, attr)()
    return [float(x) for x in val]


def _bootstrap_ci(
    values: Sequence[float], n_boot: int, seed: int, alpha: float = 0.05
) -> list[float] | None:
    n = len(values)
    if n == 0:
        return None
    if n == 1 or n_boot <= 0:
        return [float(values[0]), float(values[0])]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int((alpha / 2) * (len(means) - 1))]
    hi = means[int((1 - alpha / 2) * (len(means) - 1))]
    return [float(lo), float(hi)]


def evaluate_choice_cross_k(
    scorer: Any,
    items: Sequence[dict[str, Any]],
    k_subsets: Sequence[int],
    seed: int = 0,
    n_boot: int = 1000,
    boot_seed: int = 0,
) -> dict[str, Any]:
    """Choice candidate-subset invariance over deterministic subsets.

    For each choice item with natural K > k_sub, build a natural-option subset
    of size k_sub containing the gold option, score the subset item with the
    same model in canonical order, and compare the subset distribution with the
    full-set canonical distribution restricted to the subset and renormalised
    (contract_check ``candidate_subset_invariance``).  Reports per-k_sub means,
    item-bootstrap 95% CIs for mean TV and mean delta NLL (subset - full
    restricted), and skipped counts.
    """
    choice_items = sorted(
        [it for it in items if it.get("q_type") == "choice"],
        key=lambda it: str(it["id"]),
    )
    subs = sorted({int(k) for k in k_subsets})
    out: dict[str, Any] = {
        "contract_version": osem.CONTRACT_VERSION,
        "n_choice_items": len(choice_items),
        "natural_k_values": sorted({len(it["texts"]) for it in choice_items}),
        "order": "canonical",
        "subset_choice": "deterministic random natural-option subsets containing gold",
        "seed": seed,
        "subsets": {},
    }
    if not choice_items or not subs:
        out["note"] = "no choice items or no k_subsets given"
        return out
    full_scores: dict[str, list[float]] = {}
    for it in choice_items:
        full_scores[it["id"]] = _scorer_scores(scorer, it, list(range(len(it["texts"]))))
    for k_sub in subs:
        tvs: list[float] = []
        d_nlls: list[float] = []
        nll_sub: list[float] = []
        nll_full: list[float] = []
        skipped = 0
        for it in choice_items:
            spec = subset_spec(it, k_sub, seed=seed)
            if spec is None:
                skipped += 1
                continue
            full_probs = osem.softmax(full_scores[it["id"]])
            sub_scores = _scorer_scores(
                scorer, spec["item"], list(range(len(spec["item"]["texts"])))
            )
            sub_probs = osem.softmax(sub_scores)
            res = checks.candidate_subset_invariance(
                full_probs=full_probs,
                subset_probs=sub_probs,
                subset_indices=spec["indices"],
                gold_in_subset=spec["gold_in_subset"],
            )
            tvs.append(res["total_variation"])
            d_nlls.append(res["delta_nll"])
            nll_sub.append(res["nll_subset"])
            nll_full.append(res["nll_full_restricted"])
        n = len(tvs)
        out["subsets"][str(k_sub)] = {
            "k_subset": k_sub,
            "n_compared": n,
            "n_skipped_natural_k_le_subset": skipped,
            "vacuous": n == 0,
            "status": "ok" if n else "vacuous_no_natural_k_gt_subset",
            "mean_total_variation": (sum(tvs) / n) if n else None,
            "total_variation_ci95": _bootstrap_ci(tvs, n_boot, boot_seed + k_sub),
            "mean_delta_nll": (sum(d_nlls) / n) if n else None,
            "delta_nll_ci95": _bootstrap_ci(d_nlls, n_boot, boot_seed + 1000 + k_sub),
            "mean_nll_subset": (sum(nll_sub) / n) if n else None,
            "mean_nll_full_restricted": (sum(nll_full) / n) if n else None,
        }
    vacuous = sorted(
        int(k) for k, v in out["subsets"].items() if v["n_compared"] == 0
    )
    if vacuous:
        max_natural = max((len(it["texts"]) for it in choice_items), default=0)
        out["vacuous_subsets"] = vacuous
        out["warning"] = (
            f"requested cross-K subset(s) {vacuous} have n_compared=0: no choice "
            f"item has natural K > k_subset (max natural K={max_natural}); "
            "use distractor-grown items or smaller k_subsets for candidate-set invariance"
        )
    return out


# ---------------------------------------------------------------------------
# Explicit masked / excluded counts and evaluation summary
# ---------------------------------------------------------------------------


def excluded_ids_for(
    recs: Sequence[dict[str, Any]],
    plan_items: dict[str, dict[str, Any]],
    extra_excluded_ids: Iterable[str] = (),
) -> dict[str, list[str]]:
    """Ids excluded from primary metrics, by reason."""
    scored_ids = {str(r["id"]) for r in recs}
    duplicates = sorted(
        rid
        for rid, it in plan_items.items()
        if rid in scored_ids and has_duplicate_option_texts(it["texts"])
    )
    explicit = sorted({str(x) for x in extra_excluded_ids})
    return {"duplicate_option_text": duplicates, "explicit_ids": explicit}


def primary_records(
    recs: Sequence[dict[str, Any]],
    plan_items: dict[str, dict[str, Any]],
    extra_excluded_ids: Iterable[str] = (),
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    reasons = excluded_ids_for(recs, plan_items, extra_excluded_ids)
    excluded = set(reasons["duplicate_option_text"]) | set(reasons["explicit_ids"])
    keep = [r for r in recs if str(r["id"]) not in excluded]
    return keep, reasons


def counts_summary(
    recs: Sequence[dict[str, Any]],
    plan_items: dict[str, dict[str, Any]],
    masked_rows: int = 0,
    extra_excluded_ids: Iterable[str] = (),
    plan_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Explicit counts of masked rows and excluded prediction rows."""
    reasons = excluded_ids_for(recs, plan_items, extra_excluded_ids)
    excluded = set(reasons["duplicate_option_text"]) | set(reasons["explicit_ids"])
    excluded_recs = [r for r in recs if str(r["id"]) in excluded]
    primary = [r for r in recs if str(r["id"]) not in excluded]
    out: dict[str, Any] = {
        "n_predictions": len(recs),
        "n_primary": len(primary),
        "n_excluded_predictions": len(excluded_recs),
        "excluded_ids": sorted(excluded),
        "excluded_reasons": {
            "duplicate_option_text": reasons["duplicate_option_text"],
            "explicit_ids": reasons["explicit_ids"],
        },
        "masked_answerable_false": int(masked_rows),
        "per_task_predictions": dict(Counter(r["q_type"] for r in recs)),
        "per_task_primary": dict(Counter(r["q_type"] for r in primary)),
        "per_task_excluded": dict(Counter(r["q_type"] for r in excluded_recs)),
        "n_plan_items": len(plan_items),
    }
    if plan_meta:
        out["plan"] = plan_meta
    return out


def summarize_evaluation(
    recs: Sequence[dict[str, Any]],
    plan_items: dict[str, dict[str, Any]],
    *,
    scope: str,
    contract_version: str | None = None,
    plan_counts: dict[str, Any] | None = None,
    extra_excluded_ids: Iterable[str] = (),
    cross_k_invariance: dict[str, Any] | None = None,
    order: str = "canonical",
    bins: int = 10,
) -> dict[str, Any]:
    """Assemble the contract summary with checks wired in.

    Primary metrics exclude duplicate-option-text rows and explicit
    ``extra_excluded_ids``; the same rows are reported in ``counts`` and an
    ``excluded_sensitivity`` block gives the included-all per-task metrics when
    anything was excluded.  ``plan_counts`` carries the masked row count and
    plan metadata from ``parse_plan_report``.
    """
    primary, reasons = primary_records(recs, plan_items, extra_excluded_ids)
    metrics = osem.evaluate_predictions(primary, plan_items)
    checks_out = {
        "contract_version": checks.CONTRACT_VERSION,
        "risk_coverage": risk_coverage_report(primary, plan_items, order=order),
        "score_ordinal_reliability": per_rubric_ordinal_reliability(
            primary, plan_items, order=order, bins=bins
        ),
        "choice_cross_k_invariance": cross_k_invariance,
    }
    counts = counts_summary(
        recs,
        plan_items,
        masked_rows=int((plan_counts or {}).get("masked_answerable_false", 0)),
        extra_excluded_ids=extra_excluded_ids,
        plan_meta=plan_counts,
    )
    out: dict[str, Any] = {
        "scope": scope,
        "contract_version": contract_version or osem.CONTRACT_VERSION,
        "n_items": len(recs),
        "n_primary_items": len(primary),
        "per_task": metrics["per_task"],
        "mixed_diagnostic": {
            "n_items": len(recs),
            "note": "NOT a proper score: pools Bernoulli, categorical and ordinal tasks; report per_task only",
        },
        "counts": counts,
        "contract_checks": checks_out,
    }
    excluded = set(reasons["duplicate_option_text"]) | set(reasons["explicit_ids"])
    if excluded and len(primary) != len(recs):
        included_all = osem.evaluate_predictions(recs, plan_items)
        out["excluded_sensitivity"] = {
            "description": "per-task metrics with excluded rows included (not primary)",
            "n_items": len(recs),
            "per_task": included_all["per_task"],
        }
    return out


def load_predictions(path: Path) -> list[dict[str, Any]]:
    """Read a predictions.jsonl into records."""
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def plan_item_map(items: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(it["id"]): it for it in items}
