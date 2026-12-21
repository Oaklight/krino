"""Companion contract checks for ``krino.output_semantics/1.0``.

Canonical semantics and proper scores live in
``model/evaluation/output_semantics.py`` (commit ``c8c2253``).  This module
holds the checks the pilot/full study need on top of those losses, using only
NumPy and the canonical per-item probability dicts (no duplicate proper-score
implementation):

* order invariance (canonical vs reversed or any two display orders),
* choice candidate-subset invariance (Section 6.2 of note 324),
* abstention risk-coverage curves and AURC (Section 4/6 of note 324),
* ordinal-calibration reliability for score: threshold-averaged reliability of
  ``P(L <= t)`` and expected-level reliability ``E[L]`` vs mean gold level.

Probability dicts are the canonical natural-order outputs of the canonical
module: ``{"p_yes": float}`` (noul), ``{"probs": [...]}`` (choice),
``{"probs_by_level": [...], "levels": [...]}`` (score).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

CONTRACT_VERSION = "krino.output_semantics/1.0"


# ---------------------------------------------------------------------------
# Order invariance
# ---------------------------------------------------------------------------


def order_invariance(
    task: str,
    canon: Sequence[dict[str, Any]],
    rev: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Paired comparison of two display orders in natural option order."""
    if len(canon) != len(rev):
        raise ValueError("order lists must have the same length")
    n = len(canon)
    if n == 0:
        raise ValueError("no items")
    if task == "noul":
        dp = [abs(float(a["p_yes"]) - float(b["p_yes"])) for a, b in zip(canon, rev)]
        flip = [
            int((float(a["p_yes"]) >= 0.5) != (float(b["p_yes"]) >= 0.5))
            for a, b in zip(canon, rev)
        ]
        return {
            "n": n,
            "mean_abs_dp_yes": float(np.mean(dp)),
            "max_abs_dp_yes": float(np.max(dp)),
            "top1_flip": float(np.mean(flip)),
        }
    if task == "choice":
        tvs = []
        flips = []
        for a, b in zip(canon, rev):
            pa = np.asarray(a["probs"], dtype=np.float64)
            pb_ = np.asarray(b["probs"], dtype=np.float64)
            if pa.shape != pb_.shape:
                raise ValueError("choice orders must share the option set")
            tvs.append(0.5 * float(np.sum(np.abs(pa - pb_))))
            flips.append(int(np.argmax(pa) != np.argmax(pb_)))
        return {
            "n": n,
            "mean_total_variation": float(np.mean(tvs)),
            "max_total_variation": float(np.max(tvs)),
            "top1_flip": float(np.mean(flips)),
        }
    if task == "score":
        tvs = []
        flips = []
        des = []
        for a, b in zip(canon, rev):
            pa = np.asarray(a["probs_by_level"], dtype=np.float64)
            pb_ = np.asarray(b["probs_by_level"], dtype=np.float64)
            levels = np.asarray(a["levels"], dtype=np.float64)
            if pa.shape != pb_.shape or levels.shape != pa.shape:
                raise ValueError("score orders must share the rubric levels")
            tvs.append(0.5 * float(np.sum(np.abs(pa - pb_))))
            flips.append(int(np.argmax(pa) != np.argmax(pb_)))
            des.append(abs(float(np.dot(levels, pa) - np.dot(levels, pb_))))
        return {
            "n": n,
            "mean_total_variation": float(np.mean(tvs)),
            "max_total_variation": float(np.max(tvs)),
            "top1_flip": float(np.mean(flips)),
            "mean_abs_expected_level_shift": float(np.mean(des)),
        }
    raise ValueError(f"unknown task {task!r}")


# ---------------------------------------------------------------------------
# Choice candidate-subset invariance
# ---------------------------------------------------------------------------


def candidate_subset_invariance(
    full_probs: Sequence[float],
    subset_probs: Sequence[float],
    subset_indices: Sequence[int],
    gold_in_subset: int,
) -> dict[str, Any]:
    """Compare full-set vs subset-set choice conditioning on shared options.

    ``subset_indices[s]`` is the index in ``full_probs`` of subset option s;
    ``gold_in_subset`` is the gold index in subset coordinates.  The full
    distribution is restricted to the subset and renormalised.
    """
    f = np.asarray(full_probs, dtype=np.float64)
    s = np.asarray(subset_probs, dtype=np.float64)
    idx = np.asarray(subset_indices, dtype=np.int64)
    if f.ndim != 1 or s.ndim != 1 or idx.ndim != 1 or s.size != idx.size:
        raise ValueError("bad shapes")
    fs = f[idx]
    fs = fs / fs.sum()
    s = s / s.sum()
    g = int(gold_in_subset)
    if not (0 <= g < s.size):
        raise ValueError("gold_in_subset out of range")
    nll_f = -math.log(max(float(fs[g]), 1e-12))
    nll_s = -math.log(max(float(s[g]), 1e-12))
    return {
        "total_variation": 0.5 * float(np.sum(np.abs(fs - s))),
        "nll_full_restricted": nll_f,
        "nll_subset": nll_s,
        "delta_nll": nll_s - nll_f,
    }


# ---------------------------------------------------------------------------
# Abstention risk-coverage
# ---------------------------------------------------------------------------


def risk_coverage(
    confidences: Sequence[float],
    losses: Sequence[float],
    coverages: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> dict[str, Any]:
    """Risk-coverage curve after accepting the most confident items.

    ``losses`` is a non-negative per-item loss (0/1 error for label risk, or
    |E[L] - gold| for score MAE risk).  AURC is the trapezoidal area under
    risk vs coverage over the reported grid.
    """
    c = np.asarray(confidences, dtype=np.float64)
    l = np.asarray(losses, dtype=np.float64)
    if c.shape != l.shape or c.ndim != 1 or c.size == 0:
        raise ValueError("confidences and losses must be equal non-empty 1-D arrays")
    if np.any(l < 0):
        raise ValueError("losses must be non-negative")
    order = np.argsort(-c, kind="stable")
    l = l[order]
    n = l.size
    pts = []
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        pts.append(
            {
                "coverage": k / n,
                "threshold": float(c[order][k - 1]),
                "risk": float(l[:k].mean()),
            }
        )
    xs = np.array([0.0] + [p["coverage"] for p in pts])
    ys = np.array([float(l.mean())] + [p["risk"] for p in pts])
    if hasattr(np, "trapezoid"):
        aurc = float(np.trapezoid(ys, xs))
    else:  # pragma: no cover - older NumPy
        aurc = float(np.trapz(ys, xs))
    return {"n": n, "points": pts, "aurc": aurc}


# ---------------------------------------------------------------------------
# Ordinal-calibration reliability for score
# ---------------------------------------------------------------------------


def _reliability_binary(
    probs: Sequence[float], labels: Sequence[int], bins: int = 10
) -> dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError("probs and labels must have the same shape")
    rows = []
    ece = 0.0
    n = p.size
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        mask = (p >= lo) & (p < hi if b < bins - 1 else p <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append({"bin": b, "lo": lo, "hi": hi, "n": 0})
            continue
        mp = float(p[mask].mean())
        my = float(y[mask].mean())
        rows.append({"bin": b, "lo": lo, "hi": hi, "n": cnt, "mean_prob": mp, "mean_label": my})
        ece += cnt / n * abs(mp - my)
    return {"n": n, "bins": rows, "ece": float(ece)}


def ordinal_threshold_reliability(
    probs_by_level: Sequence[Sequence[float]],
    gold_levels: Sequence[int],
    bins: int = 10,
) -> dict[str, Any]:
    """Threshold-averaged reliability of cumulative ``P(L <= t)`` vs ``1[gold <= t]``."""
    if len(probs_by_level) != len(gold_levels):
        raise ValueError("row counts differ")
    th_p: list[float] = []
    th_y: list[float] = []
    per_threshold: dict[int, dict[str, Any]] = {}
    by_t: dict[int, tuple[list[float], list[float]]] = {}
    for p_raw, gl_raw in zip(probs_by_level, gold_levels):
        p = np.asarray(p_raw, dtype=np.float64)
        if p.ndim != 1 or p.size < 2:
            raise ValueError("score row needs a 1-D distribution over >=2 levels")
        p = p / p.sum()
        gl = int(gl_raw)
        if not (0 <= gl < p.size):
            raise ValueError("gold level out of range")
        for t in range(p.size - 1):
            f = float(p[: t + 1].sum())
            y = float(gl <= t)
            th_p.append(f)
            th_y.append(y)
            by_t.setdefault(t, ([], []))[0].append(f)
            by_t[t][1].append(y)
    pooled = _reliability_binary(th_p, th_y, bins=bins)
    for t, (ps, ys) in sorted(by_t.items()):
        per_threshold[t] = _reliability_binary(ps, ys, bins=bins)
    return {
        "threshold_avg_ece": pooled["ece"],
        "threshold_avg_reliability": pooled,
        "per_threshold": per_threshold,
    }


def expected_level_reliability(
    probs_by_level: Sequence[Sequence[float]],
    gold_levels: Sequence[int],
    bins: int | None = None,
) -> dict[str, Any]:
    """Reliability of the expected ordinal level against mean gold level."""
    if len(probs_by_level) != len(gold_levels):
        raise ValueError("row counts differ")
    expected = []
    golds = []
    levels = []
    for p_raw, gl_raw in zip(probs_by_level, gold_levels):
        p = np.asarray(p_raw, dtype=np.float64)
        p = p / p.sum()
        e = float(np.dot(np.arange(p.size, dtype=np.float64), p))
        expected.append(e)
        golds.append(float(gl_raw))
        levels.append(p.size)
    e_arr = np.asarray(expected)
    g_arr = np.asarray(golds)
    max_levels = max(levels) if levels else 0
    out_bins = []
    max_bias = 0.0
    for lv in range(max_levels):
        # nearest-level bins of E[L]; the final level is included in the top bin
        if lv < max_levels - 1:
            mask = (e_arr >= lv - 0.5) & (e_arr < lv + 0.5)
        else:
            mask = (e_arr >= lv - 0.5) & (e_arr <= lv + 0.5)
        cnt = int(mask.sum())
        if cnt == 0:
            out_bins.append({"level_bin": lv, "n": 0})
            continue
        me = float(e_arr[mask].mean())
        mg = float(g_arr[mask].mean())
        out_bins.append(
            {"level_bin": lv, "n": cnt, "mean_expected_level": me, "mean_gold_level": mg}
        )
        max_bias = max(max_bias, abs(me - mg))
    return {
        "n": len(expected),
        "bins": out_bins,
        "max_abs_bias": max_bias,
        "mean_expected_level": float(e_arr.mean()),
        "mean_gold_level": float(g_arr.mean()),
    }
