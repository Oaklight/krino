"""Definitive output semantics and task-specific proper metrics (contract v1.0).

Output semantics (``CONTRACT_VERSION = "krino.output_semantics/1.0"``):

* ``noul``: one calibrated Bernoulli per item, ``P(true | context, question)``.
  No normalization across questions.
* ``choice``: one categorical distribution over the presented options,
  ``P(option | context, question, choice set)``, summing to 1 over the set.
* ``score``: one ordinal level distribution over the rubric levels,
  ``P(level | context, rubric, item)``, summing to 1 over levels only.  The
  reported score is the expected ordinal level.  Scores are never normalized
  across items; cross-item comparisons need a shared rubric/scale.

All functions here normalize within one item only.
"""

from __future__ import annotations

import math
import re
from typing import Sequence

import numpy as np

CONTRACT_VERSION = "krino.output_semantics/1.0"
LEVEL_RE = re.compile(r"^(?:Option:\s*)?Level\s+(\d+):")


def softmax(values: Sequence[float]) -> list[float]:
    m = max(values)
    ex = [math.exp(v - m) for v in values]
    t = sum(ex)
    return [e / t for e in ex]


def parse_score_levels(texts: Sequence[str]) -> list[int]:
    """Ordinal level (0-based) of each presented option, from its text.

    The plan permutes option order, so the option index is not the level.
    Raises if any option lacks a ``Level N:`` prefix or the levels are not
    exactly ``0..k-1`` once each.
    """
    levels = []
    for text in texts:
        m = LEVEL_RE.match(str(text).strip())
        if not m:
            raise ValueError(f"score option has no Level prefix: {str(text)[:50]!r}")
        levels.append(int(m.group(1)))
    if sorted(levels) != list(range(len(texts))):
        raise ValueError(f"score levels are not 0..{len(texts) - 1}: {levels}")
    return levels


def level_distribution(
    option_scores: Sequence[float], levels: Sequence[int]
) -> list[float]:
    """Probability per ordinal level (index = level), softmax over options."""
    k = len(option_scores)
    if sorted(levels) != list(range(k)):
        raise ValueError("levels must permute 0..k-1")
    probs = softmax(option_scores)
    out = [0.0] * k
    for j, p in enumerate(probs):
        out[levels[j]] = p
    return out


def rps_level(prob_by_level: Sequence[float], gold_level: int) -> float:
    """Ranked probability score over ordinal levels (lower is better)."""
    k = len(prob_by_level)
    if k < 2:
        return 0.0
    cum = 0.0
    total = 0.0
    for i in range(k - 1):
        cum += prob_by_level[i]
        total += (cum - (1.0 if i >= gold_level else 0.0)) ** 2
    return total / (k - 1)


def expected_level(prob_by_level: Sequence[float]) -> float:
    return sum(i * p for i, p in enumerate(prob_by_level))


def level_mae(prob_by_level: Sequence[float], gold_level: int) -> float:
    return abs(expected_level(prob_by_level) - gold_level)


def brier_binary(p_true: float, y: int) -> float:
    return (p_true - float(y)) ** 2


def brier_categorical(probs: Sequence[float], gold: int) -> float:
    """Sum over classes of (p_j - y_j)^2 (range 0..2)."""
    return sum((p - (1.0 if i == gold else 0.0)) ** 2 for i, p in enumerate(probs))


def reliability_bins(
    probs: Sequence[float], outcomes: Sequence[int], bins: int = 10
) -> list[dict]:
    out = []
    n = len(probs)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [
            i
            for i, p in enumerate(probs)
            if (p > lo or (b == 0 and p >= lo))
            and (p <= hi or (b == bins - 1 and p <= hi))
        ]
        # simple half-open bins except the last: [lo, hi)
        idx = [
            i
            for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == bins - 1 and p >= hi)
        ]
        cnt = len(idx)
        out.append(
            {
                "bin": b,
                "lo": lo,
                "hi": hi,
                "n": cnt,
                "mean_p": (sum(probs[i] for i in idx) / cnt) if cnt else None,
                "emp_rate": (sum(outcomes[i] for i in idx) / cnt) if cnt else None,
                "frac": cnt / n if n else 0.0,
            }
        )
    return out


def ece_from_bins(bins: list[dict]) -> float:
    total = 0.0
    for b in bins:
        if b["n"]:
            total += b["frac"] * abs(b["mean_p"] - b["emp_rate"])
    return total


def ece_binary(p_true: Sequence[float], y: Sequence[int], bins: int = 10) -> float:
    return ece_from_bins(reliability_bins(list(p_true), list(y), bins))


def ece_top1(conf: Sequence[float], correct: Sequence[int], bins: int = 10) -> float:
    return ece_from_bins(reliability_bins(list(conf), list(correct), bins))


def nll_binary(p_true: Sequence[float], y: Sequence[int]) -> float:
    return -sum(
        math.log(max(p if Y else 1 - p, 1e-12)) for p, Y in zip(p_true, y)
    ) / len(y)


def nll_categorical(
    probs_list: Sequence[Sequence[float]], golds: Sequence[int]
) -> float:
    return -sum(math.log(max(p[g], 1e-12)) for p, g in zip(probs_list, golds)) / len(
        golds
    )


# --------------------------------------------------------------------------
# Post-hoc calibrators (shared parameters across items, fit on a calibration set)
# --------------------------------------------------------------------------


def _nll_scale(logits: list[list[float]], golds: list[int], scale: float) -> float:
    tot = 0.0
    for z, g in zip(logits, golds):
        p = softmax([scale * x for x in z])
        tot -= math.log(max(p[g], 1e-12))
    return tot / len(golds)


def fit_temperature(logits: list[list[float]], golds: list[int]) -> float:
    """Temperature T minimizing NLL of softmax(z / T); returned T (>0)."""
    grid = [math.exp(x / 20.0) for x in range(-80, 81)]
    vals = [(_nll_scale(logits, golds, 1.0 / t), t) for t in grid]
    _, best = min(vals)
    lo, hi = best * 0.9, best * 1.1
    for _ in range(60):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if _nll_scale(logits, golds, 1.0 / m1) <= _nll_scale(logits, golds, 1.0 / m2):
            hi = m2
        else:
            lo = m1
    return lo + (hi - lo) / 2


def fit_binary_affine(
    margins: Sequence[float], y: Sequence[int]
) -> tuple[float, float]:
    """Vector scaling for a Bernoulli: p = sigmoid(a * margin + b), Newton fit."""
    m = np.asarray(margins, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    a, b = 1.0, 0.0
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(a * m + b)))
        w = p * (1 - p) + 1e-9
        ga = float(((p - t) * m).sum())
        gb = float((p - t).sum())
        haa = float((w * m * m).sum()) + 1e-6
        hab = float((w * m).sum())
        hbb = float(w.sum()) + 1e-6
        det = haa * hbb - hab * hab
        da = (hbb * ga - hab * gb) / det
        db = (-hab * ga + haa * gb) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-10:
            break
    return float(a), float(b)


def fit_vector_choice(
    logits: list[list[float]],
    golds: list[int],
    max_k: int | None = None,
    iters: int = 400,
) -> dict:
    """Vector scaling: z'_j = a_j z_j + b_j per class j, Adam on NLL with L2 toward a=1,b=0."""
    kmax = max_k or max(len(z) for z in logits)
    a = np.ones(kmax)
    b = np.zeros(kmax)
    ma = np.zeros(kmax)
    va = np.zeros(kmax)
    mb = np.zeros(kmax)
    vb = np.zeros(kmax)
    lr = 0.05
    l2 = 1e-3
    for t in range(1, iters + 1):
        ga = np.zeros(kmax)
        gb = np.zeros(kmax)
        for z, g in zip(logits, golds):
            k = len(z)
            zz = np.array(z, dtype=np.float64)
            p = softmax(list(a[:k] * zz + b[:k]))
            for j in range(k):
                e = p[j] - (1.0 if j == g else 0.0)
                ga[j] += e * zz[j]
                gb[j] += e
        n = len(logits)
        ga = ga / n + l2 * (a - 1.0)
        gb = gb / n + l2 * b
        ma = 0.9 * ma + 0.1 * ga
        va = 0.999 * va + 0.001 * ga * ga
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        a -= lr * (ma / (1 - 0.9**t)) / (np.sqrt(va / (1 - 0.999**t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9**t)) / (np.sqrt(vb / (1 - 0.999**t)) + 1e-8)
    return {"a": [float(x) for x in a], "b": [float(x) for x in b]}


def apply_vector_choice(z: Sequence[float], params: dict) -> list[float]:
    a, b = params["a"], params["b"]
    return [a[j] * z[j] + b[j] for j in range(len(z))]


def _cum_logits(probs: Sequence[float]) -> list[float]:
    out = []
    cum = 0.0
    for j in range(len(probs) - 1):
        cum += probs[j]
        c = min(max(cum, 1e-9), 1 - 1e-9)
        out.append(math.log(c / (1 - c)))
    return out


def _ordinal_nll_and_grad(
    params: np.ndarray, cum_z: list[list[float]], golds: list[int], l2: float = 1e-4
):
    kmax = max(len(c) for c in cum_z) + 1
    alpha0 = params[0]
    deltas = params[1 : kmax - 1]
    beta = params[kmax - 1]
    alphas = [alpha0]
    for d in deltas:
        alphas.append(alphas[-1] + math.log1p(math.exp(d)))
    nll = 0.0
    g_alpha0 = 0.0
    g_deltas = [0.0] * len(deltas)
    g_beta = 0.0
    for c, g in zip(cum_z, golds):
        k = len(c) + 1
        # numeric approach: P(L<=j) for j=0..k-2
        qs = [1.0 / (1.0 + math.exp(-(alphas[j] + beta * c[j]))) for j in range(k - 1)]
        p_g = (qs[g] if g <= k - 2 else 1.0) - (qs[g - 1] if g - 1 >= 0 else 0.0)
        p_g = max(p_g, 1e-12)
        nll -= math.log(p_g)
        # d p_g / d q
        for j in range(k - 1):
            dq = 0.0
            if j == g and g <= k - 2:
                dq += 1.0
            if j == g - 1:
                dq -= 1.0
            if dq:
                dqdp = qs[j] * (1 - qs[j])
                dp_j = -dq * dqdp
                g_beta += (dp_j / p_g) * c[j]
                g_alpha0 += dp_j / p_g
                for t in range(j):
                    g_deltas[t] += dp_j / p_g
    n = len(golds)
    nll /= n
    g_alpha0 /= n
    g_beta /= n
    g_deltas = [gx / n + l2 * math.exp(d) for gx, d in zip(g_deltas, deltas)]
    return nll, np.array([g_alpha0] + g_deltas + [g_beta])


def fit_ordinal_cumulative(
    prob_by_level: list[list[float]], golds: list[int], iters: int = 300
) -> dict:
    """Proportional-odds recalibration on model cumulative log-odds.

    P_cal(L <= j) = sigmoid(alpha_j + beta * c_j), c_j the model's cumulative
    log-odds; alpha monotone via increments exp(delta).  Fit by Adam on NLL.
    """
    cum_z = [_cum_logits(p) for p in prob_by_level]
    kmax = max(len(c) for c in cum_z) + 1
    params = np.zeros(kmax)
    params[0] = -0.5
    params[kmax - 1] = 1.0
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    lr = 0.05
    for t in range(1, iters + 1):
        _, g = _ordinal_nll_and_grad(params, cum_z, golds)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        params -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    kmax_out = kmax
    alphas = [float(params[0])]
    for d in params[1 : kmax_out - 1]:
        alphas.append(alphas[-1] + float(math.log1p(math.exp(d))))
    return {"alpha": alphas, "beta": float(params[kmax_out - 1])}


def apply_ordinal_cumulative(
    prob_by_level: Sequence[float], params: dict
) -> list[float]:
    c = _cum_logits(prob_by_level)
    alphas, beta = params["alpha"], params["beta"]
    qs = [1.0 / (1.0 + math.exp(-(alphas[j] + beta * c[j]))) for j in range(len(c))]
    out = []
    prev = 0.0
    for q in qs:
        out.append(max(q - prev, 0.0))
        prev = q
    out.append(max(1.0 - prev, 0.0))
    s = sum(out)
    return [x / s for x in out] if s > 0 else [1.0 / len(out)] * len(out)


def _rel_summary(
    probs: Sequence[float], outcomes: Sequence[int], bins: int = 10
) -> dict:
    rb = reliability_bins(probs, outcomes, bins)
    return {"ece": ece_from_bins(rb), "reliability": rb}


def evaluate_predictions(preds: Sequence[dict], plan: dict) -> dict:
    """Contract v1.0 metrics per task from per-item score vectors.

    ``preds`` items: {id, q_type, gold, k, scores, scores_rev}; ``plan`` maps
    id -> item with ``texts`` (option texts) and ``gold``.  ``all`` metrics are
    NOT computed: each task gets its own semantics (see module docstring).
    """
    by: dict[str, list[dict]] = {}
    for r in preds:
        q = r["q_type"]
        it = plan[r["id"]]
        row = dict(r)
        row["texts"] = list(it["texts"])
        by.setdefault(q, []).append(row)
    out: dict[str, dict] = {}
    for q, recs in sorted(by.items()):
        n = len(recs)
        if q == "noul":
            acc_rev = 0.0
            flip = 0.0
            p_yes, p_yes_rev, ys, correct = [], [], [], []
            for r in recs:
                p = softmax(r["scores"])
                pr = softmax(r["scores_rev"])
                pred = max(range(len(r["scores"])), key=lambda i: r["scores"][i])
                pred_r = max(
                    range(len(r["scores_rev"])), key=lambda i: r["scores_rev"][i]
                )
                p_yes.append(p[1])
                p_yes_rev.append(pr[1])
                ys.append(int(r["gold"]))
                correct.append(int(pred == r["gold"]))
                acc_rev += int(pred_r == r["gold"])
                flip += int(pred != pred_r)
            nll = 0.5 * (nll_binary(p_yes, ys) + nll_binary(p_yes_rev, ys))
            rel = _rel_summary(p_yes, ys)
            out[q] = {
                "n": n,
                "acc": sum(correct) / n,
                "acc_reverse": acc_rev / n,
                "flip_canon_vs_rev": flip / n,
                "nll_bernoulli": nll,
                "brier_bernoulli": sum(brier_binary(p, y) for p, y in zip(p_yes, ys))
                / n,
                "ece_bernoulli": rel["ece"],
                "reliability_bernoulli": rel["reliability"],
                "semantics": "independent Bernoulli P(true) over ['no','yes']; no cross-item normalization",
            }
        elif q == "choice":
            nlls = []
            briers = []
            conf = []
            correct = []
            flip = 0.0
            order_tv = []
            slot0 = []
            other = []
            kmax = max(r["k"] for r in recs)
            gp = [0.0] * kmax
            pp = [0.0] * kmax
            for r in recs:
                p = softmax(r["scores"])
                pr = softmax(r["scores_rev"])
                pred = max(range(r["k"]), key=lambda i: r["scores"][i])
                pred_r = max(range(r["k"]), key=lambda i: r["scores_rev"][i])
                nlls.append(
                    0.5
                    * (
                        -math.log(max(p[r["gold"]], 1e-12))
                        - math.log(max(pr[r["gold"]], 1e-12))
                    )
                )
                briers.append(brier_categorical(p, r["gold"]))
                conf.append(max(p))
                correct.append(int(pred == r["gold"]))
                flip += int(pred != pred_r)
                order_tv.append(0.5 * sum(abs(x - y) for x, y in zip(p, pr)))
                gp[r["gold"]] += 1 / n
                pp[pred] += 1 / n
                (slot0 if r["gold"] == 0 else other).append(int(pred == r["gold"]))
            rel = _rel_summary(conf, correct)
            prim = (sum(slot0) / len(slot0) if slot0 else float("nan")) - (
                sum(other) / len(other) if other else float("nan")
            )
            out[q] = {
                "n": n,
                "acc": sum(correct) / n,
                "acc_reverse": sum(
                    1
                    for r in recs
                    if max(range(r["k"]), key=lambda i: r["scores_rev"][i]) == r["gold"]
                )
                / n,
                "flip_canon_vs_rev": flip / n,
                "nll_categorical": sum(nlls) / n,
                "brier_categorical": sum(briers) / n,
                "ece_top1": rel["ece"],
                "reliability_top1": rel["reliability"],
                "primacy_gap": prim,
                "slot_tv": 0.5 * sum(abs(a - b) for a, b in zip(gp, pp)),
                "order_tv_mean": sum(order_tv) / n,
                "semantics": "categorical over the presented option set; sums to 1 over options",
            }
        elif q == "score":
            rps_v, mae_v, nll_v, brier_v = [], [], [], []
            expected, gold_levels = [], []
            all_p, all_y, top_conf, top_ok = [], [], [], []
            by_k: dict[int, tuple[list[float], list[int]]] = {}
            order_tv = []
            exp_shift = []
            pred_opt_ok = 0
            pred_opt_ok_rev = 0
            flip = 0
            for r in recs:
                levels = parse_score_levels(r["texts"])
                gl = levels[r["gold"]]
                pl = level_distribution(r["scores"], levels)
                pl_rev = level_distribution(r["scores_rev"], levels)
                rps_v.append(rps_level(pl, gl))
                mae_v.append(level_mae(pl, gl))
                expected.append(expected_level(pl))
                gold_levels.append(gl)
                nll_v.append(
                    0.5
                    * (-math.log(max(pl[gl], 1e-12)) - math.log(max(pl_rev[gl], 1e-12)))
                )
                brier_v.append(brier_categorical(pl, gl))
                order_tv.append(0.5 * sum(abs(x - y) for x, y in zip(pl, pl_rev)))
                exp_shift.append(abs(expected_level(pl) - expected_level(pl_rev)))
                kp, ky = by_k.setdefault(len(pl), ([], []))
                for lvl, p in enumerate(pl):
                    all_p.append(p)
                    all_y.append(int(lvl == gl))
                    kp.append(p)
                    ky.append(int(lvl == gl))
                pred_l = max(range(len(pl)), key=lambda i: pl[i])
                pred_l_rev = max(range(len(pl_rev)), key=lambda i: pl_rev[i])
                top_conf.append(max(pl))
                top_ok.append(int(pred_l == gl))
                pred_opt_ok += int(r["scores"].index(max(r["scores"])) == r["gold"])
                pred_opt_ok_rev += int(
                    r["scores_rev"].index(max(r["scores_rev"])) == r["gold"]
                )
                flip += int(pred_l != pred_l_rev)
            rel = _rel_summary(all_p, all_y)
            by_k_rel = {
                str(k): _rel_summary(kp, ky)["ece"]
                for k, (kp, ky) in sorted(by_k.items())
            }
            top_rel = _rel_summary(top_conf, top_ok)
            out[q] = {
                "n": n,
                "rps": sum(rps_v) / n,
                "level_mae": sum(mae_v) / n,
                "expected_level_mean": sum(expected) / n,
                "gold_level_mean": sum(gold_levels) / n,
                "nll_level": sum(nll_v) / n,
                "brier_levels": sum(brier_v) / n,
                "ece_level": rel["ece"],
                "ece_level_by_level_count": by_k_rel,
                "ece_level_scope": "ece_level pools across rubric scales and is not comparable across scales; prefer ece_level_by_level_count",
                "reliability_level": rel["reliability"],
                "ece_top1_diagnostic": top_rel["ece"],
                "top1_level_acc_secondary": pred_opt_ok / n,
                "top1_level_acc_reverse_secondary": pred_opt_ok_rev / n,
                "top1_level_flip_secondary": flip / n,
                "order_tv_mean": sum(order_tv) / n,
                "order_expected_level_shift_mean": sum(exp_shift) / n,
                "semantics": "ordinal distribution over parsed Level 0..k-1; sums to 1 over levels; expected level reported",
            }
        else:
            raise ValueError(f"unknown q_type {q!r}")
    return {"contract_version": CONTRACT_VERSION, "per_task": out}
