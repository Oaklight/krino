#!/usr/bin/env python3
"""Independent reference implementation of ``krino.output_semantics/1.0``.

Audit-only: this module is the independent NumPy cross-check used by
``model/scripts/rq2_contract_audit.py`` to verify the canonical implementation
at ``model/evaluation/output_semantics.py`` (architecture worktree).  It is not
the runtime evaluation path.  Contract: research/324-output-semantics-contract-v1.md.

The three output types never share a probability scale:

* ``noul``   -- independent Bernoulli P(true | context, question).  The two
  natural options are ``["no", "yes"]``; ``p_yes = softmax(logits)[1]``.
  Items are independent; there is no cross-item normalisation.
* ``choice`` -- categorical P(option | context, question, choice set) over the
  item's own candidate set; ``softmax`` over those candidates only.  The
  distribution is conditional on the set.
* ``score``  -- ordinal per-item distribution P(level | context, rubric, item)
  over the rubric levels; ``softmax`` over the rubric options only, mapped to
  the parsed ``Level N`` numbers.  The reported score is the expected ordinal
  level E[L].  Levels are never normalised across items and are comparable
  across items only under a shared rubric/scale.

Metrics are computed per task.  There is no pooled cross-task NLL/ECE/RPS:
mixing Bernoulli, multi-class and ordinal quantities has no scale.

Calibration fitters take model logits on a separate calibration split and
return parameters for the same split's task semantics:

* ``temperature`` -- one scalar inverse temperature on the logits.  Set-
  equivariant: applies to noul, choice and score.
* ``platt``       -- noul only: affine recalibration of the yes/no logit margin.
* ``vector``      -- score only: per-level diagonal scale and bias (shared
  across items with the same number of levels, because level index is shared
  through the rubric scale).  Not justified for choice: candidate identities
  change across items, so a per-position vector is not identifiable.
* ``ordinal``     -- score only: ordered cumulative-logit recalibration.  The
  base cumulative probabilities F(t) = P(L <= t) are transformed through a
  monotone logistic with an ordered threshold vector and one positive slope.

All functions are pure NumPy and deterministic.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Sequence

import numpy as np

CONTRACT_VERSION = "krino.output_semantics/1.0"
LEVEL_RE = re.compile(r"\bLevel\s*(\d+)\b")


# ---------------------------------------------------------------------------
# Probability helpers
# ---------------------------------------------------------------------------


def softmax(logits: Sequence[float] | np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 1 or z.size == 0:
        raise ValueError("softmax expects a non-empty 1-D vector")
    m = float(np.max(z))
    e = np.exp(z - m)
    return e / e.sum()


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


# ---------------------------------------------------------------------------
# Task semantics: canonical probabilities from natural-order logits
# ---------------------------------------------------------------------------


def noul_p_yes(logits: Sequence[float], texts: Sequence[str] | None = None) -> float:
    """P(true | context, question) for natural order ["no", "yes"]."""
    if texts is not None and list(texts) != ["no", "yes"]:
        raise ValueError(f"noul natural order must be ['no','yes'], got {list(texts)!r}")
    p = softmax(logits)
    if p.size != 2:
        raise ValueError(f"noul needs two logits, got {p.size}")
    return float(p[1])


def parse_score_level(text: str) -> int:
    m = LEVEL_RE.search(text)
    if m is None:
        raise ValueError(f"score option text has no 'Level N' marker: {text[:60]!r}")
    return int(m.group(1))


def parse_score_levels(texts: Sequence[str]) -> list[int]:
    """Parse ``Level N`` per option; require contiguous 0..L-1 once each."""
    levels = [parse_score_level(t) for t in texts]
    if sorted(levels) != list(range(len(levels))):
        raise ValueError(
            "score rubric levels must be contiguous 0..L-1 with no duplicates; "
            f"got {levels}"
        )
    return levels


def score_probs_by_level(
    logits: Sequence[float], texts: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Softmax over rubric options, reordered to ascending ordinal level."""
    if len(logits) != len(texts):
        raise ValueError("logits and texts must have the same length")
    levels = np.asarray(parse_score_levels(texts), dtype=np.int64)
    p = softmax(logits)
    order = np.argsort(levels)
    return p[order], levels[order]


def task_probabilities(
    q_type: str, logits: Sequence[float], texts: Sequence[str]
) -> dict[str, Any]:
    """Canonical per-item probabilities for one task and one display order."""
    if q_type == "noul":
        return {"p_yes": noul_p_yes(logits, texts)}
    if q_type == "choice":
        if len(logits) != len(texts):
            raise ValueError("logits and texts must have the same length")
        return {"probs": softmax(logits)}
    if q_type == "score":
        probs, levels = score_probs_by_level(logits, texts)
        return {"probs_by_level": probs, "levels": levels}
    raise ValueError(f"unknown q_type {q_type!r}")


# ---------------------------------------------------------------------------
# Reliability and proper scores
# ---------------------------------------------------------------------------


def reliability_probability(
    probs: Sequence[float], labels: Sequence[int], bins: int = 10
) -> dict[str, Any]:
    """Reliability of a predicted probability of the positive label."""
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
        mean_p = float(p[mask].mean())
        mean_y = float(y[mask].mean())
        rows.append(
            {"bin": b, "lo": lo, "hi": hi, "n": cnt, "mean_prob": mean_p, "mean_label": mean_y}
        )
        ece += cnt / n * abs(mean_p - mean_y)
    return {"n": n, "bins": rows, "ece": float(ece)}


def reliability_top1(
    confidences: Sequence[float], correct: Sequence[int], bins: int = 10
) -> dict[str, Any]:
    """Reliability of the top-1 confidence against top-1 correctness."""
    c = np.asarray(confidences, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    if c.shape != y.shape:
        raise ValueError("confidences and correct must have the same shape")
    rows = []
    ece = 0.0
    n = c.size
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        mask = (c >= lo) & (c < hi if b < bins - 1 else c <= hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append({"bin": b, "lo": lo, "hi": hi, "n": 0})
            continue
        mc = float(c[mask].mean())
        ma = float(y[mask].mean())
        rows.append(
            {"bin": b, "lo": lo, "hi": hi, "n": cnt, "mean_conf": mc, "mean_accuracy": ma}
        )
        ece += cnt / n * abs(mc - ma)
    return {"n": n, "bins": rows, "ece": float(ece)}


def _rps_row(probs: np.ndarray, gold: int) -> float:
    k = probs.size
    if k < 2:
        raise ValueError("RPS needs at least two ordered levels")
    cdf = np.cumsum(probs)[:-1]
    target = (np.arange(k - 1) >= gold).astype(np.float64)
    return float(np.mean((cdf - target) ** 2))


def noul_metrics(probs_yes: Sequence[float], labels: Sequence[int], bins: int = 10) -> dict[str, Any]:
    p = np.clip(np.asarray(probs_yes, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(labels, dtype=np.float64)
    if p.shape != y.shape:
        raise ValueError("probs_yes and labels must have the same shape")
    pred = (p >= 0.5).astype(np.int64)
    curve = reliability_probability(p, y, bins=bins)
    return {
        "task": "noul",
        "n": int(p.size),
        "acc": float((pred == y.astype(np.int64)).mean()),
        "nll": float(-np.mean(y * np.log(p) + (1.0 - y) * np.log1p(-p))),
        "brier": float(np.mean((p - y) ** 2)),
        "ece_prob": curve["ece"],
        "reliability_prob": curve,
    }


def choice_metrics(probs_rows: Sequence[Sequence[float]], golds: Sequence[int], bins: int = 10) -> dict[str, Any]:
    if len(probs_rows) != len(golds):
        raise ValueError("probs_rows and golds must have the same length")
    n = len(golds)
    if n == 0:
        raise ValueError("no choice items")
    nll = brier = correct = 0.0
    conf = []
    ok = []
    for p_raw, gold in zip(probs_rows, golds):
        p = np.asarray(p_raw, dtype=np.float64)
        if p.ndim != 1 or p.size == 0:
            raise ValueError("each choice row needs a non-empty 1-D vector")
        if not (0 <= int(gold) < p.size):
            raise ValueError("gold outside candidate range")
        p = p / p.sum()
        gold = int(gold)
        nll += -math.log(max(float(p[gold]), 1e-12))
        y = np.zeros_like(p)
        y[gold] = 1.0
        brier += float(np.sum((p - y) ** 2))
        pred = int(np.argmax(p))
        correct += int(pred == gold)
        conf.append(float(p.max()))
        ok.append(float(pred == gold))
    curve = reliability_top1(conf, ok, bins=bins)
    return {
        "task": "choice",
        "n": n,
        "acc": correct / n,
        "nll": nll / n,
        "brier_multiclass": brier / n,
        "ece_top1": curve["ece"],
        "reliability_top1": curve,
    }


def score_metrics(
    probs_by_level: Sequence[Sequence[float]],
    levels_rows: Sequence[Sequence[int]],
    gold_levels: Sequence[int],
    bins: int = 10,
) -> dict[str, Any]:
    if not (len(probs_by_level) == len(levels_rows) == len(gold_levels)):
        raise ValueError("score inputs must have the same length")
    n = len(gold_levels)
    if n == 0:
        raise ValueError("no score items")
    nll = rps_sum = brier = correct = mae = mse = 0.0
    top_conf = []
    top_ok = []
    thresh_p: list[float] = []
    thresh_y: list[float] = []
    exp_levels: list[float] = []
    golds_f: list[float] = []
    for p_raw, lv_raw, gl_raw in zip(probs_by_level, levels_rows, gold_levels):
        p = np.asarray(p_raw, dtype=np.float64)
        lv = np.asarray(lv_raw, dtype=np.int64)
        if p.shape != lv.shape or p.ndim != 1 or p.size < 2:
            raise ValueError("score row needs matching 1-D probs and levels with >=2 levels")
        if not np.array_equal(lv, np.arange(lv.size)):
            raise ValueError(f"levels must be ascending 0..L-1, got {lv.tolist()}")
        p = p / p.sum()
        gl = int(gl_raw)
        if not (0 <= gl < p.size):
            raise ValueError("gold level outside rubric range")
        nll += -math.log(max(float(p[gl]), 1e-12))
        rps_sum += _rps_row(p, gl)
        y = np.zeros_like(p)
        y[gl] = 1.0
        brier += float(np.sum((p - y) ** 2))
        pred = int(np.argmax(p))
        correct += int(pred == gl)
        e = float(np.dot(np.arange(p.size, dtype=np.float64), p))
        exp_levels.append(e)
        golds_f.append(float(gl))
        mae += abs(e - gl)
        mse += (e - gl) ** 2
        top_conf.append(float(p.max()))
        top_ok.append(float(pred == gl))
        for t in range(p.size - 1):
            thresh_p.append(float(p[: t + 1].sum()))
            thresh_y.append(float(gl <= t))
    thresh_rel = reliability_probability(thresh_p, thresh_y, bins=bins)
    top_rel = reliability_top1(top_conf, top_ok, bins=bins)
    # Reliability of the expected ordinal level: bin E[L], compare mean E[L]
    # with mean gold level.
    e_arr = np.asarray(exp_levels, dtype=np.float64)
    g_arr = np.asarray(golds_f, dtype=np.float64)
    max_l = max(int(np.max(l)) for l in levels_rows)
    exp_bins = []
    max_bias = 0.0
    for b in range(max_l):
        mask = np.floor(e_arr + 0.5) == b
        cnt = int(mask.sum())
        if cnt == 0:
            exp_bins.append({"level_bin": b, "n": 0})
            continue
        me = float(e_arr[mask].mean())
        mg = float(g_arr[mask].mean())
        exp_bins.append(
            {"level_bin": b, "n": cnt, "mean_expected_level": me, "mean_gold_level": mg}
        )
        max_bias = max(max_bias, abs(me - mg))
    return {
        "task": "score",
        "n": n,
        "acc": correct / n,
        "nll": nll / n,
        "brier_multiclass": brier / n,
        "rps": rps_sum / n,
        "expected_level_mae": mae / n,
        "expected_level_mse": mse / n,
        "top1_ece": top_rel["ece"],
        "ordinal_ece_threshold_avg": thresh_rel["ece"],
        "reliability_top1": top_rel,
        "reliability_threshold": thresh_rel,
        "expected_level_reliability": {"bins": exp_bins, "max_abs_bias": max_bias},
    }


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def _gold_matrix(rows: Sequence[Sequence[float]], golds: Sequence[int]) -> np.ndarray:
    z = np.asarray(rows, dtype=np.float64)
    y = np.zeros_like(z)
    for i, g in enumerate(golds):
        y[i, int(g)] = 1.0
    return y


def _nll_and_grad_beta(z: np.ndarray, y: np.ndarray, beta: float) -> tuple[float, float, float]:
    s = beta * z
    s = s - s.max(axis=1, keepdims=True)
    e = np.exp(s)
    p = e / e.sum(axis=1, keepdims=True)
    nll = float(-np.mean(np.sum(y * np.log(np.clip(p, 1e-300, None)), axis=1)))
    ez = np.sum(p * z, axis=1)
    zg = np.sum(y * z, axis=1)
    grad = float(np.mean(ez - zg))
    var = np.sum(p * (z - ez[:, None]) ** 2, axis=1)
    hess = float(np.mean(var))
    return nll, grad, hess


def fit_temperature(logits_rows: Sequence[Sequence[float]], golds: Sequence[int]) -> dict[str, Any]:
    """Inverse-temperature scaling on logits; Newton in beta = 1/T."""
    z = np.asarray(logits_rows, dtype=np.float64)
    y = _gold_matrix(logits_rows, golds)
    beta = 1.0
    best = (abs(0.0), None)
    for _ in range(100):
        nll, grad, hess = _nll_and_grad_beta(z, y, beta)
        if abs(grad) < 1e-10:
            break
        step = grad / hess if hess > 1e-12 else 0.0
        new_beta = float(np.clip(beta - step, 1e-3, 1e3))
        # backtracking on NLL
        lr = 1.0
        for _ in range(40):
            cand = beta + lr * (new_beta - beta)
            cand = float(np.clip(cand, 1e-3, 1e3))
            cnll = _nll_and_grad_beta(z, y, cand)[0]
            if cnll <= nll + 1e-12:
                beta = cand
                break
            lr *= 0.5
        else:
            break
    nll, _, _ = _nll_and_grad_beta(z, y, beta)
    return {"method": "temperature", "beta": beta, "T": 1.0 / beta, "fit_nll": nll}


def apply_temperature(logits: Sequence[float], params: dict[str, Any]) -> np.ndarray:
    return softmax(params["beta"] * np.asarray(logits, dtype=np.float64))


def _adam(fn_grad, x0: np.ndarray, steps: int = 1500, lr: float = 0.05) -> np.ndarray:
    x = x0.astype(np.float64).copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t in range(1, steps + 1):
        _, g = fn_grad(x)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        mh = m / (1 - 0.9**t)
        vh = v / (1 - 0.999**t)
        x -= lr * mh / (np.sqrt(vh) + 1e-8)
    return x


def fit_platt(logits_rows: Sequence[Sequence[float]], labels: Sequence[int], l2: float = 1e-4) -> dict[str, Any]:
    """Noul Platt scaling: p_yes = sigmoid(a * (z_yes - z_no) + b)."""
    z = np.asarray(logits_rows, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError("platt needs [no, yes] logits rows")
    m = z[:, 1] - z[:, 0]
    y = np.asarray(labels, dtype=np.float64)

    def grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = theta
        p = _sigmoid(a * m + b)
        loss = float(-np.mean(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1))))
        loss += 0.5 * l2 * ((a - 1.0) ** 2 + b**2)
        d = (p - y) / y.size
        g = np.array([np.dot(d, m) + l2 * (a - 1.0), d.sum() + l2 * b], dtype=np.float64)
        return loss, g

    theta = _adam(grad, np.array([1.0, 0.0]))
    loss, _ = grad(theta)
    return {"method": "platt", "a": float(theta[0]), "b": float(theta[1]), "fit_nll": loss}


def apply_platt(logits: Sequence[float], params: dict[str, Any]) -> float:
    z = np.asarray(logits, dtype=np.float64)
    if z.size != 2:
        raise ValueError("platt apply needs [no, yes] logits")
    return float(_sigmoid(params["a"] * (z[1] - z[0]) + params["b"]))


def fit_vector(logits_rows: Sequence[Sequence[float]], golds: Sequence[int], l2: float = 1e-3) -> dict[str, Any]:
    """Score level vector scaling: p = softmax(w * z + b), w,b per level."""
    z = np.asarray(logits_rows, dtype=np.float64)
    y = _gold_matrix(logits_rows, golds)
    c = z.shape[1]
    if c < 2:
        raise ValueError("vector scaling needs >=2 levels")
    if np.asarray(golds).max() >= c or np.asarray(golds).min() < 0:
        raise ValueError("gold outside rubric levels")

    def grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:c]
        b = theta[c:]
        s = z * w + b
        s = s - s.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        loss = float(-np.mean(np.sum(y * np.log(np.clip(p, 1e-300, None)), axis=1)))
        loss += 0.5 * l2 * float(np.sum((w - 1.0) ** 2) + np.sum(b**2))
        d = (p - y) / z.shape[0]
        gw = np.sum(d * z, axis=0) + l2 * (w - 1.0)
        gb = d.sum(axis=0) + l2 * b
        return loss, np.concatenate([gw, gb])

    theta = _adam(grad, np.concatenate([np.ones(c), np.zeros(c)]), steps=2000)
    loss, _ = grad(theta)
    return {
        "method": "vector",
        "scale": theta[:c].astype(float).tolist(),
        "bias": theta[c:].astype(float).tolist(),
        "fit_nll": loss,
    }


def apply_vector(logits: Sequence[float], params: dict[str, Any]) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    w = np.asarray(params["scale"], dtype=np.float64)
    b = np.asarray(params["bias"], dtype=np.float64)
    if z.size != w.size:
        raise ValueError("vector scaling applies only to the fitted level count/order")
    return softmax(w * z + b)


def _cum_logits(probs: np.ndarray) -> np.ndarray:
    f = np.cumsum(probs)[:-1]
    f = np.clip(f, 1e-9, 1.0 - 1e-9)
    return np.log(f) - np.log1p(-f)


def fit_ordinal(
    probs_rows: Sequence[Sequence[float]], gold_levels: Sequence[int], l2: float = 1e-3
) -> dict[str, Any]:
    """Ordered cumulative-logit recalibration for score rows of one scale.

    q_t = sigmoid(a_t + slope * logit(F(t))) with a_1 < ... < a_{L-1},
    slope > 0, fit by BCE against 1[gold <= t] on the calibration split.
    """
    probs = np.asarray(probs_rows, dtype=np.float64)
    L = probs.shape[1]
    if L < 2:
        raise ValueError("ordinal calibration needs >=2 levels")
    v = np.stack([_cum_logits(p) for p in probs])
    T = L - 1
    y = np.zeros((probs.shape[0], T), dtype=np.float64)
    for i, g in enumerate(gold_levels):
        g = int(g)
        if not (0 <= g < L):
            raise ValueError("gold outside rubric levels")
        y[i, g:] = 1.0

    def unpack(theta: np.ndarray) -> tuple[np.ndarray, float]:
        a0 = theta[0]
        inc = np.log1p(np.exp(np.clip(theta[1:T], -30, 30)))
        a = np.concatenate([[a0], a0 + np.cumsum(inc)])
        slope = float(np.exp(np.clip(theta[T], -5, 5)))
        return a, slope

    def grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        a, slope = unpack(theta)
        q = _sigmoid(a[None, :] + slope * v)
        loss = float(-np.mean(y * np.log(np.clip(q, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-12, 1))))
        loss += 0.5 * l2 * float(theta[0] ** 2 + theta[T] ** 2)
        d = (q - y) / (y.shape[0] * y.shape[1])
        # chain through ordered thresholds
        da = np.sum(d, axis=0)  # d/d a_t
        g_inc = np.zeros(T - 1)
        for t in range(1, T):
            # a_t = a0 + sum_{j=1..t} inc[j-1]; inc is softplus(theta[1+t-1])
            s = theta[t]
            sig = 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30)))
            g_inc[t - 1] = float(np.sum(da[t:])) * sig
        g_a0 = float(np.sum(da))
        g_logs = float(np.sum(d * v)) * slope
        g_logs += l2 * theta[T]
        g_a0 += l2 * theta[0]
        return loss, np.concatenate([[g_a0], g_inc, [g_logs]])

    x0 = np.zeros(T + 1)
    x0[1:T] = 0.5413  # softplus(0.5413) ~= 1
    theta = _adam(grad, x0, steps=2000, lr=0.02)
    loss, _ = grad(theta)
    a, slope = unpack(theta)
    return {
        "method": "ordinal",
        "thresholds": a.astype(float).tolist(),
        "slope": float(slope),
        "fit_nll": loss,
    }


def apply_ordinal(probs: Sequence[float], params: dict[str, Any]) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    th = np.asarray(params["thresholds"], dtype=np.float64)
    if p.size - 1 != th.size:
        raise ValueError("ordinal calibrator applies only to the fitted level count")
    v = _cum_logits(p / p.sum())
    q = _sigmoid(th + params["slope"] * v)
    out = np.empty_like(p)
    out[0] = q[0]
    out[1:-1] = q[1:] - q[:-1]
    out[-1] = 1.0 - q[-1]
    out = np.clip(out, 0.0, None)
    return out / out.sum()


# ---------------------------------------------------------------------------
# Task-scoped calibration interface
# ---------------------------------------------------------------------------


def _items_to_probs(q_type: str, logits_rows: Sequence[Sequence[float]], texts_rows: Sequence[Sequence[str]]):
    if q_type == "noul":
        return np.array([[noul_p_yes(z, t)] for z, t in zip(logits_rows, texts_rows)], dtype=np.float64)
    raise ValueError("use per-task helpers for choice/score")


def fit_calibrator(
    task: str,
    method: str,
    examples: Sequence[dict[str, Any]],
    l2: float | None = None,
) -> dict[str, Any]:
    """Fit a calibrator on fit examples ``{logits, texts, gold}``.

    ``gold`` is the natural-order gold index (noul/choice) or gold level
    index in natural option order (score; mapped by ``Level N`` internally).
    """
    logits = [e["logits"] for e in examples]
    texts = [e["texts"] for e in examples]
    if method == "none":
        return {"method": "none", "task": task}
    if method == "temperature":
        golds = [int(e["gold"]) for e in examples]
        out = fit_temperature(logits, golds)
        out["task"] = task
        return out
    if method == "platt":
        if task != "noul":
            raise ValueError("platt is a noul calibrator")
        labels = [int(e["gold"]) for e in examples]
        out = fit_platt(logits, labels, l2=1e-4 if l2 is None else l2)
        out["task"] = task
        return out
    if task == "score" and method in ("vector", "ordinal"):
        rows = []
        gold_levels = []
        L = None
        for e in examples:
            levels = parse_score_levels(e["texts"])
            p, lv = score_probs_by_level(e["logits"], e["texts"])
            if L is None:
                L = p.size
            if p.size != L:
                raise ValueError(
                    "calibrator must be fit per shared rubric scale; mixed level counts"
                )
            rows.append(p)
            gold_levels.append(int(levels[int(e["gold"])]))
        if method == "vector":
            # vector scaling operates on natural-option logits mapped to level
            # order: rebuild level-ordered logits
            order = np.argsort(parse_score_levels(examples[0]["texts"]))
            z_lv = []
            lv_list = None
            for e in examples:
                levels = np.asarray(parse_score_levels(e["texts"]))
                order_i = np.argsort(levels)
                z_lv.append(np.asarray(e["logits"], dtype=np.float64)[order_i])
            out = fit_vector(z_lv, gold_levels, l2=1e-3 if l2 is None else l2)
        else:
            out = fit_ordinal(rows, gold_levels, l2=1e-3 if l2 is None else l2)
        out["task"] = task
        out["n_levels"] = L
        return out
    if task == "choice" and method in ("vector", "ordinal"):
        raise ValueError(
            f"{method} calibration is not justified for choice: candidate identities "
            "change across items"
        )
    raise ValueError(f"unknown calibrator {method!r} for task {task!r}")


def apply_calibrator(
    task: str,
    method: str,
    params: dict[str, Any],
    logits: Sequence[float],
    texts: Sequence[str],
) -> dict[str, Any]:
    """Canonical probabilities for one item after calibration."""
    if method == "none":
        return task_probabilities(task, logits, texts)
    if task == "noul":
        if method == "temperature":
            p = apply_temperature(logits, params)
            return {"p_yes": float(p[1])}
        if method == "platt":
            return {"p_yes": apply_platt(logits, params)}
    if task == "score":
        if method == "temperature":
            z = params["beta"] * np.asarray(logits, dtype=np.float64)
            return task_probabilities("score", z, texts)
        if method == "vector":
            levels = np.asarray(parse_score_levels(texts))
            order = np.argsort(levels)
            z_lv = np.asarray(logits, dtype=np.float64)[order]
            p = apply_vector(z_lv, params)
            return {"probs_by_level": p, "levels": levels[order]}
        if method == "ordinal":
            probs, levels = score_probs_by_level(logits, texts)
            return {"probs_by_level": apply_ordinal(probs, params), "levels": levels}
    if task == "choice" and method == "temperature":
        p = apply_temperature(logits, params)
        return {"probs": p}
    raise ValueError(f"unsupported {method!r} for {task!r}")


# ---------------------------------------------------------------------------
# Order invariance, candidate-set invariance and abstention
# ---------------------------------------------------------------------------


def order_invariance(
    task: str,
    canon: Sequence[dict[str, Any]],
    rev: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Paired canonical-vs-reverse comparison in natural option order."""
    if len(canon) != len(rev):
        raise ValueError("canonical and reversed lists must be the same length")
    n = len(canon)
    if n == 0:
        raise ValueError("no items")
    if task == "noul":
        dp = [abs(a["p_yes"] - b["p_yes"]) for a, b in zip(canon, rev)]
        flip = [
            int((a["p_yes"] >= 0.5) != (b["p_yes"] >= 0.5)) for a, b in zip(canon, rev)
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
            tvs.append(0.5 * float(np.sum(np.abs(pa - pb_))))
            flips.append(int(np.argmax(pa) != np.argmax(pb_)))
            levels = np.asarray(a["levels"], dtype=np.float64)
            des.append(abs(float(np.dot(levels, pa) - np.dot(levels, pb_))))
        return {
            "n": n,
            "mean_total_variation": float(np.mean(tvs)),
            "max_total_variation": float(np.max(tvs)),
            "top1_flip": float(np.mean(flips)),
            "mean_abs_expected_level_shift": float(np.mean(des)),
        }
    raise ValueError(f"unknown task {task!r}")


def candidate_subset_invariance(
    full_probs: Sequence[float],
    subset_probs: Sequence[float],
    subset_indices: Sequence[int],
    gold_in_subset: int,
) -> dict[str, Any]:
    """Choice-only: compare full-set vs subset-set conditioning.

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


def risk_coverage(
    confidences: Sequence[float],
    losses: Sequence[float],
    coverages: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> dict[str, Any]:
    """Risk-coverage curve after accepting the most confident items.

    ``losses`` is a non-negative per-item loss (0/1 error for label risk, or
    |E[L]-gold| for score MAE risk).  AURC is the trapezoidal area under risk
    vs coverage over the reported grid.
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
        pts.append({"coverage": k / n, "threshold": float(c[order][k - 1]), "risk": float(l[:k].mean())})
    xs = np.array([0.0] + [p["coverage"] for p in pts])
    ys = np.array([float(l.mean())] + [p["risk"] for p in pts])
    aurc = float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))
    return {"n": n, "points": pts, "aurc": aurc}
