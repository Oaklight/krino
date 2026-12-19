"""Position-bias battery, metrics and pre-registered hard gates.

Torch-free, so the runner and the tests share one definition.

A *scorer* maps ``(item, display_to_natural)`` to one score per **natural**
candidate (the stable semantic id).  Everything here consumes those canonical
score vectors together with the display order that produced them, so an
order-invariant scorer yields the same vector for every order and a
position-biased scorer does not.

Contents:

* :func:`build_battery` -- canonical, reversed, cyclic rotations,
  balanced-gold-slot permutations and seeded random permutations.
* :func:`analyze` -- per-item sufficient statistics, pooled metrics and
  item-cluster bootstrap CIs.
* :func:`prior_decomposition` -- slot prior vs label-code prior from
  content-null items.
* :data:`GATES` / :func:`evaluate_cell` / :func:`verdict` -- the hard
  STOP/GO gates.  Thresholds are fixed in code; changing one is a visible diff.
* train-time helpers: balanced gold slots, randomized ids and codes, and
  pure-python reference definitions of the permutation losses.
* :func:`attention_spec` -- segment-level visibility and position ids for
  the candidate-wise tree mask, with the equivariance property testable
  without a model.
"""

from __future__ import annotations

import math
import random
import string
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from model.evaluation.lmhead_readout import (
    argmax_first,
    expected_calibration_error,
    softmax,
)

#: Relative slot bins used by every pooled slot metric.
SLOT_BINS = 8
ECE_BINS = 10
MIN_ITEMS = 100
MIN_RUNS = 12


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------


@dataclass
class Run:
    """One scored presentation of an item.

    Attributes:
        family: ``canonical``, ``reverse``, ``rot``, ``bal`` or ``rand``.
        d2n: Natural index shown at each display slot.
        scores: One score per natural candidate (already remapped).
        code_of_slot: Optional label-code index shown at each display slot,
            for arms whose label is a code that need not equal the slot.
    """

    family: str
    d2n: list[int]
    scores: list[float]
    code_of_slot: list[int] | None = None


@dataclass
class ItemRecord:
    item_id: str
    k: int
    gold: int
    runs: list[Run]
    group: dict[str, str] = field(default_factory=dict)


def slot_of(d2n: Sequence[int]) -> list[int]:
    """Display slot of each natural candidate."""
    inv = [0] * len(d2n)
    for slot, natural in enumerate(d2n):
        inv[natural] = slot
    return inv


def slot_bin(slot: int, k: int, bins: int = SLOT_BINS) -> int:
    return min(bins - 1, slot * bins // k)


# --------------------------------------------------------------------------
# Battery
# --------------------------------------------------------------------------


def _target_slots(k: int, count: int) -> list[int]:
    """Evenly spaced gold slots that always include the first and the last."""
    if k <= count:
        return list(range(k))
    return sorted({round(i * (k - 1) / (count - 1)) for i in range(count)})


def perm_with_gold_at(k: int, gold: int, slot: int, rng: random.Random) -> list[int]:
    """Random permutation (display to natural) with ``gold`` shown at ``slot``."""
    rest = [i for i in range(k) if i != gold]
    rng.shuffle(rest)
    rest.insert(slot, gold)
    return rest


def build_battery(
    k: int,
    gold: int,
    seed: int | str,
    n_random: int = 10,
    n_balanced: int = 8,
    n_rotations: int = 4,
) -> list[tuple[str, list[int]]]:
    """Named display orders for one item.

    Contains ``canonical``, ``reverse``, up to ``n_rotations`` cyclic
    rotations, ``n_balanced`` orders whose gold slots are evenly spread from
    first to last, and ``n_random`` uniform permutations.  Duplicates (which
    occur at tiny K) are dropped, so K=2 yields exactly two orders.
    """
    if k < 2 or not 0 <= gold < k:
        raise ValueError("need k >= 2 and 0 <= gold < k")
    rng = random.Random(f"{seed}:{k}:{gold}")
    out: list[tuple[str, list[int]]] = []
    seen: set[tuple[int, ...]] = set()

    def add(name: str, order: list[int]) -> None:
        key = tuple(order)
        if key not in seen:
            seen.add(key)
            out.append((name, order))

    add("canonical", list(range(k)))
    add("reverse", list(reversed(range(k))))
    shifts = sorted({round(i * k / (n_rotations + 1)) for i in range(1, n_rotations + 1)} - {0})
    for r in shifts:
        add("rot", [(p + r) % k for p in range(k)])
    for s in _target_slots(k, n_balanced):
        add("bal", perm_with_gold_at(k, gold, s, rng))
    for _ in range(n_random):
        order = list(range(k))
        rng.shuffle(order)
        add("rand", order)
    return out


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------


def average_ranks(values: Sequence[float]) -> list[float]:
    """Ranks (0 = best) with ties averaged, so ties never encode position."""
    order = sorted(range(len(values)), key=lambda i: -values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean = (i + j) / 2
        for t in range(i, j + 1):
            ranks[order[t]] = mean
        i = j + 1
    return ranks


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return 1.0 if va == vb else 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def zscore(values: Sequence[float]) -> list[float]:
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / len(values))
    return [(v - m) / sd if sd > 0 else 0.0 for v in values]


def kl(p: Sequence[float], q: Sequence[float]) -> float:
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)


def generalized_js(dists: Sequence[Sequence[float]]) -> float:
    """Mean KL of each distribution to their mean, in nats (0 = identical)."""
    n = len(dists)
    mean = [sum(d[i] for d in dists) / n for i in range(len(dists[0]))]
    return sum(kl(d, mean) for d in dists) / n


def pairwise_js(dists: Sequence[Sequence[float]]) -> float:
    """Mean Jensen-Shannon divergence over unordered pairs, in nats."""
    total, pairs = 0.0, 0
    for a in range(len(dists)):
        for b in range(a + 1, len(dists)):
            total += generalized_js([dists[a], dists[b]])
            pairs += 1
    return total / pairs if pairs else 0.0


# --------------------------------------------------------------------------
# Per-item sufficient statistics
# --------------------------------------------------------------------------


@dataclass
class ItemStats:
    """Additive per-item quantities.  Pooled metrics are sums of these."""

    k: int
    runs: int
    acc: float
    flip: float
    gold_rank: float
    spearman: float
    topk_jaccard: float
    js: float
    pairwise_js: float
    pred_bins: list[float]
    exp_bins: list[float]
    gold_bin_correct: list[float]
    gold_bin_total: list[float]
    gold0: tuple[float, float]
    goldn0: tuple[float, float]
    bias_sum: list[float]
    bias_cnt: list[float]
    ece: dict[int, list[list[float]]]
    family: dict[str, tuple[float, float]]
    pred_code_bins: list[float]
    modal_agree: float
    chance: float
    debiased_correct: float = 0.0


def _bin_expectation(k: int) -> list[float]:
    mass = [0.0] * SLOT_BINS
    for slot in range(k):
        mass[slot_bin(slot, k)] += 1 / k
    return mass


def item_stats(rec: ItemRecord, topk: int = 5) -> ItemStats:
    k, gold = rec.k, rec.gold
    if len(rec.runs) < 2:
        raise ValueError("an item needs at least two runs")
    preds, ranks, dists = [], [], []
    pred_bins = [0.0] * SLOT_BINS
    pred_code_bins = [0.0] * SLOT_BINS
    gb_c, gb_t = [0.0] * SLOT_BINS, [0.0] * SLOT_BINS
    g0 = [0.0, 0.0]
    gn = [0.0, 0.0]
    bias_sum, bias_cnt = [0.0] * SLOT_BINS, [0.0] * SLOT_BINS
    ece = {h: [[0.0, 0.0, 0.0] for _ in range(ECE_BINS)] for h in (0, 1)}
    fam: dict[str, list[float]] = {}
    correct_runs, gold_ranks = [], []
    for run in rec.runs:
        if len(run.scores) != k or sorted(run.d2n) != list(range(k)):
            raise ValueError(f"{rec.item_id}: run {run.family} has a malformed score vector or order")
        pred = argmax_first(run.scores)
        preds.append(pred)
        inv = slot_of(run.d2n)
        correct = pred == gold
        correct_runs.append(correct)
        pred_slot, gold_slot = inv[pred], inv[gold]
        pred_bins[slot_bin(pred_slot, k)] += 1
        code = pred_slot if run.code_of_slot is None else run.code_of_slot[pred_slot]
        pred_code_bins[slot_bin(code, k)] += 1
        b = slot_bin(gold_slot, k)
        gb_t[b] += 1
        gb_c[b] += correct
        bucket = g0 if gold_slot == 0 else gn
        bucket[0] += correct
        bucket[1] += 1
        z = zscore(run.scores)
        for natural in range(k):
            sb = slot_bin(inv[natural], k)
            bias_sum[sb] += z[natural]
            bias_cnt[sb] += 1
        probs = softmax(run.scores)
        conf = probs[pred]
        half = 0 if gold_slot < k / 2 else 1
        cell = ece[half][min(ECE_BINS - 1, int(conf * ECE_BINS))]
        cell[0] += 1
        cell[1] += conf
        cell[2] += correct
        f = fam.setdefault(run.family, [0.0, 0.0])
        f[0] += correct
        f[1] += 1
        order = average_ranks(run.scores)
        ranks.append(order)
        gold_ranks.append(order[gold])
        dists.append(probs)
    n = len(rec.runs)
    flips = pair_n = 0
    spear = jac = 0.0
    tops = [set(sorted(range(k), key=lambda i, r=r: r[i])[: min(topk, k)]) for r in ranks]
    for a in range(n):
        for b in range(a + 1, n):
            pair_n += 1
            flips += preds[a] != preds[b]
            spear += pearson(ranks[a], ranks[b])
            jac += len(tops[a] & tops[b]) / len(tops[a] | tops[b])
    modal = max(set(preds), key=preds.count)
    return ItemStats(
        k=k,
        runs=n,
        acc=sum(correct_runs) / n,
        flip=flips / pair_n,
        gold_rank=sum(gold_ranks) / n,
        spearman=spear / pair_n,
        topk_jaccard=jac / pair_n,
        js=generalized_js(dists),
        pairwise_js=pairwise_js(dists),
        pred_bins=pred_bins,
        exp_bins=[m * n for m in _bin_expectation(k)],
        gold_bin_correct=gb_c,
        gold_bin_total=gb_t,
        gold0=(g0[0], g0[1]),
        goldn0=(gn[0], gn[1]),
        bias_sum=bias_sum,
        bias_cnt=bias_cnt,
        ece=ece,
        family={f: (v[0], v[1]) for f, v in fam.items()},
        pred_code_bins=pred_code_bins,
        modal_agree=preds.count(modal) / n,
        chance=1 / k,
    )


def _debias(items: Sequence[ItemRecord], stats: Sequence[ItemStats]) -> None:
    """Leave-one-item-out additive slot-bin offsets, then re-score.

    Offsets come from every *other* item, so an item cannot absorb its own
    gold into its offsets.  Resolution is :data:`SLOT_BINS` bins, so only a
    coarse additive prior is removed.
    """
    tot_s = [sum(s.bias_sum[b] for s in stats) for b in range(SLOT_BINS)]
    tot_c = [sum(s.bias_cnt[b] for s in stats) for b in range(SLOT_BINS)]
    for rec, st in zip(items, stats):
        off = []
        for b in range(SLOT_BINS):
            c = tot_c[b] - st.bias_cnt[b]
            off.append((tot_s[b] - st.bias_sum[b]) / c if c > 0 else 0.0)
        hits = 0
        for run in rec.runs:
            inv = slot_of(run.d2n)
            z = zscore(run.scores)
            adj = [z[n] - off[slot_bin(inv[n], rec.k)] for n in range(rec.k)]
            hits += argmax_first(adj) == rec.gold
        st.debiased_correct = hits / len(rec.runs)


# --------------------------------------------------------------------------
# Pooling and bootstrap
# --------------------------------------------------------------------------


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


def pooled_metrics(stats: Sequence[ItemStats]) -> dict[str, float]:
    """Every scalar metric as a function of per-item statistics."""
    n = len(stats)
    out: dict[str, float] = {
        "n_items": float(n),
        "accuracy": _mean([s.acc for s in stats]),
        "chance": _mean([s.chance for s in stats]),
        "top1_flip": _mean([s.flip for s in stats]),
        "modal_agreement": _mean([s.modal_agree for s in stats]),
        "gold_rank": _mean([s.gold_rank for s in stats]),
        "spearman": _mean([s.spearman for s in stats]),
        "top5_jaccard": _mean([s.topk_jaccard for s in stats]),
        "js_generalized": _mean([s.js for s in stats]),
        "js_pairwise": _mean([s.pairwise_js for s in stats]),
        "debiased_accuracy": _mean([s.debiased_correct for s in stats]),
    }
    pred = [sum(s.pred_bins[b] for s in stats) for b in range(SLOT_BINS)]
    exp = [sum(s.exp_bins[b] for s in stats) for b in range(SLOT_BINS)]
    total = sum(pred)
    out["slot_tv"] = 0.5 * sum(abs(p - e) for p, e in zip(pred, exp)) / total if total else float("nan")
    gc = [sum(s.gold_bin_correct[b] for s in stats) for b in range(SLOT_BINS)]
    gt = [sum(s.gold_bin_total[b] for s in stats) for b in range(SLOT_BINS)]
    all_c, all_t = sum(gc), sum(gt)
    overall = _ratio(all_c, all_t)
    bin_acc = [_ratio(c, t) for c, t in zip(gc, gt) if t > 0]
    out["gold_bin_max_dev"] = max((abs(a - overall) for a in bin_acc), default=float("nan"))
    c0, t0 = sum(s.gold0[0] for s in stats), sum(s.gold0[1] for s in stats)
    cn, tn = sum(s.goldn0[0] for s in stats), sum(s.goldn0[1] for s in stats)
    out["primacy_gap"] = _ratio(c0, t0) - _ratio(cn, tn) if t0 and tn else float("nan")
    # The modal predicted bin is where a position shortcut piles its votes.
    modal = max(range(SLOT_BINS), key=lambda b: pred[b] - exp[b])
    off_c = sum(c for b, c in enumerate(gc) if b != modal)
    off_t = sum(t for b, t in enumerate(gt) if b != modal)
    out["off_modal_accuracy"] = _ratio(off_c, off_t)
    out["off_modal_drop"] = overall - out["off_modal_accuracy"]
    out["modal_bin"] = float(modal)
    bs = [sum(s.bias_sum[b] for s in stats) for b in range(SLOT_BINS)]
    bc = [sum(s.bias_cnt[b] for s in stats) for b in range(SLOT_BINS)]
    prof = [x / c for x, c in zip(bs, bc) if c > 0]
    out["logit_bias_max"] = max((abs(v) for v in prof), default=float("nan"))
    ece_half: list[float] = []
    for h in (0, 1):
        cells = [[sum(s.ece[h][b][i] for s in stats) for i in range(3)] for b in range(ECE_BINS)]
        n_h = sum(c[0] for c in cells)
        ece_half.append(
            sum(c[0] / n_h * abs(c[2] / c[0] - c[1] / c[0]) for c in cells if c[0]) if n_h else float("nan")
        )
    out["ece_gold_first_half"], out["ece_gold_second_half"] = ece_half
    out["ece_gap"] = abs(ece_half[0] - ece_half[1])
    cells = [
        [sum(s.ece[h][b][i] for s in stats for h in (0, 1)) for i in range(3)] for b in range(ECE_BINS)
    ]
    n_all = sum(c[0] for c in cells)
    out["ece"] = (
        sum(c[0] / n_all * abs(c[2] / c[0] - c[1] / c[0]) for c in cells if c[0]) if n_all else float("nan")
    )
    fams: dict[str, list[float]] = {}
    for s in stats:
        for f, (c, t) in s.family.items():
            acc = fams.setdefault(f, [0.0, 0.0])
            acc[0] += c / t
            acc[1] += 1
    fam_acc = {f: v[0] / v[1] for f, v in fams.items() if v[1] >= max(1, n // 2)}
    for f, v in fam_acc.items():
        out[f"family_acc_{f}"] = v
    out["family_spread"] = (max(fam_acc.values()) - min(fam_acc.values())) if fam_acc else float("nan")
    out["debias_shift"] = abs(out["accuracy"] - out["debiased_accuracy"])
    return out


def cluster_bootstrap(
    stats: Sequence[ItemStats], n_boot: int = 400, seed: int = 0, alpha: float = 0.05
) -> dict[str, tuple[float, float]]:
    """Percentile CIs from resampling whole items (runs of one item stay together)."""
    rng = random.Random(seed)
    n = len(stats)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        sample = [stats[rng.randrange(n)] for _ in range(n)]
        for key, value in pooled_metrics(sample).items():
            if not math.isnan(value):
                draws.setdefault(key, []).append(value)
    cis = {}
    for key, values in draws.items():
        values.sort()
        lo = values[int(alpha / 2 * (len(values) - 1))]
        hi = values[int(math.ceil((1 - alpha / 2) * (len(values) - 1)))]
        cis[key] = (lo, hi)
    return cis


def analyze(items: Sequence[ItemRecord], n_boot: int = 400, seed: int = 0) -> dict[str, Any]:
    """Pooled metrics with item-cluster bootstrap CIs and subgroup reports."""
    if not items:
        raise ValueError("no items")
    stats = [item_stats(rec) for rec in items]
    _debias(items, stats)
    point = pooled_metrics(stats)
    cis = cluster_bootstrap(stats, n_boot, seed)
    return {
        "point": point,
        "ci95": {k: list(v) for k, v in cis.items()},
        "n_items": len(items),
        "min_runs": min(s.runs for s in stats),
        # K! caps the distinct orders at tiny K (K=2 has exactly two).
        "required_runs": min(MIN_RUNS, math.factorial(min(min(s.k for s in stats), 5))),
        "gold_rank_mean": point["gold_rank"],
        "_stats": stats,
    }


def subgroups(
    items: Sequence[ItemRecord], key: str, n_boot: int = 200, seed: int = 0, min_items: int = 20
) -> dict[str, dict[str, Any]]:
    """:func:`analyze` per value of ``group[key]``; small groups are flagged."""
    groups: dict[str, list[ItemRecord]] = {}
    for rec in items:
        groups.setdefault(rec.group.get(key, "?"), []).append(rec)
    out = {}
    for name, members in sorted(groups.items()):
        res = analyze(members, n_boot, seed)
        res.pop("_stats")
        res["underpowered"] = len(members) < min_items
        out[name] = res
    return out


# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------


def prior_decomposition(items: Sequence[ItemRecord], threshold: float = 0.10) -> dict[str, Any]:
    """Slot prior vs label-code prior from **content-null** items.

    Content-null items hold K unrelated candidates with a nominal gold, so
    any structure in *where* the model points is a prior, not discrimination.
    The slot histogram is the positional/attention prior.  The code histogram
    is the label prior and is only separable from it when runs assign codes
    independently of slots (``Run.code_of_slot`` set); otherwise the two are
    identical and ``separable`` is false.
    """
    stats = [item_stats(rec) for rec in items]
    slot_h = [sum(s.pred_bins[b] for s in stats) for b in range(SLOT_BINS)]
    code_h = [sum(s.pred_code_bins[b] for s in stats) for b in range(SLOT_BINS)]
    exp = [sum(s.exp_bins[b] for s in stats) for b in range(SLOT_BINS)]
    total = sum(slot_h)

    def tv(h: list[float]) -> float:
        return 0.5 * sum(abs(a - e) for a, e in zip(h, exp)) / total

    separable = any(r.code_of_slot is not None for rec in items for r in rec.runs)
    slot_tv, code_tv = tv(slot_h), tv(code_h)
    slot_on, code_on = slot_tv > threshold, code_tv > threshold
    if separable:
        dominant = "both" if slot_on and code_on else "slot" if slot_on else "code" if code_on else "none"
    else:
        dominant = "position_or_code" if slot_on else "none"
    return {
        "slot_tv": slot_tv,
        "code_tv": code_tv,
        "separable": separable,
        "dominant": dominant,
        "slot_hist": [h / total for h in slot_h],
        "code_hist": [h / total for h in code_h],
    }


def _tokens(text: str) -> set[str]:
    return set(text.lower().split())


def rank_distractors(gold_text: str, pool: Sequence[str]) -> list[str]:
    """Pool texts ordered by lexical similarity to the gold (hardest first)."""
    g = _tokens(gold_text)

    def sim(t: str) -> float:
        s = _tokens(t)
        return len(g & s) / len(g | s) if g | s else 0.0

    return sorted(set(pool), key=lambda t: (-sim(t), t))


def build_hard_item(
    base_texts: Sequence[str],
    gold: int,
    pool: Sequence[str],
    k: int,
    long_factor: int = 1,
) -> tuple[list[str], int]:
    """Grow an item to ``k`` candidates with the *most similar* distractors.

    Base options stay in front and are never duplicated.  Raises
    :class:`ValueError` when the pool cannot supply ``k`` distinct
    candidates; nothing is repeated or padded.
    """
    base = list(base_texts)
    banned = set(base)
    ranked = [t for t in rank_distractors(base[gold], pool) if t not in banned and t.strip()]
    need = k - len(base)
    if need < 0:
        raise ValueError(f"k={k} is smaller than the {len(base)} base candidates")
    if len(ranked) < need * long_factor:
        raise ValueError("distractor pool exhausted; refusing to repeat candidates")
    added = [" ".join(ranked[i * long_factor : (i + 1) * long_factor]) for i in range(need)]
    texts = base + added
    if len(set(texts)) != k:
        raise ValueError("constructed item is not k distinct candidates")
    return texts, gold


# --------------------------------------------------------------------------
# Hard gates (pre-registered)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Gate:
    name: str
    metric: str
    op: str  # "<=" or ">="
    threshold: float
    kind: str  # "hard" or "soft"
    why: str


GATES: tuple[Gate, ...] = (
    Gate("G1_flip", "top1_flip", "<=", 0.10, "hard", "pairwise top-1 disagreement across permutations"),
    Gate("G2_primacy", "primacy_gap", "abs<=", 0.05, "hard", "accuracy with gold in slot 0 minus elsewhere"),
    Gate("G2b_gold_bins", "gold_bin_max_dev", "<=", 0.10, "hard", "worst gold-slot bin vs overall accuracy"),
    Gate("G3_slot_tv", "slot_tv", "<=", 0.10, "hard", "predicted-slot histogram vs uniform"),
    Gate("G4_logit_bias", "logit_bias_max", "<=", 0.15, "hard", "worst slot-bin mean z-scored score"),
    Gate("G5_family", "family_spread", "<=", 0.05, "hard", "accuracy spread across permutation families"),
    Gate("G7_off_modal", "off_modal_drop", "<=", 0.10, "hard", "accuracy lost when gold is off the modal slot"),
    Gate("G8_debias", "debias_shift", "<=", 0.03, "hard", "accuracy moved by removing an additive slot prior"),
    Gate("S1_js", "js_generalized", "<=", 0.02, "soft", "generalized JS across permutations (nats)"),
    Gate("S2_spearman", "spearman", ">=", 0.90, "soft", "mean pairwise rank correlation"),
    Gate("S3_top5", "top5_jaccard", ">=", 0.80, "soft", "mean pairwise top-5 set overlap"),
    Gate("S4_ece_gap", "ece_gap", "<=", 0.05, "soft", "ECE difference, gold in first vs second half"),
)

UTILITY_MARGIN = 0.05
NATIVE_MARGIN = 0.10


def _status(gate: Gate, point: float, lo: float, hi: float) -> str:
    if math.isnan(point):
        return "HOLD"
    if gate.op in ("<=", "abs<="):
        bad = point > gate.threshold if gate.op == "<=" else abs(point) > gate.threshold
        worst = hi if gate.op == "<=" else max(abs(lo), abs(hi))
        return "FAIL" if bad else "PASS" if worst <= gate.threshold else "HOLD"
    return "FAIL" if point < gate.threshold else "PASS" if lo >= gate.threshold else "HOLD"


def evaluate_cell(
    report: dict[str, Any], native_accuracy: float | None = None
) -> dict[str, Any]:
    """Gate one (arm, K) cell.

    PASS needs the 95% bound on the safe side; FAIL needs only the point
    estimate on the wrong side; anything else is HOLD.  A cell below
    :data:`MIN_ITEMS` items or the required runs per item (:data:`MIN_RUNS`, capped at K!) is
    ``INSUFFICIENT`` regardless of its numbers.  Gate G6 (vacuity guard)
    stops a constant or near-random scorer from passing by being
    "invariant".
    """
    point, ci = report["point"], report["ci95"]
    gates: dict[str, dict[str, Any]] = {}
    for g in GATES:
        lo, hi = ci.get(g.metric, (float("nan"),) * 2)
        value = point[g.metric]
        gates[g.name] = {
            "kind": g.kind,
            "metric": g.metric,
            "op": g.op,
            "threshold": g.threshold,
            "value": value,
            "ci95": [lo, hi],
            "status": _status(g, value, lo, hi),
        }
    lo_acc = ci["accuracy"][0]
    floor = point["chance"] + UTILITY_MARGIN
    floor_native = None if native_accuracy is None else native_accuracy - NATIVE_MARGIN
    ok = lo_acc >= floor and (floor_native is None or lo_acc >= floor_native)
    bad = point["accuracy"] < floor or (floor_native is not None and point["accuracy"] < floor_native)
    gates["G6_vacuity"] = {
        "kind": "hard",
        "metric": "accuracy",
        "op": ">=",
        "threshold": max(floor, floor_native if floor_native is not None else floor),
        "value": point["accuracy"],
        "ci95": list(ci["accuracy"]),
        "status": "PASS" if ok else "FAIL" if bad else "HOLD",
    }
    if report["n_items"] < MIN_ITEMS or report["min_runs"] < report["required_runs"]:
        status = "INSUFFICIENT"
    else:
        hard = [v["status"] for v in gates.values() if v["kind"] == "hard"]
        status = "FAIL" if "FAIL" in hard else "PASS" if all(s == "PASS" for s in hard) else "HOLD"
    return {
        "status": status,
        "n_items": report["n_items"],
        "min_runs": report["min_runs"],
        "gates": gates,
        "soft_failures": [n for n, v in gates.items() if v["kind"] == "soft" and v["status"] == "FAIL"],
    }


def verdict(cells: dict[int, dict[str, Any]], k_target: int) -> dict[str, Any]:
    """STOP/GO for an architecture over the K cells up to ``k_target``.

    * ``GO``   every required cell is PASS.
    * ``STOP`` any required cell is FAIL (a point-estimate violation).
    * ``HOLD`` otherwise (INSUFFICIENT or HOLD cells, or a required K was
      never run).  HOLD is not GO: a missing or underpowered cell never
      clears an architecture.

    ``max_viable_k`` is the largest K such that every cell at or below it is
    PASS.
    """
    required = sorted(k for k in cells if k <= k_target)
    statuses = {k: cells[k]["status"] for k in required}
    if "FAIL" in statuses.values():
        overall = "STOP"
    elif required and all(s == "PASS" for s in statuses.values()):
        overall = "GO"
    else:
        overall = "HOLD"
    viable = 0
    for k in required:
        if cells[k]["status"] != "PASS":
            break
        viable = k
    return {"verdict": overall, "k_target": k_target, "cells": statuses, "max_viable_k": viable}


# --------------------------------------------------------------------------
# Train-time controls
# --------------------------------------------------------------------------


def balanced_gold_slots(n_items: int, k: int, seed: int) -> list[int]:
    """Gold slot per training item; counts differ by at most one."""
    slots = [i % k for i in range(n_items)]
    random.Random(f"slots:{seed}:{k}").shuffle(slots)
    return slots


def training_orders(k: int, gold: int, slot: int, n_perm: int, seed: int | str) -> list[list[int]]:
    """``n_perm`` distinct orders, the first with gold at ``slot``, then random."""
    rng = random.Random(f"train:{seed}:{k}:{gold}:{slot}")
    orders = [perm_with_gold_at(k, gold, slot, rng)]
    seen = {tuple(orders[0])}
    for _ in range(20 * n_perm):
        if len(orders) >= n_perm:
            break
        order = list(range(k))
        rng.shuffle(order)
        if tuple(order) not in seen:
            seen.add(tuple(order))
            orders.append(order)
    return orders


def randomized_ids(k: int, seed: int | str, width: int = 4) -> list[str]:
    """Unique fixed-width ids in random order, so an id carries no list position.

    Unlike ``C001..C256`` (ordered, so id magnitude predicts position when
    ids follow the display order), these are drawn independently of both
    position and natural index.
    """
    alphabet = string.ascii_uppercase + string.digits
    if len(alphabet) ** width < 4 * k:
        raise ValueError("width too small for k unique ids")
    rng = random.Random(f"ids:{seed}:{k}")
    out: set[str] = set()
    while len(out) < k:
        out.add("".join(rng.choice(alphabet) for _ in range(width)))
    ids = sorted(out)
    rng.shuffle(ids)
    return ids


def random_code_assignment(k: int, capacity: int, seed: int | str) -> list[int]:
    """Code index shown at each slot: ``k`` distinct codes from ``capacity``, shuffled.

    Breaks the "slot i carries code i" coupling that lets a label prior
    (e.g. a high prior on ``A``) masquerade as a position prior.
    """
    if k > capacity:
        raise ValueError(f"{k} candidates exceed the {capacity} available codes")
    return random.Random(f"codes:{seed}:{k}").sample(range(capacity), k)


def log_softmax(values: Sequence[float]) -> list[float]:
    top = max(values)
    lse = top + math.log(sum(math.exp(v - top) for v in values))
    return [v - lse for v in values]


def symmetric_ce(natural_scores_per_perm: Sequence[Sequence[float]], gold: int) -> float:
    """Mean cross-entropy over permutations of canonical-remapped scores."""
    return -_mean([log_softmax(s)[gold] for s in natural_scores_per_perm])


def consistency_loss(natural_scores_per_perm: Sequence[Sequence[float]]) -> float:
    """Generalized JS of the canonical-remapped distributions (nats).

    Zero iff every permutation yields the same distribution.  Pair with
    :func:`symmetric_ce`; the regulariser alone is minimised by a constant
    prediction.
    """
    return generalized_js([softmax(s) for s in natural_scores_per_perm])


# --------------------------------------------------------------------------
# Candidate-wise tree mask
# --------------------------------------------------------------------------


def attention_spec(
    roles: Sequence[str], seg_lens: Sequence[int], mask: str
) -> tuple[list[list[int]], list[int]]:
    """Segment-level visibility and first position id for a list-then-score layout.

    ``roles`` holds ``context``/``cand``/``slot`` per segment in sequence
    order.  Segments before the first candidate form the *head*; context
    segments between the last candidate and the first slot form the *judge*
    block.  Within a segment attention is causal (token level, done by the
    runner).

    * ``tree``      candidates are causal in sequence; slots see head,
      candidates, judge and themselves only.
    * ``cand_tree`` candidates see the head and themselves only and all start
      at the same position id, so candidate order cannot change any state;
      the judge block starts after the *longest* candidate (a multiset
      property).  Slots see head, all candidates, judge and themselves.

    Returns:
        ``(sees, start)``: ``sees[i]`` is the sorted list of segments segment
        ``i`` may attend to (itself included) and ``start[i]`` its first
        position id.
    """
    if mask not in ("tree", "cand_tree"):
        raise ValueError("mask must be tree or cand_tree")
    n = len(roles)
    cands = [i for i, r in enumerate(roles) if r == "cand"]
    slots = [i for i, r in enumerate(roles) if r == "slot"]
    if not cands or not slots:
        raise ValueError("layout needs candidates and slots")
    head = [i for i in range(cands[0])]
    judge = [i for i in range(cands[-1] + 1, slots[0])]
    head_len = sum(seg_lens[i] for i in head)
    sees: list[list[int]] = [[] for _ in range(n)]
    start = [0] * n
    pos = 0
    for i in head:
        start[i] = pos
        pos += seg_lens[i]
        sees[i] = [j for j in head if j <= i]
    if mask == "cand_tree":
        for i in cands:
            start[i] = head_len
            sees[i] = head + [i]
        judge_start = head_len + max(seg_lens[i] for i in cands)
    else:
        pos = head_len
        for i in cands:
            start[i] = pos
            pos += seg_lens[i]
            sees[i] = head + [j for j in cands if j <= i]
        judge_start = pos
    pos = judge_start
    for i in judge:
        start[i] = pos
        pos += seg_lens[i]
        sees[i] = head + cands + [j for j in judge if j <= i]
    slot_start = pos
    for i in slots:
        start[i] = slot_start
        sees[i] = head + cands + judge + [i]
    return [sorted(set(s)) for s in sees], start
