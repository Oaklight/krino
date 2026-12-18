"""Paired uncertainty over items and seeds.

One training seed is one independent draw of the arm, and the development
items are one draw of the item population, so an interval that resamples only
items understates the noise.  ``paired_bootstrap`` resamples both:

1. draw seeds with replacement (the same seed list for arm and comparator, so
   runs that share an initialisation stay paired);
2. draw items with replacement within each stratum (the same items for arm,
   comparator and every drawn seed, since all runs score the same items);
3. recompute the arm-minus-comparator statistic on the resample.

With three seeds the seed draw is coarse.  The interval is honest about that
(it is wide), and the decision layer also reports the per-seed deltas and the
sign agreement so a reader can see the replicates themselves.

Standard library only.  Deterministic for a given ``seed``.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from model.evaluation.gate import expected_calibration_error
from model.evaluation.v3_batch.common import V3BatchError

# One stratum of one run: per-item values, plus a second vector for ``ece``
# (confidence in ``values``, correctness 0/1 in ``aux``).
Stratum = tuple[list[float], list[float] | None]
Series = dict[str, Stratum]


@dataclass(frozen=True)
class Interval:
    delta: float
    low: float
    high: float
    level: float
    per_seed_deltas: dict[int, float]
    n_items: int
    n_seeds: int
    n_boot: int

    def to_dict(self) -> dict[str, object]:
        return {
            "delta": self.delta,
            "ci_low": self.low,
            "ci_high": self.high,
            "level": self.level,
            "per_seed_deltas": {
                str(k): v for k, v in sorted(self.per_seed_deltas.items())
            },
            "n_items": self.n_items,
            "n_seeds": self.n_seeds,
            "n_boot": self.n_boot,
        }


def _stat(kind: str, stratum: Stratum, idx: Sequence[int] | None, n_bins: int) -> float:
    values, aux = stratum
    if idx is None:
        idx = range(len(values))
    if kind == "mean":
        return sum(values[i] for i in idx) / len(idx)
    if kind == "ece":
        assert aux is not None
        return expected_calibration_error(
            [values[i] for i in idx], [aux[i] >= 0.5 for i in idx], n_bins
        )
    raise V3BatchError(f"unknown statistic kind {kind!r}")


def point_value(kind: str, series: Series, n_bins: int = 10) -> float:
    """Macro over strata of the statistic on the full item set."""
    return sum(_stat(kind, s, None, n_bins) for s in series.values()) / len(series)


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted sequence."""
    if not sorted_values:
        raise V3BatchError("quantile of an empty sample")
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def paired_bootstrap(
    arm: Mapping[int, Series],
    control: Mapping[int, Series],
    kind: str,
    *,
    scale: float = 1.0,
    n_bins: int = 10,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Interval for ``arm - control`` of a macro-of-strata statistic.

    Args:
        arm: ``{training_seed: Series}`` for the candidate.
        control: Same for the comparator; seeds and strata must match exactly.
        kind: ``mean`` or ``ece``.
        scale: Multiplier applied to the reported numbers (100 for pp).
        n_bins: ECE bins.
        n_boot: Bootstrap resamples.
        seed: RNG seed; the result is a pure function of the inputs and this.
        level: Two-sided confidence level.

    Raises:
        V3BatchError: if seeds, strata or item counts differ, or a stratum is empty.
    """
    seeds = sorted(arm)
    if seeds != sorted(control) or not seeds:
        raise V3BatchError(
            f"arm seeds {seeds} and control seeds {sorted(control)} differ"
        )
    strata = sorted(arm[seeds[0]])
    sizes: dict[str, int] = {}
    for s in seeds:
        for series in (arm[s], control[s]):
            if sorted(series) != strata:
                raise V3BatchError("arm and control strata differ")
            for name in strata:
                n = len(series[name][0])
                if n == 0:
                    raise V3BatchError(f"stratum {name!r} is empty")
                if sizes.setdefault(name, n) != n:
                    raise V3BatchError(f"stratum {name!r} has differing item counts")

    def delta_for(s: int, idx: Mapping[str, Sequence[int]] | None) -> float:
        total = 0.0
        for name in strata:
            sel = None if idx is None else idx[name]
            total += _stat(kind, arm[s][name], sel, n_bins) - _stat(
                kind, control[s][name], sel, n_bins
            )
        return total / len(strata)

    per_seed = {s: delta_for(s, None) * scale for s in seeds}
    point = sum(per_seed.values()) / len(seeds)

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        drawn = rng.choices(seeds, k=len(seeds))
        idx = {name: rng.choices(range(sizes[name]), k=sizes[name]) for name in strata}
        cache: dict[int, float] = {}
        total = 0.0
        for s in drawn:
            if s not in cache:
                cache[s] = delta_for(s, idx)
            total += cache[s]
        boots.append(scale * total / len(drawn))
    boots.sort()
    tail = (1.0 - level) / 2.0
    return Interval(
        delta=point,
        low=quantile(boots, tail),
        high=quantile(boots, 1.0 - tail),
        level=level,
        per_seed_deltas=per_seed,
        n_items=sum(sizes.values()),
        n_seeds=len(seeds),
        n_boot=n_boot,
    )
