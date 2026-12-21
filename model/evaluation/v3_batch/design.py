"""Arm design: baseline, replacement, expansion and matched-compute controls.

Budget matching is exact, in whole optimizer steps:

* ``B0`` trains ``optimizer_steps`` steps of ``tokens_per_step`` tokens.
* ``replace`` arms train the same steps and tokens.  A batch's tokens replace
  the same number of B0 tokens *of the same task*, so the task mix equals
  recipe mix and only content changes.  A tool_api batch carries its own task
  composition; replacing task-by-task keeps tool/API orthogonal to the mix.
* ``expand`` arms add the batch on top of B0, so they train more steps and
  tokens.  Their comparator is a matched-compute control: B0 content repeated
  to the same step and token count.  Comparing an expansion with B0 alone
  would credit data for what extra compute bought.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

from model.evaluation.v3_batch.common import TASKS, V3BatchError, largest_remainder
from model.evaluation.v3_batch.registry_contract import RegistryView
from model.evaluation.v3_batch.spec import BatchSpec, ExperimentSpec

BASELINE_ID = "B0"


@dataclass(frozen=True)
class ArmPlan:
    arm_id: str
    kind: str  # baseline | replace | expand | control
    batches: tuple[str, ...]
    comparator: str | None
    optimizer_steps: int
    tokens_per_step: int
    base_tokens: dict[str, int]
    batch_tokens: dict[str, dict[str, int]]
    target_metric: str | None
    max_repeat_factor: float | None = None

    @property
    def total_tokens(self) -> int:
        return sum(self.base_tokens.values()) + sum(
            sum(per_task.values()) for per_task in self.batch_tokens.values()
        )

    def task_tokens(self) -> dict[str, int]:
        out = dict(self.base_tokens)
        for per_task in self.batch_tokens.values():
            for task, n in per_task.items():
                out[task] += n
        return out

    def mix(self) -> dict[str, float]:
        total = self.total_tokens
        return {t: n / total for t, n in self.task_tokens().items()}

    def to_dict(self, recipe_mix: dict[str, Fraction]) -> dict[str, Any]:
        mix = self.mix()
        return {
            "arm_id": self.arm_id,
            "kind": self.kind,
            "batches": list(self.batches),
            "comparator": self.comparator,
            "target_metric": self.target_metric,
            "optimizer_steps": self.optimizer_steps,
            "tokens_per_step": self.tokens_per_step,
            "total_tokens": self.total_tokens,
            "base_tokens": self.base_tokens,
            "batch_tokens": self.batch_tokens,
            "task_mix": {t: round(mix[t], 6) for t in TASKS},
            "max_mix_shift_pp": round(
                100 * max(abs(mix[t] - float(recipe_mix[t])) for t in TASKS), 4
            ),
            "max_repeat_factor": (
                "inf"
                if self.max_repeat_factor is not None
                and math.isinf(self.max_repeat_factor)
                else self.max_repeat_factor
            ),
        }


@dataclass(frozen=True)
class Design:
    arms: dict[str, ArmPlan]
    candidates: tuple[str, ...]
    registry_bound: bool
    pool_status: dict[str, Any]


def _batch_steps(spec: ExperimentSpec, fraction: Fraction) -> int:
    return max(1, round(fraction * spec.optimizer_steps))


def _composition(
    spec: ExperimentSpec, batch: BatchSpec, steps: int, registry: RegistryView | None
) -> dict[str, int]:
    """Task token composition of one batch of ``steps`` whole steps."""
    tokens = steps * spec.tokens_per_step
    if batch.kind in TASKS:
        return {t: (tokens if t == batch.kind else 0) for t in TASKS}
    # tool_api: tag orthogonal to task.  Use the registry's real composition;
    # without a registry, assume the recipe mix and say so in the manifest.
    if registry is not None:
        rec = registry.batches[batch.registry_batch_id]
        weights: dict[str, Any] = dict(rec.tokens)
        if sum(weights.values()) == 0:
            raise V3BatchError(
                f"registry batch {batch.registry_batch_id} has zero tokens"
            )
    else:
        weights = dict(spec.task_mix)
    return largest_remainder(tokens, weights)


def _base_tokens(spec: ExperimentSpec, total_tokens: int) -> dict[str, int]:
    return largest_remainder(total_tokens, spec.task_mix)


def build_design(spec: ExperimentSpec, registry: RegistryView | None = None) -> Design:
    """Build every arm.  Raises ``V3BatchError`` if a batch cannot fit its task share."""
    base_total = spec.base_tokens
    base = _base_tokens(spec, base_total)
    arms: dict[str, ArmPlan] = {}
    arms[BASELINE_ID] = ArmPlan(
        BASELINE_ID,
        "baseline",
        (),
        None,
        spec.optimizer_steps,
        spec.tokens_per_step,
        base,
        {},
        None,
    )

    groups: list[tuple[str, tuple[BatchSpec, ...], str]] = [
        (b.batch_id, (b,), b.target_metric) for b in spec.batches
    ]
    by_id = {b.batch_id: b for b in spec.batches}
    groups.append(
        (
            spec.combined.batch_id,
            tuple(by_id[m] for m in spec.combined.members),
            spec.combined.target_metric,
        )
    )

    candidates: list[str] = []
    for group_id, members, target in groups:
        comp: dict[str, dict[str, int]] = {}
        steps_added = 0
        for b in members:
            steps = _batch_steps(spec, b.budget_fraction)
            steps_added += steps
            comp[b.batch_id] = _composition(spec, b, steps, registry)
        if "replace" in spec.modes:
            removed = {t: sum(c[t] for c in comp.values()) for t in TASKS}
            kept = {t: base[t] - removed[t] for t in TASKS}
            short = {t: kept[t] for t in TASKS if kept[t] < 0}
            if short:
                raise V3BatchError(
                    f"{group_id}: replacement exceeds the B0 share of {sorted(short)}; "
                    "lower budget_fraction or change the recipe mix"
                )
            arm_id = f"{group_id}-replace"
            arms[arm_id] = ArmPlan(
                arm_id,
                "replace",
                tuple(m.batch_id for m in members),
                BASELINE_ID,
                spec.optimizer_steps,
                spec.tokens_per_step,
                kept,
                comp,
                target,
            )
            candidates.append(arm_id)
        if "expand" in spec.modes:
            steps = spec.optimizer_steps + steps_added
            ctrl_id = f"{BASELINE_ID}@{steps}"
            if ctrl_id not in arms:
                arms[ctrl_id] = ArmPlan(
                    ctrl_id,
                    "control",
                    (),
                    None,
                    steps,
                    spec.tokens_per_step,
                    _base_tokens(spec, steps * spec.tokens_per_step),
                    {},
                    None,
                )
            arm_id = f"{group_id}-expand"
            arms[arm_id] = ArmPlan(
                arm_id,
                "expand",
                tuple(m.batch_id for m in members),
                ctrl_id,
                steps,
                spec.tokens_per_step,
                dict(base),
                comp,
                target,
            )
            candidates.append(arm_id)

    pool: dict[str, Any] = {
        "eligible_target_rows": spec.eligible_target_rows,
        "registry_bound": registry is not None,
    }
    if registry is not None:
        base_rec = registry.batches[spec.base_registry_batch_id]
        pool["base_eligible_rows"] = base_rec.eligible_rows
        pool["base_shortfall_rows"] = max(
            0, spec.eligible_target_rows - base_rec.eligible_rows
        )
        arms = {k: _with_repeat(v, spec, registry) for k, v in arms.items()}
    return Design(arms, tuple(candidates), registry is not None, pool)


def _with_repeat(
    plan: ArmPlan, spec: ExperimentSpec, registry: RegistryView
) -> ArmPlan:
    """Attach the worst repeat factor: tokens demanded over unique tokens available."""
    base = registry.batches[spec.base_registry_batch_id]
    worst = 0.0
    for task in TASKS:
        if plan.base_tokens.get(task, 0):
            avail = base.tokens[task]
            worst = max(
                worst, math.inf if avail == 0 else plan.base_tokens[task] / avail
            )
    reg_of = {b.batch_id: b.registry_batch_id for b in spec.batches}
    for bid, per_task in plan.batch_tokens.items():
        rec = registry.batches[reg_of[bid]]
        for task, n in per_task.items():
            if n:
                worst = max(
                    worst, math.inf if rec.tokens[task] == 0 else n / rec.tokens[task]
                )
    return replace(
        plan, max_repeat_factor=worst if math.isinf(worst) else round(worst, 6)
    )
