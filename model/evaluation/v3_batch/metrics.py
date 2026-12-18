"""Per-task, cross-task, calibration, permutation and cost metrics.

Definitions (all on the development split, canonical option order unless noted):

* ``cc`` is chance-corrected correctness per item, ``(correct - 1/K) / (1 - 1/K)``
  with K the item's option count; effects are reported in pp of ``cc``.
* ``macro_cc`` is the unweighted mean of the three task ``cc`` means, so a task
  with many items cannot hide a regression in a small one.
* Items tagged ``tool_api`` are excluded from the task metrics and reported as
  their own slice.  Tool/API is orthogonal to task: it must never move the
  task macro.
* ``ece_macro`` is the mean over tasks of top-1 ECE.
* ``perm_drop`` is ``cc`` in canonical order minus mean ``cc`` over the
  permutations, per item, on the permuted tasks.  Lower is more robust.
* ``perm_flip`` is the share of permutations where the predicted option changes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from statistics import fmean, pstdev
from typing import Any

from model.evaluation import gate
from model.evaluation.v3_batch.common import IDENTITY_PERM, TASKS, TOOL_TAG
from model.evaluation.v3_batch.ingest import EvalRow, EvalTable, RunEval, RunRecord
from model.evaluation.v3_batch.spec import ExperimentSpec
from model.evaluation.v3_batch.stats import Series


@dataclass(frozen=True)
class MetricDef:
    name: str
    kind: str  # mean | ece
    scale: float
    higher_is_better: bool


MACRO_CC = MetricDef("macro_cc", "mean", 100.0, True)
ECE_MACRO = MetricDef("ece_macro", "ece", 1.0, False)
PERM_DROP = MetricDef("perm_drop", "mean", 100.0, False)
PERM_FLIP = MetricDef("perm_flip", "mean", 100.0, False)
BRIER_MACRO = MetricDef("brier_macro", "mean", 1.0, False)


def task_cc_def(task: str) -> MetricDef:
    return MetricDef(f"cc:{task}", "mean", 100.0, True)


TOOL_CC = MetricDef(f"cc:{TOOL_TAG}", "mean", 100.0, True)

TARGET_TO_METRIC = {
    "macro": "macro_cc",
    **{f"task:{t}": f"cc:{t}" for t in TASKS},
    f"slice:{TOOL_TAG}": f"cc:{TOOL_TAG}",
}


def all_metric_defs() -> dict[str, MetricDef]:
    defs = [MACRO_CC, ECE_MACRO, PERM_DROP, PERM_FLIP, BRIER_MACRO, TOOL_CC]
    defs += [task_cc_def(t) for t in TASKS]
    return {d.name: d for d in defs}


def cc(row: gate.Prediction) -> float:
    chance = 1.0 / len(row.probs)
    return ((1.0 if row.correct else 0.0) - chance) / (1.0 - chance)


def brier(row: gate.Prediction) -> float:
    idx = row.label_index
    assert idx is not None
    if row.q_type == "noul":
        return gate.binary_brier(row.probs[1], bool(row.label))
    return gate.multiclass_brier(row.probs, idx)


def _core(rows: dict[str, EvalRow], task: str | None) -> list[EvalRow]:
    """Identity-order rows, tool slice excluded, sorted by item id."""
    out = [
        r
        for r in rows.values()
        if r.capability is None and (task is None or r.prediction.q_type == task)
    ]
    return sorted(out, key=lambda r: r.prediction.item_id)


def item_sets(run: RunEval) -> dict[str, tuple[str, ...]]:
    """Item ids per stratum (task, ``tool_api``) in the identity order."""
    ident = run.perms.get(IDENTITY_PERM, {})
    sets = {t: tuple(r.prediction.item_id for r in _core(ident, t)) for t in TASKS}
    tool = sorted(
        r.prediction.item_id for r in ident.values() if r.capability == TOOL_TAG
    )
    sets[TOOL_TAG] = tuple(tool)
    return sets


def build_series(run: RunEval, spec: ExperimentSpec) -> dict[str, Series]:
    """Per-metric series for one run, keyed by metric name.

    Metrics with no items (for example the tool slice in a file with no tool
    rows) are omitted, and the decision layer reports them as not evaluated.
    """
    ident = run.perms.get(IDENTITY_PERM, {})
    out: dict[str, Series] = {}
    core_by_task = {t: _core(ident, t) for t in TASKS}
    present = {t: rows for t, rows in core_by_task.items() if rows}
    if len(present) == len(TASKS):
        out["macro_cc"] = {
            t: ([cc(r.prediction) for r in rows], None) for t, rows in present.items()
        }
        out["ece_macro"] = {
            t: (
                [r.prediction.confidence for r in rows],
                [1.0 if r.prediction.correct else 0.0 for r in rows],
            )
            for t, rows in present.items()
        }
        out["brier_macro"] = {
            t: ([brier(r.prediction) for r in rows], None)
            for t, rows in present.items()
        }
    for t, rows in present.items():
        out[f"cc:{t}"] = {t: ([cc(r.prediction) for r in rows], None)}
    tool_rows = sorted(
        (r for r in ident.values() if r.capability == TOOL_TAG),
        key=lambda r: r.prediction.item_id,
    )
    if tool_rows:
        out[f"cc:{TOOL_TAG}"] = {
            TOOL_TAG: ([cc(r.prediction) for r in tool_rows], None)
        }

    drop: Series = {}
    flip: Series = {}
    for task in spec.permuted_tasks:
        d_vals: list[float] = []
        f_vals: list[float] = []
        for row in core_by_task.get(task, []):
            item = row.prediction.item_id
            perm_rows = [
                run.perms[p][item].prediction
                for p in spec.permutations
                if p in run.perms and item in run.perms[p]
            ]
            if not perm_rows:
                continue
            d_vals.append(cc(row.prediction) - fmean(cc(p) for p in perm_rows))
            f_vals.append(
                fmean(
                    1.0 if p.predicted_key != row.prediction.predicted_key else 0.0
                    for p in perm_rows
                )
            )
        if d_vals:
            drop[task] = (d_vals, None)
            flip[task] = (f_vals, None)
    if drop:
        out["perm_drop"] = drop
        out["perm_flip"] = flip
    return out


def permutation_gaps(run: RunEval, spec: ExperimentSpec) -> list[str]:
    """Descriptions of permuted-task items missing a permutation row."""
    ident = run.perms.get(IDENTITY_PERM, {})
    gaps: list[str] = []
    for task in spec.permuted_tasks:
        for row in _core(ident, task):
            item = row.prediction.item_id
            missing = [p for p in spec.permutations if item not in run.perms.get(p, {})]
            if missing:
                gaps.append(f"{item}:{','.join(missing)}")
    return gaps


def describe_run(run: RunEval, n_bins: int) -> dict[str, Any]:
    """Descriptive per-task numbers from the shared gate code (not bootstrapped)."""
    ident = run.perms.get(IDENTITY_PERM, {})
    out: dict[str, Any] = {}
    for task in TASKS:
        rows = [r.prediction for r in _core(ident, task)]
        out[task] = gate.summarize(rows, n_bins) if rows else {"n": 0}
    tool = [r.prediction for r in ident.values() if r.capability == TOOL_TAG]
    out[TOOL_TAG] = gate.summarize(tool, n_bins) if tool else {"n": 0}
    return out


def describe_arm(table: EvalTable, arm_id: str, n_bins: int) -> dict[str, Any]:
    """Mean and spread over seeds of each per-task summary number."""
    runs = [r for (a, _), r in sorted(table.runs.items()) if a == arm_id]
    per_run = [describe_run(r, n_bins) for r in runs]
    out: dict[str, Any] = {"seeds": [r.seed for r in runs], "tasks": {}}
    for task in (*TASKS, TOOL_TAG):
        fields: dict[str, list[float]] = {}
        for desc in per_run:
            for k, v in desc[task].items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    fields.setdefault(k, []).append(float(v))
        out["tasks"][task] = {
            k: {"mean": fmean(v), "sd_over_seeds": pstdev(v) if len(v) > 1 else 0.0}
            for k, v in fields.items()
        }
    return out


def cost_summary(records: Iterable[RunRecord]) -> dict[str, float]:
    recs = list(records)
    out: dict[str, float] = {
        "tokens_seen": fmean(r.tokens_seen for r in recs),
        "optimizer_steps": fmean(r.optimizer_steps for r in recs),
        "gpu_seconds": fmean(r.gpu_seconds for r in recs),
    }
    mem = [r.peak_mem_gb for r in recs if r.peak_mem_gb is not None]
    if mem:
        out["peak_mem_gb"] = max(mem)
    return out
