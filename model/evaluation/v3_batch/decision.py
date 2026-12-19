"""Gate and promotion decisions: Promote, Investigate or Reject.

Every candidate arm in the manifest gets a decision, including arms with no
results.  Each decision is the sum of named checks, each in one of four states:

``pass``        the evidence supports it
``fail``        the evidence supports the opposite (a supported regression, or
                a gain supported to be below the bar)
``unresolved``  the interval crosses the threshold, or the data to judge is absent
``invalid``     the comparison itself is not sound (budget, items, seeds, registry
                attestations, threshold override)

Rules, in order, with no override path:

1. any ``invalid`` check  -> Investigate (nothing can be concluded from an unsound comparison)
2. any ``fail`` check     -> Reject
3. every check ``pass``   -> Promote
4. otherwise              -> Investigate

So a Promote needs every check to pass explicitly.  Missing data cannot pass.
The ``gate`` checks establish validity; the ``evidence`` checks decide the
effect.  A comparator is B0 for replacement arms and the matched-compute
control for expansion arms.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from model.evaluation.v3_batch import metrics as M
from model.evaluation.v3_batch.common import (
    SCHEMA_REPORT,
    TASKS,
    TOOL_TAG,
    V3BatchError,
    sha256_json,
)
from model.evaluation.v3_batch.ingest import EvalTable, RunRecord
from model.evaluation.v3_batch.leakage_gate import verify_report
from model.evaluation.v3_batch.manifest import load_manifest
from model.evaluation.v3_batch.spec import ExperimentSpec, Thresholds
from model.evaluation.v3_batch.stats import Interval, Series, paired_bootstrap

PASS, FAIL, UNRESOLVED, INVALID = "pass", "fail", "unresolved", "invalid"
PROMOTE, INVESTIGATE, REJECT = "Promote", "Investigate", "Reject"


@dataclass
class Check:
    name: str
    stage: str  # gate | evidence
    status: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "stage": self.stage,
            "status": self.status,
            "detail": self.detail,
        }


def combine(checks: list[Check]) -> str:
    """Fold checks into a decision by the module's rules."""
    statuses = {c.status for c in checks}
    if not checks or INVALID in statuses:
        return INVESTIGATE
    if FAIL in statuses:
        return REJECT
    if statuses == {PASS}:
        return PROMOTE
    return INVESTIGATE


def band_status(iv: Interval, limit: float) -> str:
    """Status for a metric that must not exceed ``limit`` (delta <= limit)."""
    if iv.low > limit:
        return FAIL
    if iv.high <= limit:
        return PASS
    return UNRESOLVED


def regression_status(iv: Interval, margin: float) -> str:
    """Status for a metric that must not fall below ``-margin``."""
    if iv.high < -margin:
        return FAIL
    if iv.low >= -margin:
        return PASS
    return UNRESOLVED


def gain_status(iv: Interval, min_delta: float) -> str:
    if iv.high < min_delta:
        return FAIL
    if iv.low > 0 and iv.delta >= min_delta:
        return PASS
    return UNRESOLVED


def _fmt(iv: Interval, unit: str = "") -> str:
    return (
        f"delta {iv.delta:+.3f}{unit} [{iv.low:+.3f}, {iv.high:+.3f}] at {iv.level:.4f}"
    )


@dataclass
class _Ctx:
    spec: ExperimentSpec
    manifest: dict[str, Any]
    table: EvalTable
    runs: Mapping[tuple[str, int], RunRecord]
    th: Thresholds
    level: float
    plans: dict[str, dict[str, Any]]
    leakage_problems: list[str] = field(default_factory=list)
    _series: dict[tuple[str, int], dict[str, Series]] = field(default_factory=dict)
    _iv: dict[tuple[str, str, str], Interval | str] = field(default_factory=dict)

    def series(self, arm: str, seed: int) -> dict[str, Series]:
        key = (arm, seed)
        if key not in self._series:
            self._series[key] = M.build_series(self.table.runs[key], self.spec)
        return self._series[key]

    def interval(self, arm: str, ctrl: str, metric: str) -> Interval | str:
        """Interval for ``arm - ctrl`` or a string explaining why it cannot be computed."""
        key = (arm, ctrl, metric)
        if key in self._iv:
            return self._iv[key]
        defs = M.all_metric_defs()
        d = defs[metric]
        arm_s: dict[int, Series] = {}
        ctrl_s: dict[int, Series] = {}
        result: Interval | str
        try:
            for seed in self.spec.seeds:
                if (arm, seed) not in self.table.runs or (
                    ctrl,
                    seed,
                ) not in self.table.runs:
                    raise V3BatchError(f"seed {seed} missing for {arm} or {ctrl}")
                a, c = self.series(arm, seed), self.series(ctrl, seed)
                if metric not in a or metric not in c:
                    raise V3BatchError(f"no {metric} data (seed {seed})")
                arm_s[seed], ctrl_s[seed] = a[metric], c[metric]
            result = paired_bootstrap(
                arm_s,
                ctrl_s,
                d.kind,
                scale=d.scale,
                n_bins=self.spec.n_bins,
                n_boot=self.spec.bootstrap_n,
                seed=self.spec.bootstrap_seed,
                level=self.level,
            )
        except V3BatchError as exc:
            result = str(exc)
        self._iv[key] = result
        return result


def leakage_problems(
    manifest: Mapping[str, Any], spec: ExperimentSpec, report: Mapping[str, Any] | None
) -> list[str]:
    """Reasons the leakage report cannot back a decision; empty means it can.

    The report must verify (hash, criteria, derived PASS), be bound to this
    experiment's registry manifest and dev set, and its recomputed per-batch
    content hashes must equal the registry's for every batch in use.
    """
    if report is None:
        return ["no leakage gate report was supplied"]
    registry = manifest.get("registry") or {}
    expected = {
        "registry_sha256": str(registry.get("sha256")),
        "dev_set_sha256": spec.dev_set_sha256,
    }
    errs = verify_report(report, expected)
    inputs = report.get("inputs", {})
    if inputs.get("pools", {}).get("eval", {}).get("rows", 0) < 1:
        errs.append("leakage report covers no eval rows")
    got = inputs.get("train_batch_content_sha256", {})
    for batch_id, rec in sorted((registry.get("batches") or {}).items()):
        if got.get(batch_id) is None:
            errs.append(
                f"leakage report has no recomputed content hash for batch {batch_id}"
            )
        elif got[batch_id] != rec["content_sha256"]:
            errs.append(
                f"batch {batch_id}: leakage rows hash to {str(got[batch_id])[:12]}, registry says {rec['content_sha256'][:12]}"
            )
    return errs


def _gate_checks(
    ctx: _Ctx, arm_id: str, comp_id: str, plan: dict[str, Any], comp: dict[str, Any]
) -> list[Check]:
    spec, th = ctx.spec, ctx.th
    checks: list[Check] = []

    def add(name: str, status: str, detail: str) -> None:
        checks.append(Check(name, "gate", status, detail))

    add(
        "registry_bound",
        PASS if ctx.manifest.get("registry_bound") else INVALID,
        "registry manifest validated and bound"
        if ctx.manifest.get("registry_bound")
        else "manifest planned without a registry manifest; benchmark-family, lineage and overlap attestations were never checked",
    )
    migrated = sum(
        rec.get("v2_migrated_rows", 0)
        for rec in ((ctx.manifest.get("registry") or {}).get("batches") or {}).values()
    )
    add(
        "leakage_gate",
        INVALID if ctx.leakage_problems else PASS,
        "; ".join(ctx.leakage_problems[:4])
        if ctx.leakage_problems
        else "independent leakage gate PASS, bound to the registry manifest, dev set and "
        f"recomputed batch hashes (v2_migrated_rows={migrated}: salvaged rows are covered "
        "by this gate, not exempt from it)",
    )
    present = [
        s
        for s in spec.seeds
        if (arm_id, s) in ctx.table.runs and (comp_id, s) in ctx.table.runs
    ]
    missing = [s for s in spec.seeds if s not in present]
    if missing or len(present) < th.min_seeds:
        add(
            "runs_complete",
            INVALID,
            f"seeds with results for both arms: {present}; spec seeds {list(spec.seeds)}; need >= {th.min_seeds}",
        )
    else:
        add("runs_complete", PASS, f"{len(present)} paired seeds")
    if missing:
        return checks

    problems: list[str] = []
    for arm, p in ((arm_id, plan), (comp_id, comp)):
        for seed in spec.seeds:
            rec = ctx.runs.get((arm, seed))
            if rec is None:
                problems.append(f"no run record for {arm}/s{seed}")
                continue
            if rec.manifest_sha256 != ctx.manifest["manifest_sha256"]:
                problems.append(f"{arm}/s{seed} was run under a different manifest")
            if rec.optimizer_steps != p["optimizer_steps"]:
                problems.append(
                    f"{arm}/s{seed} ran {rec.optimizer_steps} steps, plan {p['optimizer_steps']}"
                )
            planned = p["total_tokens"]
            if abs(rec.tokens_seen - planned) > float(spec.token_tolerance) * planned:
                problems.append(
                    f"{arm}/s{seed} saw {rec.tokens_seen} tokens, plan {planned} (tolerance {spec.token_tolerance})"
                )
    if not problems and plan["kind"] == "replace":
        for seed in spec.seeds:
            a, c = ctx.runs[(arm_id, seed)], ctx.runs[(comp_id, seed)]
            if (
                a.optimizer_steps != c.optimizer_steps
                or abs(a.tokens_seen - c.tokens_seen)
                > float(spec.token_tolerance) * c.tokens_seen
            ):
                problems.append(
                    f"s{seed}: replacement arm and B0 differ in realised budget"
                )
    add(
        "budget_matched",
        INVALID if problems else PASS,
        "; ".join(problems[:6])
        or "steps exact and tokens within tolerance of plan and comparator",
    )

    ref = None
    mismatch: list[str] = []
    for arm in (arm_id, comp_id):
        for seed in spec.seeds:
            sets = M.item_sets(ctx.table.runs[(arm, seed)])
            ref = ref or sets
            if sets != ref:
                mismatch.append(f"{arm}/s{seed}")
    add(
        "item_alignment",
        INVALID if mismatch else PASS,
        f"item sets differ in {mismatch[:6]}"
        if mismatch
        else "identical dev items in every run",
    )

    gaps: list[str] = []
    for arm in (arm_id, comp_id):
        for seed in spec.seeds:
            gaps += [
                f"{arm}/s{seed}:{g}"
                for g in M.permutation_gaps(ctx.table.runs[(arm, seed)], spec)[:2]
            ]
    add(
        "permutations_complete",
        INVALID if gaps else PASS,
        f"missing permutation rows: {gaps[:4]}"
        if gaps
        else f"all {len(spec.permutations)} permutations present for every permuted item",
    )

    rf = [plan.get("max_repeat_factor"), comp.get("max_repeat_factor")]
    known = [x for x in rf if x is not None]
    if len(known) != len(rf):
        add(
            "data_sufficiency",
            INVALID,
            "repeat factor unknown: no registry token counts",
        )
    else:
        worst = max(float("inf") if x == "inf" else float(x) for x in known)
        ok = worst <= th.max_repeat_factor
        add(
            "data_sufficiency",
            PASS if ok else INVALID,
            f"worst repeat factor {worst:.2f} vs limit {th.max_repeat_factor:g}; the pool is not padded to reach it",
        )
    return checks


def _evidence_checks(
    ctx: _Ctx, arm_id: str, comp_id: str, plan: dict[str, Any]
) -> list[Check]:
    th = ctx.th
    checks: list[Check] = []
    target = M.TARGET_TO_METRIC[plan["target_metric"]]

    def need(metric: str) -> Interval | str:
        return ctx.interval(arm_id, comp_id, metric)

    def add(name: str, status: str, detail: str) -> None:
        checks.append(Check(name, "evidence", status, detail))

    iv = need(target)
    if isinstance(iv, str):
        add("target_gain", INVALID, f"{target}: {iv}")
    else:
        st = gain_status(iv, th.promote_min_delta_pp)
        add(
            "target_gain",
            st,
            f"{target} {_fmt(iv, ' pp')}; bar +{th.promote_min_delta_pp:g} pp",
        )
        agree = sum(1 for d in iv.per_seed_deltas.values() if d > 0) / len(
            iv.per_seed_deltas
        )
        add(
            "seed_consistency",
            PASS if agree + 1e-9 >= th.min_seed_sign_agreement else UNRESOLVED,
            f"{agree:.2f} of seeds improve (need {th.min_seed_sign_agreement:g}); per-seed {[round(v, 3) for v in iv.per_seed_deltas.values()]}",
        )

    guards = [("guard_macro", "macro_cc", th.guard_macro_regression_pp)]
    guards += [
        (f"guard_task:{t}", f"cc:{t}", th.guard_task_regression_pp) for t in TASKS
    ]
    guards.append((f"guard_{TOOL_TAG}", f"cc:{TOOL_TAG}", th.guard_task_regression_pp))
    for name, metric, margin in guards:
        giv = need(metric)
        if isinstance(giv, str):
            add(
                name,
                UNRESOLVED
                if metric == f"cc:{TOOL_TAG}" and target != metric
                else INVALID,
                f"{metric}: {giv}",
            )
        else:
            add(
                name,
                regression_status(giv, margin),
                f"{metric} {_fmt(giv, ' pp')}; must not fall below -{margin:g} pp",
            )

    eiv = need("ece_macro")
    if isinstance(eiv, str):
        add("calibration_ece", INVALID, f"ece_macro: {eiv}")
    else:
        add(
            "calibration_ece",
            band_status(eiv, th.max_ece_increase),
            f"ece_macro {_fmt(eiv)}; must not rise by more than {th.max_ece_increase:g}",
        )
    piv = need("perm_drop")
    if isinstance(piv, str):
        add("permutation_robustness", INVALID, f"perm_drop: {piv}")
    else:
        add(
            "permutation_robustness",
            band_status(piv, th.max_perm_drop_increase_pp),
            f"perm_drop {_fmt(piv, ' pp')}; must not rise by more than {th.max_perm_drop_increase_pp:g} pp",
        )

    a = [ctx.runs.get((arm_id, s)) for s in ctx.spec.seeds]
    c = [ctx.runs.get((comp_id, s)) for s in ctx.spec.seeds]
    if any(r is None for r in a + c):
        add("cost", INVALID, "run records missing")
    else:
        ga = sum(r.gpu_seconds for r in a if r) / len(a)
        gc = sum(r.gpu_seconds for r in c if r) / len(c)
        rel = ga / gc - 1.0 if gc > 0 else math.inf
        over = rel > th.max_cost_increase_frac
        add(
            "cost",
            (FAIL if th.cost_blocking else UNRESOLVED) if over else PASS,
            f"gpu_seconds {rel:+.1%} vs comparator; limit +{th.max_cost_increase_frac:.0%}",
        )
    return checks


def decide(
    manifest_doc: Mapping[str, Any],
    table: EvalTable,
    runs: Mapping[tuple[str, int], RunRecord],
    thresholds: Thresholds | None = None,
    leakage_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the report for every candidate arm in the manifest.

    Args:
        manifest_doc: The manifest from ``build_manifest``; its hash is verified.
        table: Dev-split predictions from ``ingest``.
        runs: Per-run cost and budget records.
        leakage_report: The independent leakage gate report. Without a PASS report
            bound to this manifest's registry, dev set and batch hashes, every
            decision is Investigate at best.
        thresholds: Optional override.  Anything that differs from the manifest
            thresholds makes every decision Investigate at best, and the report
            says so.

    Raises:
        V3BatchError: the manifest was edited or is internally inconsistent.
    """
    spec, manifest = load_manifest(manifest_doc)
    used = thresholds or spec.thresholds
    overridden = sha256_json(_th_dict(used)) != manifest["thresholds_sha256"]
    candidates = manifest["candidates"]
    family = len(candidates) if used.multiplicity == "bonferroni" else 1
    level = 1.0 - (1.0 - used.confidence) / family
    plans = {a["arm_id"]: a for a in manifest["arms"]}
    ctx = _Ctx(spec, manifest, table, runs, used, level, plans)
    ctx.leakage_problems = leakage_problems(manifest, spec, leakage_report)

    arms_out: list[dict[str, Any]] = []
    for arm_id in candidates:
        plan = plans[arm_id]
        comp_id = plan["comparator"]
        comp = plans[comp_id]
        checks: list[Check] = []
        if overridden:
            checks.append(
                Check(
                    "thresholds_match_manifest",
                    "gate",
                    INVALID,
                    "thresholds differ from the manifest's; a decision under other thresholds is not a decision of this experiment",
                )
            )
        else:
            checks.append(
                Check(
                    "thresholds_match_manifest",
                    "gate",
                    PASS,
                    "thresholds equal the manifest's",
                )
            )
        gate_checks = _gate_checks(ctx, arm_id, comp_id, plan, comp)
        checks += gate_checks
        runnable = all(
            (arm_id, s) in table.runs and (comp_id, s) in table.runs for s in spec.seeds
        )
        if runnable:
            checks += _evidence_checks(ctx, arm_id, comp_id, plan)
        else:
            checks.append(
                Check("evidence", "evidence", INVALID, "not evaluated: results missing")
            )
        decision = combine(checks)
        deciding = {INVESTIGATE: INVALID, REJECT: FAIL}.get(decision)
        if decision == INVESTIGATE and not any(c.status == INVALID for c in checks):
            deciding = UNRESOLVED
        reasons = [c.name for c in checks if c.status == deciding]
        metrics_out: dict[str, Any] = {}
        if runnable:
            for name, d in M.all_metric_defs().items():
                iv = ctx.interval(arm_id, comp_id, name)
                metrics_out[name] = (
                    {**iv.to_dict(), "higher_is_better": d.higher_is_better}
                    if isinstance(iv, Interval)
                    else {"not_evaluated": iv}
                )
        entry: dict[str, Any] = {
            "arm_id": arm_id,
            "kind": plan["kind"],
            "comparator": comp_id,
            "target_metric": plan["target_metric"],
            "decision": decision,
            "reasons": reasons if decision != PROMOTE else [],
            "checks": [c.to_dict() for c in checks],
            "metrics_vs_comparator": metrics_out,
        }
        if runnable and plan["kind"] == "expand":
            tgt = M.TARGET_TO_METRIC[plan["target_metric"]]
            vs = ctx.interval(arm_id, "B0", tgt)
            entry["vs_baseline_total_effect"] = (
                vs.to_dict() if isinstance(vs, Interval) else {"not_evaluated": vs}
            )
        arms_out.append(entry)

    _add_interaction(arms_out, spec)
    known = set(plans)
    unexpected = sorted({a for (a, _) in table.runs} - known)
    return {
        "schema": SCHEMA_REPORT,
        "experiment_id": spec.experiment_id,
        "manifest_sha256": manifest["manifest_sha256"],
        "selection_split": "eval",
        "sealed_data_read": False,
        "thresholds": _th_dict(used),
        "thresholds_sha256": sha256_json(_th_dict(used)),
        "thresholds_overridden": overridden,
        "family_size": family,
        "interval_level": level,
        "unexpected_arms_in_results": unexpected,
        "leakage_gate": {
            "status": "bound_pass" if not ctx.leakage_problems else "unusable",
            "problems": ctx.leakage_problems,
            "report_sha256": (leakage_report or {}).get("report_sha256"),
        },
        "baseline": {
            "arm_id": "B0",
            "descriptive": M.describe_arm(table, "B0", spec.n_bins)
            if any(a == "B0" for a, _ in table.runs)
            else None,
        },
        "arms": arms_out,
        "summary": {
            d: sum(1 for a in arms_out if a["decision"] == d)
            for d in (PROMOTE, INVESTIGATE, REJECT)
        },
    }


def _th_dict(th: Thresholds) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(th)


def _add_interaction(arms_out: list[dict[str, Any]], spec: ExperimentSpec) -> None:
    """Informational: does the combined arm gain what its members gain alone?"""
    by_id = {a["arm_id"]: a for a in arms_out}
    for mode in spec.modes:
        comb = by_id.get(f"{spec.combined.batch_id}-{mode}")
        if comb is None:
            continue
        parts = [by_id.get(f"{m}-{mode}") for m in spec.combined.members]
        macro = comb["metrics_vs_comparator"].get("macro_cc", {})
        part_macros = [
            p["metrics_vs_comparator"].get("macro_cc", {}) for p in parts if p
        ]
        if "delta" in macro and part_macros and all("delta" in m for m in part_macros):
            total = sum(m["delta"] for m in part_macros)
            comb["interaction_macro_cc_pp"] = {
                "combined_delta": macro["delta"],
                "sum_of_members": total,
                "excess": macro["delta"] - total,
                "note": "informational only; not used in the decision",
            }
