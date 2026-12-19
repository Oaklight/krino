"""Experiment spec: the single input that fixes a batch-evaluation experiment.

The spec is JSON, validated with every problem reported at once.  Fractions
are strings so the recipe arithmetic is exact.  The resolved spec, including
every default, is hashed into the manifest, so a threshold or budget cannot
change silently between planning and deciding.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from model.evaluation.v3_batch.common import (
    BENCHMARK_FAMILY_FLOOR,
    QUARANTINED_CORPORA,
    SCHEMA_SPEC,
    TASKS,
    TOOL_TAG,
    SpecError,
    family_hits,
    normalize_family,
    sha256_json,
)

MODES = ("replace", "expand")
BATCH_KINDS = (*TASKS, TOOL_TAG)


@dataclass(frozen=True)
class Thresholds:
    """Configurable decision thresholds.  Effects are pp of chance-corrected accuracy."""

    promote_min_delta_pp: float = 1.0
    guard_macro_regression_pp: float = 1.0
    guard_task_regression_pp: float = 1.5
    max_ece_increase: float = 0.01
    max_perm_drop_increase_pp: float = 2.0
    min_seeds: int = 3
    min_seed_sign_agreement: float = 0.67
    max_cost_increase_frac: float = 0.10
    cost_blocking: bool = True
    max_repeat_factor: float = 4.0
    confidence: float = 0.95
    multiplicity: str = "bonferroni"

    def problems(self) -> list[str]:
        errs: list[str] = []
        for name in (
            "promote_min_delta_pp",
            "guard_macro_regression_pp",
            "guard_task_regression_pp",
            "max_ece_increase",
            "max_perm_drop_increase_pp",
            "max_cost_increase_frac",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or value < 0
            ):
                errs.append(f"thresholds.{name} must be a non-negative number")
        if not isinstance(self.min_seeds, int) or self.min_seeds < 2:
            errs.append("thresholds.min_seeds must be an integer >= 2")
        if not 0 < self.min_seed_sign_agreement <= 1:
            errs.append("thresholds.min_seed_sign_agreement must be in (0, 1]")
        if not self.max_repeat_factor >= 1:
            errs.append("thresholds.max_repeat_factor must be >= 1")
        if not 0.5 < self.confidence < 1:
            errs.append("thresholds.confidence must be in (0.5, 1)")
        if self.multiplicity not in ("bonferroni", "none"):
            errs.append("thresholds.multiplicity must be 'bonferroni' or 'none'")
        return errs


@dataclass(frozen=True)
class BatchSpec:
    batch_id: str
    kind: str
    registry_batch_id: str
    budget_fraction: Fraction
    target_metric: str


@dataclass(frozen=True)
class CombinedSpec:
    batch_id: str
    members: tuple[str, ...]
    target_metric: str = "macro"


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    task_mix: dict[str, Fraction]
    eligible_target_rows: int
    optimizer_steps: int
    tokens_per_step: int
    token_tolerance: Fraction
    seeds: tuple[int, ...]
    batches: tuple[BatchSpec, ...]
    combined: CombinedSpec
    modes: tuple[str, ...]
    tokenizer: dict[str, str]
    permutations: tuple[str, ...]
    permuted_tasks: tuple[str, ...]
    n_bins: int
    bootstrap_n: int
    bootstrap_seed: int
    benchmark_denylist: tuple[str, ...]
    thresholds: Thresholds = field(default_factory=Thresholds)
    base_registry_batch_id: str = "B0"
    dev_set_id: str = ""
    dev_set_sha256: str = ""

    @property
    def base_tokens(self) -> int:
        return self.optimizer_steps * self.tokens_per_step

    def target_metrics(self) -> set[str]:
        return {"macro", *(f"task:{t}" for t in TASKS), f"slice:{TOOL_TAG}"}

    def to_dict(self) -> dict[str, Any]:
        """Resolved, JSON-ready form; every default is spelled out."""
        return {
            "schema": SCHEMA_SPEC,
            "experiment_id": self.experiment_id,
            "recipe": {
                "task_mix": {k: str(v) for k, v in self.task_mix.items()},
                "eligible_target_rows": self.eligible_target_rows,
                "tool_api_orthogonal": True,
            },
            "budget": {
                "optimizer_steps": self.optimizer_steps,
                "tokens_per_step": self.tokens_per_step,
                "token_tolerance": str(self.token_tolerance),
            },
            "seeds": list(self.seeds),
            "base_registry_batch_id": self.base_registry_batch_id,
            "batches": [
                {
                    "batch_id": b.batch_id,
                    "kind": b.kind,
                    "registry_batch_id": b.registry_batch_id,
                    "budget_fraction": str(b.budget_fraction),
                    "target_metric": b.target_metric,
                }
                for b in self.batches
            ],
            "combined": {
                "batch_id": self.combined.batch_id,
                "members": list(self.combined.members),
                "target_metric": self.combined.target_metric,
            },
            "modes": list(self.modes),
            "tokenizer": dict(self.tokenizer),
            "evaluation": {
                "selection_split": "eval",
                "dev_set": {
                    "id": self.dev_set_id,
                    "sha256": self.dev_set_sha256,
                    "canonical_v2_derived": False,
                },
                "permutations": list(self.permutations),
                "permuted_tasks": list(self.permuted_tasks),
                "n_bins": self.n_bins,
                "bootstrap": {"n": self.bootstrap_n, "seed": self.bootstrap_seed},
            },
            "benchmark_denylist": list(self.benchmark_denylist),
            "thresholds": asdict(self.thresholds),
        }

    def sha256(self) -> str:
        return sha256_json(self.to_dict())


def _frac(value: Any) -> Fraction:
    return Fraction(str(value))


def _int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_spec(doc: Mapping[str, Any]) -> ExperimentSpec:
    """Validate ``doc`` and return the spec; raise ``SpecError`` listing all problems."""
    errs: list[str] = []
    if doc.get("schema") != SCHEMA_SPEC:
        errs.append(f"schema must be {SCHEMA_SPEC!r}")
    experiment_id = doc.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id:
        errs.append("experiment_id must be a non-empty string")

    recipe = doc.get("recipe", {})
    mix: dict[str, Fraction] = {}
    try:
        raw_mix = recipe.get("task_mix", {})
        if set(raw_mix) != set(TASKS):
            errs.append(f"recipe.task_mix keys must be exactly {list(TASKS)}")
        else:
            mix = {t: _frac(raw_mix[t]) for t in TASKS}
            if sum(mix.values()) != 1 or any(v <= 0 for v in mix.values()):
                errs.append("recipe.task_mix must be positive and sum to 1")
    except (ValueError, ZeroDivisionError, TypeError):
        errs.append("recipe.task_mix values must be numbers")
    if recipe.get("tool_api_orthogonal") is not True:
        errs.append(
            "recipe.tool_api_orthogonal must be true: tool/API is a tag, not a task"
        )
    target = recipe.get("eligible_target_rows")
    if not _int(target) or target <= 0:
        errs.append("recipe.eligible_target_rows must be a positive integer")

    budget = doc.get("budget", {})
    steps, tps = budget.get("optimizer_steps"), budget.get("tokens_per_step")
    if not _int(steps) or steps <= 0:
        errs.append("budget.optimizer_steps must be a positive integer")
    if not _int(tps) or tps <= 0:
        errs.append("budget.tokens_per_step must be a positive integer")
    try:
        tol = _frac(budget.get("token_tolerance", "0.01"))
        if not 0 <= tol < 1:
            errs.append("budget.token_tolerance must be in [0, 1)")
    except (ValueError, ZeroDivisionError):
        tol = Fraction(1, 100)
        errs.append("budget.token_tolerance must be a number")

    seeds = doc.get("seeds", [])
    if not isinstance(seeds, list) or not seeds or not all(_int(s) for s in seeds):
        errs.append("seeds must be a non-empty list of integers")
        seeds = []
    elif len(set(seeds)) != len(seeds):
        errs.append("seeds must be unique")

    batches: list[BatchSpec] = []
    valid_targets = {"macro", *(f"task:{t}" for t in TASKS), f"slice:{TOOL_TAG}"}
    seen_ids: set[str] = set()
    for i, raw in enumerate(doc.get("batches", [])):
        where = f"batches[{i}]"
        bid = raw.get("batch_id")
        kind = raw.get("kind")
        if not isinstance(bid, str) or not bid or bid in seen_ids or bid == "B0":
            errs.append(f"{where}.batch_id must be a unique string other than 'B0'")
        seen_ids.add(str(bid))
        if kind not in BATCH_KINDS:
            errs.append(f"{where}.kind must be one of {list(BATCH_KINDS)}")
        try:
            frac = _frac(raw.get("budget_fraction"))
            if not 0 < frac < 1:
                errs.append(f"{where}.budget_fraction must be in (0, 1)")
        except (ValueError, ZeroDivisionError, TypeError):
            frac = Fraction(0)
            errs.append(f"{where}.budget_fraction must be a number")
        tm = raw.get("target_metric")
        if tm not in valid_targets:
            errs.append(f"{where}.target_metric must be one of {sorted(valid_targets)}")
        elif kind in TASKS and tm != f"task:{kind}":
            errs.append(f"{where}: a {kind} batch must target 'task:{kind}'")
        elif kind == TOOL_TAG and tm != f"slice:{TOOL_TAG}":
            errs.append(f"{where}: the tool batch must target 'slice:{TOOL_TAG}'")
        reg_id = raw.get("registry_batch_id", bid)
        if not isinstance(reg_id, str) or not reg_id:
            errs.append(f"{where}.registry_batch_id must be a non-empty string")
        batches.append(BatchSpec(str(bid), str(kind), str(reg_id), frac, str(tm)))
    kinds = [b.kind for b in batches]
    if len(set(kinds)) != len(kinds):
        errs.append("each batch kind may appear once")
    if not batches:
        errs.append("batches must not be empty")

    comb = doc.get("combined", {})
    members = tuple(comb.get("members", ()))
    cid = comb.get("batch_id")
    if not isinstance(cid, str) or not cid or cid in seen_ids or cid == "B0":
        errs.append("combined.batch_id must be a unique string other than 'B0'")
    if (
        len(members) < 2
        or not set(members) <= seen_ids
        or len(set(members)) != len(members)
    ):
        errs.append("combined.members must name two or more distinct declared batches")
    combined = CombinedSpec(str(cid), members, str(comb.get("target_metric", "macro")))
    if combined.target_metric not in valid_targets:
        errs.append(f"combined.target_metric must be one of {sorted(valid_targets)}")

    modes = tuple(doc.get("modes", MODES))
    if not modes or not set(modes) <= set(MODES):
        errs.append(f"modes must be a non-empty subset of {list(MODES)}")

    tokenizer = doc.get("tokenizer", {})
    if (
        not isinstance(tokenizer, dict)
        or not tokenizer.get("id")
        or not tokenizer.get("revision")
    ):
        errs.append(
            "tokenizer must give 'id' and 'revision' (token budgets are meaningless without them)"
        )

    ev = doc.get("evaluation", {})
    if ev.get("selection_split", "eval") != "eval":
        errs.append(
            "evaluation.selection_split must be 'eval': batch selection uses development data only"
        )
    dev = ev.get("dev_set", {})
    if not isinstance(dev, dict):
        dev = {}
    dev_id, dev_sha = dev.get("id"), dev.get("sha256")
    if not isinstance(dev_id, str) or not dev_id:
        errs.append("evaluation.dev_set.id is required: name the V3 development pool")
    elif family_hits(dev_id, set(QUARANTINED_CORPORA)):
        errs.append(
            f"evaluation.dev_set.id {dev_id!r} names a quarantined corpus; "
            "canonical V2 must not be used in V3 eval"
        )
    if not isinstance(dev_sha, str) or len(dev_sha) != 64:
        errs.append("evaluation.dev_set.sha256 must be a 64-char hex digest")
    if dev.get("canonical_v2_derived") is not False:
        errs.append(
            "evaluation.dev_set.canonical_v2_derived must be explicitly false "
            "(Canonical V2 is quarantined by the owner's leakage gate)"
        )
    perms = tuple(ev.get("permutations", ()))
    if not perms or "identity" in perms or len(set(perms)) != len(perms):
        errs.append(
            "evaluation.permutations must list unique non-identity permutation ids"
        )
    permuted_tasks = tuple(ev.get("permuted_tasks", ("choice",)))
    if not set(permuted_tasks) <= set(TASKS) or not permuted_tasks:
        errs.append(
            "evaluation.permuted_tasks must be a non-empty subset of the task types"
        )
    n_bins = ev.get("n_bins", 10)
    boot = ev.get("bootstrap", {})
    boot_n, boot_seed = boot.get("n", 2000), boot.get("seed", 0)
    if not _int(n_bins) or n_bins < 2:
        errs.append("evaluation.n_bins must be an integer >= 2")
    if not _int(boot_n) or boot_n < 200:
        errs.append("evaluation.bootstrap.n must be an integer >= 200")
    if not _int(boot_seed):
        errs.append("evaluation.bootstrap.seed must be an integer")

    extra = doc.get("benchmark_denylist", [])
    if not isinstance(extra, list) or not all(isinstance(x, str) for x in extra):
        errs.append("benchmark_denylist must be a list of strings")
        extra = []
    deny = tuple(
        sorted({normalize_family(x) for x in (*BENCHMARK_FAMILY_FLOOR, *extra)})
    )

    th_doc = doc.get("thresholds", {})
    known = set(Thresholds.__dataclass_fields__)
    unknown = set(th_doc) - known
    if unknown:
        errs.append(f"unknown thresholds {sorted(unknown)}")
    thresholds = Thresholds(**{k: v for k, v in th_doc.items() if k in known})
    errs.extend(thresholds.problems())

    if errs:
        raise SpecError("; ".join(errs))
    assert isinstance(experiment_id, str)
    return ExperimentSpec(
        experiment_id=experiment_id,
        task_mix=mix,
        eligible_target_rows=int(target),
        optimizer_steps=int(steps),
        tokens_per_step=int(tps),
        token_tolerance=tol,
        seeds=tuple(seeds),
        batches=tuple(batches),
        combined=combined,
        modes=modes,
        tokenizer={"id": str(tokenizer["id"]), "revision": str(tokenizer["revision"])},
        permutations=perms,
        permuted_tasks=permuted_tasks,
        n_bins=int(n_bins),
        bootstrap_n=int(boot_n),
        bootstrap_seed=int(boot_seed),
        benchmark_denylist=deny,
        thresholds=thresholds,
        base_registry_batch_id=str(doc.get("base_registry_batch_id", "B0")),
        dev_set_id=str(dev.get("id")),
        dev_set_sha256=str(dev.get("sha256")),
    )


def load_spec(path: str | Path) -> ExperimentSpec:
    """Read and validate a spec file."""
    return parse_spec(json.loads(Path(path).read_text(encoding="utf-8")))
