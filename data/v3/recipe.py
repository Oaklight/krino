"""Versioned V3 recipe: validation, deterministic quota allocation, ordering.

The recipe fixes three mutually exclusive task types (choice, noul, score).
Tool/API use is an orthogonal capability tag on rows and sources. It is never a
fourth task type and never takes quota.
"""

from __future__ import annotations

import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 1
TASK_TYPES = ("choice", "noul", "score")
CAPABILITY_TAGS = ("tool_api",)
LICENSE_VERDICTS = ("permissive", "restrictive", "unresolved", "prohibited")
PROVENANCE_TIERS = ("gold", "execution", "teacher")
SOURCE_ROLES = ("train", "eval_only")
SOURCE_KINDS = (
    "operational_record",
    "api_tool_spec",
    "documentation",
    "workflow_record",
    "verified_label_set",
    "synthetic_derived",
)
MIGRATION_SCREENS = (
    "exact_dedup",
    "near_dup",
    "benchmark_family",
    "license",
    "protected_refs",
    "label_validity",
    "sentinel_labels",
    "template_cluster",
)
BENCHMARK_VERDICTS = ("not_benchmark", "benchmark_family", "unknown")
ROW_STATES = ("candidate", "quarantined", "accepted", "rejected")
SPLITS = ("train", "eval", "protected_eval")


class RecipeError(ValueError):
    """Raised with every validation problem joined, so one run shows all."""


def canonical_json(obj: Any) -> str:
    """Return the canonical JSON text used for every hash in this package."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: Any) -> str:
    """Return the sha256 hex digest of ``canonical_json(obj)``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def load_json(path: str | Path) -> Any:
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _frac(value: Any) -> Fraction:
    return Fraction(str(value))


def validate_recipe(recipe: Mapping[str, Any]) -> list[str]:
    """Return a list of problems; empty means the recipe is valid."""
    errs: list[str] = []
    if recipe.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION}")
    for key in ("recipe_id", "version"):
        if not isinstance(recipe.get(key), str) or not recipe.get(key):
            errs.append(f"{key} must be a non-empty string")
    target = recipe.get("target_rows")
    if not isinstance(target, int) or isinstance(target, bool) or target <= 0:
        errs.append("target_rows must be a positive integer")
    mix = recipe.get("task_mix")
    if not isinstance(mix, dict):
        errs.append("task_mix must be an object")
    else:
        if set(mix) != set(TASK_TYPES):
            errs.append(
                f"task_mix keys must be exactly {list(TASK_TYPES)}; "
                f"got {sorted(mix)} (capability tags are never task types)"
            )
        else:
            try:
                total = sum(_frac(v) for v in mix.values())
                if total != 1:
                    errs.append(f"task_mix must sum to 1, got {float(total)}")
                if any(_frac(v) <= 0 for v in mix.values()):
                    errs.append("task_mix shares must be positive")
                if isinstance(target, int) and total == 1:
                    for t, v in mix.items():
                        if (target * _frac(v)).denominator != 1:
                            errs.append(f"target_rows * task_mix[{t}] is not an integer")
            except (ValueError, ZeroDivisionError):
                errs.append("task_mix values must be numbers")
    caps = recipe.get("default_caps", {})
    for k in ("max_share_of_task", "max_share_of_total"):
        v = caps.get(k)
        if v is None or not (0 < _frac(v) <= 1):
            errs.append(f"default_caps.{k} must be in (0, 1]")
    tags = recipe.get("capability_tags")
    if not isinstance(tags, dict) or not tags:
        errs.append("capability_tags must be a non-empty object")
    else:
        for name, spec in tags.items():
            if name in TASK_TYPES:
                errs.append(f"capability tag {name!r} collides with a task type")
            if name not in CAPABILITY_TAGS:
                errs.append(f"unknown capability tag {name!r}")
            if not isinstance(spec, dict) or spec.get("counts_toward_task_quota") is not False:
                errs.append(f"capability tag {name!r} must set counts_toward_task_quota=false")
    lic = recipe.get("license_policy", {})
    allowed = lic.get("allowed_verdicts")
    if not isinstance(allowed, list) or not allowed or not set(allowed) <= set(LICENSE_VERDICTS):
        errs.append(f"license_policy.allowed_verdicts must be a non-empty subset of {list(LICENSE_VERDICTS)}")
    order = recipe.get("candidate_order", {})
    if order.get("method") != "seeded_sha256" or not isinstance(order.get("seed"), str):
        errs.append("candidate_order must be {method: seeded_sha256, seed: <str>}")
    split = recipe.get("split", {})
    if split.get("unit") != "cluster":
        errs.append("split.unit must be 'cluster' (cluster-first split)")
    ef = split.get("eval_fraction")
    if ef is None or not (0 < _frac(ef) < 1):
        errs.append("split.eval_fraction must be in (0, 1)")
    if not isinstance(split.get("seed"), str):
        errs.append("split.seed must be a string")
    if recipe.get("exact_dedup") is not True:
        errs.append("exact_dedup must be true")
    bx = recipe.get("benchmark_exclusion", {})
    if bx.get("fail_closed") is not True:
        errs.append("benchmark_exclusion.fail_closed must be true")
    if bx.get("applies_to_all_splits") is not True or bx.get("derivatives_inherit") is not True:
        errs.append(
            "benchmark_exclusion must set applies_to_all_splits and derivatives_inherit to true"
        )
    fams = bx.get("denylist_families")
    if not isinstance(fams, list) or not fams:
        errs.append("benchmark_exclusion.denylist_families must be a non-empty list")
    kinds = bx.get("allowed_source_kinds")
    if not isinstance(kinds, list) or not kinds or not set(kinds) <= set(SOURCE_KINDS):
        errs.append(f"benchmark_exclusion.allowed_source_kinds must be a non-empty subset of {list(SOURCE_KINDS)}")
    qc = recipe.get("quarantined_corpora", {})
    if qc.get("leakage_gate_status") != "FAIL":
        errs.append("quarantined_corpora.leakage_gate_status must be FAIL (owner hard gate)")
    ids = {c.get("id") for c in qc.get("corpora", [])}
    if not {"canonical_v1", "canonical_v2"} <= ids or any(
        c.get("status") != "quarantined" for c in qc.get("corpora", [])
    ):
        errs.append("quarantined_corpora must list canonical_v1 and canonical_v2 as quarantined")
    sal = qc.get("row_level_salvage")
    if sal is not None and (
        sal.get("allowed") is not True
        or sal.get("whole_corpus_whitelist") is not False
        or sal.get("legacy_split_ignored") is not True
        or set(sal.get("requires_screens", [])) != set(MIGRATION_SCREENS)
    ):
        errs.append(
            "row_level_salvage needs allowed, whole_corpus_whitelist=false, "
            f"legacy_split_ignored and requires_screens == {list(MIGRATION_SCREENS)}"
        )
    prot = recipe.get("protected_eval", {})
    if prot.get("never_in_train") is not True:
        errs.append("protected_eval.never_in_train must be true")
    return errs


def load_recipe(path: str | Path) -> dict[str, Any]:
    """Load and validate a recipe; raise ``RecipeError`` listing all problems."""
    recipe = load_json(path)
    errs = validate_recipe(recipe)
    if errs:
        raise RecipeError("; ".join(errs))
    return recipe


def source_tasks(source: Mapping[str, Any]) -> tuple[str, ...]:
    """Task types a source may supply: ``task_types`` if given, else ``task_type``."""
    if source.get("task_types"):
        return tuple(source["task_types"])
    return (source["task_type"],) if source.get("task_type") else ()


def validate_catalog(catalog: Mapping[str, Any], recipe: Mapping[str, Any]) -> list[str]:
    """Check a source catalog against the recipe vocabulary."""
    errs: list[str] = []
    seen: set[str] = set()
    sources = catalog.get("sources")
    if not isinstance(sources, list) or not sources:
        return ["catalog.sources must be a non-empty list"]
    for s in sources:
        sid = s.get("source_id")
        if not isinstance(sid, str) or not sid:
            errs.append("source without source_id")
            continue
        if sid in seen:
            errs.append(f"duplicate source_id {sid}")
        seen.add(sid)
        tasks = source_tasks(s)
        if not tasks or not set(tasks) <= set(TASK_TYPES) or (s.get("task_type") and s.get("task_types")):
            errs.append(f"{sid}: give either task_type or task_types, from {list(TASK_TYPES)}")
        if s.get("role", "train") not in SOURCE_ROLES:
            errs.append(f"{sid}: role must be one of {list(SOURCE_ROLES)}")
        if s.get("provenance_tier") not in PROVENANCE_TIERS:
            errs.append(f"{sid}: provenance_tier must be one of {list(PROVENANCE_TIERS)}")
        licence = s.get("license")
        if not isinstance(licence, dict) or licence.get("verdict") not in LICENSE_VERDICTS:
            errs.append(f"{sid}: license.verdict must be one of {list(LICENSE_VERDICTS)}")
        elif licence["verdict"] != "unresolved" and not licence.get("evidence"):
            errs.append(f"{sid}: license.evidence is required unless the verdict is unresolved")
        if not s.get("origin"):
            errs.append(f"{sid}: origin (provenance pointer) is required")
        bs = s.get("benchmark_screen")
        if bs is not None and (
            not isinstance(bs, dict) or bs.get("verdict") not in BENCHMARK_VERDICTS
        ):
            errs.append(f"{sid}: benchmark_screen.verdict must be one of {list(BENCHMARK_VERDICTS)}")
        if s.get("synthetic") and not s.get("derived_from"):
            errs.append(f"{sid}: synthetic sources must list derived_from lineage")
        for t in s.get("tags", []):
            if t not in recipe.get("capability_tags", {}):
                errs.append(f"{sid}: unknown capability tag {t!r}")
        for k in ("max_rows", "available_rows"):
            v = s.get(k)
            if v is not None and (not isinstance(v, int) or v < 0):
                errs.append(f"{sid}: {k} must be a non-negative integer or null")
        w = s.get("weight", 1)
        if not isinstance(w, (int, float)) or w <= 0:
            errs.append(f"{sid}: weight must be positive")
    return errs


def _norm_family(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _hits_denylist(name: str, deny: set[str]) -> bool:
    """Match a name against the denylist on whole name, tokens and adjacent token pairs.

    ``mmlu_train`` and ``glue-sst2-v2`` hit; ``search_api`` does not hit ``ARC``.
    """
    tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]
    cands = {_norm_family(name), *tokens}
    cands |= {tokens[i] + tokens[i + 1] for i in range(len(tokens) - 1)}
    return bool(cands & deny)


def quarantine_gate(source: Mapping[str, Any], recipe: Mapping[str, Any]) -> str | None:
    """Reason a source touches a quarantined corpus (Canonical V2), else None.

    Checks the source id, ``derived_from``, ``corpus_lineage`` and the corpus
    ``sha256`` fields against ids, aliases and hashes. It is independent of the
    benchmark gate, and no flag on the source can waive it.
    """
    qc = recipe["quarantined_corpora"]
    names = {_norm_family(c["id"]) for c in qc["corpora"]} | {_norm_family(a) for a in qc["aliases"]}
    shas = {c["sha256"] for c in qc["corpora"] if c.get("sha256")}
    prefixes = [c["sha256_prefix"] for c in qc["corpora"] if c.get("sha256_prefix")]
    refs = [source["source_id"], *source.get("derived_from", []), *source.get("corpus_lineage", [])]
    if source.get("migration") is True and (qc.get("row_level_salvage") or {}).get("allowed"):
        return None  # the rows are decided one by one in migration_gate
    for ref in refs:
        low = str(ref).lower()
        if low in shas or any(low.startswith(p) for p in prefixes):
            return f"quarantined_corpus_sha:{ref}"
        if _hits_denylist(str(ref), names):
            return f"quarantined_corpus:{ref}"
    return None


def migration_gate(
    row: Mapping[str, Any], source: Mapping[str, Any], recipe: Mapping[str, Any]
) -> str | None:
    """Row-level check for V2-derived rows; None means the record is complete and clean.

    A row of a ``migration`` source needs its own record: the pinned V2 corpus
    sha, the old id, the old row hash and every required screen passed with an
    evidence hash. A migration record on any other source is refused. The legacy
    split is kept for audit only and is never used to place the row.
    """
    rec = row.get("migration")
    if not source.get("migration"):
        return "migration_record_on_non_migration_source" if rec else None
    salvage = recipe["quarantined_corpora"].get("row_level_salvage") or {}
    if not salvage.get("allowed"):
        return "salvage_not_allowed_by_recipe"
    if not isinstance(rec, dict):
        return "migration_record_missing"
    pinned = {c["sha256"] for c in recipe["quarantined_corpora"]["corpora"] if c.get("sha256")}
    if rec.get("v2_corpus_sha256") not in pinned:
        return "migration_v2_corpus_sha_not_pinned"
    for k in ("v2_id", "v2_row_sha256"):
        if not rec.get(k):
            return f"migration_missing:{k}"
    screens = rec.get("screens") or {}
    for name in salvage["requires_screens"]:
        sc = screens.get(name)
        if not isinstance(sc, dict) or "passed" not in sc:
            return f"migration_screen_missing:{name}"
        if sc["passed"] is not True:
            return f"migration_screen_failed:{name}"
        if not sc.get("evidence_sha256"):
            return f"migration_screen_no_evidence:{name}"
    return None


def benchmark_gate(
    source: Mapping[str, Any],
    recipe: Mapping[str, Any],
    by_id: Mapping[str, Mapping[str, Any]],
    _seen: frozenset[str] = frozenset(),
) -> str | None:
    """Return the reason a source fails the benchmark gate, or None if cleared.

    Fail closed: a source is cleared only with an explicit ``not_benchmark``
    verdict plus evidence. A missing or unknown screen, a denylisted family
    name, or any uncleared ancestor in ``derived_from`` excludes the source,
    whatever its split or license. This gate is independent of license and
    dedup.
    """
    deny = {_norm_family(f) for f in recipe["benchmark_exclusion"]["denylist_families"]}
    if source.get("benchmark_family"):
        return f"benchmark_family:{source['benchmark_family']}"
    if source.get("source_kind") not in recipe["benchmark_exclusion"]["allowed_source_kinds"]:
        return f"source_kind_not_allowed:{source.get('source_kind')}"
    if source.get("source_kind") == "synthetic_derived" and not source.get("derived_from"):
        return "synthetic_without_lineage"
    screen = source.get("benchmark_screen")
    if not screen:
        return "benchmark_screen_missing"
    if screen["verdict"] == "benchmark_family":
        return f"benchmark_family:{screen.get('family', 'unspecified')}"
    if screen["verdict"] != "not_benchmark":
        return "benchmark_screen_unknown"
    if not screen.get("evidence"):
        return "benchmark_screen_no_evidence"
    names = [source["source_id"], screen.get("family") or ""]
    if any(_hits_denylist(n, deny) for n in names if n):
        return "benchmark_family_denylist"
    sid = source["source_id"]
    for parent in source.get("derived_from", []):
        if _hits_denylist(parent, deny):
            return f"derived_from_benchmark:{parent}"
        if parent in _seen or parent == sid:
            return f"lineage_cycle:{parent}"
        if parent in by_id:
            why = benchmark_gate(by_id[parent], recipe, by_id, _seen | {sid})
            if why:
                return f"derived_from_uncleared:{parent}"
    return None


def largest_remainder(total: int, weights: Mapping[str, Fraction]) -> dict[str, int]:
    """Split ``total`` proportionally to ``weights``; ties break by key."""
    wsum = sum(weights.values())
    exact = {k: total * w / wsum for k, w in weights.items()}
    out = {k: int(v) for k, v in exact.items()}
    left = total - sum(out.values())
    for k in sorted(exact, key=lambda k: (-(exact[k] - out[k]), k))[:left]:
        out[k] += 1
    return out


def allocate_capped(
    total: int, weights: Mapping[str, Fraction], caps: Mapping[str, int]
) -> tuple[dict[str, int], int]:
    """Proportional allocation with hard caps; return (allocation, shortfall)."""
    alloc = {k: 0 for k in weights}
    active = {k for k in weights if caps[k] > 0}
    remaining = total
    while remaining > 0 and active:
        quota = largest_remainder(remaining, {k: weights[k] for k in active})
        over = sorted(k for k in active if alloc[k] + quota[k] > caps[k])
        if not over:
            for k in active:
                alloc[k] += quota[k]
            remaining = 0
            break
        for k in over:
            remaining -= caps[k] - alloc[k]
            alloc[k] = caps[k]
            active.discard(k)
    return alloc, remaining


def task_quotas(recipe: Mapping[str, Any]) -> dict[str, int]:
    """Exact per-task row quotas from the mutually exclusive mix."""
    target = recipe["target_rows"]
    return {
        t: int(target * _frac(v)) for t, v in sorted(recipe["task_mix"].items())
    }


def source_cap(source: Mapping[str, Any], recipe: Mapping[str, Any], quota: int) -> int:
    """Row cap for one source: the minimum of every applicable bound."""
    caps = recipe["default_caps"]
    bounds = [
        int(quota * _frac(source.get("max_share_of_task", caps["max_share_of_task"]))),
        int(
            recipe["target_rows"]
            * _frac(source.get("max_share_of_total", caps["max_share_of_total"]))
        ),
    ]
    for k in ("max_rows", "available_rows"):
        if source.get(k) is not None:
            bounds.append(source[k])
    return min(bounds)


def allocate(recipe: Mapping[str, Any], catalog: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic plan: per-task quotas, then per-source row allocations.

    The result is a plan only. It records ``rows_acquired: 0`` because
    allocation says what to acquire, not what exists.
    """
    errs = validate_recipe(recipe) + validate_catalog(catalog, recipe)
    if errs:
        raise RecipeError("; ".join(errs))
    allowed = set(recipe["license_policy"]["allowed_verdicts"])
    quotas = task_quotas(recipe)
    tasks: dict[str, Any] = {}
    excluded: list[dict[str, str]] = []
    by_id = {s["source_id"]: s for s in catalog["sources"]}
    gate_failures = {
        sid: benchmark_gate(s, recipe, by_id) for sid, s in by_id.items()
    }
    allocations: dict[str, int] = {}
    for task in TASK_TYPES:
        pool = []
        for s in catalog["sources"]:
            if task not in source_tasks(s):
                continue
            if quarantine_gate(s, recipe):
                excluded.append(
                    {
                        "source_id": s["source_id"],
                        "gate": "quarantined_corpus",
                        "reason": quarantine_gate(s, recipe),
                    }
                )
            elif gate_failures[s["source_id"]]:
                excluded.append(
                    {
                        "source_id": s["source_id"],
                        "gate": "benchmark",
                        "reason": gate_failures[s["source_id"]],
                    }
                )
            elif s.get("role", "train") != "train":
                excluded.append(
                    {"source_id": s["source_id"], "gate": "role", "reason": "role=eval_only"}
                )
            elif s["license"]["verdict"] not in allowed:
                excluded.append(
                    {
                        "source_id": s["source_id"],
                        "gate": "license",
                        "reason": f"license={s['license']['verdict']}",
                    }
                )
            else:
                pool.append(s)
        caps = {s["source_id"]: source_cap(s, recipe, quotas[task]) for s in pool}
        weights = {s["source_id"]: _frac(s.get("weight", 1)) for s in pool}
        alloc, short = (
            allocate_capped(quotas[task], weights, caps) if pool else ({}, quotas[task])
        )
        allocations.update(alloc)
        tasks[task] = {
            "quota": quotas[task],
            "allocated": sum(alloc.values()),
            "shortfall": short,
            "sources": {
                sid: {"rows": n, "cap": caps[sid], "weight": str(weights[sid])}
                for sid, n in sorted(alloc.items())
            },
        }
    tag_report = {}
    for tag in recipe["capability_tags"]:
        tagged = [s for s in catalog["sources"] if tag in s.get("tags", [])]
        tag_report[tag] = {
            "counts_toward_task_quota": False,
            "planned_rows_from_tagged_sources": sum(
                allocations.get(s["source_id"], 0) for s in tagged
            ),
            "note": "upper bound; per-row tags are set at batch build",
        }
    plan = {
        "schema_version": SCHEMA_VERSION,
        "kind": "v3_allocation_plan",
        "recipe_id": recipe["recipe_id"],
        "recipe_version": recipe["version"],
        "recipe_sha256": sha256_json(recipe),
        "catalog_sha256": sha256_json(catalog),
        "target_rows": recipe["target_rows"],
        "planned_rows": sum(allocations.values()),
        "rows_acquired": 0,
        "status": "plan_only",
        "shortfall_total": sum(t["shortfall"] for t in tasks.values()),
        "tasks": tasks,
        "capability_tags": tag_report,
        "excluded_sources": sorted(excluded, key=lambda e: e["source_id"]),
        "excluded_by_gate": {
            g: sum(1 for e in excluded if e["gate"] == g) for g in sorted({e["gate"] for e in excluded})
        },
        "canonical_v2_leakage_gate": recipe["quarantined_corpora"]["leakage_gate_status"],
    }
    plan["allocation_sha256"] = sha256_json(plan)
    return plan


def order_key(seed: str, source_id: str, row_id: str) -> str:
    """Candidate-order key: independent of input order and of other rows."""
    return hashlib.sha256(f"{seed}|{source_id}|{row_id}".encode()).hexdigest()


def order_candidates(rows: Sequence[Mapping[str, Any]], seed: str) -> list[Mapping[str, Any]]:
    """Sort rows by the seeded hash key (row_id breaks ties)."""
    return sorted(rows, key=lambda r: (order_key(seed, r["source_id"], r["row_id"]), r["row_id"]))
