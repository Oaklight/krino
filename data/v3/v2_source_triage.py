"""Source-level triage of Canonical V2 rows using existing row-level audits.

The Canonical V2 leakage gate stays FAIL. This tool does not re-run the expensive
full near-duplicate audit; it reuses the pinned clean_salvage ledger and the
existing S2R4/S4R5 audit references. It reclassifies rows under the current
recipe, separates licence verdicts from owner internal-research authorization,
and never treats an unknown source or licence as clean.

Outputs a machine-readable manifest, a compact per-row triage ledger, and an
internal-research salvage row set for rows whose only remaining blocker was the
generator-terms authorization explicitly named by the owner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from data.intake.normalize import content_key
from data.provenance import AUTHORED_SOURCES, DATASET_SOURCES
from data.synthetic_templates import DOMAIN_TEMPLATES
from data.v3 import gates as G
from data.v3.matched_gold import benchmark_hit
from data.v3.migrate_v2 import label_ok, resolve_license, seed_source

SCHEMA = "krino.v3.v2_source_triage/v1"
V2_STATUS = "FAIL (unchanged)"
CLASSES = ("clean", "rederive", "quarantine")
PRIORITY_SEMANTIC = {
    "typed_decisions",
    "medical_triage",
    "legal_judgment",
    "academic_reasoning",
    "logical_inference",
    "scientific_reasoning",
    "commonsense_decision",
    "adversarial_inference",
}
PRIORITY_TOOL = {
    "apigen_policy_compliance",
    "apigen_tool_action",
    "apigen_tool_argument",
    "apigen_tool_choice",
    "apigen_tool_next_action",
}
KNOWN_APIGEN_SOURCES = frozenset(
    {
        "apigen_policy_compliance",
        "apigen_tool_action",
        "apigen_tool_argument",
        "apigen_tool_choice",
        "apigen_tool_next_action",
    }
)
KNOWN_SOURCES = frozenset(DATASET_SOURCES) | frozenset(AUTHORED_SOURCES) | KNOWN_APIGEN_SOURCES | {"synthetic", "openjev_authored144"}

PINNED_V2_SHA256 = "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
PINNED_V2_ROWS = 234285
PINNED_RECIPE_SHA256 = "b174b1fc9b46b56cfcd6067afe1f7be37479198a704e02e32e5de4f9cc6595b7"
PINNED_LICENSES_SHA256 = "ebfecf33f6798e2e3a0339e500b7482bd2c14a504d8735a62d3b27bf8ea345a1"
PINNED_RESEARCH_TIERS_SHA256 = "1094d17aa6e2ed889ef9c356b144c2ae50e27cc0e9fa1ebcdb2c1de7915abc23"
PINNED_AUTHORIZATION_SHA256 = "05cebe840d2c5651af9f06dcd0c5ed7a9475ab6a8ed1c1752b192df9ff0bb5e9"
PINNED_CLEAN_MANIFEST_SHA256 = "ae1c715ed8fcbcbda8814c497d9775aac8823f51037d67fb4613ea153880aa48"
PINNED_CLEAN_LEDGER_SHA256 = "2a4570b60a3bc46d9fcf624a372f323546550a3a8963abf903a3aaed73251cfc"
PINNED_AUDIT_SHA256 = {
    "S2R4_manifest": "1286a688b108603e7088ae58700a1aa9722cfc89d63a2fb34ad10fec3ad8835f",
    "S4R5_manifest": "d31306f6a50920390a76e43c14bc6b1ea4228bad9a09747758c8261ba8f42fc4",
    "registry_verify_all": "42a42f19d362d25602f379c858b3bbc1bf8cbd87ee7d945ddc93f0555502debb",
    "dropped_lineage": "852cbabb38af6ce86f9420d66ac6d3990e56e67d114db1963fe59237539190c3",
    "lineage_exclusions_S2R3": "3f5d04fd60f271f05006fa9f63705888958eae217c4a615fbe574de30b532aee",
    "lineage_exclusions_S4R3": "5fb66d543e15e7d1397d54793a4399f021a81e1134084a6aad42bc26b3b7eb32",
}
REQUIRED_AUDITS = frozenset(PINNED_AUDIT_SHA256)
EXACT_RESEARCH_TIERS = frozenset(
    {
        "a_research_training_allowed",
        "b_commercial_or_redistribution_restricted",
        "d_unresolved",
        "d_credentialed",
        "d_provider_terms_owner_decision",
    }
)
RESEARCH_ALLOWED_TIERS = frozenset(
    {"a_research_training_allowed", "b_commercial_or_redistribution_restricted"}
)
OWNER_DECISION_TIER = "d_provider_terms_owner_decision"
PINNED_AUTHORIZATION = {
    "authorization_id": "owner-2026-12-24-internal-research-v2",
    "scope": "internal research training only",
    "models": ["gpt-5.6-luna", "deepseek-v4.1-flash"],
    "generator_terms_keys": ["_generator_terms"],
    "not_provider_license": True,
    "public_release": "not_cleared",
}


PRIORITY_COMPOSITE = {
    "multi_hop_reasoning",
    "multi_agent_coordination",
    "sequential_action",
    "long_document",
    "numerical_reasoning",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, value: Mapping[str, Any]) -> str:
    data = (json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode()
    atomic_write(path, data)
    return hashlib.sha256(data).hexdigest()


def _domain(row: Mapping[str, Any], synthetic_domain: str | None) -> str:
    if row.get("domain"):
        return str(row["domain"])
    source = str(row.get("source") or "")
    if source == "synthetic":
        return synthetic_domain or "synthetic_unknown"
    if source.startswith("apigen_"):
        return "tool_api"
    if source == "typed_decisions":
        return "decision_support"
    return "benchmark" if source else "unknown"


def _operation(row: Mapping[str, Any], synthetic_domain: str | None) -> str:
    source = str(row.get("source") or "")
    if source.startswith("apigen_tool_"):
        return source.removeprefix("apigen_tool_")
    if source == "apigen_policy_compliance":
        return "policy_compliance"
    if source == "typed_decisions":
        return "semantic_decision"
    if source == "synthetic" and synthetic_domain:
        if synthetic_domain in PRIORITY_TOOL:
            return "tool"
        if synthetic_domain in PRIORITY_COMPOSITE:
            return "composite_decision"
        if synthetic_domain in PRIORITY_SEMANTIC:
            return "semantic_decision"
        return synthetic_domain
    task = str((row.get("question") or {}).get("type") or "")
    return f"benchmark_{task}" if task else "unknown"


def _priority(row: Mapping[str, Any], synthetic_domain: str | None) -> str:
    source = str(row.get("source") or "")
    if source in PRIORITY_TOOL or source.startswith("apigen_"):
        return "tool"
    if source in PRIORITY_SEMANTIC or synthetic_domain in PRIORITY_SEMANTIC:
        return "semantic"
    if source in PRIORITY_COMPOSITE or synthetic_domain in PRIORITY_COMPOSITE:
        return "composite"
    return "other"


def _upstream_dataset(row: Mapping[str, Any], synthetic_domain: str | None, seed: str | None) -> str:
    source = str(row.get("source") or "")
    if source == "synthetic":
        if synthetic_domain not in DOMAIN_TEMPLATES:
            return "unknown"
        return seed or "project_pure_generation"
    if source == "typed_decisions":
        return "LocalLLaMA/typed-decisions"
    if source.startswith("apigen_"):
        return "Salesforce/APIGen-MT-5k"
    if source == "openjev_authored144":
        return "project_authored_openjev"
    return source if source in KNOWN_SOURCES else "unknown"


def _derivation_recipe(row: Mapping[str, Any], synthetic_domain: str | None, seed: str | None) -> str:
    source = str(row.get("source") or "")
    if source == "synthetic":
        if seed:
            return f"synthetic_seed:{seed}"
        return f"synthetic_pure:{synthetic_domain or 'unknown'}"
    if source == "typed_decisions":
        return "teacher_rendered_structured_decision"
    if source.startswith("apigen_"):
        return "apigen_tool_trajectory"
    if source == "openjev_authored144":
        return "project_authored"
    return "dataset_native"


def _source_row_id(row: Mapping[str, Any]) -> tuple[str, str]:
    explicit = row.get("source_row_id")
    if explicit:
        return str(explicit), "explicit"
    source = str(row.get("source") or "")
    row_id = str(row.get("id") or "")
    prefix = source + "-"
    if source and row_id.startswith(prefix) and row_id[len(prefix) :]:
        return row_id[len(prefix) :], "derived_from_v2_id"
    return "missing", "missing"


def _label_lineage(row: Mapping[str, Any]) -> dict[str, str]:
    # teacher_probs keys are label values (true/false/options/levels), not model ids.
    teacher_name = row.get("teacher_name")
    return {
        "label_model": str(teacher_name) if teacher_name else "not_recorded",
        "judge_model": "not_recorded",
    }


def _owner_authorization(
    authorization: Mapping[str, Any] | None, why: str, row: Mapping[str, Any]
) -> tuple[bool, str]:
    """Return (authorized, evidence) using exact pinned scope and model membership."""
    if not authorization:
        return False, "not_recorded"
    expected = PINNED_AUTHORIZATION
    valid = (
        authorization.get("authorization_id") == expected["authorization_id"]
        and authorization.get("scope") == expected["scope"]
        and authorization.get("models") == expected["models"]
        and authorization.get("generator_terms_keys") == expected["generator_terms_keys"]
        and authorization.get("not_provider_license") is True
        and authorization.get("public_release") == "not_cleared"
        and why in expected["generator_terms_keys"]
    )
    explicit_model = row.get("generator")
    if explicit_model and explicit_model not in expected["models"]:
        valid = False
    evidence = "batch_level:" + "|".join(expected["models"]) if valid else "not_recorded"
    return valid, evidence


def _source_group(source: str, synthetic_domain: str | None, seed: str | None) -> str:
    if source == "synthetic":
        return seed or "project"
    if source.startswith("apigen_"):
        return "apigen"
    aliases = {
        "2wiki_long_choice": "2wiki",
        "mmlu_pro_short_reasoning_choice": "mmlu_pro",
        "race_short_passage_choice": "race",
        "hotpotqa_long_choice": "hotpotqa",
        "longbench_long_choice": "longbench",
    }
    return aliases.get(source, source)


def classify_row(
    row: Mapping[str, Any],
    ledger: Mapping[str, Any] | None,
    licenses: Mapping[str, str],
    families: list[str],
    authorization: Mapping[str, Any] | None,
    research_tiers: Mapping[str, Mapping[str, Any]] | None = None,
    audit_exclusions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Classify one row without treating missing evidence as permission."""
    source = str(row.get("source") or "unknown")
    row_id = str(row.get("id") or "")
    parts = row_id.split("-")
    synthetic_domain = parts[1] if source == "synthetic" and len(parts) > 2 else None
    seed = seed_source(dict(row)) if source == "synthetic" else None
    known_source = source in KNOWN_SOURCES
    known_synthetic_domain = source != "synthetic" or synthetic_domain in DOMAIN_TEMPLATES
    source_family_hit = benchmark_hit(source, families)
    seed_family_hit = benchmark_hit(seed, families) if seed else None
    family_hit = source_family_hit or seed_family_hit
    verdict, license_key = resolve_license(dict(row), licenses)
    label_issue = label_ok(dict(row))
    group = _source_group(source, synthetic_domain, seed)
    tier_spec = (research_tiers or {}).get(group, {})
    research_tier = str(tier_spec.get("tier") or "unknown")
    if research_tier not in EXACT_RESEARCH_TIERS:
        research_tier = "unknown"
    research_allowed = research_tier in RESEARCH_ALLOWED_TIERS
    ledger_state = str((ledger or {}).get("state") or "missing_ledger")
    ledger_reason = str((ledger or {}).get("reason") or "missing_ledger")
    protected_hit = ledger_reason.startswith(("protected_", "public_eval_split", "benchmark_family", "sentinel"))
    owner_generator, generator_authorization = _owner_authorization(authorization, license_key, row)
    audit_exclusion = (audit_exclusions or {}).get(row_id)

    source_row_id, source_row_basis = _source_row_id(row)
    upstream = _upstream_dataset(row, synthetic_domain, seed)
    recipe = _derivation_recipe(row, synthetic_domain, seed)
    lineage = _label_lineage(row)
    missing = [
        name
        for name, present in (
            ("source_row_id", source_row_basis != "missing"),
            ("upstream_dataset", upstream != "unknown"),
            ("derivation_recipe", recipe != "unknown"),
            ("generator_model", bool(row.get("generator"))),
            ("label_model", lineage["label_model"] != "not_recorded"),
            ("judge_model", lineage["judge_model"] != "not_recorded"),
        )
        if not present
    ]

    if not known_source or not known_synthetic_domain:
        classification = "quarantine"
        reason = "unknown_source" if not known_source else "unknown_synthetic_domain"
    elif audit_exclusion:
        classification, reason = "quarantine", f"audit_exclusion:{audit_exclusion}"
    elif family_hit:
        classification = "quarantine"
        reason = f"benchmark_family:{family_hit}"
    elif ledger_state == "missing_ledger":
        classification, reason = "quarantine", "missing_ledger"
    elif protected_hit:
        classification, reason = "quarantine", ledger_reason
    elif label_issue:
        can_rederive = research_allowed and upstream != "unknown"
        classification = "rederive" if can_rederive else "quarantine"
        reason = f"rederive:{label_issue}" if classification == "rederive" else f"invalid_label:{label_issue}"
    elif ledger_state == "eligible" and verdict == "permissive" and upstream != "unknown" and research_allowed:
        classification, reason = "clean", "existing_eligible_and_permissive"
    elif ledger_state == "eligible_pending_license":
        owner_allowed = research_allowed or research_tier == OWNER_DECISION_TIER
        if verdict == "unresolved" and license_key == "_generator_terms" and owner_generator and owner_allowed:
            classification, reason = "clean", "owner_internal_research_generator_authorization"
        elif verdict in {"unresolved", "conditional"} and upstream != "unknown" and research_allowed:
            classification, reason = "rederive", f"rederive:license_pending:{verdict}:{license_key}"
        else:
            classification, reason = "quarantine", f"license_{verdict}:{license_key}:tier_{research_tier}"
    elif ledger_reason.startswith(("exact_duplicate_of", "near_duplicate_of", "label_conflict")):
        can_rederive = research_allowed and upstream != "unknown"
        classification = "rederive" if can_rederive else "quarantine"
        reason = f"rederive:{ledger_reason}" if classification == "rederive" else ledger_reason
    elif ledger_reason.startswith("license_restrictive"):
        classification, reason = "quarantine", ledger_reason
    else:
        classification, reason = "quarantine", f"unclassified:{ledger_state}:{ledger_reason}"

    return {
        "old_id": row_id,
        "source": source,
        "task": str((row.get("question") or {}).get("type") or "unknown"),
        "domain": _domain(row, synthetic_domain),
        "operation": _operation(row, synthetic_domain),
        "semantic_domain": synthetic_domain or "not_applicable",
        "upstream_dataset": upstream,
        "derivation_recipe": recipe,
        "source_row_id": source_row_id,
        "source_row_id_basis": source_row_basis,
        "seed_source": seed or "none",
        "benchmark_family": family_hit or "none",
        "license_verdict": verdict,
        "license_key": license_key,
        "research_use_tier": research_tier,
        "research_use_group": group,
        "owner_generator_authorized": owner_generator,
        "label_issue": label_issue or "none",
        "label_model": lineage["label_model"],
        "judge_model": lineage["judge_model"],
        "generator_model": str(row.get("generator")) if row.get("generator") else "not_recorded",
        "generator_authorization": generator_authorization,
        "generator_lineage": "batch_level_owner_supplied" if owner_generator else "not_recorded",
        "ledger_state": ledger_state,
        "ledger_reason": ledger_reason,
        "classification": classification,
        "reason": reason,
        "priority": _priority(row, synthetic_domain),
        "missing_lineage": missing,
        "internal_research_only": classification == "clean" and owner_generator,
        "public_release": "not_cleared",
    }


def load_audit_exclusions(audit_refs: Mapping[str, Path]) -> dict[str, str]:
    """Load pinned row-level audit exclusions; missing evidence fails closed."""
    exclusions: dict[str, str] = {}
    for name in ("dropped_lineage", "lineage_exclusions_S2R3", "lineage_exclusions_S4R3"):
        path = audit_refs.get(name)
        if path is None or not path.is_file():
            raise FileNotFoundError(f"required audit exclusion file is missing: {name}")
        for row in read_jsonl(path):
            old_id = row.get("old_id")
            if not old_id:
                raise ValueError(f"audit exclusion without old_id: {name}")
            reason = row.get("reason") or ";".join(row.get("lineage_causes") or []) or "audit_exclusion"
            previous = exclusions.setdefault(str(old_id), str(reason))
            if previous != str(reason):
                raise ValueError(f"conflicting audit exclusions for {old_id}")
    return exclusions


def build_manifest(
    rows: Iterable[Mapping[str, Any]],
    *,
    corpus: Path,
    clean_manifest: Path,
    clean_ledger: Path,
    licenses_path: Path,
    recipe_path: Path,
    authorization: Mapping[str, Any] | None,
    audit_refs: Mapping[str, Path],
    research_tiers_path: Path | None = None,
    enforce_pins: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if research_tiers_path is None or not research_tiers_path.is_file():
        raise FileNotFoundError("pinned research-use tiers are required")
    input_paths = [corpus, clean_manifest, clean_ledger, licenses_path, recipe_path, research_tiers_path]
    before_hashes = {path: sha256_file(path) for path in input_paths}
    expected_hashes = {
        corpus: PINNED_V2_SHA256,
        clean_manifest: PINNED_CLEAN_MANIFEST_SHA256,
        clean_ledger: PINNED_CLEAN_LEDGER_SHA256,
        licenses_path: PINNED_LICENSES_SHA256,
        recipe_path: PINNED_RECIPE_SHA256,
        research_tiers_path: PINNED_RESEARCH_TIERS_SHA256,
    }
    if enforce_pins:
        for path, expected in expected_hashes.items():
            if before_hashes[path] != expected:
                raise ValueError(f"input hash is not pinned: {path} expected {expected} got {before_hashes[path]}")
    clean_meta = json.loads(clean_manifest.read_text())
    if enforce_pins:
        if clean_meta.get("ledger_sha256") != PINNED_CLEAN_LEDGER_SHA256:
            raise ValueError("clean manifest ledger hash is not pinned")
        if clean_meta.get("v2_corpus_sha256") != PINNED_V2_SHA256:
            raise ValueError("clean manifest corpus hash is not pinned")
        if clean_meta.get("v2_rows") != PINNED_V2_ROWS:
            raise ValueError("clean manifest row count is not pinned")
        missing_audits = REQUIRED_AUDITS - set(audit_refs)
        if missing_audits:
            raise ValueError(f"required audits are missing: {sorted(missing_audits)}")
    audit_status = {}
    for name, path in audit_refs.items():
        if not path.is_file():
            raise FileNotFoundError(f"required audit is missing: {name}={path}")
        digest = sha256_file(path)
        pinned = PINNED_AUDIT_SHA256.get(name)
        if enforce_pins and pinned is not None and digest != pinned:
            raise ValueError(f"audit hash is not pinned: {name} expected {pinned} got {digest}")
        if name.startswith("S2R") or name.startswith("S4R"):
            audit = json.loads(path.read_text())
            if audit.get("status") != "candidate_not_accepted" or not str(audit.get("v2_status", "")).startswith("FAIL"):
                raise ValueError(f"adverse or unexpected salvage audit: {name}")
        if name == "registry_verify_all":
            text = path.read_text(errors="ignore")
            if "ALL CHECKS PASS" not in text or "FAIL " in text:
                raise ValueError(f"registry audit is not clean: {name}")
        audit_status[name] = {"path": str(path), "sha256": digest, "status": "reused", "pinned": pinned is not None}
    audit_before_hashes = {name: entry["sha256"] for name, entry in audit_status.items()}
    audit_exclusions = load_audit_exclusions(audit_refs) if enforce_pins else {}
    licenses = json.loads(licenses_path.read_text())
    research_document = json.loads(research_tiers_path.read_text())
    research_tiers = research_document.get("groups", {})
    declared_tiers = {str(spec.get("tier")) for spec in research_tiers.values()}
    if enforce_pins and declared_tiers != EXACT_RESEARCH_TIERS:
        raise ValueError(f"research tier vocabulary is not pinned: {sorted(declared_tiers)}")
    recipe = json.loads(recipe_path.read_text())
    families = recipe["benchmark_exclusion"]["denylist_families"]
    ledger = {entry["old_id"]: entry for entry in read_jsonl(clean_ledger)}
    split_seed = str(clean_meta.get("split_seed") or "krino-v3-split-0")
    eval_fraction = float(clean_meta.get("eval_fraction") or 0.05)

    triage_rows: list[dict[str, Any]] = []
    clean_rows: list[dict[str, Any]] = []
    rederive_rows: list[dict[str, Any]] = []
    by_source: dict[str, Counter] = defaultdict(Counter)
    by_domain: dict[str, Counter] = defaultdict(Counter)
    by_recipe: dict[str, Counter] = defaultdict(Counter)
    by_task: dict[str, Counter] = defaultdict(Counter)
    by_reason: dict[str, Counter] = defaultdict(Counter)
    by_tier: dict[str, Counter] = defaultdict(Counter)
    by_class: Counter = Counter()
    by_priority: Counter = Counter()
    missing_lineage: Counter = Counter()
    total = 0

    for row in read_jsonl(corpus):
        total += 1
        entry = classify_row(
            row,
            ledger.get(str(row.get("id"))),
            licenses,
            families,
            authorization,
            research_tiers,
            audit_exclusions,
        )
        triage_rows.append(entry)
        classification = entry["classification"]
        by_class[classification] += 1
        by_priority[entry["priority"]] += 1
        for field in entry["missing_lineage"]:
            missing_lineage[field] += 1
        for bucket, key in (
            (by_source, entry["source"]),
            (by_domain, entry["domain"]),
            (by_recipe, entry["derivation_recipe"]),
            (by_task, entry["task"]),
            (by_reason, entry["reason"]),
            (by_tier, entry["research_use_tier"]),
        ):
            bucket[key][classification] += 1
            bucket[key]["total"] += 1
        if classification == "clean":
            content = content_key(dict(row))
            cid = G.cluster_id(row)
            row_id = "v2is-" + hashlib.sha256(f"{row['id']}|{content}".encode()).hexdigest()[:14]
            clean_rows.append(
                {
                    "id": row_id,
                    "old_id": row["id"],
                    "source": row.get("source"),
                    "task_type": (row.get("question") or {}).get("type"),
                    "state": row.get("state"),
                    "question": row.get("question"),
                    "label": row.get("label"),
                    "cluster_id": cid,
                    "split": G.global_split(cid, split_seed, eval_fraction),
                    "content_sha256": content,
                    "provenance": "v2_internal_research_salvage",
                    "legacy_split": row.get("split"),
                    "upstream_dataset": entry["upstream_dataset"],
                    "derivation_recipe": entry["derivation_recipe"],
                    "license_verdict": entry["license_verdict"],
                    "license_key": entry["license_key"],
                    "research_use_tier": entry["research_use_tier"],
                    "internal_research_authorization": (authorization or {}).get("authorization_id"),
                    "public_release": "not_cleared",
                }
            )
        elif classification == "rederive":
            rederive_rows.append(entry)

    if enforce_pins and total != PINNED_V2_ROWS:
        raise ValueError(f"corpus row count is not pinned: expected {PINNED_V2_ROWS} got {total}")
    after_hashes = {path: sha256_file(path) for path in input_paths}
    for name, path in audit_refs.items():
        if sha256_file(path) != audit_before_hashes[name]:
            raise ValueError(f"audit file changed during triage: {name}")
    if after_hashes != before_hashes:
        changed = [str(path) for path in input_paths if after_hashes[path] != before_hashes[path]]
        raise ValueError(f"input files changed during triage: {changed}")
    disjoint = G.check_global_disjoint(clean_rows)
    if disjoint:
        raise ValueError(f"salvage split is not cluster/content disjoint: {disjoint[:3]}")
    exact_by_split: dict[str, set[str]] = defaultdict(set)
    for row in clean_rows:
        exact_by_split[row["content_sha256"]].add(row["split"])
    cross_split_exact = sum(1 for splits in exact_by_split.values() if len(splits) > 1)

    manifest = {
        "schema": SCHEMA,
        "v2_status": V2_STATUS,
        "v2_corpus": {"path": str(corpus), "sha256": before_hashes[corpus]},
        "inputs": {
            "clean_manifest": {"path": str(clean_manifest), "sha256": before_hashes[clean_manifest]},
            "clean_ledger": {"path": str(clean_ledger), "sha256": before_hashes[clean_ledger]},
            "licenses": {"path": str(licenses_path), "sha256": before_hashes[licenses_path]},
            "recipe": {"path": str(recipe_path), "sha256": before_hashes[recipe_path]},
            "research_use_tiers": {"path": str(research_tiers_path), "sha256": before_hashes[research_tiers_path]},
        },
        "input_pins": {
            "v2_sha256": PINNED_V2_SHA256,
            "v2_rows": PINNED_V2_ROWS,
            "recipe_sha256": PINNED_RECIPE_SHA256,
            "licenses_sha256": PINNED_LICENSES_SHA256,
            "research_tiers_sha256": PINNED_RESEARCH_TIERS_SHA256,
            "authorization_sha256": PINNED_AUTHORIZATION_SHA256,
            "clean_manifest_sha256": PINNED_CLEAN_MANIFEST_SHA256,
            "clean_ledger_sha256": PINNED_CLEAN_LEDGER_SHA256,
            "audit_sha256": PINNED_AUDIT_SHA256,
        },
        "audit_exclusions": len(audit_exclusions),
        "existing_audits": audit_status,
        "audit_reuse": "required pinned audits validated before classification",
        "owner_authorization": authorization,
        "authorization_scope": "internal research training only; not a provider licence and not public release",
        "public_release": "not_cleared",
        "rows": total,
        "by_class": dict(by_class),
        "by_priority": dict(by_priority),
        "missing_lineage": dict(missing_lineage),
        "by_source": {key: dict(value) for key, value in sorted(by_source.items())},
        "by_domain": {key: dict(value) for key, value in sorted(by_domain.items())},
        "by_derivation_recipe": {key: dict(value) for key, value in sorted(by_recipe.items())},
        "by_task": {key: dict(value) for key, value in sorted(by_task.items())},
        "by_reason": {key: dict(value) for key, value in sorted(by_reason.items())},
        "by_research_use_tier": {key: dict(value) for key, value in sorted(by_tier.items())},
        "cross_split": {
            "method": "exact content hash and cluster disjointness on the clean salvage subset; near-duplicate audit reused from existing ledger/S2R4-S4R5 evidence",
            "clean_rows": len(clean_rows),
            "exact_content_hashes_in_two_splits": cross_split_exact,
            "cluster_disjoint_violations": len(disjoint),
            "near_duplicate_audit": "reused; not rerun",
        },
        "admissible_internal_research_rows": len(clean_rows),
        "rederive_candidates": len(rederive_rows),
        "quarantine_rows": int(by_class.get("quarantine", 0)),
        "batch_migration": "clean rows are a first internal-research lane; rederive and quarantine rows are not admitted",
    }
    return manifest, triage_rows, clean_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--clean-manifest", type=Path, required=True)
    parser.add_argument("--clean-ledger", type=Path, required=True)
    parser.add_argument("--licenses", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--authorization", type=Path)
    parser.add_argument("--research-use-tiers", type=Path)
    parser.add_argument("--audit-ref", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.authorization is None:
        raise SystemExit("--authorization is required and must match the pinned owner authorization")
    if sha256_file(args.authorization) != PINNED_AUTHORIZATION_SHA256:
        raise SystemExit("authorization hash is not pinned")
    authorization = json.loads(args.authorization.read_text())
    audit_refs = {}
    for item in args.audit_ref:
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"invalid --audit-ref {item!r}")
        audit_refs[name] = Path(path)

    manifest, triage_rows, clean_rows = build_manifest(
        read_jsonl(args.corpus),
        corpus=args.corpus,
        clean_manifest=args.clean_manifest,
        clean_ledger=args.clean_ledger,
        licenses_path=args.licenses,
        recipe_path=args.recipe,
        authorization=authorization,
        audit_refs=audit_refs,
        research_tiers_path=args.research_use_tiers,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    triage_data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in triage_rows).encode()
    clean_data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in clean_rows).encode()
    atomic_write(args.out_dir / "triage_rows.jsonl", triage_data)
    atomic_write(args.out_dir / "internal_research_salvage_rows.jsonl", clean_data)
    manifest["outputs"] = {
        "triage_rows": {"file": "triage_rows.jsonl", "rows": len(triage_rows), "sha256": hashlib.sha256(triage_data).hexdigest()},
        "internal_research_salvage_rows": {"file": "internal_research_salvage_rows.jsonl", "rows": len(clean_rows), "sha256": hashlib.sha256(clean_data).hexdigest()},
    }
    manifest_sha = atomic_json(args.out_dir / "v2_source_triage_manifest.json", manifest)
    print(json.dumps({"manifest_sha256": manifest_sha, "rows": manifest["rows"], "by_class": manifest["by_class"], "admissible_internal_research_rows": manifest["admissible_internal_research_rows"], "rederive_candidates": manifest["rederive_candidates"], "quarantine_rows": manifest["quarantine_rows"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
