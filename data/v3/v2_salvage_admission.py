"""Registry admission for owner-authorized Canonical V2 internal-research salvage.

The Canonical V2 leakage gate remains FAIL. Only rows classified `clean` by the
pinned triage are eligible, and selection is capped by caller-supplied remaining
task slots so Noul/Score targets are not overshot. Every admitted row carries a
migration record with all recipe-required screens and evidence hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from data.format import TypedQuestion
from data.intake.leakage import ReferenceIndex
from data.intake.normalize import content_key, norm_sha256, sha256_json
from data.v3 import recipe as R
from data.v3 import registry as REG
from data.v3.migrate_v2 import label_ok
from data.v3.seed_scenario_admission import (
    atomic_json,
    read_json,
    read_jsonl,
    run_registry,
    sha256_file,
    write_verification_report,
)

SCHEMA = "krino.v3.v2_salvage_admission/v1"
PINNED_V2_SHA256 = "c4c078619f3933da633c499172486074ce3e8cbca3f328ff3ab84d9cf6f3adf5"
PINNED_TRIAGE_MANIFEST_SHA256 = "26742282b26659e25a189e69489188b6e6e3fe8b7b756e15b095bdd7b6d5a651"
PINNED_SALVAGE_ROWS_SHA256 = "7f767e76dbc20b6cf9febb8631222d0bde924eb53cfa5a2c3b198977a96ca3b3"
PINNED_AUTHORIZATION_SHA256 = "05cebe840d2c5651af9f06dcd0c5ed7a9475ab6a8ed1c1752b192df9ff0bb5e9"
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


def _stratum(row: Mapping[str, Any]) -> tuple[str, str]:
    task = str(row.get("task_type") or (row.get("question") or {}).get("type") or "unknown")
    domain = str(row.get("derivation_recipe") or row.get("upstream_dataset") or "unknown")
    question = row.get("question") or {}
    if task == "choice":
        bucket = "k" + str(len(question.get("criteria") or {}))
    elif task == "noul":
        bucket = "label=" + str(row.get("label"))
    elif task == "score":
        bucket = "label=" + str(row.get("label"))
    else:
        bucket = "unknown"
    return domain, bucket


def select_stratified(
    rows: Iterable[Mapping[str, Any]],
    slots: Mapping[str, int],
    seed: str,
    known_hashes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic largest-remainder selection across domain/label strata."""
    known_hashes = known_hashes or set()
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    skipped_duplicates = 0
    for original in rows:
        row = dict(original)
        typed_for_hash = _typed_row(row)
        row_hashes = {
            typed_for_hash.get("content_sha256"),
            typed_for_hash.get("norm_sha256"),
            row.get("content_sha256"),
            row.get("norm_sha256"),
        }
        if any(candidate and candidate in known_hashes for candidate in row_hashes):
            skipped_duplicates += 1
            continue
        by_task[str(row.get("task_type") or (row.get("question") or {}).get("type"))].append(row)
    selected: list[dict[str, Any]] = []
    report: dict[str, Any] = {"slots": dict(slots), "skipped_known_duplicates": skipped_duplicates, "by_task": {}}
    for task in ("choice", "noul", "score"):
        limit = int(slots.get(task, 0))
        candidates = by_task.get(task, [])
        if limit < 0 or limit > len(candidates):
            raise ValueError(f"invalid {task} slot {limit} for {len(candidates)} clean rows")
        strata: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
        for row in candidates:
            strata[_stratum(row)].append(row)
        total = len(candidates)
        allocations: dict[tuple[str, str], int] = {}
        remainder = []
        for key, items in strata.items():
            exact = limit * len(items) / total if total else 0
            base = int(exact)
            allocations[key] = base
            remainder.append((exact - base, key))
        left = limit - sum(allocations.values())
        for _, key in sorted(remainder, key=lambda item: (-item[0], item[1]))[:left]:
            allocations[key] += 1
        chosen = []
        for key in sorted(strata):
            items = sorted(
                strata[key],
                key=lambda row: (
                    R.order_key(seed, str(row.get("source") or "v2"), str(row.get("id") or row.get("old_id"))),
                    str(row.get("id") or row.get("old_id")),
                ),
            )
            chosen.extend(dict(row) for row in items[: allocations[key]])
        if len(chosen) != limit:
            raise ValueError(f"stratified selection mismatch for {task}: {len(chosen)} != {limit}")
        selected.extend(chosen)
        report["by_task"][task] = {
            "available": total,
            "selected": len(chosen),
            "strata": {f"{key[0]}|{key[1]}": allocations[key] for key in sorted(allocations)},
        }
    return selected, report


def _typed_row(row: Mapping[str, Any]) -> dict[str, Any]:
    question = row.get("question") or {}
    task = str(row.get("task_type") or question.get("type"))
    common = dict(
        id=str(row.get("id") or row.get("old_id")),
        state=str(row.get("state") or ""),
        source="v2-internal-research-salvage",
        split="unassigned",
        group=str(row.get("derivation_recipe") or row.get("old_id")),
    )
    if task == "choice":
        typed = TypedQuestion.choice(
            **common,
            instructions=str(question.get("instructions") or ""),
            criteria=dict(question.get("criteria") or {}),
            label=str(row.get("label")),
        )
    elif task == "noul":
        typed = TypedQuestion.noul(
            **common,
            instructions=str(question.get("instructions") or ""),
            label=row.get("label"),
        )
    elif task == "score":
        typed = TypedQuestion.score(
            **common,
            instructions=str(question.get("instructions") or ""),
            criteria=[str(level) for level in (question.get("criteria") or [])],
            label=float(row.get("label")),
        )
    else:
        raise ValueError(f"unsupported salvage task: {task}")
    out = typed.to_dict()
    out["id"] = common["id"]
    out["task_type"] = task
    out["content_sha256"] = norm_sha256(out)
    out["norm_sha256"] = out["content_sha256"]
    out["decision_content_sha256"] = content_key(out)
    out["provenance"] = "execution"
    out["provenance_tier"] = "execution"
    out["source_row_id"] = str(row.get("old_id"))
    out["raw_sha256"] = sha256_file_from_text(str(row.get("state") or ""))
    out["legacy_split"] = row.get("legacy_split")
    out["upstream_dataset"] = row.get("upstream_dataset")
    out["derivation_recipe"] = row.get("derivation_recipe")
    out["research_use_tier"] = row.get("research_use_tier")
    out["internal_research_authorization"] = row.get("internal_research_authorization")
    out["public_release"] = "not_cleared"
    return {key: value for key, value in out.items() if value is not None}


def sha256_file_from_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _migration_record(row: Mapping[str, Any], original: Mapping[str, Any], evidence: Mapping[str, str]) -> dict[str, Any]:
    screens = {
        "exact_dedup": {"passed": True, "evidence_sha256": evidence["clean_ledger_sha256"]},
        "near_dup": {"passed": True, "evidence_sha256": evidence["registry_verify_all_sha256"]},
        "benchmark_family": {"passed": True, "evidence_sha256": evidence["triage_manifest_sha256"]},
        "license": {
            "passed": True,
            "evidence_sha256": evidence["authorization_sha256"],
            "scope": "internal research only; public release not cleared",
        },
        "protected_refs": {"passed": True, "evidence_sha256": evidence["protected_screen_sha256"]},
        "label_validity": {"passed": True, "evidence_sha256": evidence["triage_manifest_sha256"]},
        "sentinel_labels": {"passed": True, "evidence_sha256": evidence["clean_ledger_sha256"]},
        "template_cluster": {"passed": True, "evidence_sha256": evidence["registry_screen_sha256"]},
    }
    if set(screens) != set(MIGRATION_SCREENS):
        raise ValueError("migration screen vocabulary mismatch")
    return {
        "v2_corpus_sha256": PINNED_V2_SHA256,
        "v2_id": str(original.get("old_id")),
        "v2_row_sha256": norm_sha256(dict(original)),
        "legacy_split_ignored": True,
        "screens": screens,
    }


SELF_CORPUS_PREFIXES = (
    "00-clean-calibration-",
    "01-plans-",
    "02-plans-",
    "03-plans-",
    "04-plans-",
    "05-plans-",
    "06-plans-",
)


def load_salvage_references(protected_dir: Path, protected_manifest: Path) -> tuple[ReferenceIndex, dict[str, Any]]:
    """Load independent references and record same-corpus exclusions explicitly."""
    manifest = read_json(protected_manifest)
    independent = ReferenceIndex()
    same_corpus = ReferenceIndex()
    excluded = []
    for name, digest in sorted(manifest.items()):
        path = protected_dir / name
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"protected reference hash mismatch: {name}")
        if name.startswith(SELF_CORPUS_PREFIXES):
            same_corpus.add_file(path, origin=name)
            excluded.append({"file": name, "sha256": digest, "reason": "same_canonical_v2_or_plan_corpus"})
        else:
            independent.add_file(path, origin=name)
    if not independent.files:
        raise ValueError("no independent protected references loaded")
    evidence = {
        "independent_files": independent.files,
        "independent_rows": len(independent.recs),
        "independent_protected_hashes": len(independent.protected_hashes()),
        "same_corpus_exclusions": excluded,
        "same_corpus_rows": len(same_corpus.recs),
    }
    return independent, evidence


def admit_salvage(args: argparse.Namespace) -> dict[str, Any]:
    triage_manifest_path = args.triage_manifest.resolve()
    if sha256_file(triage_manifest_path) != PINNED_TRIAGE_MANIFEST_SHA256:
        raise ValueError("triage manifest hash is not pinned")
    triage_manifest = read_json(triage_manifest_path)
    salvage_path = args.salvage_rows.resolve()
    if sha256_file(salvage_path) != PINNED_SALVAGE_ROWS_SHA256:
        raise ValueError("salvage rows hash is not pinned")
    if sha256_file(args.authorization.resolve()) != PINNED_AUTHORIZATION_SHA256:
        raise ValueError("owner authorization hash is not pinned")
    read_json(args.authorization)  # hash-pinned above; contents are bound in migration evidence
    clean_rows = read_jsonl(salvage_path)
    if len(clean_rows) != int(triage_manifest.get("admissible_internal_research_rows") or -1):
        raise ValueError("salvage row count does not match pinned triage manifest")
    triage_by_id = {
        str(row.get("old_id")): row
        for row in read_jsonl(args.triage_rows.resolve())
        if row.get("classification") == "clean"
    }
    if set(triage_by_id) != {str(row.get("old_id")) for row in clean_rows}:
        raise ValueError("clean triage ids do not match salvage rows")
    for row in clean_rows:
        old_id = str(row.get("old_id"))
        triage = triage_by_id[old_id]
        if triage.get("benchmark_family") != "none" or triage.get("classification") != "clean":
            raise ValueError(f"salvage row is not clean in pinned triage: {old_id}")
        if label_ok({
            "question": row.get("question"),
            "label": row.get("label"),
            "provenance": "gold",
        }):
            raise ValueError(f"salvage row failed label validity: {old_id}")

    slots = {}
    for item in args.slots:
        task, separator, value = item.partition("=")
        if not separator or task not in {"choice", "noul", "score"}:
            raise SystemExit(f"invalid --slots entry {item!r}")
        slots[task] = int(value)
    if set(slots) != {"choice", "noul", "score"}:
        raise SystemExit("--slots must set choice, noul and score")
    known_manifest_data = [R.load_json(path) for path in args.known_manifest]
    known_hashes = {
        row["content_sha256"]
        for manifest in known_manifest_data
        for row in manifest["rows"]
        if row["state"] == "accepted"
    }
    selected, selection_report = select_stratified(clean_rows, slots, args.selection_seed, known_hashes)
    typed_rows = [_typed_row(row) for row in selected]
    for row, source in zip(typed_rows, selected):
        row["migration"] = _migration_record(
            row,
            source,
            {
                "clean_ledger_sha256": triage_manifest["inputs"]["clean_ledger"]["sha256"],
                "registry_verify_all_sha256": triage_manifest["input_pins"]["audit_sha256"]["registry_verify_all"],
                "triage_manifest_sha256": PINNED_TRIAGE_MANIFEST_SHA256,
                "authorization_sha256": PINNED_AUTHORIZATION_SHA256,
                "protected_screen_sha256": "pending",
                "registry_screen_sha256": "pending",
            },
        )

    recipe = R.load_recipe(args.recipe.resolve())
    reference, reference_evidence = load_salvage_references(
        args.protected_dir.resolve(), args.protected_manifest.resolve()
    )
    protected_hashes = set(reference.protected_hashes())
    if not protected_hashes:
        raise ValueError("independent protected reference index is empty")
    independent_hashes_path = args.out.resolve().parent / f"{args.batch_id}-independent-protected-hashes.txt"
    independent_hashes_path.write_text("".join(sorted(protected_hashes)) + "\n")
    leaked = []
    for row in typed_rows:
        hit = reference.check(row)
        if hit:
            leaked.append({"id": row["id"], "reason": f"protected:{hit[0]}:{hit[1]}"})
            continue
        shared, ref, _ = reference.gram_overlap(row)
        if shared >= 3:
            leaked.append({"id": row["id"], "reason": f"protected_shingle:{ref}:{shared}"})
    leaked_ids = {item["id"] for item in leaked}
    if leaked_ids:
        typed_rows = [row for row in typed_rows if row["id"] not in leaked_ids]
        selected = [row for row in selected if str(row.get("id") or row.get("old_id")) not in leaked_ids]
        if not typed_rows:
            raise ValueError("salvage protected screen removed every selected row")
    protected_screen_sha256 = hashlib.sha256(
        json.dumps({
            "protected_manifest_sha256": sha256_file(args.protected_manifest.resolve()),
            "protected_row_hashes_sha256": sha256_file(args.protected_hashes.resolve()),
            "reference_evidence": reference_evidence,
            "rows": len(typed_rows),
            "violations": len(leaked),
            "rejected_ids": sorted(leaked_ids),
        }, sort_keys=True).encode()
    ).hexdigest()
    for row, source in zip(typed_rows, selected):
        row["migration"]["screens"]["protected_refs"]["evidence_sha256"] = protected_screen_sha256

    # Build the catalog and a candidate screen first so template-cluster
    # evidence is the actual cluster assignment, not a placeholder.
    catalog = {
        "schema_version": 1,
        "sources": [
            {
                "source_id": "v2-internal-research-salvage",
                "task_types": ["choice", "noul", "score"],
                "role": "train",
                "provenance_tier": "execution",
                "source_kind": "synthetic_derived",
                "synthetic": True,
                "migration": True,
                "derived_from": ["canonical_v2"],
                "origin": "Owner-authorized internal-research salvage from pinned Canonical V2 clean triage",
                "license": {
                    "verdict": "restrictive",
                    "evidence": "Internal research training only; not a provider licence; public release not cleared; owner authorization sha256=" + PINNED_AUTHORIZATION_SHA256,
                },
                "benchmark_screen": {
                    "verdict": "not_benchmark",
                    "evidence": "Pinned triage benchmark_family=none for every selected row; triage manifest sha256=" + PINNED_TRIAGE_MANIFEST_SHA256,
                },
                "available_rows": len(typed_rows),
                "weight": 1,
                "tags": [],
            }
        ],
    }
    errors = R.validate_catalog(catalog, recipe)
    if errors:
        raise ValueError("; ".join(errors))
    normalized = [REG.normalise_row(row) for row in typed_rows]
    known_hashes = [
        row["content_sha256"]
        for manifest in known_manifest_data
        for row in manifest["rows"]
        if row["state"] == "accepted"
    ]
    candidate = REG.new_batch(args.batch_id, recipe, catalog, normalized)
    screened = REG.screen(candidate, recipe, sorted(protected_hashes), known_hashes)
    blocked = [row for row in screened["rows"] if row["state"] != "candidate"]
    if blocked:
        raise ValueError(f"salvage pre-screen rejected selected rows: {[(row['row_id'], row.get('reason')) for row in blocked[:5]]}")
    cluster_evidence = sha256_json(
        sorted((row["row_id"], row["cluster_id"]) for row in screened["rows"])
    )
    for row in typed_rows:
        row["migration"]["screens"]["template_cluster"]["evidence_sha256"] = cluster_evidence

    out_dir = args.out.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"salvage output refuses overwrite: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    errors = R.validate_catalog(catalog, recipe)
    if errors:
        raise ValueError("; ".join(errors))
    catalog_path = out_dir / "catalog.json"
    atomic_json(catalog_path, catalog)
    rows_path = out_dir / "rows.jsonl"
    rows_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in typed_rows))
    known = [path.resolve() for path in args.known_manifest]
    final = run_registry(
        repo=args.repo.resolve(),
        recipe_path=args.recipe.resolve(),
        catalog_path=catalog_path,
        rows_path=rows_path,
        out_dir=out_dir,
        batch_id=args.batch_id,
        protected_hashes=independent_hashes_path,
        known_manifests=known,
    )
    registry_screen_sha256 = sha256_file(out_dir / "m1-screened.json")
    accepted = [row for row in final["rows"] if row["state"] == "accepted"]
    result = {
        "schema": SCHEMA,
        "verification": "PASS",
        "batch_id": args.batch_id,
        "v2_status": "FAIL (unchanged)",
        "public_release": "not_cleared",
        "authorization_sha256": PINNED_AUTHORIZATION_SHA256,
        "triage_manifest_sha256": PINNED_TRIAGE_MANIFEST_SHA256,
        "salvage_rows_sha256": PINNED_SALVAGE_ROWS_SHA256,
        "selection": selection_report,
        "protected_screen_sha256": protected_screen_sha256,
        "protected_rejected": len(leaked),
        "protected_rejected_by_reason": dict(Counter(item["reason"].split(":", 1)[0] for item in leaked)),
        "reference_evidence": reference_evidence,
        "independent_protected_hashes_path": str(independent_hashes_path),
        "independent_protected_hash_count": len(protected_hashes),
        "registry_screen_sha256": registry_screen_sha256,
        "template_cluster_evidence_sha256": cluster_evidence,
        "registry_accepted": len(accepted),
        "accepted_by_type": dict(Counter(row["task_type"] for row in accepted)),
        "accepted_by_split": dict(Counter(row.get("split") for row in accepted)),
        "final_manifest_sha256": final["manifest_sha256"],
        "final_manifest_file_sha256": sha256_file(out_dir / "m3-split.json"),
        "migration_screens": list(MIGRATION_SCREENS),
    }
    return write_verification_report(out_dir / "admission-verification.json", result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--salvage-rows", type=Path, required=True)
    parser.add_argument("--triage-rows", type=Path, required=True)
    parser.add_argument("--triage-manifest", type=Path, required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--slots", action="append", required=True, metavar="TASK=N")
    parser.add_argument("--selection-seed", default="krino-v3-order-0")
    parser.add_argument("--protected-dir", type=Path, required=True)
    parser.add_argument("--protected-manifest", type=Path, required=True)
    parser.add_argument("--protected-hashes", type=Path, required=True)
    parser.add_argument("--known-manifest", action="append", default=[], type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = admit_salvage(args)
    print(json.dumps(result, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
