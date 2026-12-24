"""Fail-closed benchmark, lineage, protected-overlap, and dedup screening."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from data.intake.leakage import ReferenceIndex
from data.intake.normalize import norm_sha256, normalise_text
from data.v3.gates import CandidateIndex
from data.v3.matched_gold import benchmark_hit
from data.v3.recipe import benchmark_gate, load_recipe, quarantine_gate


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def intake_record(question: dict[str, Any]) -> dict[str, Any]:
    """Adapt a derived question to the existing leakage-index record shape."""
    task = question["task"]
    if task == "choice":
        labels = [row["label"] for row in question["records"]]
        criteria = {chr(65 + i): label for i, label in enumerate(labels)}
        label = next((key for key, value in criteria.items() if value == question["gold"]["value"]), None)
        instructions = "Choose the single option satisfying every stated constraint."
    elif task == "noul":
        criteria: Any = {}
        label = question["gold"]["value"]
        instructions = "Decide whether the statement is true."
    else:
        count = int(question["option_count"])
        criteria = [round(i / (count - 1), 4) for i in range(count)] if count > 1 else [0.0, 1.0]
        label = question["gold"]["value"]
        instructions = "Compute the fraction of satisfied conditions."
    if label is None:
        raise ValueError(f"gold label absent from options: {question['prompt_id']}")
    return {"id": question["prompt_id"], "state": normalise_text(question["state"]),
            "question": {"type": task, "instructions": instructions, "criteria": criteria}, "label": label}


def _source_for_gate(seed: dict[str, Any], evidence: str) -> dict[str, Any]:
    return {"source_id": seed["source_name"], "source_kind": seed["source_kind"],
            "benchmark_family": None, "derived_from": [seed["source_url"], seed["source_revision"]],
            "corpus_lineage": [seed["source_url"], seed["source_revision"]],
            "benchmark_screen": {"verdict": "not_benchmark", "evidence": evidence, "family": seed["family"]}}


def screen_questions(questions: list[dict[str, Any]], seeds: list[dict[str, Any]], *,
                     recipe_path: str | Path, protected_dir: str | Path,
                     protected_manifest: str | Path, protected_row_hashes: str | Path,
                     protected_files: Iterable[str], previous_questions: Iterable[dict[str, Any]] = ()
                     ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    recipe = load_recipe(recipe_path)
    manifest = json.loads(Path(protected_manifest).read_text())
    protected_dir = Path(protected_dir)
    reference = ReferenceIndex()
    loaded = []
    for name in protected_files:
        path = protected_dir / name
        if not path.is_file():
            raise ValueError(f"protected reference missing: {path}")
        actual = sha256_file(path)
        if manifest.get(name) != actual:
            raise ValueError(f"protected reference hash mismatch: {name}")
        rows = reference.add_file(path, origin="protected_eval")
        loaded.append({"name": name, "sha256": actual, "rows": rows})
    if not loaded:
        raise ValueError("no protected references configured; screening would protect nothing")
    hash_path = Path(protected_row_hashes)
    protected_hashes = {line.strip() for line in hash_path.read_text().splitlines() if line.strip()}
    if not protected_hashes:
        raise ValueError("protected row-hash list is empty")

    family_list = recipe["benchmark_exclusion"]["denylist_families"]
    by_source: dict[str, list[dict[str, Any]]] = {}
    for seed in seeds:
        by_source.setdefault(seed["source_name"], []).append(seed)
    source_report = {}
    rejected_sources = set()
    for source, rows in sorted(by_source.items()):
        first = rows[0]
        revisions = {r["source_revision"] for r in rows}
        licences = {r["license_id"] for r in rows}
        if len(revisions) != 1 or len(licences) != 1:
            rejected_sources.add(source)
            source_report[source] = {"verdict": "mixed_revision_or_licence"}
            continue
        hit = benchmark_hit(source, family_list) or benchmark_hit(first["family"], family_list)
        evidence_obj = {"method": "recipe-token-and-lineage-screen", "source": source,
                        "family": first["family"], "revision": first["source_revision"],
                        "denylist_sha256": hashlib.sha256(json.dumps(family_list).encode()).hexdigest(),
                        "token_hit": hit}
        evidence = hashlib.sha256(json.dumps(evidence_obj, sort_keys=True).encode()).hexdigest()
        gate_source = _source_for_gate(first, evidence)
        why = benchmark_gate(gate_source, recipe, {}) or quarantine_gate(gate_source, recipe)
        if hit or why:
            rejected_sources.add(source)
            source_report[source] = {"verdict": "rejected", "reason": why or f"benchmark_family:{hit}",
                                     "evidence_sha256": evidence}
        else:
            source_report[source] = {"verdict": "not_benchmark", "evidence_sha256": evidence,
                                     "revision": first["source_revision"], "license_id": first["license_id"]}

    previous_count = 0
    candidate_index = CandidateIndex()
    for question in previous_questions:
        try:
            candidate_index.add(intake_record(question))
        except (KeyError, ValueError):
            continue
        previous_count += 1

    seed_by_id = {seed["seed_id"]: seed for seed in seeds}
    kept, rejected = [], []
    reasons: Counter = Counter()
    for question in questions:
        provenance = question.get("provenance") or {}
        contributors = provenance.get("contributors") or [provenance]
        consistent = question["source_name"] in by_source
        for contributor in contributors:
            seed = seed_by_id.get(contributor.get("seed_id"))
            if not seed:
                consistent = False
                break
            record = next((row for row in question.get("records", []) if row.get("label") == contributor.get("label")), None)
            if (record is None or seed["source_name"] != question["source_name"]
                    or seed["record_sha256"] != contributor.get("record_sha256")
                    or seed["source_revision"] != contributor.get("source_revision")
                    or seed["license_id"] != contributor.get("license_id")
                    or record["attrs"] != seed["attrs"]):
                consistent = False
                break
        if not consistent:
            rejected.append({"prompt_id": question["prompt_id"], "reason": "provenance_mismatch"})
            reasons["provenance_mismatch"] += 1
            continue
        if question["source_name"] in rejected_sources:
            rejected.append({"prompt_id": question["prompt_id"], "reason": "source_gate"})
            reasons["source_gate"] += 1
            continue
        if question.get("split") not in (None, "unassigned"):
            rejected.append({"prompt_id": question["prompt_id"], "reason": "split_already_assigned"})
            reasons["split_already_assigned"] += 1
            continue
        try:
            record = intake_record(question)
        except (KeyError, ValueError) as exc:
            rejected.append({"prompt_id": question["prompt_id"], "reason": f"adapt:{exc}"})
            reasons["adapt"] += 1
            continue
        digest = norm_sha256(record)
        why = None
        if digest in protected_hashes:
            why = "protected_row_hash"
        else:
            overlap = reference.check(record)
            if overlap:
                why = f"protected_{overlap[0]}:{overlap[1]}"
            else:
                shared, ref_id, _ = reference.gram_overlap(record)
                if shared:
                    why = f"protected_shingle:{ref_id}:{shared}"
        if why is None:
            duplicate = candidate_index.check(record)
            if duplicate:
                why = f"{duplicate[0]}:{duplicate[1]}"
        if why:
            rejected.append({"prompt_id": question["prompt_id"], "reason": why})
            reasons[why.split(":", 1)[0]] += 1
            continue
        candidate_index.add(record)
        kept.append(question)
    report = {"recipe_sha256": sha256_file(Path(recipe_path)),
              "protected_manifest_sha256": sha256_file(Path(protected_manifest)),
              "protected_row_hashes_sha256": sha256_file(hash_path),
              "protected_row_hash_count": len(protected_hashes), "protected_files": loaded,
              "previous_questions_indexed": previous_count, "sources": source_report,
              "input": len(questions), "kept": len(kept), "rejected": len(rejected),
              "rejection_reasons": dict(reasons), "split": "all candidates remain unassigned"}
    return kept, rejected, report
