"""Deterministic, source-specific admission for owner-confirmed ALCF output.

The owner decision dated 2026-12-23 covers research output, training and
distillation for models hosted by ALCF. It is not a provider licence, a
redistribution grant, or clearance for non-ALCF teachers. Legacy rows without
recorded ALCF generator identity remain pending.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from data.v3.gateway import GATEWAY_HOST
from typing import Any

from data.v3.generators import ACTIVE

DECISION_DATE = "2026-12-23"
DECISION_CANONICAL_SHA256 = "f369a9a8ee8c11b75b2cf8c5a3d743ffa31954c4bc682ecad3a116bc09b0929d"
ALCF_GENERATORS = frozenset(ACTIVE)
DISABLED_ALCF_GENERATORS = frozenset({"inkling"})
UNICODE_NOTICE_SHA256 = "afa89b71eaafff9cc038bc4883ab298b4f20365094732916ec3562a0b1defbe3"
ALCF_DOMAIN_WEIGHTS = {"unicode": 0.80, "zone": 0.20}
CLEARED_SOURCES = {
    "zone": "permissive_public_domain",
    "unicode": "permissive_with_notice",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def validate_gateway_evidence(path: Path, decision: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate listing structure and bind it to the pinned owner decision."""
    listing = json.loads(path.read_text())
    required = {"schema", "gateway_host", "http_status", "observed_at", "models"}
    missing = required - set(listing)
    if missing:
        raise ValueError(f"gateway evidence missing fields: {sorted(missing)}")
    if listing["schema"] != "krino.v3.gateway_model_listing/v1":
        raise ValueError(f"gateway evidence schema mismatch: {listing['schema']!r}")
    if listing["gateway_host"] != GATEWAY_HOST:
        raise ValueError("gateway evidence host mismatch")
    if listing["http_status"] != 200:
        raise ValueError(f"gateway evidence HTTP status is {listing['http_status']!r}")
    if not isinstance(listing["models"], list) or not listing["models"]:
        raise ValueError("gateway evidence models must be a non-empty list")
    hosted = set()
    for model in listing["models"]:
        if not isinstance(model, dict) or not model.get("id") or not str(model.get("owned_by", "")).startswith("alcf-"):
            raise ValueError(f"invalid gateway model entry: {model!r}")
        hosted.add(model["id"])
    if not ALCF_GENERATORS <= hosted:
        raise ValueError(f"active ALCF generators missing from hosting evidence: {sorted(ALCF_GENERATORS - hosted)}")
    decision = decision_record() if decision is None else decision
    expected_path = decision["gateway_hosting_evidence"]
    # Temporary copies are allowed only when their bytes are identical to the pinned evidence.
    # The hash below is the security boundary; a basename alone is not identity.
    digest = sha256(path)
    if decision.get("gateway_evidence_sha256") != digest:
        raise ValueError("gateway evidence sha256 is not pinned by the owner decision")
    return {"path": str(path), "sha256": digest, "alcf_hosted_ids": sorted(hosted),
            "schema": listing["schema"], "gateway_host": listing["gateway_host"],
            "http_status": listing["http_status"], "observed_at": listing["observed_at"]}


def canonical_decision_sha256(record: dict[str, Any]) -> str:
    payload = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def require_pinned_decision(record: dict[str, Any]) -> None:
    """Compare the supplied decision with an independent constant pin."""
    if canonical_decision_sha256(record) != DECISION_CANONICAL_SHA256:
        raise ValueError("owner decision does not match the independent canonical sha256 pin")


def decision_record() -> dict[str, Any]:
    """Return the narrow owner statement; do not infer external terms."""
    return {
        "schema": "krino.v3.owner_admission/v1",
        "decision_date": DECISION_DATE,
        "owner_statement": "ALCF-hosted models have no restrictions for this output research, including training and distillation.",
        "scope": {
            "scientific_validity": "owner confirmation only; not independent scientific validation",
            "internal_training": "permitted for confirmed ALCF model/provider or generation-batch lineage",
            "distillation": "permitted only when teacher lineage is separately confirmed ALCF",
            "redistribution": "not decided by this statement; source notices and other rights still apply",
            "non_alcf_teachers": "unchanged and unresolved",
        },
        "evidence_limits": "No provider document is created or implied. Gateway owned_by values in the existing wave2 listing bind the approved generation endpoints to ALCF hosting.",
        "alcf_generators": sorted(ALCF_GENERATORS),
        "gateway_hosting_evidence": "results/v3_production/shared/gateway_models_2026-12-24.json",
        "gateway_evidence_sha256": "c7e24e560e96652944eb0f536166df9b90177c4b371b598f69f2aac4e240b716",
        "disabled_alcf_generators": sorted(DISABLED_ALCF_GENERATORS),
        "source_verdicts": CLEARED_SOURCES,
        "unresolved_sources": {"pkg": "Arch repository metadata collection licence remains unresolved"},
        "legacy_v2": "Rows without deterministic ALCF generator lineage remain pending; V2 leakage FAIL and protected splits are unchanged.",
    }


def admission_reason(row: dict[str, Any]) -> str | None:
    """Return why a generated row is not admitted, or None when eligible."""
    if row.get("domain") not in CLEARED_SOURCES:
        return "source_unresolved:pkg" if row.get("domain") == "pkg" else "source_unresolved"
    for field in ("generator", "solver"):
        if row.get(field) not in ALCF_GENERATORS:
            return f"lineage_unconfirmed:{field}"
    if row.get("provenance") != "program_gold":
        return "gold_not_program_verified"
    return None


def filter_rows(rows: Iterable[dict[str, Any]], *, require_distinct_solver: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach source obligations and split eligible rows without semantic review."""
    accepted, rejected = [], []
    for original in rows:
        row = dict(original)
        reason = admission_reason(row)
        if reason is None and row.get("domain") == "unicode":
            notice = Path(__file__).with_name("evidence") / "UNICODE-LICENSE.txt"
            if not notice.is_file() or sha256(notice) != UNICODE_NOTICE_SHA256:
                reason = "unicode_notice_missing"
            else:
                row["unicode_notice"] = "data/v3/evidence/UNICODE-LICENSE.txt"
                row["unicode_notice_sha256"] = sha256(notice)
        if reason is None and require_distinct_solver and row.get("solver") == row.get("generator"):
            reason = "solver_not_independent"
        if reason:
            rejected.append({"id": row.get("id"), "reason": reason})
        else:
            row["admission"] = "alcf_owner_2026-12-23"
            accepted.append(row)
    return accepted, rejected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=["decision", "filter-wave2"])
    parser.add_argument("--input", action="append", default=[], help="train.jsonl or dev.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--source-manifest", help="Existing integrated batch manifest")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "decision":
        path = out / "alcf_owner_decision.json"
        path.write_text(json.dumps(decision_record(), indent=2) + "\n")
        print(json.dumps({"path": str(path), "sha256": sha256(path)}))
        return 0
    if not args.input or not args.source_manifest:
        raise SystemExit("filter-wave2 requires --input and --source-manifest")
    source = Path(args.source_manifest)
    source_data = json.loads(source.read_text())
    if source_data.get("accepted") is not False:
        raise SystemExit("refusing to filter a manifest not recorded as unaccepted")
    accepted, rejected = [], []
    inputs = {}
    file_hashes = source_data.get("files_sha256")
    if file_hashes is None:
        file_hashes = {key: (source_data.get(key) or {}).get("file") for key in ("train", "dev")}
        file_hashes.update({key: (source_data.get(key) or {}).get("sha256") for key in ("train", "dev")})
    source_hashes = {"train.jsonl": file_hashes.get("train.jsonl") or file_hashes.get("train"),
                     "dev.jsonl": file_hashes.get("dev.jsonl") or file_hashes.get("dev")}
    if not all(source_hashes.values()):
        raise SystemExit("parent manifest lacks exact train/dev file hashes")
    for name in args.input:
        path = Path(name)
        rows = list(read_jsonl(path))
        kept, rejected_part = filter_rows(rows)
        accepted.extend(kept)
        rejected.extend(rejected_part)
        digest = sha256(path)
        inputs[path.name] = {"rows": len(rows), "sha256": digest}
        if path.name not in source_hashes:
            raise SystemExit(f"unexpected input file: {path.name}")
        expected = source_hashes[path.name]
        if digest != expected:
            raise SystemExit(f"input hash does not match parent manifest: {path.name}")
    split_counts = Counter(row.get("split") for row in accepted)
    if set(split_counts) - {"train", "eval"}:
        raise SystemExit(f"unexpected preserved splits: {sorted(split_counts)}")
    before = {(row.get("id"), row.get("split"), row.get("cluster_id")) for path in args.input for row in read_jsonl(Path(path))}
    after = {(row.get("id"), row.get("split"), row.get("cluster_id")) for row in accepted}
    if not after <= before:
        raise SystemExit("split or cluster membership changed during admission filtering")
    clusters = {}
    for row in accepted:
        cluster = row.get("cluster_id")
        split = row.get("split")
        if cluster in clusters and clusters[cluster] != split:
            raise SystemExit(f"cluster crosses protected splits after filtering: {cluster}")
        clusters[cluster] = split
    for split, filename in (("train", "train.jsonl"), ("eval", "dev.jsonl")):
        selected = [row for row in accepted if row.get("split") == split]
        (out / filename).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
    (out / "rejected.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rejected))
    notice = Path(__file__).with_name("evidence") / "UNICODE-LICENSE.txt"
    manifest = {
        "schema": "krino.v3.alcf_admission/v1",
        "parent_manifest": {"path_name": source.name, "sha256": sha256(source)},
        "owner_decision": decision_record(),
        "method": "deterministic generator/solver/domain/provenance filters; no LLM row review",
        "inputs": inputs,
        "rows": len(accepted),
        "by_split": dict(split_counts),
        "by_domain": dict(Counter(row["domain"] for row in accepted)),
        "by_task": dict(Counter(row["question"]["type"] for row in accepted)),
        "rejected": len(rejected),
        "rejected_by_reason": dict(Counter(row["reason"] for row in rejected)),
        "unicode_notice_sha256": sha256(notice),
        "v2_status": "FAIL (unchanged)",
        "protected_splits": "inherited unchanged; independent gate must be rerun on child files",
        "accepted": False,
        "files_sha256": {name: sha256(out / name) for name in ("train.jsonl", "dev.jsonl", "rejected.jsonl")},
        "acceptance_scope": "eligible for subsequent independent gating, not yet registry admission or redistribution",
    }
    path = out / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"rows": len(accepted), "rejected": len(rejected), "manifest_sha256": sha256(path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
