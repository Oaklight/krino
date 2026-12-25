from pathlib import Path
# ruff: noqa: E402
import argparse
from collections import Counter
import hashlib
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--repo", required=True)
parser.add_argument("--source-dir", required=True)
parser.add_argument("--dedup-manifest", required=True)
parser.add_argument("--corpus-dir", required=True)
parser.add_argument("--finalize-log-prefix", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--merge-verification", required=True)
parser.add_argument("--allow-unlogged-finalize", action="store_true")
parser.add_argument("--finalize-reconciliation")
args = parser.parse_args()
root = Path(args.root)
repo = Path(args.repo)
out = Path(args.source_dir)
sys.path.insert(0, str(repo))
from data.v3 import gen_stage as G
from data.v3.admission import decision_record, require_pinned_decision

# Match the official finalize CLI quota update before replaying selection.
G.QUOTAS.update({"choice": 9000, "noul": 6000, "score": 5000})
from data.intake.normalize import norm_sha256
from model.evaluation.v3_batch import hash_audit as ha


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


merge_report = json.loads(Path(args.merge_verification).read_text())
assert merge_report["verification"] == "PASS"
expected = {
    "prompts.jsonl": merge_report["prompt_sha256"],
    "calls.jsonl": merge_report["ledger_sha256"],
    "generation_admission_evidence.json": merge_report["evidence_sha256"],
}
official_manifest = json.loads((out / "manifest.json").read_text())
expected.update({
    "rows.jsonl": official_manifest["rows_sha256"],
    "rejected.jsonl": sha(out / "rejected.jsonl"),
    "manifest.json": sha(out / "manifest.json"),
})
actual = {name: sha(out / name) for name in expected}
assert actual == expected, (actual, expected)
finalize_log_status = "logged"
if args.allow_unlogged_finalize:
    if not args.finalize_reconciliation:
        raise SystemExit("--allow-unlogged-finalize requires --finalize-reconciliation")
    reconciliation = json.loads(Path(args.finalize_reconciliation).read_text())
    if reconciliation.get("finalize_exit") != "unknown":
        raise SystemExit("unlogged finalize reconciliation must record finalize_exit=unknown")
    if reconciliation.get("artifact_sha256") != actual:
        raise SystemExit("unlogged finalize reconciliation artifact hashes do not match current artifacts")
    finalize_log_status = "reconciled_unlogged"
else:
    assert (root / "logs" / (args.finalize_log_prefix + ".exit")).read_text().strip() == "0"
    assert (root / "logs" / (args.finalize_log_prefix + ".err")).read_bytes() == b""
prompts_list = read_jsonl(out / "prompts.jsonl")
prompts = {p["prompt_id"]: p for p in prompts_list}
calls_list = read_jsonl(out / "calls.jsonl")
rows = read_jsonl(out / "rows.jsonl")
rejected = read_jsonl(out / "rejected.jsonl")
manifest = json.loads((out / "manifest.json").read_text())
evidence = json.loads((out / "generation_admission_evidence.json").read_text())
assert len(prompts_list) == len(prompts) == manifest["prompts"]
successful_calls = [c for c in calls_list if c.get("ok")]
failed_calls = [c for c in calls_list if not c.get("ok")]
expected_successful = manifest["request_fingerprints"]["records_verified_by_phase"]["gen"] + manifest["request_fingerprints"]["records_verified_by_phase"].get("repair", 0) + manifest["request_fingerprints"]["records_verified_by_phase"]["solve"]
assert len(successful_calls) == expected_successful, (len(successful_calls), expected_successful)
assert len({c["key"] for c in calls_list}) == len(calls_list)
assert all(c.get("key") for c in failed_calls)
assert evidence["prompts_sha256"] == actual["prompts.jsonl"]
assert evidence["ledger_sha256"] == actual["calls.jsonl"]
records, stats = G.load_calls([out / "calls.jsonl"])
assert stats["skipped_unparsable"] == 0
fingerprints = G.validate_request_fingerprints(prompts_list, records)
assert fingerprints == manifest["request_fingerprints"]
assert sum(fingerprints["records_verified_by_phase"].values()) == len(successful_calls)
accepted, gate_rejected = G.gate_items(prompts_list, records)
assert len(accepted) == manifest["gate_passed"]
assert len(gate_rejected) + sum(r["reason"].startswith("corpus_") for r in rejected) == len(rejected) == manifest["rejected"]
assert Counter(r["reason"] for r in gate_rejected) == Counter(manifest["rejected_by_reason"])
rebuilt = G.to_rows(accepted)
corpora = [Path(args.corpus_dir) / name for name in manifest["corpus_dedup"]["corpus_files"]]
kept, corpus_rejected, corpus_info = G.dedup_against_corpora(rebuilt, corpora, log=lambda _: None, expected_hashes=json.loads((Path(args.dedup_manifest)).read_text()))
assert not corpus_rejected
assert corpus_info == manifest["corpus_dedup"]
policy_path = root / "main-policy/alcf_owner_decision.json"
policy = json.loads(policy_path.read_text())
assert policy == decision_record()
require_pinned_decision(policy)
assert sha(policy_path) == "383964cc05bf26d57206294c547e7e852fc0105cc8465fbc7c164698304feb9a"
from data.v3.admission import filter_rows
admitted, admission_rejected = filter_rows(kept, require_distinct_solver=True)
assert not admission_rejected
assert len(admitted) == manifest["admission"]["eligible"] == manifest["balanced_pool"]
selected = G.balance_choice_positions(G.select_quota(admitted))
assert len(selected) == len(rows) == manifest["selected"]
assert [r["id"] for r in selected] == [r["id"] for r in rows]
assert selected == rows
assert manifest["rows_sha256"] == actual["rows.jsonl"]
assert manifest["accepted"] is False
assert manifest["acceptance_scope"] == "gated candidate only; not registry admission or redistribution"
assert len({r["id"] for r in rows}) == len(rows)
assert len({r["group"] for r in rows}) == len(rows)
assert all(r["group"] in prompts for r in rows)
assert all(r["generator"] != r["solver"] for r in rows)
assert all(r["provenance"] == "program_gold" for r in rows)
assert all(r["admission"] == "alcf_owner_2026-12-23" for r in rows)
assert all(r["domain"] in {"unicode", "zone"} for r in rows)
assert all(r["domain"] != "unicode" or r.get("unicode_notice_sha256") == "afa89b71eaafff9cc038bc4883ab298b4f20365094732916ec3562a0b1defbe3" for r in rows)
assert all(ha.item_sha256(r) == norm_sha256(r) for r in rows)
assert len({norm_sha256(r) for r in rows}) == len(rows)
assert all(r["cluster_id"] == __import__("data.v3.gates", fromlist=["cluster_id"]).cluster_id(r) for r in rows)
reference_hashes = json.loads((root / "protected_hashes.json").read_text())
assert len(reference_hashes) == 18
reference_rows = 0
protected_items = set()
for name, digest in reference_hashes.items():
    path = root / "protected_refs" / name
    assert sha(path) == digest, name
    for line in path.read_text(errors="ignore").splitlines():
        if not line.strip():
            continue
        reference_rows += 1
        ref = ha.reference_record(json.loads(line))
        if ref is not None and ref.get("label") is not None:
            protected_items.add(norm_sha256(ref))
assert reference_rows == manifest["independent_protected_gate"]["reference_rows"] == 246623
assert len(protected_items) == manifest["independent_protected_gate"]["protected_item_hashes"] == 71267
candidate_items = {norm_sha256(r) for r in rows}
protected_hits = candidate_items & protected_items
assert not protected_hits, sorted(protected_hits)[:10]
protected = manifest["independent_protected_gate"]
assert protected["checked"] is True and protected["violations"] == 0
assert protected["cross_pool_exact_overlap"] == 0
assert protected["candidate_within_pool_exact_duplicates"] == 0
assert protected["near_duplicate"] == 0
assert protected["protected_item_hits"] == []
dedup_hashes = json.loads((Path(args.dedup_manifest)).read_text())
assert len(dedup_hashes) == len(manifest["corpus_dedup"]["corpus_files"])
for name, digest in dedup_hashes.items():
    assert sha(Path(args.corpus_dir) / name) == digest, name
prompts_by_family = Counter((p["task"], p.get("family") or "legacy") for p in prompts_list)
selected_by_family = Counter((prompts[r["group"]]["task"], prompts[r["group"]].get("family") or "legacy") for r in rows)
rejected_by_family = Counter((prompts[r["prompt_id"]]["task"], prompts[r["prompt_id"]].get("family") or "legacy") for r in rejected)
quota_excluded = len(admitted) - len(selected)
assert quota_excluded == manifest["balanced_pool"] - manifest["selected"]
assert sum(selected_by_family.values()) + sum(rejected_by_family.values()) + quota_excluded == len(prompts_list)
for key, count in prompts_by_family.items():
    excluded = sum(1 for r in admitted if r["id"] not in {row["id"] for row in selected} and (prompts[r["group"]]["task"], prompts[r["group"]].get("family") or "legacy") == key)
    assert selected_by_family[key] + rejected_by_family[key] + excluded == count, key
selected_by_type = Counter(r["question"]["type"] for r in rows)
assert dict(selected_by_type) == manifest["selected_by_type"]
noul_labels = Counter(r["label"] for r in rows if r["question"]["type"] == "noul")
assert noul_labels[True] == noul_labels[False]
result = {
    "verification": "PASS",
    "method": "Independent readback plus deterministic replay of official gates, fingerprints, dedup, admission, quota selection, position balancing, and canonical protected item hashes",
    "finalize_exit": "unknown" if finalize_log_status == "reconciled_unlogged" else 0,
    "finalize_log_status": finalize_log_status,
    "finalize_stderr_bytes": "unknown" if finalize_log_status == "reconciled_unlogged" else 0,
    "artifact_sha256": actual,
    "prompts": len(prompts_list),
    "ledger_records": len(calls_list),
    "successful_ledger_records": len(successful_calls),
    "failed_ledger_records": len(failed_calls),
    "fingerprints": fingerprints,
    "gate_passed": len(accepted),
    "rejected": len(rejected),
    "rejected_by_reason": dict(sorted(Counter(r["reason"] for r in rejected).items())),
    "prompt_by_family": {f"{task}/{family}": count for (task, family), count in sorted(prompts_by_family.items())},
    "selected_by_family": {f"{task}/{family}": count for (task, family), count in sorted(selected_by_family.items())},
    "rejected_by_family": {f"{task}/{family}": count for (task, family), count in sorted(rejected_by_family.items())},
    "selected_yield_by_family": {f"{task}/{family}": selected_by_family[(task, family)] / count for (task, family), count in sorted(prompts_by_family.items())},
    "selected_by_type": dict(sorted(selected_by_type.items())),
    "mix_percent": {task: round(100 * count / len(rows), 4) for task, count in sorted(selected_by_type.items())},
    "noul_labels": {str(key): value for key, value in sorted(noul_labels.items())},
    "dedup_manifest_sha256": sha(Path(args.dedup_manifest)),
    "dedup_corpus_sha256": dedup_hashes,
    "dedup_corpora": len(dedup_hashes),
    "dedup_corpus_rows": corpus_info["corpus_rows"],
    "dedup_rejected": len(corpus_rejected),
    "protected_files": len(reference_hashes),
    "protected_reference_rows": reference_rows,
    "protected_item_hashes": len(protected_items),
    "protected_item_hits": len(protected_hits),
    "protected_violations": protected["violations"],
    "admission_eligible": len(admitted),
    "admission_rejected": len(admission_rejected),
    "quota_excluded_after_admission": quota_excluded,
    "distinct_solver_violations": sum(r["generator"] == r["solver"] for r in rows),
    "canonical_hash_cross_check": f"{len(rows)}/{len(rows)} gen-stage protected item hashes equal intake norm_sha256",
    "accepted_field": manifest["accepted"],
    "registry_accepted": 0,
    "note": "Gated candidates only. This verification does not perform registry admission or redistribution clearance.",
}
result_path = Path(args.output)
assert not result_path.exists(), result_path
result_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
result["verification_sha256"] = sha(result_path)
print(json.dumps(result, indent=1, sort_keys=True))
