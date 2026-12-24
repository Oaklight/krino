from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
# ruff: noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--repo", required=True)
parser.add_argument("--batch-id", required=True)
parser.add_argument("--source-dir", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--final-verification", required=True)
parser.add_argument("--source-commit", required=True)
args = parser.parse_args()
root = Path(args.root)
repo = Path(args.repo)
source = Path(args.source_dir)
out = Path(args.out)
logs = root / "logs"
sys.path.insert(0, str(repo))
from data.intake.families import match_families
from data.intake.leakage import ReferenceIndex
from data.intake.normalize import norm_sha256
from data.v3 import recipe as R
from data.v3 import registry as G
from data.v3.admission import decision_record, require_pinned_decision


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def run_cli(cli_args, log_name):
    command = [sys.executable, "-m", "data.v3", *map(str, cli_args)]
    completed = subprocess.run(command, cwd=repo, env={**os.environ, "PYTHONPATH": str(repo)}, capture_output=True, text=True)
    (logs / f"{log_name}.out").write_text(completed.stdout)
    (logs / f"{log_name}.err").write_text(completed.stderr)
    (logs / f"{log_name}.exit").write_text(str(completed.returncode) + "\n")
    if completed.returncode:
        raise RuntimeError(f"{log_name} failed ({completed.returncode}): {completed.stderr}")
    return completed.stdout.strip()


assert not out.exists(), f"refusing to overwrite {out}"
final_verification_path = Path(args.final_verification)
final_verification = json.loads(final_verification_path.read_text())
assert final_verification["verification"] == "PASS"
assert final_verification.get("dedup_manifest_sha256")
assert final_verification.get("dedup_corpus_sha256")
manifest = json.loads((source / "manifest.json").read_text())
assert manifest["accepted"] is False
rows = read_jsonl(source / "rows.jsonl")
prompts = {p["prompt_id"]: p for p in read_jsonl(source / "prompts.jsonl")}
assert rows
assert sha(source / "rows.jsonl") == manifest["rows_sha256"] == final_verification["artifact_sha256"]["rows.jsonl"]
policy_path = root / "main-policy/alcf_owner_decision.json"
policy = json.loads(policy_path.read_text())
assert policy == decision_record()
require_pinned_decision(policy)
assert sha(policy_path) == "383964cc05bf26d57206294c547e7e852fc0105cc8465fbc7c164698304feb9a"
recipe_path = repo / "data/v3/recipe.v3.3.json"
recipe = R.load_recipe(recipe_path)
assert sha(recipe_path) == (repo / "data/v3/recipe.v3.3.sha256").read_text().strip()
assert recipe["quarantined_corpora"]["leakage_gate_status"] == "FAIL"
assert recipe["task_mix"] == {"choice": 0.45, "noul": 0.3, "score": 0.25}
reference_hashes = json.loads((root / "protected_hashes.json").read_text())
assert len(reference_hashes) == 18
index = ReferenceIndex()
for name, digest in sorted(reference_hashes.items()):
    path = root / "protected_refs" / name
    assert sha(path) == digest, name
    index.add_file(path, origin=name)
protected = index.protected_hashes()
assert protected
assert all(norm_sha256(r) not in protected for r in rows)

source_ids = sorted({r["source"] for r in rows})
assert source_ids == ["v3gen"]
domains = sorted({r["domain"] for r in rows})
assert set(domains) <= {"unicode", "zone"}
assert not match_families("v3gen", "synthetic_generated", args.batch_id)
families_by_task = {task: sorted({prompts[r["group"]].get("family") or "legacy" for r in rows if r["question"]["type"] == task}) for task in ("choice", "noul", "score")}
assert not any(match_families(family) for values in families_by_task.values() for family in values)
source_entries = []
for domain in domains:
    verdict = "permissive_with_notice" if domain == "unicode" else "permissive_public_domain"
    evidence = f"Owner decision 2026-12-23 source_verdicts.{domain}={verdict}; pinned decision sha256=383964cc05bf26d57206294c547e7e852fc0105cc8465fbc7c164698304feb9a"
    if domain == "unicode":
        evidence += "; Unicode notice sha256=afa89b71eaafff9cc038bc4883ab298b4f20365094732916ec3562a0b1defbe3"
    source_entries.append({
        "source_id": domain,
        "task_types": ["choice", "noul", "score"],
        "role": "train",
        "provenance_tier": "gold",
        "source_kind": "documentation",
        "origin": f"Cleared {domain} source records used by deterministic program-gold generation",
        "license": {"verdict": "permissive", "evidence": evidence},
        "benchmark_screen": {"verdict": "not_benchmark", "evidence": f"Owner-cleared {domain} reference data; not a benchmark family; independent protected screen passed"},
        "available_rows": 0,
        "weight": 1,
        "tags": [],
    })
source_entries.append({
    "source_id": "v3gen",
    "task_types": ["choice", "noul", "score"],
    "role": "train",
    "provenance_tier": "execution",
    "source_kind": "synthetic_derived",
    "synthetic": True,
    "derived_from": domains,
    "origin": f"{args.batch_id} deterministic program-gold rows; confirmed ALCF generator and independent solvers; source commit {args.source_commit}",
    "license": {
        "verdict": "permissive",
        "evidence": "Owner decision 2026-12-23 permits internal training for confirmed ALCF generation-batch lineage; source notices retained; redistribution undecided",
    },
    "benchmark_screen": {
        "verdict": "not_benchmark",
        "evidence": "data.intake.families.match_families empty for generated source and every configured family; independent protected reference screen has zero violations",
    },
    "available_rows": len(rows),
    "weight": 1,
    "tags": [],
})
catalog = {"schema_version": 1, "sources": source_entries}
assert R.validate_catalog(catalog, recipe) == []
by_id = {s["source_id"]: s for s in catalog["sources"]}
assert R.benchmark_gate(by_id["v3gen"], recipe, by_id) is None
assert R.quarantine_gate(by_id["v3gen"], recipe) is None

out.mkdir()
intake = out / "intake"
intake.mkdir()
meta = []
for row in rows:
    prompt = prompts[row["group"]]
    assert row["source"] == "v3gen"
    assert row["provenance"] == "program_gold"
    assert row["generator"] in policy["alcf_generators"]
    assert row["solver"] in policy["alcf_generators"]
    assert row["generator"] != row["solver"]
    assert row["domain"] in domains
    assert row["admission"] == "alcf_owner_2026-12-23"
    if row["domain"] == "unicode":
        assert row["unicode_notice_sha256"] == "afa89b71eaafff9cc038bc4883ab298b4f20365094732916ec3562a0b1defbe3"
    assert not match_families(row["source"], row["group"], prompt.get("family"))
    meta.append({
        "id": row["id"],
        "source": row["source"],
        "source_row_id": row["group"],
        "task_type": row["question"]["type"],
        "norm_sha256": norm_sha256(row),
        "cluster_id": row["cluster_id"],
        "provenance_tier": "execution",
        "raw_sha256": sha(source / "rows.jsonl"),
        "corpus_lineage": [row["domain"]],
        "tags": [],
    })
write_jsonl(intake / "rows.jsonl", [{"id": row["id"]} for row in rows])
write_jsonl(intake / "meta.jsonl", meta)
write_jsonl(intake / "quarantine.jsonl", [])
(out / "protected_hashes.txt").write_text("".join(h + "\n" for h in protected))
(out / "catalog.json").write_text(json.dumps(catalog, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
recipe_copy = out / "recipe.json"
recipe_copy.write_bytes(recipe_path.read_bytes())
inputs = {
    "source_rows_sha256": sha(source / "rows.jsonl"),
    "source_manifest_sha256": sha(source / "manifest.json"),
    "source_prompts_sha256": sha(source / "prompts.jsonl"),
    "source_ledger_sha256": sha(source / "calls.jsonl"),
    "final_verification_sha256": sha(final_verification_path),
    "source_commit": args.source_commit,
    "dedup_manifest_sha256": final_verification["dedup_manifest_sha256"],
    "dedup_corpus_sha256": final_verification["dedup_corpus_sha256"],
    "owner_decision_sha256": sha(policy_path),
    "recipe_sha256": sha(recipe_path),
    "catalog_sha256": sha(out / "catalog.json"),
    "intake_rows_sha256": sha(intake / "rows.jsonl"),
    "intake_meta_sha256": sha(intake / "meta.jsonl"),
    "protected_hashes_sha256": hashlib.sha256("\n".join(protected).encode()).hexdigest(),
    "protected_hash_count": len(protected),
    "reference_file_sha256": reference_hashes,
}
(out / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True) + "\n")

m0 = out / "m0-candidate.json"
m1 = out / "m1-screened.json"
m2 = out / "m2-accepted.json"
m3 = out / "m3-split.json"
prefix = f"{args.batch_id}-registry"
print(run_cli(["validate-recipe", recipe_copy, "--catalog", out / "catalog.json", "--denylist", repo / "data/intake/benchmark_families.json"], prefix + "-validate"))
print(run_cli(["build-batch", "--recipe", recipe_copy, "--catalog", out / "catalog.json", "--batch-id", args.batch_id, "--intake", intake, "--out", m0], prefix + "-build"))
print(run_cli(["screen", m0, "--recipe", recipe_copy, "--protected-hashes", out / "protected_hashes.txt", "--out", m1], prefix + "-screen"))
print(run_cli(["transition", m1, "--to", "accepted", "--all-in-state", "candidate", "--reason", "Independent final verification PASS; deterministic ALCF/source owner admission; real protected-hash screen passed", "--out", m2], prefix + "-accept"))
print(run_cli(["split", m2, "--recipe", recipe_copy, "--catalog", out / "catalog.json", "--out", m3], prefix + "-split"))
print(run_cli(["verify", m0, m1, m2, m3], prefix + "-verify"))
print(run_cli(["check-split", m3, "--catalog", out / "catalog.json", "--protected-hashes", out / "protected_hashes.txt"], prefix + "-check-split"))
print(run_cli(["ci-gate", "--recipe", recipe_copy, "--catalog", out / "catalog.json", "--protected-hashes", out / "protected_hashes.txt", m3], prefix + "-ci-gate"))
final = json.loads(m3.read_text())
assert G.verify_manifest(final) == []
assert G.ci_gate(recipe, catalog, [final], protected) == []
accepted = [r for r in final["rows"] if r["state"] == "accepted"]
assert len(accepted) == len(rows)
result = {
    "verification": "PASS",
    "batch_id": args.batch_id,
    "registry_accepted": len(accepted),
    "accepted_by_type": dict(sorted(__import__("collections").Counter(r["task_type"] for r in accepted).items())),
    "accepted_by_split": dict(sorted(__import__("collections").Counter(r["split"] for r in accepted).items())),
    "candidate_manifest_sha256": json.loads(m0.read_text())["manifest_sha256"],
    "screened_manifest_sha256": json.loads(m1.read_text())["manifest_sha256"],
    "accepted_manifest_sha256": json.loads(m2.read_text())["manifest_sha256"],
    "final_manifest_sha256": final["manifest_sha256"],
    "final_manifest_file_sha256": sha(m3),
    "protected_hash_count": len(protected),
    "screening": final["screening"],
    "ci_gate": "PASS",
    "check_split": "PASS",
    "v2_leakage_gate": "FAIL (unchanged)",
    "scope": "Registry admission for internal training under the existing owner decision. Not independent scientific validation and not redistribution clearance.",
    "inputs": inputs,
}
result_path = out / "admission-verification.json"
result_path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
result["verification_sha256"] = sha(result_path)
print(json.dumps(result, indent=1, sort_keys=True))
