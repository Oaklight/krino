import json
from data.v3.persistent_admission_worker import (
    corpus_dir_name,
    ensure_dedup_chain,
    merge_verification,
    sha256_file,
)


def test_dedup_chain_is_idempotent_and_verifies_hashes(tmp_path):
    root = tmp_path
    previous = "scale-r6"
    batch = "scale-r7"
    previous_corpus = root / corpus_dir_name(previous)
    previous_corpus.mkdir()
    (previous_corpus / "corpus-a.jsonl").write_text("a\n")
    digest = sha256_file(previous_corpus / "corpus-a.jsonl")
    (root / f"wave3-{previous}-dedup-hashes.json").write_text(json.dumps({"corpus-a.jsonl": digest}))
    previous_rows = root / f"wave3-{previous}-merged" / "rows.jsonl"
    previous_rows.parent.mkdir()
    previous_rows.write_text("row\n")
    dedup_path, corpus_dir, dedup = ensure_dedup_chain(root, batch, previous, previous_rows)
    assert dedup["corpus-a.jsonl"] == digest
    assert dedup[f"wave3-{previous}-rows.jsonl"] == sha256_file(previous_rows)
    assert (corpus_dir / "corpus-a.jsonl").is_symlink()
    first = dedup_path.read_bytes()
    again_path, again_dir, again = ensure_dedup_chain(root, batch, previous, previous_rows)
    assert again_path == dedup_path
    assert again_dir == corpus_dir
    assert again == dedup
    assert dedup_path.read_bytes() == first


def test_merge_verification_reuses_matching_existing_report(tmp_path):
    root = tmp_path
    merged = root / "merged"
    merged.mkdir()
    (merged / "prompts.jsonl").write_text("p\n")
    (merged / "calls.jsonl").write_text("c\n")
    evidence = {
        "prompts_sha256": sha256_file(merged / "prompts.jsonl"),
        "ledger_sha256": sha256_file(merged / "calls.jsonl"),
    }
    (merged / "generation_admission_evidence.json").write_text(json.dumps(evidence))
    path = merge_verification(root, "hs1", merged)
    first = path.read_bytes()
    assert merge_verification(root, "hs1", merged) == path
    assert path.read_bytes() == first
