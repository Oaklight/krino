"""Audit a clean V2 salvage run against a provisional run.

The clean run must use the license verdicts as evidence (no --assume-generator-terms).
This records that V2 FAIL is unchanged and that every row the provisional run admitted
only because of an assumed generator-terms verdict is pending in the clean ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path) -> dict[str, dict]:
    return {r["old_id"]: r for r in map(json.loads, p.read_text().splitlines())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clean-dir", type=Path, required=True)
    ap.add_argument("--provisional-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    clean = load(a.clean_dir / "ledger.jsonl")
    prov = load(a.provisional_dir / "ledger.jsonl")
    cm = json.loads((a.clean_dir / "manifest.json").read_text())
    pm = json.loads((a.provisional_dir / "manifest.json").read_text())
    assert cm.get("provisional_assumption") is None
    assert cm["v2_status"] == "FAIL (unchanged)" and pm["v2_status"] == "FAIL (unchanged)"
    assert cm["v2_corpus_sha256"] == pm["v2_corpus_sha256"]
    prov_eligible = {k for k, r in prov.items() if r["state"] == "eligible"}
    clean_status = Counter(clean[k]["state"] for k in prov_eligible)
    clean_reasons = Counter(clean[k]["reason"] for k in prov_eligible)
    other = {k for k, r in prov.items() if r["state"] != "eligible"}
    mismatch = [k for k in other if clean[k]["state"] != prov[k]["state"] or clean[k]["reason"] != prov[k]["reason"]]
    out = {
        "schema": "krino.v3.clean_salvage_audit/v1",
        "v2_status": cm["v2_status"],
        "v2_corpus_sha256": cm["v2_corpus_sha256"],
        "clean": {"eligible": cm["eligible"], "eligible_pending_license": cm["eligible_pending_license"],
                  "batch_written": cm["batch_written"], "accepted": cm["accepted"],
                  "manifest_sha256": sha(a.clean_dir / "manifest.json"), "ledger_sha256": sha(a.clean_dir / "ledger.jsonl")},
        "provisional": {"eligible": pm["eligible"], "eligible_pending_license": pm["eligible_pending_license"],
                        "provisional_assumption": pm["provisional_assumption"], "accepted": pm["accepted"],
                        "manifest_sha256": sha(a.provisional_dir / "manifest.json"), "ledger_sha256": sha(a.provisional_dir / "ledger.jsonl")},
        "provisional_eligible_rows": len(prov_eligible),
        "provisional_eligible_under_clean_policy": dict(clean_status),
        "provisional_eligible_clean_reasons": dict(clean_reasons),
        "non_eligible_mismatch_rows": len(mismatch),
        "unchanged_pending_rows": sum(1 for r in clean.values() if r["state"] == "eligible_pending_license") - len(prov_eligible),
    }
    assert out["provisional_eligible_under_clean_policy"] == {"eligible_pending_license": len(prov_eligible)}
    assert set(out["provisional_eligible_clean_reasons"]) == {"license_unresolved:_generator_terms"}
    assert len(mismatch) == 0
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
