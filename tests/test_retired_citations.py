"""Lint: canonical research docs must not quote retired numbers or claims.

The ledger and historical notes are exempt. See research/handoff-evidence-ledger.md.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "research" / "handoff-retired-claims.json").read_text())
LEDGER = (ROOT / "research" / "handoff-evidence-ledger.md").read_text()
README = (ROOT / "research" / "README.md").read_text()


def test_canonical_docs_have_no_retired_claims():
    hits = []
    for rel in SPEC["canonical_docs"]:
        text = (ROOT / rel).read_text()
        for item in SPEC["retired"]:
            for m in re.finditer(item["pattern"], text):
                hits.append((rel, item["id"], m.group(0)))
    assert not hits, f"retired claims quoted in canonical docs: {hits}"


def test_retired_patterns_catch_known_strings():
    # The pattern set must fire on the strings it exists to catch.
    samples = {
        "L19": "noul 24/74", "L05": "scored 140/231", "L02": "capacity saturates near 4B",
        "L01": "on the same weights", "L17": "the flip rate is exactly zero",
        "L08": "a 7.8x gain", "L25": "19-benchmark average", "L12": "threshold 0.5187",
        "L20": "noul cc 0.3477",
    }
    for item in SPEC["retired"]:
        assert re.search(item["pattern"], samples[item["id"]]), item["id"]


def test_ledger_marks_retired_ids_do_not_quote():
    for lid in SPEC["required_ledger_ids"]:
        rows = [ln for ln in LEDGER.splitlines() if ln.startswith(f"| {lid} |")]
        assert rows, f"ledger row {lid} missing"
        assert "DO NOT QUOTE" in rows[0], f"{lid} row lacks DO NOT QUOTE"


def test_readme_points_to_ledger_and_flags_superseded():
    head = README[:4000]
    assert "handoff-evidence-ledger.md" in head
    assert "handoff-canonical-status.md" in head
    assert "DO NOT QUOTE" in README
    for name in ("36-reranker-size-ladder.md", "49-judgement-readout-arm.md",
                 "15-option-order-and-count.md", "12-marker-readout-result.md"):
        line = next(ln for ln in README.splitlines() if f"`{name}`" in ln and ln.startswith("|"))
        assert "ledger" in line, f"{name} row has no ledger flag"
