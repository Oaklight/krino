"""The experiment index must point at real files and well-formed archive refs."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "experiments" / "manifest.json"


def _manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_schema_and_unique_ids():
    m = _manifest()
    assert m["schema"] == "krino.experiment_index/1"
    ids = [f["id"] for f in m["families"]]
    assert len(ids) == len(set(ids)) and ids
    for f in m["families"]:
        assert f["status"] and f["reports"] and f["artifacts"] and f["archive_refs"]


def test_every_listed_report_and_artifact_exists():
    missing = []
    for f in _manifest()["families"]:
        for key in ("reports", "artifacts"):
            for p in f[key]:
                if not (ROOT / p).exists():
                    missing.append((f["id"], p))
    assert missing == []


def test_archive_refs_are_branch_at_sha():
    pat = re.compile(r"^[A-Za-z0-9._/-]+@[0-9a-f]{7,40}$")
    bad = [r for f in _manifest()["families"] for r in f["archive_refs"] if not pat.match(r)]
    assert bad == []


def test_paper_evidence_index_is_linked():
    text = (ROOT / "paper" / "evidence-index.md").read_text(encoding="utf-8")
    assert "## 1. Scientific evidence matrix" in text
    assert "V2 leakage gate" in text and "FAIL" in text
    assert "zero-shot" in text.lower() and "p2" in text.lower()
