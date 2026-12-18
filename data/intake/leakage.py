"""Train/eval leakage gates against reference (evaluation) files.

Reference files are read-only. Two checks, both fail-closed: exact (content
key or full norm hash) and near-duplicate (word-shingle Jaccard).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from .normalize import content_key, norm_sha256, normalise_text
from .quality import NEAR_DUP_JACCARD, jaccard, record_text, shingles, sketch


def load_reference(path: Path) -> Iterator[dict[str, Any]]:
    """Yield minimal records (state, question, label) from a jsonl or json file.

    Accepts TypedQuestion rows and the JevBench shape (``expected`` as label).
    Rows that cannot be reduced to a state and a question dict are skipped and
    counted by the caller through the returned records only.
    """
    text = Path(path).read_text(encoding="utf-8")
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(x) for x in text.splitlines() if x.strip()]
    for r in rows:
        state = r.get("state", r.get("text"))
        q = r.get("question")
        if state is None or not isinstance(q, dict):
            continue
        yield {
            "id": str(r.get("id", "")),
            "state": normalise_text(state),
            "question": {**q, "instructions": normalise_text(q.get("instructions", ""))},
            "label": r.get("label", r.get("expected")),
        }


class ReferenceIndex:
    def __init__(self) -> None:
        self.content: dict[str, str] = {}
        self.full: set[str] = set()
        self.recs: list[dict[str, Any]] = []
        self.sets: list[frozenset[int]] = []
        self.inv: dict[int, list[int]] = {}
        self.files: list[dict[str, Any]] = []

    def add_file(self, path: Path) -> int:
        n = 0
        raw = Path(path).read_bytes()
        import hashlib

        for rec in load_reference(path):
            n += 1
            self.content.setdefault(content_key(rec), rec["id"])
            if rec["label"] is not None:
                self.full.add(norm_sha256(rec))
            sh = shingles(record_text(rec))
            idx = len(self.sets)
            self.sets.append(sh)
            self.recs.append(rec)
            for h in sketch(sh):
                self.inv.setdefault(h, []).append(idx)
        self.files.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "rows": n})
        return n

    def protected_hashes(self) -> list[str]:
        return sorted(self.full)

    def check(self, rec: dict[str, Any], threshold: float = NEAR_DUP_JACCARD) -> tuple[str, str, float] | None:
        ck = content_key(rec)
        if ck in self.content:
            return "exact_content", self.content[ck], 1.0
        sh = shingles(record_text(rec))
        cand: set[int] = set()
        for h in sketch(sh):
            cand.update(self.inv.get(h, ()))
        best: tuple[str, str, float] | None = None
        for j in cand:
            s = jaccard(self.sets[j], sh)
            if s >= threshold and (best is None or s > best[2]):
                best = ("near_duplicate", self.recs[j]["id"], s)
        return best


def leakage_gate(kept: list[dict[str, Any]], index: ReferenceIndex) -> tuple[list[tuple[dict[str, Any], str]], dict[str, Any]]:
    """Return ``(leaked, gate_result)`` for the kept rows.

    Leaked rows are returned for quarantine; the gate result describes the
    output after removal, so the pipeline re-checks the survivors and flips
    ``passed`` if any remain (see ``recheck``). The gate passes only when zero
    surviving rows match a reference. With no
    reference file loaded the gate fails: absence of a reference is not a pass.
    """
    if not index.files:
        return [], {"gate": "train_eval_leakage", "passed": False, "reason": "no_reference_files_loaded", "references": []}
    leaked = []
    for r in kept:
        hit = index.check(r)
        if hit:
            leaked.append((r, f"leakage:{hit[0]}:{hit[1]}"))
    return leaked, {"gate": "train_eval_leakage", "passed": True, "quarantined_leaks": len(leaked), "references": index.files, "reference_rows": len(index.recs)}


def recheck(survivors: list[dict[str, Any]], index: ReferenceIndex, gate: dict[str, Any]) -> dict[str, Any]:
    """Re-run the match on the rows that will be written; fail if any hit."""
    residual = [r["id"] for r in survivors if index.check(r)]
    if residual:
        return {**gate, "passed": False, "residual_leaks": residual}
    return {**gate, "residual_leaks": []}
