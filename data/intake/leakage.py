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

import hashlib
import re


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


GRAM_WORDS = 8
GRAM_FAIL = 3  # distinct shared 8-grams at or above this fail (the V2 gate rule)
ADJUDICATION_PATH = Path(__file__).with_name("shingle_adjudications.json")


def grams8(text: str) -> frozenset[int]:
    """Distinct word 8-gram hashes. Counts are distinct, never occurrences.

    V2 root cause 3: the audit summed per-row occurrences ("15", "54") where the
    rule means distinct shared shingles (max 2 against the plans).
    """
    w = re.findall(r"\w+", text.lower())
    return frozenset(
        int.from_bytes(hashlib.blake2b(" ".join(w[i : i + GRAM_WORDS]).encode(), digest_size=8).digest(), "big")
        for i in range(len(w) - GRAM_WORDS + 1)
    )


def load_adjudications(path: Path | None = None) -> list[dict[str, Any]]:
    p = path or ADJUDICATION_PATH
    return json.loads(p.read_text())["entries"] if p.exists() else []


def approved_grams(entries: list[dict[str, Any]]) -> frozenset[int]:
    out: set[int] = set()
    for e in entries:
        if e.get("status") == "approved" and e.get("evidence") and e.get("approved_by"):
            out |= grams8(e["phrase"])
    return frozenset(out)


class ReferenceIndex:
    def __init__(self, adjudications: list[dict[str, Any]] | None = None) -> None:
        self.adjudications = load_adjudications() if adjudications is None else adjudications
        self.approved = approved_grams(self.adjudications)
        self.gram_inv: dict[int, list[int]] = {}
        self.pending: list[dict[str, Any]] = []
        self.flags: list[dict[str, Any]] = []
        self.last_top: tuple[int, str] = (0, "")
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
            for g in grams8(record_text(rec)):
                self.gram_inv.setdefault(g, []).append(idx)
        self.files.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "rows": n})
        return n

    def add_records(self, recs: list[dict[str, Any]], name: str, sha256: str = "") -> int:
        """Add in-memory reference rows, e.g. legacy test/heldout rows of a corpus."""
        n = 0
        for rec in recs:
            if rec.get("state") is None or not isinstance(rec.get("question"), dict):
                continue
            n += 1
            self.content.setdefault(content_key(rec), str(rec.get("id", "")))
            if rec.get("label") is not None:
                self.full.add(norm_sha256(rec))
            sh = shingles(record_text(rec))
            idx = len(self.sets)
            self.sets.append(sh)
            self.recs.append(rec)
            for h in sketch(sh):
                self.inv.setdefault(h, []).append(idx)
            for g in grams8(record_text(rec)):
                self.gram_inv.setdefault(g, []).append(idx)
        self.files.append({"path": name, "sha256": sha256, "rows": n})
        return n

    def protected_hashes(self) -> list[str]:
        return sorted(self.full)

    def gram_overlap(self, rec: dict[str, Any]) -> tuple[int, str, int]:
        """Return ``(distinct_shared, ref_id, waived)`` for the worst reference item.

        Shared 8-grams that sit inside an approved adjudication phrase are
        waived and not counted; ``waived`` reports how many were set aside.
        """
        mine = grams8(record_text(rec))
        per: dict[int, set[int]] = {}
        for g in mine:
            for idx in self.gram_inv.get(g, ()):
                per.setdefault(idx, set()).add(g)
        best = (0, "", 0)
        waived = 0
        top = (0, "")
        for idx, shared in per.items():
            live = shared - self.approved
            waived = max(waived, len(shared) - len(live))
            if len(shared) > top[0]:
                top = (len(shared), self.recs[idx]["id"])
            if len(live) > best[0]:
                best = (len(live), self.recs[idx]["id"], 0)
        self.last_top = top  # worst reference by raw shared count, waived or not
        return best[0], best[1], waived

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
    pending = []
    waived = 0
    for r in kept:
        hit = index.check(r)
        if hit:
            leaked.append((r, f"leakage:{hit[0]}:{hit[1]}"))
            continue
        n, ref, w = index.gram_overlap(r)
        waived += 1 if w else 0
        if index.last_top[0]:
            index.flags.append({"row": r["id"], "ref": index.last_top[1], "score": index.last_top[0], "live": n, "waived": w})
        if n >= GRAM_FAIL:
            leaked.append((r, f"leakage:shingle8:{ref}:{n}"))
        elif n >= 1:
            leaked.append((r, f"leakage:shingle8_unadjudicated:{ref}:{n}"))
            pending.append({"id": r["id"], "ref": ref, "distinct_shared": n})
    index.pending = pending
    index.waived_rows = waived
    return leaked, {"gate": "train_eval_leakage", "passed": True, "quarantined_leaks": len(leaked), "shingle_pending_adjudication": index.pending, "shingle_waived_rows": index.waived_rows, "adjudication_entries": [{"phrase_sha256": hashlib.sha256(e["phrase"].encode()).hexdigest(), "status": e.get("status")} for e in index.adjudications], "references": index.files, "reference_rows": len(index.recs)}


def recheck(survivors: list[dict[str, Any]], index: ReferenceIndex, gate: dict[str, Any]) -> dict[str, Any]:
    """Re-run the match on the rows that will be written; fail if any hit."""
    residual = [r["id"] for r in survivors if index.check(r) or index.gram_overlap(r)[0] >= 1]
    if residual:
        return {**gate, "passed": False, "residual_leaks": residual}
    return {**gate, "residual_leaks": []}
