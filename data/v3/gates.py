"""V3 leakage gates that fix the root causes found in the Canonical V2 audit (research/73, 74).

Each gate returns a reason string (reject/quarantine) or None, and none relaxes silently:

1. ``global_split``      one cluster-hash assignment for every namespace; ``check_global_disjoint``
                         fails if a cluster or content hash sits in two namespaces.
2. ``source_split_gate`` public test/validation/dev rows are protected by source id, not by the
                         legacy ``split`` field; benchmark families come from the recipe denylist.
3. ``ProtectedShingles`` distinct (not occurrence) 8-word shingles per protected item: >= 3 is a
                         hard hit; 1-2 needs a recorded adjudication or the row is quarantined.
4. ``sentinel_gate``     STS-B test rows and any constant-label (source, public-split) group.
5. ``dedup``             exact and near-duplicate indexes; ``enforce`` raises on any residual.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from data.intake.leakage import ReferenceIndex
from data.intake.normalize import content_key, normalise_text
from data.intake.quality import jaccard, record_text, shingles, sketch
from data.v3.matched_gold import benchmark_hit

RECIPE = Path(__file__).with_name("recipe.v3.0.json")
SPLIT_TOKEN = re.compile(r"(?:^|[-_])(test|validation|val|dev)(?:[-_]|$)", re.I)
HARD_SHINGLES = 3
SHINGLE_N = 8
NEAR_DUP = 0.8


class GateFailure(RuntimeError):
    pass


def families() -> list[str]:
    return json.loads(RECIPE.read_text())["benchmark_exclusion"]["denylist_families"]


def canon(row: Mapping[str, Any]) -> dict[str, Any]:
    """Row in the shape the intake index expects, text-normalised the same way for both sides."""
    q = dict(row["question"])
    q["instructions"] = normalise_text(q.get("instructions", ""))
    return {"id": str(row["id"]), "state": normalise_text(row["state"]), "question": q, "label": row.get("label")}


# ----------------------------------------------------------------------------- 2 + 4: source gates

def public_split_token(row_id: str) -> str | None:
    m = SPLIT_TOKEN.search(row_id)
    return m.group(1).lower() if m else None


def source_split_gate(row: Mapping[str, Any], fams: list[str] | None = None) -> str | None:
    """Reason to quarantine a row by source provenance, ignoring the legacy split field."""
    fam = benchmark_hit(str(row["source"]), fams if fams is not None else families())
    if fam:
        return f"benchmark_family:{fam}"
    tok = public_split_token(str(row["id"]))
    if tok and row.get("provenance") != "synthetic" and row["source"] != "synthetic":
        return f"public_eval_split:{tok}"
    return None


def sentinel_gate(row: Mapping[str, Any]) -> str | None:
    """STS-B test rows are placeholders (all 0.0 in the raw source), never real labels."""
    src = re.sub(r"[^a-z0-9]", "", str(row["source"]).lower())
    if src in ("stsb", "stsbenchmark") and public_split_token(str(row["id"])) == "test":
        return "stsb_test_sentinel"
    return None


def constant_label_groups(rows: Iterable[Mapping[str, Any]], min_n: int = 20) -> set[tuple[str, str]]:
    """(source, public-split token) groups whose labels are all identical: a sentinel signature."""
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    count: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        tok = public_split_token(str(r["id"]))
        if tok:
            k = (str(r["source"]), tok)
            seen[k].add(json.dumps(r.get("label"), sort_keys=True))
            count[k] += 1
    return {k for k, v in seen.items() if len(v) == 1 and count[k] >= min_n}


# --------------------------------------------------------------------------- 3: protected shingles

def _h(gram: str) -> int:
    return int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8).digest(), "big")


def grams(text: str, n: int = SHINGLE_N) -> set[int]:
    w = re.findall(r"\w+", text.lower())
    return {_h(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


class ProtectedShingles:
    """Per-item inverted index of hashed 8-word shingles; raw protected text is not retained."""

    def __init__(self, adjudicated: Mapping[str, str] | None = None) -> None:
        self.inv: dict[int, list[int]] = defaultdict(list)
        self.items = 0
        self.adjudicated = {int(k, 16) if isinstance(k, str) else k: v for k, v in (adjudicated or {}).items()}

    def add(self, rec: Mapping[str, Any]) -> None:
        for g in grams(record_text(rec)):
            self.inv[g].append(self.items)
        self.items += 1

    def check(self, rec: Mapping[str, Any]) -> tuple[str, int] | None:
        per_item: dict[int, set[int]] = defaultdict(set)
        for g in grams(record_text(rec)):
            for i in self.inv.get(g, ()):
                per_item[i].add(g)
        if not per_item:
            return None
        worst = max(per_item.values(), key=len)
        n = len(worst)
        if n >= HARD_SHINGLES:
            return "protected_shingle_hard", n
        if all(g in self.adjudicated for g in worst):
            return None
        return "protected_shingle_needs_adjudication", n


# ------------------------------------------------------------------------------- 5: dedup indexes

class CandidateIndex:
    """Incremental exact + near-duplicate index over accepted candidates."""

    def __init__(self, threshold: float = NEAR_DUP) -> None:
        self.t = threshold
        self.keys: dict[str, str] = {}
        self.sets: list[frozenset[int]] = []
        self.ids: list[str] = []
        self.inv: dict[int, list[int]] = defaultdict(list)

    def check(self, rec: Mapping[str, Any]) -> tuple[str, str] | None:
        ck = content_key(dict(rec))
        if ck in self.keys:
            return "exact_duplicate", self.keys[ck]
        sh = shingles(record_text(rec))
        cand: set[int] = set()
        for h in sketch(sh):
            cand.update(self.inv.get(h, ()))
        for j in cand:
            if jaccard(self.sets[j], sh) >= self.t:
                return "near_duplicate", self.ids[j]
        return None

    def add(self, rec: Mapping[str, Any]) -> None:
        self.keys[content_key(dict(rec))] = str(rec["id"])
        sh = shingles(record_text(rec))
        idx = len(self.sets)
        self.sets.append(sh)
        self.ids.append(str(rec["id"]))
        for h in sketch(sh):
            self.inv[h].append(idx)


def load_protected(paths: Mapping[str, Path]) -> tuple[ReferenceIndex, ProtectedShingles, list[dict[str, Any]]]:
    idx, shg, info = ReferenceIndex(), ProtectedShingles(), []
    for name, p in paths.items():
        n = idx.add_file(Path(p))
        from data.intake.leakage import load_reference
        for rec in load_reference(Path(p)):
            shg.add(rec)
        info.append({"name": name, "rows": n, "sha256": idx.files[-1]["sha256"]})
    return idx, shg, info


# ------------------------------------------------------------------------------ 1: global split

def cluster_id(row: Mapping[str, Any]) -> str:
    return "g:" + hashlib.sha256(f"{row['source']}|{row.get('group') or row['id']}".encode()).hexdigest()[:16]


def split_unit(seed: str, cid: str) -> float:
    return int(hashlib.sha256(f"{seed}|{cid}".encode()).hexdigest()[:8], 16) / 2**32


def global_split(cid: str, seed: str, eval_fraction: float) -> str:
    """One namespace decision per cluster; the legacy split field is never consulted."""
    return "eval" if split_unit(seed, cid) < eval_fraction else "train"


def check_global_disjoint(rows: Iterable[Mapping[str, Any]]) -> list[str]:
    errs: list[str] = []
    by_cluster: dict[str, set[str]] = defaultdict(set)
    by_content: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_cluster[r["cluster_id"]].add(r["split"])
        by_content[r["content_sha256"]].add(r["split"])
    errs += [f"cluster {c} spans {sorted(s)}" for c, s in by_cluster.items() if len(s) > 1]
    errs += [f"content {h[:12]} spans {sorted(s)}" for h, s in by_content.items() if len(s) > 1]
    return errs


def enforce(report: Mapping[str, Any]) -> None:
    if not report.get("passed"):
        raise GateFailure(json.dumps({k: report[k] for k in report if k != "details"}, default=str)[:800])
