"""PII screen, exact duplicates, near-duplicate clusters, structural checks.

Near-duplicate candidates use word-shingle sets with a bottom-k sketch for
candidate generation and exact Jaccard for verification. Clusters are
union-find components over verified pairs.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

from .normalize import content_key, norm_sha256, normalise_text

SHINGLE_WORDS = 5
SKETCH_K = 16
NEAR_DUP_JACCARD = 0.8

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[ -.])?\(?\d{3}\)?[ -.]\d{3}[ -.]\d{4}(?!\d)")
_SSN = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_IPV4 = re.compile(r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d)")
_SECRET = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|hf_[A-Za-z0-9]{30,})\b")


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def pii_flags(text: str) -> list[str]:
    """Return sorted PII kinds found in ``text``. Detection only, no redaction."""
    flags = set()
    if _EMAIL.search(text):
        flags.add("email")
    if _SSN.search(text):
        flags.add("ssn")
    if _PHONE.search(text):
        flags.add("phone")
    if _IPV4.search(text):
        flags.add("ipv4")
    if _SECRET.search(text):
        flags.add("secret")
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            flags.add("card")
    return sorted(flags)


def record_text(rec: dict[str, Any], normalised: bool = True) -> str:
    q = rec["question"]
    crit = q.get("criteria")
    fix = normalise_text if normalised else str
    parts = [fix(rec["state"]), fix(q.get("instructions", ""))]
    if isinstance(crit, dict):
        parts += [str(v) for v in crit.values()]
    elif isinstance(crit, list):
        parts += [str(v) for v in crit]
    return "\n".join(parts)


def structural_problems(rec: dict[str, Any]) -> list[str]:
    q = rec["question"]
    out = []
    if q.get("type") == "choice":
        crit = q.get("criteria") or {}
        if len(crit) < 2:
            out.append("fewer_than_two_options")
        if len({v for v in crit.values()}) != len(crit):
            out.append("duplicate_option_text")
        if rec["label"] not in crit:
            out.append("gold_not_in_options")
        if any(not str(v).strip() for v in crit.values()):
            out.append("empty_option")
    elif q.get("type") == "score":
        crit = q.get("criteria") or []
        if len(crit) < 2:
            out.append("fewer_than_two_levels")
    return out


def shingles(text: str, n: int = SHINGLE_WORDS) -> frozenset[int]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        grams = [" ".join(words)] if words else []
    else:
        grams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    return frozenset(int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") for g in grams)


def jaccard(a: frozenset[int], b: frozenset[int]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def sketch(sh: frozenset[int], k: int = SKETCH_K) -> list[int]:
    return sorted(sh)[:k]


class _UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_duplicate_pairs(texts: list[str], threshold: float = NEAR_DUP_JACCARD) -> list[tuple[int, int, float]]:
    sets = [shingles(t) for t in texts]
    index: dict[int, list[int]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    pairs = []
    for i, sh in enumerate(sets):
        cand: set[int] = set()
        for h in sketch(sh):
            cand.update(index[h])
        for j in sorted(cand):
            if (j, i) in seen:
                continue
            seen.add((j, i))
            s = jaccard(sets[j], sh)
            if s >= threshold:
                pairs.append((j, i, s))
        for h in sketch(sh):
            index[h].append(i)
    return pairs


def screen(recs: list[dict[str, Any]], near_threshold: float = NEAR_DUP_JACCARD):
    """Return ``(kept, quarantined, clusters)``.

    ``quarantined`` is a list of ``(record, reason)``. ``clusters`` maps record
    id to a cluster id for every record in a near-duplicate component of size
    two or more, kept or not. The first record of a component is kept.
    """
    quarantined: list[tuple[dict[str, Any], str]] = []
    alive: list[dict[str, Any]] = []
    for r in recs:
        probs = structural_problems(r)
        if probs:
            quarantined.append((r, "structural:" + ",".join(probs)))
            continue
        flags = pii_flags(record_text(r))
        if flags:
            quarantined.append((r, "pii:" + ",".join(flags)))
            continue
        alive.append(r)

    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in alive:
        by_key[content_key(r)].append(r)
    conflict_ids = {r["id"] for g in by_key.values() if len({str(x["label"]) for x in g}) > 1 for r in g}
    deduped: list[dict[str, Any]] = []
    seen_full: set[str] = set()
    for r in alive:
        if r["id"] in conflict_ids:
            quarantined.append((r, "label_conflict"))
            continue
        h = norm_sha256(r)
        if h in seen_full:
            quarantined.append((r, "exact_duplicate"))
            continue
        seen_full.add(h)
        deduped.append(r)

    pairs = near_duplicate_pairs([record_text(r) for r in deduped], near_threshold)
    uf = _UF(len(deduped))
    for a, b, _ in pairs:
        uf.union(a, b)
    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(len(deduped)):
        comps[uf.find(i)].append(i)
    clusters: dict[str, str] = {}
    kept: list[dict[str, Any]] = []
    for root, members in sorted(comps.items()):
        if len(members) > 1:
            cid = "cl-" + hashlib.sha256(deduped[root]["id"].encode()).hexdigest()[:10]
            for m in members:
                clusters[deduped[m]["id"]] = cid
        kept.append(deduped[members[0]])
        for m in members[1:]:
            quarantined.append((deduped[m], "near_duplicate"))
    kept.sort(key=lambda r: r["id"])
    return kept, quarantined, clusters


SENTINEL_SPLIT = re.compile(r"(^|[^a-z])(test|hidden|blind)([^a-z]|$)")
SENTINEL_MIN_ROWS = 20
SENTINEL_MODAL_SHARE = 0.9
_STSB_TEST = re.compile(r"stsb.*test", re.IGNORECASE)


def sentinel_screen(recs: list[dict[str, Any]]):
    """Quarantine placeholder labels on hidden-label test splits.

    V2 root cause 4: STS-B ``test`` rows carry a constant 0.0 because the
    public test labels are hidden. A score or noul group is a sentinel when its
    raw split name says test/hidden/blind and one label value covers at least
    90% of at least 20 rows. Any ``stsb`` test-prefixed score row with label 0
    is a sentinel regardless of group size.

    Returns ``(kept, quarantined)`` where ``quarantined`` is ``(record, reason)``.
    """
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        groups[(r["source"], str(r.get("_source_split") or "").lower())].append(r)
    bad: set[str] = set()
    for (_, split), rows in groups.items():
        if not split or not SENTINEL_SPLIT.search(split) or len(rows) < SENTINEL_MIN_ROWS:
            continue
        counts: dict[str, int] = defaultdict(int)
        for r in rows:
            counts[str(r["label"])] += 1
        if max(counts.values()) / len(rows) >= SENTINEL_MODAL_SHARE:
            bad.update(r["id"] for r in rows)
    kept, quarantined = [], []
    for r in recs:
        ident = f"{r['source']} {r.get('_raw_id') or ''} {r.get('_source_split') or ''}"
        stsb_zero = r["question"].get("type") == "score" and float(r["label"]) == 0.0 and _STSB_TEST.search(ident)
        if r["id"] in bad or stsb_zero:
            quarantined.append((r, "hidden_label_sentinel"))
        else:
            kept.append(r)
    return kept, quarantined
