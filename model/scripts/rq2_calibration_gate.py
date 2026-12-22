"""Fail-closed calibration-split provenance and leakage gate (contract v1.0).

Before any post-SFT calibrator is fitted, the calibration split must pass this
gate against every forbidden split (training, model-selection, evaluation/test):

* provenance: calibration rows carry calibration split labels
  (``calibration`` / ``calib`` / ``cal``) and required fields, bound to a
  manifest whose ``leakage_gate`` is ``PASS`` and whose recorded content digest
  matches the split source bytes.  Known quarantined V2 plan hashes and any
  manifest marked ``exploratory: true`` or non-PASS are refused.
* leakage: calibration vs each forbidden split is audited for exact id overlap
  (raw and canonical id), ``state_key`` overlap, normalised-state sha256
  overlap, token-5-gram Jaccard >= 0.80 pairs (with char-5 reported for each
  pair, plus short/non-ASCII token-set/char/sequence fallbacks), and exact
  choice option-text overlap.  Role texts (no/yes/true/false) are exempt, and
  score rubric texts are shared scale vocabulary (reported, not a leakage
  failure); any other shared choice option text fails.
* hygiene: duplicate option texts inside the calibration split are flagged and
  excluded from fit-eligible ids (listed explicitly); malformed or empty items,
  degenerate candidate sets, duplicate ids, missing required tasks or too few
  eligible items fail closed; duplicate option texts use lowercase/whitespace
  normalisation.  The near-duplicate threshold is pinned to the contract 0.8
  (any other value is refused, never allowed to weaken the check); provenance
  always requires manifest ``leakage_gate == "PASS"``
  (``require_gate_pass=False`` is refused), ``required_tasks`` must cover all
  three contract tasks with a pinned coverage floor (callers may raise, never
  lower), eval/test forbidden roles must also cover all three tasks after
  duplicate-option exclusion; every caller must supply the audited
  ``model_selection`` role or explicitly attest
  ``model_selection_absent_attested=True`` (CLI: ``--model-selection-plan`` or
  ``--assert-no-model-selection-split``), and ``assert_gate_passed`` requires
  that explicit attestation again; forbidden roles must have distinct split and
  role/source/split-independent canonical content digests (train cannot serve
  as eval even when relabelled/resent), forbidden roles are also audited
  against each other for id/state/near-duplicate/option overlap, eval/test
  roles reject train or model-selection split labels, and re-hashes/consistency
  checks reject forged or internally contradictory PASS reports.

The gate never fits and never reads forbidden labels beyond audit fields; it
does not mutate inputs.  ``passed`` is true only if every required check is
clean.  Callers must call :func:`assert_gate_passed` with the calibration and
forbidden bundles (it re-audits them and requires the supplied report to match
the re-audit exactly; unkeyed report hashes alone cannot bind eval provenance);
post-calibration refuses any ungated or refused stage.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

GATE_SCHEMA = "krino.calibration_split_gate/1"
CONTRACT_VERSION = "krino.output_semantics/1.0"
POLARITY_MARK = "\nQuestion: "
OPTION_MARK = "\nDoes this option correctly answer the question?"
CALIBRATION_SPLIT_LABELS = frozenset({"calibration", "calib", "cal"})
ROLE_OPTION_TEXTS = frozenset({"no", "yes", "true", "false"})
NEAR_DUP_THRESHOLD = 0.8
PREREG_MIN_ITEMS_PER_TASK = 1
VALID_Q_TYPES = ("noul", "choice", "score")
QUARANTINED_SOURCE_SHAS = frozenset(
    {
        "86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da",
        "cbc3dbda6fa3865a0e25768bf583d03c8a71ada1db897db5c236708631896cb7",
    }
)
WS_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-z0-9]+")
LEVEL_RE = re.compile(r"^(?:Option:\s*)?Level\s+(\d+):")


class CalibrationGateError(ValueError):
    """Raised when the fail-closed calibration split gate refuses a split."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def norm_text(s: Any) -> str:
    return WS_RE.sub(" ", str(s)).strip().lower()


def norm_state_sha(state: str) -> str:
    return sha256_bytes(norm_text(state).encode("utf-8"))


def canonical_id(rid: str) -> str:
    return rid.split(":", 1)[1] if ":" in rid else rid


def normalized_option_texts(texts: Sequence[Any]) -> list[str]:
    """Normalise option texts the same way as leakage option-overlap checks."""
    return [norm_text(t) for t in texts]


def has_duplicate_option_texts(texts: Sequence[Any]) -> bool:
    """True when option texts repeat after case/whitespace normalisation."""
    norm = normalized_option_texts(texts)
    return len(set(norm)) != len(norm)


def split_digest(items: Sequence[Mapping[str, Any]]) -> str:
    """Content digest of one split's items.

    Includes the split label, instructions, source and canonical id as well as
    state/texts/gold/q_type, so relabelling or rewording after the gate changes
    the digest and cannot pass a fit/apply digest check.
    """
    body = []
    for it in sorted(items, key=lambda x: str(x.get("id"))):
        rid = str(it.get("id"))
        body.append(
            {
                "id": rid,
                "canonical_id": canonical_id(rid),
                "state": str(it.get("state")),
                "instr": str(it.get("instr", "")),
                "texts": [str(t) for t in it.get("texts", [])],
                "gold": int(it.get("gold", -1)),
                "q_type": str(it.get("q_type")),
                "source": str(it.get("source", "")),
                "split": str(it.get("split", "")),
                "state_key": it.get("state_key"),
            }
        )
    return sha256_bytes(canonical_json(body).encode("utf-8"))


def canonical_content_digest(items: Sequence[Mapping[str, Any]]) -> str:
    """Role/source/split-independent canonical content digest of a split.

    Excludes split labels, source names/digests and role metadata so identical
    rows relabelled from train to eval (or with a new source sha) keep the same
    digest.  Used for calibration-vs-forbidden and forbidden cross-role checks.
    """
    body = []
    for it in sorted(items, key=lambda x: str(x.get("id"))):
        rid = str(it.get("id"))
        body.append(
            {
                "id": rid,
                "canonical_id": canonical_id(rid),
                "state": str(it.get("state")),
                "instr": str(it.get("instr", "")),
                "texts": [str(t) for t in it.get("texts", [])],
                "gold": int(it.get("gold", -1)),
                "q_type": str(it.get("q_type")),
                "state_key": it.get("state_key"),
            }
        )
    return sha256_bytes(canonical_json(body).encode("utf-8"))


def token5_shingles(state: str) -> set[tuple[str, ...]]:
    toks = TOKEN_RE.findall(norm_text(state))
    return {tuple(toks[i : i + 5]) for i in range(max(0, len(toks) - 4))}


def char5_shingles(text: str) -> set[str]:
    n = norm_text(text)
    return {n[i : i + 5] for i in range(max(0, len(n) - 4))}


def char5_jaccard(a: str, b: str) -> float:
    na, nb = norm_text(a), norm_text(b)
    A = {na[i : i + 5] for i in range(max(0, len(na) - 4))}
    B = {nb[i : i + 5] for i in range(max(0, len(nb) - 4))}
    return len(A & B) / len(A | B) if A | B else 0.0


def _sequence_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(
        None, norm_text(a), norm_text(b), autojunk=False
    ).ratio()


def _prefix_grams(
    grams: set[Any],
    inv: Mapping[Any, Sequence[str]],
    threshold: float,
) -> list[Any]:
    """Exact rare-prefix candidate filter for a Jaccard threshold.

    For a query set A of size ``la``, Jaccard >= t implies an integer overlap
    of at least ``ceil(t * la)``, so a candidate B can miss at most
    ``la - ceil(t * la) <= la - floor(t * la)`` members of A.  Any subset of A
    larger than that miss budget must intersect B at least once.  Choosing the
    lowest-document-frequency subset keeps posting-list work small while
    remaining an exact necessary condition (the caller still computes the
    exact Jaccard for every returned candidate).
    """
    if not grams or not inv:
        return []
    total = len(grams)
    floor_need = math.floor(threshold * total)
    allowed_missing = total - floor_need
    entries: list[tuple[int, Any]] = []
    missing = 0
    for gram in grams:
        ids = inv.get(gram)
        freq = len(ids) if ids else 0
        if freq == 0:
            missing += 1
        entries.append((freq, gram))
    if missing > allowed_missing:
        return []
    entries.sort(key=lambda item: item[0])
    return [gram for _, gram in entries[: min(total, allowed_missing + 1)]]


def _char_candidates(
    ac5: set[str],
    invchar: Mapping[str, Sequence[str]],
    b_clen: Mapping[str, int],
    threshold: float,
) -> set[str]:
    """Candidates whose char-5-gram overlap can reach Jaccard ``threshold``.

    For sets A (this state) and B, Jaccard >= t implies
    ``|A & B| >= t * |A|`` and ``t * |A| <= |B| <= |A| / t``; the rare-prefix
    filter and both necessary length bounds are applied before the exact
    similarity check, so candidate generation stays exact for the char-5 test.
    """
    if not ac5 or not invchar:
        return set()
    la = len(ac5)
    need = threshold * la
    lo = need - 1e-9
    hi = la / threshold + 1e-9 if threshold > 0 else float("inf")
    candidates: set[str] = set()
    for gram in _prefix_grams(ac5, invchar, threshold):
        ids = invchar.get(gram)
        if not ids:
            continue
        for bid in ids:
            lb = b_clen[bid]
            if lb < lo or lb > hi:
                continue
            candidates.add(bid)
    return candidates


def near_duplicate_pairs(
    a_states: Mapping[str, str],
    b_states: Mapping[str, str],
    threshold: float = 0.8,
) -> dict[str, Any]:
    """Near-duplicate state pairs using token-5-grams plus short/non-ASCII fallbacks.

    Token-5-gram Jaccard is the primary test for long ASCII states.  States
    shorter than five tokens or containing non-ASCII text can have no
    token-5-gram shingles, so token-set Jaccard, character-5-gram Jaccard and
    bounded sequence ratio are considered for those states.  Character-5-gram
    candidate indexing is symmetric: a long ASCII calibration state queries
    the non-ASCII/short forbidden index, and a short/non-ASCII calibration
    state queries the all-state forbidden index; both use the prefilter in
    :func:`_char_candidates` so the candidate set is exact for the char-5 test.
    """
    t = float(threshold)
    a_meta: dict[str, tuple[str, list[str], int, set[tuple[str, ...]], set[str], bool]] = {}
    short_tokens: set[str] = set()
    need_full_char_index = False
    for aid, a_text in a_states.items():
        na = norm_text(a_text)
        atoks = TOKEN_RE.findall(na)
        an = len(atoks)
        ash5 = {tuple(atoks[i : i + 5]) for i in range(max(0, an - 4))}
        ac5 = {na[i : i + 5] for i in range(max(0, len(na) - 4))}
        anon = any(ord(ch) > 127 for ch in na)
        a_meta[aid] = (na, atoks, an, ash5, ac5, anon)
        if an < 5:
            short_tokens.update(atoks)
        if an < 5 or anon:
            need_full_char_index = True

    b_info: dict[
        str, tuple[str, list[str], int, set[tuple[str, ...]], set[str], bool]
    ] = {}
    inv5: dict[tuple[str, ...], list[str]] = defaultdict(list)
    invtok: dict[str, list[str]] = defaultdict(list)
    invshorttok: dict[str, list[str]] = defaultdict(list)
    invchar_fb: dict[str, list[str]] = defaultdict(list)
    invchar_all: dict[str, list[str]] = defaultdict(list)
    b_clen: dict[str, int] = {}
    for bid, b_text in b_states.items():
        nb = norm_text(b_text)
        toks = TOKEN_RE.findall(nb)
        n = len(toks)
        sh5 = {tuple(toks[i : i + 5]) for i in range(max(0, n - 4))}
        c5 = {nb[i : i + 5] for i in range(max(0, len(nb) - 4))}
        non_ascii = any(ord(ch) > 127 for ch in nb)
        b_info[bid] = (nb, toks, n, sh5, c5, non_ascii)
        b_clen[bid] = len(c5)
        for g in sh5:
            inv5[g].append(bid)
        if short_tokens:
            for tok in set(toks) & short_tokens:
                invtok[tok].append(bid)
        if n < 5:
            for tok in set(toks):
                invshorttok[tok].append(bid)
        fallback_b = n < 5 or non_ascii
        if fallback_b:
            for g in c5:
                invchar_fb[g].append(bid)
        if need_full_char_index:
            for g in c5:
                invchar_all[g].append(bid)

    hits: list[dict[str, Any]] = []
    max_j = 0.0
    empty_invchar: Mapping[str, Sequence[str]] = {}
    for aid, (na, atoks, an, ash5, ac5, anon_ascii) in a_meta.items():
        candidates: set[str] = set()
        for gram in _prefix_grams(ash5, inv5, t):
            candidates.update(inv5.get(gram, ()))
        if an < 5:
            for tok in set(atoks):
                candidates.update(invtok.get(tok, ()))
        else:
            # A short forbidden state cannot produce token-5-grams; index it by
            # token so a long state still meets it as a candidate.
            for tok in set(atoks):
                candidates.update(invshorttok.get(tok, ()))
        full_char = an < 5 or anon_ascii
        if full_char:
            candidates.update(
                _char_candidates(
                    ac5,
                    invchar_all if need_full_char_index else empty_invchar,
                    b_clen,
                    t,
                )
            )
        else:
            candidates.update(_char_candidates(ac5, invchar_fb, b_clen, t))
        aset = set(atoks)
        for bid in sorted(candidates):
            bnb, btoks, bn, bsh5, bc5, bnon_ascii = b_info[bid]
            if ash5 and bsh5:
                inter5 = len(ash5 & bsh5)
                j5 = inter5 / (len(ash5) + len(bsh5) - inter5)
            else:
                j5 = 0.0
            need_fallback = an < 5 or bn < 5 or anon_ascii or bnon_ascii
            if need_fallback:
                if ac5 and bc5:
                    inter_c = len(ac5 & bc5)
                    cj = inter_c / (len(ac5) + len(bc5) - inter_c)
                else:
                    cj = 0.0
                if (an < 5 or bn < 5) and aset and btoks:
                    bset = set(btoks)
                    tsj = len(aset & bset) / len(aset | bset)
                else:
                    tsj = 0.0
                base = max(j5, cj, tsj)
                seq = 0.0
                # Character sequence ratio is only a bounded short-state
                # fallback; long non-ASCII states use char/token shingles.
                if base < t and len(na) <= 200 and len(bnb) <= 200:
                    seq = _sequence_ratio(na, bnb)
                sim = max(base, seq)
            else:
                cj = 0.0
                tsj = 0.0
                seq = 0.0
                sim = j5
            if sim > max_j:
                max_j = sim
            if sim >= t:
                # Report char-5 overlap accurately for hits even when the
                # primary long-state path used token-5-grams only.
                cj_report = cj
                if not need_fallback and ac5 and bc5:
                    inter_c = len(ac5 & bc5)
                    cj_report = inter_c / (len(ac5) + len(bc5) - inter_c)
                hits.append(
                    {
                        "a": aid,
                        "b": bid,
                        "similarity": round(sim, 4),
                        "token5_jaccard": round(j5, 4),
                        "char5_jaccard": round(cj_report, 4),
                        "token_set_jaccard": round(tsj, 4),
                        "sequence_ratio": round(seq, 4),
                    }
                )
    hits.sort(key=lambda x: (-x["similarity"], x["a"], x["b"]))
    return {
        "threshold": t,
        "n_pairs_ge_thresh": len(hits),
        "max_jaccard": round(max_j, 4),
        "pairs": hits[:50],
    }


def _parse_prompt_text(text: str) -> tuple[str, str]:
    if not text.startswith("State: "):
        raise ValueError(f"not a judgement prompt: {text[:40]!r}")
    head, sep, rest = text[len("State: ") :].rpartition(POLARITY_MARK)
    if not sep:
        raise ValueError(f"prompt has no {POLARITY_MARK!r} marker: {text[:40]!r}")
    instructions = rest.split("\nAnswer:", 1)[0].rstrip("\n")
    return head, instructions


def _option_of(suffix: str) -> str:
    if not suffix.startswith("Option: "):
        raise ValueError(f"option suffix missing prefix: {suffix[:30]!r}")
    return suffix[len("Option: ") :].split(OPTION_MARK, 1)[0]


def parse_plan_bytes(raw: bytes, *, split: str | None = None) -> dict[str, Any]:
    """Torch-free plan parser returning items plus masked/split counts."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    split_field: str | None = None
    masked_by_split: Counter = Counter()
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = str(rec["row_id"])
        field = (
            "internal_split"
            if "internal_split" in rec
            else "split"
            if "split" in rec
            else None
        )
        if field is None:
            raise ValueError(f"plan record {rid!r} carries no split field")
        if split_field is None:
            split_field = field
        elif field != split_field:
            raise ValueError(f"plan mixes {split_field!r} and {field!r} split fields")
        grouped.setdefault(rid, []).append(rec)
        if rid not in order:
            order.append(rid)
    items: list[dict[str, Any]] = []
    available_splits: Counter = Counter()
    masked_total = 0
    for rid in order:
        unsorted = grouped[rid]
        first_seen = unsorted[0]
        rec_split_seen = str(first_seen.get(split_field or "split", "train"))
        if first_seen.get("answerable") is False:
            masked_total += 1
            masked_by_split[rec_split_seen] += 1
            available_splits[rec_split_seen] += 1
            continue
        recs = sorted(unsorted, key=lambda r: r["option_index"])
        first = recs[0]
        rec_split = str(first.get(split_field or "split", "train"))
        available_splits[rec_split] += 1
        if first.get("answerable") is False:
            masked_total += 1
            masked_by_split[rec_split] += 1
            continue
        if split is not None and rec_split != split:
            continue
        q_type = first["q_type"]
        if q_type not in VALID_Q_TYPES:
            raise ValueError(f"row {rid!r} has unknown q_type {q_type!r}")
        if len(recs) == 1 and q_type == "noul":
            state, instr = _parse_prompt_text(first["suffix"])
            texts, gold = ["no", "yes"], 1 if first["label"] == 1 else 0
        else:
            state, instr = _parse_prompt_text(first["prefix"])
            if q_type == "noul":
                gold_recs = [r for r in recs if r["label"] == 1]
                if len(gold_recs) != 1:
                    raise ValueError(f"noul row {rid!r} does not have one gold option")
                role = gold_recs[0].get("polarity") or gold_recs[0].get("option_role")
                if role not in ("true", "false"):
                    raise ValueError(f"noul row {rid!r} lacks polarity marker")
                texts, gold = ["no", "yes"], 1 if role == "true" else 0
            else:
                texts = [_option_of(r["suffix"]) for r in recs]
                golds = [i for i, r in enumerate(recs) if r["label"] == 1]
                if len(golds) != 1:
                    raise ValueError(f"row {rid!r} does not have one gold option")
                gold = golds[0]
        items.append(
            {
                "id": rid,
                "canonical_id": canonical_id(rid),
                "state": state,
                "instr": instr,
                "texts": texts,
                "gold": gold,
                "q_type": q_type,
                "source": str(first.get("source") or rid.split(":", 1)[0]),
                "split": rec_split,
                "state_key": first.get("state_key"),
                "group": first.get("group"),
                "family": first.get("family"),
            }
        )
    return {
        "items": items,
        "split_field": split_field,
        "available_splits": dict(sorted(available_splits.items())),
        "masked_total": masked_total,
        "masked_by_split": dict(sorted(masked_by_split.items())),
    }


def load_plan_bundle(
    path: str | Path,
    *,
    split: str | None,
    name: str | None = None,
    expected_sha256: str | None = None,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    p = Path(path)
    raw = p.read_bytes()
    actual = sha256_bytes(raw)
    label = name or p.name
    if expected_sha256 is not None and actual != expected_sha256:
        raise CalibrationGateError(
            f"plan sha mismatch for {label}: expected {expected_sha256}, got {actual}"
        )
    parsed = parse_plan_bytes(raw, split=split)
    return {
        "name": label,
        "split": split,
        "items": parsed["items"],
        "source": {"sha256": actual, "kind": "plan", "name": p.name},
        "manifest": dict(manifest) if manifest is not None else None,
        "split_sha256": split_digest(parsed["items"]),
        "content_sha256": canonical_content_digest(parsed["items"]),
        "split_field": parsed["split_field"],
        "available_splits": parsed["available_splits"],
        "masked_total": parsed["masked_total"],
        "masked_by_split": parsed["masked_by_split"],
    }


def load_manifest(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validate_item(item: dict[str, Any], role: str, reasons: list[str]) -> bool:
    rid = item.get("id")
    label = f"{role}:{rid!r}"
    ok = True
    for key in ("id", "state", "texts", "gold", "q_type", "source", "split"):
        if key not in item:
            reasons.append(f"{label} missing required field {key!r}")
            ok = False
    if not ok:
        return False
    if not isinstance(item["id"], str) or not item["id"].strip():
        reasons.append(f"{label} has empty id")
        ok = False
    if not isinstance(item["state"], str) or not item["state"].strip():
        reasons.append(f"{label} has empty state")
        ok = False
    texts = item["texts"]
    if (
        not isinstance(texts, list)
        or not texts
        or not all(isinstance(t, str) and t.strip() for t in texts)
    ):
        reasons.append(f"{label} has invalid option texts")
        return False
    if item["q_type"] not in VALID_Q_TYPES:
        reasons.append(f"{label} has unknown q_type {item['q_type']!r}")
        ok = False
    else:
        if item["q_type"] == "noul":
            if list(texts) != ["no", "yes"]:
                reasons.append(f"{label} noul texts must be ['no','yes']")
                ok = False
        elif item["q_type"] == "choice":
            if len(texts) < 2:
                reasons.append(f"{label} choice needs at least 2 options")
                ok = False
        elif item["q_type"] == "score":
            if len(texts) < 2:
                reasons.append(f"{label} score rubric needs at least 2 levels")
                ok = False
            levels: list[int] = []
            for t in texts:
                m = LEVEL_RE.match(str(t).strip())
                if not m:
                    reasons.append(f"{label} score option lacks Level N prefix")
                    ok = False
                    break
                levels.append(int(m.group(1)))
            if ok and sorted(levels) != list(range(len(texts))):
                reasons.append(f"{label} score levels must be contiguous 0..L-1")
                ok = False
    gold = item["gold"]
    if (
        not isinstance(gold, int)
        or isinstance(gold, bool)
        or not (0 <= gold < len(texts))
    ):
        reasons.append(f"{label} gold index out of range")
        ok = False
    return ok


def _option_overlap(
    cal_items: Sequence[dict[str, Any]], other_items: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """Option-text overlap for leakage checks.

    Score option texts are rubric level labels and are expected to be shared by
    their rubric scale across calibration/eval rows, so they are reported
    separately and do not fail the overlap check.  Choice option texts and noul
    role words are checked (noul role words are reported but exempt).
    """
    cal_opts: dict[str, list[str]] = defaultdict(list)
    oth_opts: dict[str, list[str]] = defaultdict(list)
    cal_rubric: dict[str, list[str]] = defaultdict(list)
    oth_rubric: dict[str, list[str]] = defaultdict(list)
    for it in cal_items:
        target = cal_rubric if it.get("q_type") == "score" else cal_opts
        for t in it["texts"]:
            target[norm_text(t)].append(str(it["id"]))
    for it in other_items:
        target = oth_rubric if it.get("q_type") == "score" else oth_opts
        for t in it["texts"]:
            target[norm_text(t)].append(str(it["id"]))
    hits = sorted(set(cal_opts) & set(oth_opts))
    non_role = sorted(x for x in hits if x not in ROLE_OPTION_TEXTS)
    rubric_hits = sorted(set(cal_rubric) & set(oth_rubric))
    return {
        "n": len(hits),
        "examples": hits[:20],
        "non_role_n": len(non_role),
        "non_role_examples": non_role[:20],
        "role_only_n": len(hits) - len(non_role),
        "score_rubric_text_n": len(rubric_hits),
        "score_rubric_examples": rubric_hits[:20],
    }


def _compare_cal_to_other(
    cal_items: Sequence[dict[str, Any]],
    other_items: Sequence[dict[str, Any]],
    near_dup_threshold: float,
) -> dict[str, Any]:
    cal_ids = {str(i["id"]) for i in cal_items}
    oth_ids = {str(i["id"]) for i in other_items}
    id_hits = sorted(cal_ids & oth_ids)
    cal_canon = {canonical_id(str(i["id"])) for i in cal_items}
    oth_canon = {canonical_id(str(i["id"])) for i in other_items}
    canon_hits = sorted(cal_canon & oth_canon)

    cal_sk = {str(i.get("state_key")) for i in cal_items if i.get("state_key")}
    oth_sk = {str(i.get("state_key")) for i in other_items if i.get("state_key")}
    sk_hits = sorted(cal_sk & oth_sk)

    cal_state_sha = {str(i["id"]): norm_state_sha(i["state"]) for i in cal_items}
    oth_state_sha = {str(i["id"]): norm_state_sha(i["state"]) for i in other_items}
    by_hash: dict[str, list[str]] = defaultdict(list)
    for oid, h in oth_state_sha.items():
        by_hash[h].append(oid)
    state_hits: list[list[str]] = []
    for cid, h in cal_state_sha.items():
        state_hits.extend([cid, oid] for oid in by_hash.get(h, ()))
    state_hits.sort()

    cal_states = {str(i["id"]): str(i["state"]) for i in cal_items}
    oth_states = {str(i["id"]): str(i["state"]) for i in other_items}
    near = near_duplicate_pairs(cal_states, oth_states, threshold=near_dup_threshold)
    opts = _option_overlap(cal_items, other_items)
    return {
        "id_overlap": {"n": len(id_hits), "examples": id_hits[:20]},
        "canonical_id_overlap": {"n": len(canon_hits), "examples": canon_hits[:20]},
        "state_key_overlap": {"n": len(sk_hits), "examples": sk_hits[:20]},
        "state_sha256_overlap": {"n": len(state_hits), "examples": state_hits[:20]},
        "option_text_overlap": opts,
        "token_5gram_jaccard": near,
    }


def _forbidden_failures(
    role: str, info: dict[str, Any], subject: str = "calibration"
) -> list[str]:
    reasons: list[str] = []
    for key, label in (
        ("id_overlap", "exact id"),
        ("canonical_id_overlap", "canonical id"),
        ("state_key_overlap", "state_key"),
        ("state_sha256_overlap", "normalised state sha256"),
    ):
        if info[key]["n"]:
            reasons.append(
                f"{subject} vs {role}: {info[key]['n']} {label} overlap(s), examples {info[key]['examples'][:5]}"
            )
    near = info["token_5gram_jaccard"]
    if near["n_pairs_ge_thresh"]:
        reasons.append(
            f"{subject} vs {role}: {near['n_pairs_ge_thresh']} token-5gram near-duplicate pair(s) "
            f">= {near['threshold']}, examples {near['pairs'][:5]}"
        )
    opts = info["option_text_overlap"]
    if opts["non_role_n"]:
        reasons.append(
            f"{subject} vs {role}: {opts['non_role_n']} non-role option-text overlap(s), "
            f"examples {opts['non_role_examples'][:5]}"
        )
    return reasons


def _provenance_reasons(
    cal: Mapping[str, Any], require_gate_pass: bool = True
) -> tuple[list[str], dict[str, Any]]:
    reasons: list[str] = []
    source = cal.get("source") or {}
    sha = source.get("sha256") if isinstance(source, Mapping) else None
    manifest = cal.get("manifest")
    manifest_sha = (
        sha256_bytes(canonical_json(manifest).encode("utf-8"))
        if isinstance(manifest, Mapping)
        else None
    )
    info: dict[str, Any] = {
        "name": cal.get("name"),
        "source_sha256": sha,
        "manifest_sha256": manifest_sha,
        "manifest_leakage_gate": None,
        "manifest_digest_keys": {},
    }
    if not isinstance(sha, str) or len(sha) != 64:
        reasons.append("calibration source sha256 missing or malformed")
    if sha in QUARANTINED_SOURCE_SHAS:
        reasons.append(
            "calibration source is a quarantined V2-derived plan (leakage gate FAIL)"
        )
    if not isinstance(manifest, Mapping):
        reasons.append(
            "calibration manifest required (leakage_gate PASS + content digest)"
        )
        return reasons, info
    gate_val = manifest.get("leakage_gate")
    info["manifest_leakage_gate"] = gate_val
    if manifest.get("exploratory") is True:
        reasons.append("calibration manifest is marked exploratory")
    digest_keys = {
        k: manifest[k]
        for k in ("plan_sha256", "rows_sha256", "sha256")
        if isinstance(manifest.get(k), str)
    }
    info["manifest_digest_keys"] = digest_keys
    if not digest_keys:
        reasons.append("calibration manifest has no bound content digest")
    else:
        for k, v in digest_keys.items():
            if sha is not None and v != sha:
                reasons.append(
                    f"calibration manifest {k} does not match source sha256"
                )
    if not isinstance(gate_val, str) or gate_val != "PASS":
        reasons.append(
            f"calibration manifest leakage_gate must be PASS, got {gate_val!r}"
        )
    if require_gate_pass is not True:
        reasons.append(
            "require_gate_pass=False is refused: provenance gate must always require PASS"
        )
    return reasons, info


def _split_fields(
    items: Sequence[Mapping[str, Any]], role: str, reasons: list[str]
) -> None:
    for item in items:
        split = item.get("split")
        if role == "calibration":
            if split not in CALIBRATION_SPLIT_LABELS:
                reasons.append(
                    f"calibration item {item.get('id')!r} has split {split!r}; "
                    f"expected one of {sorted(CALIBRATION_SPLIT_LABELS)}"
                )
                break
        elif split in CALIBRATION_SPLIT_LABELS:
            reasons.append(
                f"forbidden {role} item {item.get('id')!r} carries calibration split label"
            )
            break
        elif role in ("eval", "test") and split in ("train", "model_selection"):
            reasons.append(
                f"forbidden {role} item {item.get('id')!r} carries {split!r} split "
                "label; an eval/test role cannot be the train/model-selection split"
            )
            break
        elif role == "train" and split in (
            "eval",
            "test",
            "val",
            "dev",
            "model_selection",
        ):
            reasons.append(
                f"forbidden train item {item.get('id')!r} carries {split!r} split label"
            )
            break


def audit_calibration_split(
    cal_bundle: Mapping[str, Any],
    forbidden: Mapping[str, Mapping[str, Any]],
    *,
    near_dup_threshold: float = 0.8,
    min_items_per_task: int = PREREG_MIN_ITEMS_PER_TASK,
    required_tasks: Sequence[str] = VALID_Q_TYPES,
    require_gate_pass: bool = True,
    model_selection_absent_attested: bool = False,
    task_scope: Sequence[str] | None = None,
    scope_reason: str | None = None,
) -> dict[str, Any]:
    """Audit calibration provenance and leakage against forbidden splits.

    The default is the full three-task contract gate.  Pass ``task_scope`` (a
    nonempty subset of ``noul``/``choice``/``score``) plus a non-empty
    ``scope_reason`` for a task-scoped admission audit.  A task-scoped report
    is explicitly marked ``task_scoped`` and cannot be used as the full gate by
    ``assert_gate_passed`` or the post-calibration fit/apply path.  Returns a
    deterministic report with ``passed`` and ``status``; ``assert_gate_passed``
    converts a refusal to an exception for the full contract gate.
    """
    reasons: list[str] = []
    # The near-duplicate threshold is pinned to the contract value 0.80.
    # Raising it (e.g. to 1.0) would disable leakage detection for pairs below
    # the requested value, so any value other than 0.80 is refused and the
    # audit still runs with the pinned threshold.
    try:
        requested_threshold = float(near_dup_threshold)
    except (TypeError, ValueError):
        requested_threshold = float("nan")
    threshold_valid = (
        math.isfinite(requested_threshold)
        and requested_threshold == NEAR_DUP_THRESHOLD
    )
    if not threshold_valid:
        reasons.append(
            f"near_dup_threshold must equal the contract value "
            f"{NEAR_DUP_THRESHOLD}, got {near_dup_threshold!r}"
        )
    effective_threshold = NEAR_DUP_THRESHOLD
    if (
        not isinstance(min_items_per_task, int)
        or isinstance(min_items_per_task, bool)
        or min_items_per_task < PREREG_MIN_ITEMS_PER_TASK
    ):
        reasons.append(
            f"min_items_per_task must be an int >= {PREREG_MIN_ITEMS_PER_TASK} "
            f"(prereg task coverage minimum cannot be lowered), got {min_items_per_task!r}"
        )
        min_items_per_task = PREREG_MIN_ITEMS_PER_TASK
    scoped = task_scope is not None
    scope: tuple[str, ...] = ()
    if scoped:
        if not isinstance(scope_reason, str) or not scope_reason.strip():
            reasons.append("task_scope requires a non-empty scope_reason")
        if not isinstance(task_scope, (list, tuple, set, frozenset)):
            reasons.append("task_scope must be a non-empty sequence of contract tasks")
            scope = ()
        else:
            scope = tuple(map(str, task_scope))
            if not scope or len(set(scope)) != len(scope) or not set(scope) <= set(VALID_Q_TYPES):
                reasons.append(
                    f"task_scope must be a non-empty subset of {list(VALID_Q_TYPES)}, "
                    f"got {task_scope!r}"
                )
                scope = ()
            if set(required_tasks) not in (set(VALID_Q_TYPES), set(scope)):
                reasons.append(
                    "required_tasks must match the full contract or the declared task_scope, "
                    f"got {required_tasks!r}"
                )
        # Effective coverage is the scoped task set, never the full contract.
        required_tasks = scope or tuple(map(str, required_tasks))
    else:
        if not isinstance(required_tasks, (list, tuple, set, frozenset)) or set(
            map(str, required_tasks)
        ) != set(VALID_Q_TYPES):
            reasons.append(
                f"required_tasks must include all contract tasks {list(VALID_Q_TYPES)}, "
                f"got {required_tasks!r}"
            )
            required_tasks = VALID_Q_TYPES
        else:
            required_tasks = tuple(map(str, required_tasks))
    if not isinstance(model_selection_absent_attested, bool):
        reasons.append(
            "model_selection_absent_attested must be a bool, got "
            f"{model_selection_absent_attested!r}"
        )
        model_selection_absent_attested = False
    has_model_selection_role = (
        isinstance(forbidden, Mapping) and "model_selection" in forbidden
    )
    if not has_model_selection_role and model_selection_absent_attested is not True:
        reasons.append(
            "forbidden split role 'model_selection' missing and not explicitly "
            "attested absent (pass model_selection_absent_attested=True or "
            "supply the audited model_selection plan; prereg all-roles audit)"
        )
    model_selection_declaration = (
        "audited_role"
        if has_model_selection_role
        else ("operator_attested_absent" if model_selection_absent_attested else "not_declared")
    )
    if not isinstance(cal_bundle, Mapping):
        reasons.append("calibration bundle missing or not a mapping")
        cal_bundle = {}
    cal = dict(cal_bundle or {})
    cal_items = list(cal.get("items") or [])
    prov_reasons, prov_info = _provenance_reasons(
        cal, require_gate_pass=require_gate_pass
    )
    reasons.extend(prov_reasons)
    if not cal_items:
        reasons.append("calibration split has zero items")
    _split_fields(cal_items, "calibration", reasons)
    seen_ids: set[str] = set()
    seen_canon: set[str] = set()
    duplicate_option_ids: list[str] = []
    for item in cal_items:
        _validate_item(item, "calibration", reasons)
        rid = str(item.get("id"))
        if rid in seen_ids:
            reasons.append(f"calibration duplicate id {rid!r}")
        seen_ids.add(rid)
        cid = canonical_id(rid)
        if cid in seen_canon:
            reasons.append(f"calibration duplicate canonical id {cid!r}")
        seen_canon.add(cid)
        texts = item.get("texts") or []
        if isinstance(texts, list) and has_duplicate_option_texts(texts):
            duplicate_option_ids.append(rid)
    duplicate_option_ids = sorted(set(duplicate_option_ids))
    excluded = set(duplicate_option_ids)
    cal_split_sha = split_digest(cal_items) if cal_items else None
    cal_content_sha = canonical_content_digest(cal_items) if cal_items else None
    eligible = [i for i in cal_items if str(i.get("id")) not in excluded]
    per_task_eligible = dict(Counter(str(i.get("q_type")) for i in eligible))
    per_task_excluded = dict(
        Counter(str(i.get("q_type")) for i in cal_items if str(i.get("id")) in excluded)
    )
    for task in required_tasks:
        if per_task_eligible.get(task, 0) < min_items_per_task:
            reasons.append(
                f"calibration split has {per_task_eligible.get(task, 0)} eligible "
                f"{task} item(s), need at least {min_items_per_task}"
            )

    if "train" not in forbidden:
        reasons.append("forbidden split role 'train' is required")
    if "eval" not in forbidden and "test" not in forbidden:
        reasons.append("forbidden split role 'eval' or 'test' is required")
    forbidden_report: dict[str, Any] = {}
    for role in sorted(forbidden):
        bundle = forbidden[role] or {}
        other_items = list(bundle.get("items") or [])
        local_reasons: list[str] = []
        if not isinstance(bundle, Mapping):
            local_reasons.append(f"forbidden {role}: bundle missing")
        source = bundle.get("source") or {}
        osha = source.get("sha256")
        if not isinstance(osha, str) or len(osha) != 64:
            local_reasons.append(f"forbidden {role}: source sha256 missing or malformed")
        if not other_items:
            local_reasons.append(f"forbidden {role}: split has zero items")
        other_split_sha = split_digest(other_items) if other_items else None
        other_content_sha = canonical_content_digest(other_items) if other_items else None
        if cal_split_sha is not None and other_split_sha == cal_split_sha:
            local_reasons.append(
                f"forbidden {role}: split content digest equals calibration split digest"
            )
        if cal_content_sha is not None and other_content_sha == cal_content_sha:
            local_reasons.append(
                f"forbidden {role}: canonical content digest equals calibration content digest"
            )
        for item in other_items:
            _validate_item(item, f"forbidden:{role}", local_reasons)
        _split_fields(other_items, role, local_reasons)
        other_primary = []
        for it in other_items:
            if not isinstance(it, Mapping):
                continue
            other_texts = it.get("texts")
            if isinstance(other_texts, list) and has_duplicate_option_texts(
                other_texts
            ):
                continue
            other_primary.append(it)
        other_task_eligible = dict(
            Counter(str(it.get("q_type")) for it in other_primary)
        )
        if role in ("eval", "test"):
            for task in required_tasks:
                if other_task_eligible.get(task, 0) < min_items_per_task:
                    local_reasons.append(
                        f"forbidden {role}: eval split has "
                        f"{other_task_eligible.get(task, 0)} eligible {task} item(s), "
                        f"need at least {min_items_per_task} per required task "
                        "(prereg eval coverage)"
                    )
        checks = _compare_cal_to_other(cal_items, other_items, effective_threshold)
        local_reasons.extend(_forbidden_failures(role, checks))
        forbidden_report[role] = {
            "name": bundle.get("name"),
            "source_sha256": osha,
            "same_source_file_as_calibration": bool(
                osha and osha == prov_info.get("source_sha256")
            ),
            "split_sha256": other_split_sha,
            "content_sha256": other_content_sha,
            "n_items": len(other_items),
            "per_task_eligible": other_task_eligible,
            "manifest_leakage_gate": (bundle.get("manifest") or {}).get("leakage_gate")
            if isinstance(bundle.get("manifest"), Mapping)
            else None,
            "checks": checks,
            "passed": not local_reasons,
            "reasons": local_reasons,
        }
        reasons.extend(local_reasons)

    # Forbidden roles must identify distinct held-out splits: train as eval (or
    # any identical split content under two role names) is refused.
    by_split: dict[str, list[str]] = defaultdict(list)
    for role, entry in sorted(forbidden_report.items()):
        sha = entry.get("split_sha256")
        if isinstance(sha, str) and sha:
            by_split[sha].append(role)
    for sha, roles in sorted(by_split.items()):
        if len(roles) > 1:
            msg = (
                f"forbidden roles {sorted(roles)} share identical split content "
                f"digest {sha}; forbidden splits must be distinct"
            )
            reasons.append(msg)
            for role in roles:
                entry = forbidden_report[role]
                if msg not in entry["reasons"]:
                    entry["reasons"].append(msg)
                entry["passed"] = False

    # The same rows relabelled (split/source changed) have a different split
    # digest but identical canonical content; reject that as duplicate roles.
    by_content: dict[str, list[str]] = defaultdict(list)
    for role, entry in sorted(forbidden_report.items()):
        csha = entry.get("content_sha256")
        if isinstance(csha, str) and csha:
            by_content[csha].append(role)
    for csha, roles in sorted(by_content.items()):
        if len(roles) > 1:
            msg = (
                f"forbidden roles {sorted(roles)} share identical canonical content "
                f"digest {csha}; forbidden splits must be distinct held-out content"
            )
            reasons.append(msg)
            for role in roles:
                entry = forbidden_report[role]
                if msg not in entry["reasons"]:
                    entry["reasons"].append(msg)
                entry["passed"] = False

    # Cross-role leakage: forbidden roles (e.g. train and eval) must also be
    # disjoint from each other, not only from calibration.
    forbidden_cross_role: dict[str, Any] = {}
    role_names = sorted(forbidden_report)
    for i, r1 in enumerate(role_names):
        b1 = forbidden.get(r1)
        items1 = list(b1.get("items") or []) if isinstance(b1, Mapping) else []
        for r2 in role_names[i + 1 :]:
            b2 = forbidden.get(r2)
            items2 = list(b2.get("items") or []) if isinstance(b2, Mapping) else []
            checks = _compare_cal_to_other(items1, items2, effective_threshold)
            local = _forbidden_failures(r2, checks, subject=r1)
            key = f"{r1}|{r2}"
            forbidden_cross_role[key] = {
                "roles": [r1, r2],
                "checks": checks,
                "passed": not local,
                "reasons": local,
            }
            reasons.extend(local)

    masked_by_split = cal.get("masked_by_split") or {}
    masked_cal = sum(
        int(masked_by_split.get(label, 0)) for label in CALIBRATION_SPLIT_LABELS
    )
    report: dict[str, Any] = {
        "schema": GATE_SCHEMA,
        "contract_version": CONTRACT_VERSION,
        "status": "PASS" if not reasons else "REFUSED",
        "passed": not reasons,
        "reasons": reasons,
        "policy": {
            "near_dup_threshold": requested_threshold,
            "near_dup_threshold_effective": effective_threshold,
            "near_dup_threshold_required": NEAR_DUP_THRESHOLD,
            "near_dup_threshold_bounds": [NEAR_DUP_THRESHOLD, NEAR_DUP_THRESHOLD],
            "calibration_split_labels": sorted(CALIBRATION_SPLIT_LABELS),
            "role_option_texts_exempt_from_option_overlap_failure": sorted(
                ROLE_OPTION_TEXTS
            ),
            "score_rubric_texts_exempt_from_option_overlap_failure": True,
            "required_forbidden_roles": ["train", "eval|test"],
            "model_selection_required_declaration": True,
            "model_selection_declaration": model_selection_declaration,
            "required_tasks": list(required_tasks),
            "min_items_per_task": min_items_per_task,
            **(
                {
                    "gate_scope": "task_scoped",
                    "task_scope": list(scope),
                    "task_scope_reason": scope_reason,
                    "full_contract_required_tasks": list(VALID_Q_TYPES),
                }
                if scoped
                else {}
            ),
            "min_items_per_task_required": PREREG_MIN_ITEMS_PER_TASK,
            "min_items_per_task_policy": "pinned floor >= prereg minimum; callers may raise, never lower",
            "eval_forbidden_tasks_required": list(required_tasks),
            "duplicate_option_texts": "normalised (lowercase + whitespace collapse), flagged, excluded from fit-eligible ids, listed",
            "duplicate_option_text_normalization": "lowercase + whitespace collapse (norm_text)",
            "manifest_requires_leakage_gate": "PASS",
            "role_source_split_independent_content_digest": True,
            "forbidden_cross_role_checks_required": True,
            "quarantined_source_shas": sorted(QUARANTINED_SOURCE_SHAS),
        },
        "calibration": {
            **prov_info,
            "split_sha256": cal_split_sha,
            "content_sha256": cal_content_sha,
            "split_field": cal.get("split_field"),
            "available_splits": cal.get("available_splits"),
            "n_items": len(cal_items),
            "masked_answerable_false": masked_cal,
            "masked_total_plan": cal.get("masked_total"),
            "duplicate_option_text_ids": duplicate_option_ids,
            "excluded_duplicate_option_ids": duplicate_option_ids,
            "per_task_counts": dict(Counter(str(i.get("q_type")) for i in cal_items)),
            "per_task_eligible": per_task_eligible,
            "per_task_excluded": per_task_excluded,
            "eligible_ids": sorted(str(i["id"]) for i in eligible),
            "n_eligible": len(eligible),
        },
        "forbidden": forbidden_report,
        "forbidden_cross_role": forbidden_cross_role,
    }
    report["report_sha256"] = sha256_bytes(canonical_json(report).encode("utf-8"))
    return report


def verify_report_digest(report: Mapping[str, Any]) -> bool:
    if not isinstance(report, Mapping):
        return False
    recorded = report.get("report_sha256")
    if not isinstance(recorded, str):
        return False
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    return sha256_bytes(canonical_json(body).encode("utf-8")) == recorded


def _is_hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _gate_consistency_reasons(report: Mapping[str, Any]) -> list[str]:
    reasons: list[str] = []
    if report.get("schema") != GATE_SCHEMA:
        reasons.append(
            f"unexpected gate schema {report.get('schema')!r}, need {GATE_SCHEMA!r}"
        )
    if report.get("contract_version") != CONTRACT_VERSION:
        reasons.append(
            f"unexpected contract version {report.get('contract_version')!r}"
        )
    if report.get("passed") is not True or report.get("status") != "PASS":
        reasons.append("gate report status/passed is not PASS")
    if report.get("reasons") != []:
        reasons.append("PASS gate report has non-empty refusal reasons")
    policy = report.get("policy")
    if not isinstance(policy, Mapping):
        reasons.append("gate report policy missing")
        policy = {}
    if policy.get("manifest_requires_leakage_gate") != "PASS":
        reasons.append("gate policy does not require manifest leakage_gate PASS")
    if policy.get("near_dup_threshold_effective") != NEAR_DUP_THRESHOLD:
        reasons.append("gate policy near_dup_threshold_effective is not the pinned 0.8")
    if policy.get("near_dup_threshold") != NEAR_DUP_THRESHOLD:
        reasons.append("gate policy near_dup_threshold is not the pinned 0.8")
    required_tasks = list(policy.get("required_tasks") or [])
    policy_scope = policy.get("task_scope")
    if policy_scope is not None:
        if policy.get("gate_scope") != "task_scoped":
            reasons.append("gate policy task_scope requires gate_scope=task_scoped")
        if policy.get("full_contract_required_tasks") != list(VALID_Q_TYPES):
            reasons.append("gate policy full_contract_required_tasks is invalid")
        if not isinstance(policy.get("task_scope_reason"), str) or not policy.get(
            "task_scope_reason", ""
        ).strip():
            reasons.append("task-scoped gate policy requires scope_reason")
        if not isinstance(policy_scope, (list, tuple)) or not policy_scope:
            reasons.append("task-scoped gate policy task_scope invalid")
            policy_scope = []
        if len(set(map(str, policy_scope))) != len(policy_scope) or not set(
            map(str, policy_scope)
        ) <= set(VALID_Q_TYPES):
            reasons.append("task-scoped gate policy task_scope is not a contract subset")
        if not required_tasks or set(map(str, required_tasks)) != set(
            map(str, policy_scope)
        ):
            reasons.append("task-scoped gate policy required_tasks must equal task_scope")
        required_tasks = list(map(str, policy_scope))
    elif not required_tasks:
        reasons.append("gate policy has no required tasks")
    elif set(map(str, required_tasks)) != set(VALID_Q_TYPES):
        reasons.append(
            f"gate policy required_tasks must cover all contract tasks {list(VALID_Q_TYPES)}"
        )
    if policy.get("model_selection_required_declaration") is not True:
        reasons.append("gate policy does not require model_selection declaration")
    ms_decl = policy.get("model_selection_declaration")
    if ms_decl not in ("audited_role", "operator_attested_absent"):
        reasons.append(
            "gate policy model_selection_declaration missing or invalid"
        )
    # Role presence is checked later against report['forbidden'].
    if policy.get("min_items_per_task_required") != PREREG_MIN_ITEMS_PER_TASK:
        reasons.append(
            "gate policy min_items_per_task_required is not the prereg minimum "
            f"{PREREG_MIN_ITEMS_PER_TASK}"
        )
    min_items = policy.get("min_items_per_task")
    if (
        not isinstance(min_items, int)
        or isinstance(min_items, bool)
        or min_items < PREREG_MIN_ITEMS_PER_TASK
    ):
        reasons.append(
            "gate policy min_items_per_task invalid or below prereg minimum "
            f"{PREREG_MIN_ITEMS_PER_TASK}"
        )
        min_items = PREREG_MIN_ITEMS_PER_TASK
    cal = report.get("calibration")
    if not isinstance(cal, Mapping):
        reasons.append("gate report calibration section missing")
        cal = {}
    if cal.get("manifest_leakage_gate") != "PASS":
        reasons.append("PASS gate report calibration manifest_leakage_gate is not PASS")
    for key in ("source_sha256", "manifest_sha256", "split_sha256", "content_sha256"):
        if not _is_hex64(cal.get(key)):
            reasons.append(f"PASS gate report calibration {key} missing or malformed")
    if cal.get("source_sha256") in QUARANTINED_SOURCE_SHAS:
        reasons.append("PASS gate report calibration source is quarantined")
    eligible = cal.get("eligible_ids")
    excluded = cal.get("excluded_duplicate_option_ids")
    if not isinstance(eligible, list) or not eligible:
        reasons.append("PASS gate report has no eligible ids")
        eligible = []
    if not isinstance(excluded, list):
        reasons.append("PASS gate report excluded duplicate ids missing")
        excluded = []
    if len(set(map(str, eligible))) != len(eligible):
        reasons.append("PASS gate report eligible ids contain duplicates")
    if set(map(str, eligible)) & set(map(str, excluded)):
        reasons.append("PASS gate report eligible and excluded ids overlap")
    if cal.get("n_eligible") != len(eligible):
        reasons.append("PASS gate report n_eligible disagrees with eligible_ids")
    n_items = cal.get("n_items")
    if not isinstance(n_items, int) or n_items != len(eligible) + len(excluded):
        reasons.append("PASS gate report n_items disagrees with eligible+excluded ids")
    if cal.get("duplicate_option_text_ids") != excluded:
        reasons.append("PASS gate report duplicate option id lists disagree")
    per_task = cal.get("per_task_eligible")
    if not isinstance(per_task, Mapping):
        reasons.append("PASS gate report per_task_eligible missing")
        per_task = {}
    for task in required_tasks:
        if not isinstance(per_task.get(task), int) or per_task.get(task, 0) < min_items:
            reasons.append(f"PASS gate report has too few eligible {task} items")
    forbidden = report.get("forbidden")
    if not isinstance(forbidden, Mapping):
        reasons.append("PASS gate report forbidden section missing")
        forbidden = {}
    if "train" not in forbidden:
        reasons.append("PASS gate report lacks forbidden train role")
    if "eval" not in forbidden and "test" not in forbidden:
        reasons.append("PASS gate report lacks forbidden eval/test role")
    if "model_selection" in forbidden:
        if ms_decl != "audited_role":
            reasons.append(
                "PASS gate report has forbidden model_selection role but policy "
                "declaration is not audited_role"
            )
    elif ms_decl != "operator_attested_absent":
        reasons.append(
            "PASS gate report lacks model_selection role without explicit "
            "operator_attested_absent declaration"
        )
    for role in ("eval", "test"):
        if role not in forbidden:
            continue
        entry = forbidden.get(role)
        pte = entry.get("per_task_eligible") if isinstance(entry, Mapping) else None
        if not isinstance(pte, Mapping):
            reasons.append(f"PASS gate report forbidden {role} per_task_eligible missing")
            continue
        for task in required_tasks:
            n = pte.get(task)
            if not isinstance(n, int) or isinstance(n, bool) or n < int(min_items):
                reasons.append(
                    f"PASS gate report forbidden {role} has too few eligible {task} items"
                )
    cal_split_sha = cal.get("split_sha256")
    cal_content_sha = cal.get("content_sha256")
    forbidden_split_roles: dict[str, list[str]] = defaultdict(list)
    forbidden_content_roles: dict[str, list[str]] = defaultdict(list)
    for role, entry in sorted(forbidden.items()):
        if isinstance(entry, Mapping) and isinstance(entry.get("split_sha256"), str):
            forbidden_split_roles[entry["split_sha256"]].append(str(role))
        if isinstance(entry, Mapping) and isinstance(entry.get("content_sha256"), str):
            forbidden_content_roles[entry["content_sha256"]].append(str(role))
    for sha, roles in sorted(forbidden_split_roles.items()):
        if len(roles) > 1:
            reasons.append(
                f"PASS gate report forbidden roles {sorted(roles)} share split digest {sha}"
            )
    for csha, roles in sorted(forbidden_content_roles.items()):
        if len(roles) > 1:
            reasons.append(
                f"PASS gate report forbidden roles {sorted(roles)} share canonical content digest {csha}"
            )
    for role, entry in sorted(forbidden.items()):
        if not isinstance(entry, Mapping):
            reasons.append(f"PASS gate report forbidden {role} entry malformed")
            continue
        if entry.get("passed") is not True or entry.get("reasons") != []:
            reasons.append(f"PASS gate report forbidden {role} did not pass")
        if not _is_hex64(entry.get("source_sha256")):
            reasons.append(f"PASS gate report forbidden {role} source sha malformed")
        if not _is_hex64(entry.get("split_sha256")):
            reasons.append(f"PASS gate report forbidden {role} split sha malformed")
        if not _is_hex64(entry.get("content_sha256")):
            reasons.append(f"PASS gate report forbidden {role} content sha malformed")
        if entry.get("split_sha256") == cal_split_sha:
            reasons.append(
                f"PASS gate report forbidden {role} split digest equals calibration"
            )
        if entry.get("content_sha256") == cal_content_sha:
            reasons.append(
                f"PASS gate report forbidden {role} canonical content digest equals calibration"
            )
        checks = entry.get("checks")
        if not isinstance(checks, Mapping):
            reasons.append(f"PASS gate report forbidden {role} checks missing")
            continue
        for key in (
            "id_overlap",
            "canonical_id_overlap",
            "state_key_overlap",
            "state_sha256_overlap",
        ):
            sub = checks.get(key)
            if not isinstance(sub, Mapping) or sub.get("n") != 0:
                reasons.append(f"PASS gate report forbidden {role} has {key}")
        near = checks.get("token_5gram_jaccard")
        if not isinstance(near, Mapping) or near.get("n_pairs_ge_thresh") != 0:
            reasons.append(f"PASS gate report forbidden {role} has near-duplicate pairs")
        opt = checks.get("option_text_overlap")
        if not isinstance(opt, Mapping) or opt.get("non_role_n") != 0:
            reasons.append(f"PASS gate report forbidden {role} has option-text overlap")
    cross = report.get("forbidden_cross_role")
    if not isinstance(cross, Mapping):
        reasons.append("PASS gate report forbidden_cross_role missing")
        cross = {}
    roles_sorted = sorted(map(str, forbidden))
    expected_cross = {
        f"{r1}|{r2}"
        for i, r1 in enumerate(roles_sorted)
        for r2 in roles_sorted[i + 1 :]
    }
    if set(map(str, cross)) != expected_cross:
        reasons.append("PASS gate report forbidden_cross_role pair set mismatch")
    for key, entry in sorted(cross.items()):
        if not isinstance(entry, Mapping):
            reasons.append(f"PASS gate report cross-role {key} malformed")
            continue
        if entry.get("passed") is not True or entry.get("reasons") != []:
            reasons.append(f"PASS gate report cross-role {key} did not pass")
        checks = entry.get("checks")
        if not isinstance(checks, Mapping):
            reasons.append(f"PASS gate report cross-role {key} checks missing")
            continue
        for ckey in (
            "id_overlap",
            "canonical_id_overlap",
            "state_key_overlap",
            "state_sha256_overlap",
        ):
            sub = checks.get(ckey)
            if not isinstance(sub, Mapping) or sub.get("n") != 0:
                reasons.append(f"PASS gate report cross-role {key} has {ckey}")
        near = checks.get("token_5gram_jaccard")
        if not isinstance(near, Mapping) or near.get("n_pairs_ge_thresh") != 0:
            reasons.append(
                f"PASS gate report cross-role {key} has near-duplicate pairs"
            )
        opt = checks.get("option_text_overlap")
        if not isinstance(opt, Mapping) or opt.get("non_role_n") != 0:
            reasons.append(
                f"PASS gate report cross-role {key} has option-text overlap"
            )
    return reasons


def _assert_report_basic(report: Mapping[str, Any]) -> None:
    if not isinstance(report, Mapping):
        raise CalibrationGateError("calibration gate report missing")
    if not verify_report_digest(report):
        raise CalibrationGateError("calibration gate report digest is missing or invalid")
    consistency = _gate_consistency_reasons(report)
    if consistency:
        raise CalibrationGateError(
            "calibration gate report inconsistent (fail-closed): "
            + "; ".join(consistency)
        )
    if report.get("passed") is not True or report.get("status") != "PASS":
        reasons = report.get("reasons") or ["gate did not pass"]
        raise CalibrationGateError(
            "calibration split refused (fail-closed): " + "; ".join(map(str, reasons))
        )


def assert_gate_passed(
    report: Mapping[str, Any],
    *,
    cal_bundle: Mapping[str, Any] | None = None,
    forbidden: Mapping[str, Mapping[str, Any]] | None = None,
    model_selection_absent_attested: bool = False,
) -> None:
    """Verify internal report consistency and, mandatorily, re-audit bundles.

    A report hash alone is unkeyed; forbidden eval hashes in a rehashed report
    cannot be trusted (review R8).  Callers must supply the calibration and
    forbidden bundles so the full audit is recomputed and must equal the
    supplied report byte-for-byte (canonical JSON), including report_sha256.
    """
    _assert_report_basic(report)
    if cal_bundle is None or forbidden is None:
        raise CalibrationGateError(
            "calibration gate report cannot be verified without cal_bundle and "
            "forbidden bundles (forged eval binding protection)"
        )
    policy = report.get("policy") or {}
    if policy.get("gate_scope") == "task_scoped":
        raise CalibrationGateError(
            "task-scoped gate report cannot satisfy the full calibration gate"
        )
    threshold = policy.get("near_dup_threshold", 0.8)
    min_items = policy.get("min_items_per_task", PREREG_MIN_ITEMS_PER_TASK)
    required_tasks = policy.get("required_tasks") or list(VALID_Q_TYPES)
    recomputed = audit_calibration_split(
        cal_bundle,
        forbidden,
        near_dup_threshold=threshold,
        min_items_per_task=min_items,
        required_tasks=tuple(required_tasks),
        model_selection_absent_attested=model_selection_absent_attested,
    )
    if recomputed.get("passed") is not True:
        raise CalibrationGateError(
            "calibration split re-audit refused (fail-closed): "
            + "; ".join(map(str, recomputed.get("reasons", [])))
        )
    if canonical_json(recomputed) != canonical_json(dict(report)):
        raise CalibrationGateError(
            "calibration gate report does not match re-audit of supplied "
            "calibration/forbidden bundles (forged or stale report)"
        )


def audit_task_scoped_split(
    cal_bundle: Mapping[str, Any],
    forbidden: Mapping[str, Mapping[str, Any]],
    *,
    task_scope: Sequence[str],
    scope_reason: str,
    near_dup_threshold: float = 0.8,
    min_items_per_task: int = PREREG_MIN_ITEMS_PER_TASK,
    model_selection_absent_attested: bool = False,
) -> dict[str, Any]:
    """Genuine task-scoped leakage/provenance gate (e.g. Noul/Choice only).

    This is not the full output-semantics contract gate: the report is marked
    ``task_scoped`` and ``assert_gate_passed``/post-calibration refuse it.  It
    still requires manifest ``leakage_gate: PASS``, model-selection declaration,
    family/near-duplicate/option-leakage checks, and task coverage only for the
    scoped tasks.
    """
    return audit_calibration_split(
        cal_bundle,
        forbidden,
        near_dup_threshold=near_dup_threshold,
        min_items_per_task=min_items_per_task,
        required_tasks=VALID_Q_TYPES,
        require_gate_pass=True,
        model_selection_absent_attested=model_selection_absent_attested,
        task_scope=task_scope,
        scope_reason=scope_reason,
    )


def assert_task_scoped_gate_passed(
    report: Mapping[str, Any],
    *,
    cal_bundle: Mapping[str, Any],
    forbidden: Mapping[str, Mapping[str, Any]],
    task_scope: Sequence[str],
    scope_reason: str,
    model_selection_absent_attested: bool = False,
) -> None:
    """Verify a task-scoped report by digest, scope, and full re-audit."""
    _assert_report_basic(report)
    policy = report.get("policy") or {}
    if policy.get("gate_scope") != "task_scoped":
        raise CalibrationGateError("report is not a task-scoped gate report")
    if tuple(map(str, policy.get("task_scope") or ())) != tuple(map(str, task_scope)):
        raise CalibrationGateError("task-scoped report scope mismatch")
    if policy.get("task_scope_reason") != scope_reason:
        raise CalibrationGateError("task-scoped report scope_reason mismatch")
    recomputed = audit_task_scoped_split(
        cal_bundle,
        forbidden,
        task_scope=task_scope,
        scope_reason=scope_reason,
        near_dup_threshold=policy.get("near_dup_threshold_effective", 0.8),
        min_items_per_task=policy.get("min_items_per_task", PREREG_MIN_ITEMS_PER_TASK),
        model_selection_absent_attested=model_selection_absent_attested,
    )
    if recomputed.get("passed") is not True:
        raise CalibrationGateError(
            "task-scoped split re-audit refused (fail-closed): "
            + "; ".join(map(str, recomputed.get("reasons", [])))
        )
    if canonical_json(recomputed) != canonical_json(dict(report)):
        raise CalibrationGateError(
            "task-scoped gate report does not match re-audit of supplied bundles"
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cal-plan", type=Path, required=True)
    p.add_argument("--cal-manifest", type=Path, required=True)
    p.add_argument("--train-plan", type=Path, required=True)
    p.add_argument("--eval-plan", type=Path, required=True)
    p.add_argument("--model-selection-plan", type=Path, default=None)
    p.add_argument(
        "--assert-no-model-selection-split",
        action="store_true",
        help="explicitly attest that no model-selection split exists to audit",
    )
    p.add_argument("--cal-split", default="calibration")
    p.add_argument("--train-split", default="train")
    p.add_argument("--eval-split", default="val")
    p.add_argument("--model-selection-split", default="model_selection")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--near-dup-threshold", type=float, default=0.8)
    p.add_argument(
        "--min-items-per-task", type=int, default=PREREG_MIN_ITEMS_PER_TASK
    )
    p.add_argument(
        "--task-scope",
        default=None,
        help=(
            "comma-separated task subset for a genuine task-scoped gate, e.g. "
            "noul,choice; requires --scope-reason and never substitutes for the "
            "full contract gate"
        ),
    )
    p.add_argument(
        "--scope-reason",
        default=None,
        help="explicit reason for a task-scoped admission audit",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = _parse_args(argv)
    if a.model_selection_plan is None and not a.assert_no_model_selection_split:
        print(
            json.dumps(
                {
                    "status": "REFUSED",
                    "passed": False,
                    "reasons": [
                        "model-selection split must be declared: pass "
                        "--model-selection-plan or explicitly attest "
                        "--assert-no-model-selection-split (prereg audited roles)"
                    ],
                },
                indent=1,
            )
        )
        return 2

    def _label(path: Path) -> str:
        return f"{path.parent.name}/{path.name}"

    cal_bundle = load_plan_bundle(
        a.cal_plan,
        split=a.cal_split,
        name=_label(a.cal_plan),
        manifest=load_manifest(a.cal_manifest),
    )
    forbidden: dict[str, dict[str, Any]] = {
        "train": load_plan_bundle(
            a.train_plan, split=a.train_split, name=_label(a.train_plan)
        ),
        "eval": load_plan_bundle(
            a.eval_plan, split=a.eval_split, name=_label(a.eval_plan)
        ),
    }
    if a.model_selection_plan is not None:
        forbidden["model_selection"] = load_plan_bundle(
            a.model_selection_plan,
            split=a.model_selection_split,
            name=_label(a.model_selection_plan),
        )
    if a.task_scope is not None:
        if not a.scope_reason or not a.scope_reason.strip():
            print(
                json.dumps(
                    {
                        "status": "REFUSED",
                        "passed": False,
                        "reasons": ["--task-scope requires --scope-reason"],
                    },
                    indent=1,
                )
            )
            return 2
        scope = tuple(
            part.strip() for part in a.task_scope.split(",") if part.strip()
        )
        report = audit_task_scoped_split(
            cal_bundle,
            forbidden,
            task_scope=scope,
            scope_reason=a.scope_reason,
            near_dup_threshold=a.near_dup_threshold,
            min_items_per_task=a.min_items_per_task,
            model_selection_absent_attested=a.assert_no_model_selection_split,
        )
    else:
        report = audit_calibration_split(
            cal_bundle,
            forbidden,
            near_dup_threshold=a.near_dup_threshold,
            min_items_per_task=a.min_items_per_task,
            model_selection_absent_attested=a.assert_no_model_selection_split,
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1, sort_keys=True))
    print(
        json.dumps(
            {
                "status": report["status"],
                "passed": report["passed"],
                "reasons": report["reasons"],
                "report_sha256": report["report_sha256"],
            },
            indent=1,
        )
    )
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
