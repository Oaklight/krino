"""Programmatic, deterministic shuffling of choice options after generation.

Why this exists.  The generator bake-off (``research/71``) found that no generator
placed the gold option in position ``d`` (0 of the verified choice items) and that
``ergo`` favours ``b`` (p = 0.002).  A model trained on rows built that way learns
the position prior.  This module removes it: the options of every choice row are
re-ordered by a seeded program, and everything that points at an option is remapped
in the same step.

Contract
--------
* **Only ``question.type == "choice"`` rows are touched.**  Noul and score rows are
  returned unchanged (score criteria are ordered levels, so they must never move).
* **The output does not depend on the input order.**  Options are first put in a
  canonical order (a seeded hash of the option text), then re-arranged.  What the
  generator did with order, including a habit of putting the gold first, cannot
  survive into the output.
* **Deterministic per row.**  The row seed is ``sha256(master_seed | row id)``.  A row
  shuffled alone gives the same result as the same row shuffled in a batch (in
  ``uniform`` mode).  In ``balanced`` mode the *target gold position* comes from a
  block-randomised schedule over the batch, so it is reproducible for the same row
  set and master seed and exactly balanced (counts differ by at most 1 per option
  count).  Given the target, the other options are in uniform random order.
* **Everything is remapped together.**  Positional ids (``a b c d``, ``option_0``…,
  ``1``…) are re-issued by new position, so the id carries no information about the
  old order; the label follows the gold text.  Semantic ids (anything else, such as
  an intent name) stay attached to their text and only the order changes; the label
  is unchanged.  ``teacher_probs`` keyed by option id, or given as a position list,
  is remapped with the same permutation.
* **Provenance.**  The row gains a ``shuffle`` block with the master seed, row seed,
  mode, id scheme, original order, permuted order, the permutation, gold index
  before and after, the id map and a hash of the original criteria.  The block is
  enough to restore the original row exactly (:func:`unshuffle_row`).
* **Order-dependent rows are refused**, not shuffled: an option such as "none of the
  above" or an instruction that names "option b" stops making sense once the order
  changes.

Stdlib only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

VERSION = 1
MODES = ("uniform", "balanced")

_LETTERS = "abcdefghijklmnopqrstuvwxyz"


class ShuffleError(ValueError):
    """The row cannot be shuffled, or a shuffle invariant failed."""


class OrderDependent(ShuffleError):
    """The row's text refers to option order, so shuffling would change its meaning."""


# ----------------------------------------------------------------------------- seeds


def row_seed(master_seed: int | str, row_id: str) -> int:
    """Deterministic 64-bit seed for one row."""
    digest = hashlib.sha256(f"optshuffle-v{VERSION}|{master_seed}|{row_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _canon_key(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}|{text}".encode()).hexdigest()


def criteria_sha256(criteria: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(list(criteria.items()), ensure_ascii=False).encode()).hexdigest()


# --------------------------------------------------------------------------- id scheme


def detect_scheme(ids: list[str]) -> str:
    """``letters`` / ``option_n`` / ``numbers`` when the ids are positional, else ``semantic``."""
    n = len(ids)
    s = set(ids)
    if s == set(_LETTERS[:n]):
        return "letters"
    if s == {f"option_{i}" for i in range(n)}:
        return "option_n"
    if s == {str(i + 1) for i in range(n)}:
        return "numbers"
    return "semantic"


def canonical_ids(scheme: str, n: int) -> list[str]:
    if scheme == "letters":
        return list(_LETTERS[:n])
    if scheme == "option_n":
        return [f"option_{i}" for i in range(n)]
    if scheme == "numbers":
        return [str(i + 1) for i in range(n)]
    raise ShuffleError(f"no canonical ids for scheme {scheme!r}")


# ------------------------------------------------------------- order-dependence guard

_OPTION_DEPENDENT = re.compile(
    r"\b(all|none|both|neither|any)\s+of\s+(the\s+)?(above|these|those|them|options|choices)\b"
    r"|\b(a|b|c|d|1|2|3|4)\s+(and|or)\s+(b|c|d|2|3|4)\b(?=\s*(only|both|are|is|$|[.,;]))"
    r"|\b(above|below)\s+(options?|choices?|answers?)\b",
    re.I,
)
_INSTRUCTION_DEPENDENT = re.compile(
    r"\b(option|choice|answer)s?\s+\(?([a-j]|\d)\)?(?![a-z0-9])"
    r"|\b(first|second|third|fourth|last|previous|preceding|above)\s+(option|choice|answer)s?\b"
    r"|\bin\s+the\s+order\s+(given|listed|shown)\b",
    re.I,
)


def order_dependent_reason(row: dict[str, Any]) -> str | None:
    """Why this row's meaning depends on option order, or ``None``."""
    q = row.get("question", {})
    if _INSTRUCTION_DEPENDENT.search(str(q.get("instructions", ""))):
        return "instructions refer to option position"
    for text in (q.get("criteria") or {}).values():
        if _OPTION_DEPENDENT.search(str(text)):
            return "an option refers to other options"
    return None


# -------------------------------------------------------------------- core arrangement


def arrange(texts: list[str], gold_index: int | None, seed: int, target: int | None) -> list[int]:
    """Return ``perm`` with ``perm[new_position] = old_index``.

    Independent of the order of ``texts``: the options are canonicalised by a seeded
    hash first.  ``target`` is the new position of the gold option; ``None`` draws it
    uniformly.  Without a gold option the whole arrangement is uniform.
    """
    n = len(texts)
    if len(set(texts)) != n:
        raise ShuffleError("duplicate option texts")
    rng = random.Random(seed)
    canon = sorted(range(n), key=lambda i: _canon_key(seed, texts[i]))
    if gold_index is None:
        rng.shuffle(canon)
        return canon
    others = [i for i in canon if i != gold_index]
    rng.shuffle(others)
    pos = rng.randrange(n) if target is None else target
    if not 0 <= pos < n:
        raise ShuffleError(f"target position {pos} out of range for {n} options")
    return others[:pos] + [gold_index] + others[pos:]


def _is_choice(row: dict[str, Any]) -> bool:
    q = row.get("question")
    return isinstance(q, dict) and q.get("type") == "choice" and isinstance(q.get("criteria"), dict)


def _remap_probs(probs: Any, id_map: dict[str, str], perm: list[int]) -> Any:
    """Remap one teacher distribution; keyed by option id, or a position list."""
    if isinstance(probs, list):
        if len(probs) != len(perm):
            raise ShuffleError("teacher probability list length differs from option count")
        return [probs[old] for old in perm]
    if isinstance(probs, dict):
        if probs and all(isinstance(v, dict) or isinstance(v, list) for v in probs.values()):
            return {name: _remap_probs(v, id_map, perm) for name, v in probs.items()}  # namespaced
        unknown = set(probs) - set(id_map)
        if unknown:
            raise ShuffleError(f"teacher probabilities name unknown options: {sorted(unknown)}")
        return {id_map[k]: v for k, v in probs.items()}
    return probs


def shuffle_choice_row(
    row: dict[str, Any],
    master_seed: int | str,
    *,
    target: int | None = None,
    mode: str = "uniform",
) -> dict[str, Any]:
    """Return a shuffled deep copy of one choice row, with provenance.

    Args:
        row: A typed-question dict.  Non-choice rows are returned as an unchanged copy.
        master_seed: Run-level seed; recorded in the provenance.
        target: New position (0-based) of the gold option.  ``None`` draws it uniformly
            from the row seed.  :func:`shuffle_choice_rows` fills this in for ``balanced`` mode.
        mode: Recorded in the provenance (``uniform`` or ``balanced``).

    Raises:
        ShuffleError: On a malformed row, an already shuffled row, duplicate option
            texts, a gold label that names no option while the row claims one.
        OrderDependent: If the text refers to option order.
    """
    if mode not in MODES:
        raise ShuffleError(f"unknown mode {mode!r}")
    if not _is_choice(row):
        return copy.deepcopy(row)
    if "shuffle" in row:
        raise ShuffleError("row already shuffled; refusing to shuffle twice")
    reason = order_dependent_reason(row)
    if reason:
        raise OrderDependent(reason)
    rid = str(row.get("id", ""))
    if not rid:
        raise ShuffleError("row has no id; the row seed needs one")
    criteria: dict[str, str] = row["question"]["criteria"]
    ids = list(criteria)
    texts = [str(criteria[i]) for i in ids]
    n = len(ids)
    if n < 2:
        raise ShuffleError("fewer than two options")
    scheme = detect_scheme(ids)
    label = row.get("label")
    gold_index = ids.index(label) if isinstance(label, str) and label in criteria else None
    seed = row_seed(master_seed, rid)
    perm = arrange(texts, gold_index, seed, target)

    new_texts = [texts[old] for old in perm]
    if scheme == "semantic":
        new_ids = [ids[old] for old in perm]
        id_map = {i: i for i in ids}
    else:
        new_ids = canonical_ids(scheme, n)
        id_map = {ids[old]: new_ids[new] for new, old in enumerate(perm)}
    out = copy.deepcopy(row)
    out["question"]["criteria"] = dict(zip(new_ids, new_texts))
    remapped = ["criteria"]
    if gold_index is not None:
        out["label"] = id_map[label]
        remapped.append("label")
    if "teacher_probs" in out and out["teacher_probs"] is not None:
        out["teacher_probs"] = _remap_probs(out["teacher_probs"], id_map, perm)
        remapped.append("teacher_probs")
    out["shuffle"] = {
        "version": VERSION,
        "master_seed": master_seed,
        "row_seed": seed,
        "mode": mode,
        "scheme": scheme,
        "n_options": n,
        "original_order": ids,
        "permuted_order": [ids[old] for old in perm],
        "permutation": perm,
        "id_map": id_map,
        "gold_index_before": gold_index,
        "gold_index_after": None if gold_index is None else perm.index(gold_index),
        "label_before": label,
        "label_after": out["label"],
        "criteria_sha256_before": criteria_sha256(criteria),
        "remapped": remapped,
    }
    check_row_shuffle(out)
    return out


# --------------------------------------------------------------------- inverse + checks


def unshuffle_row(row: dict[str, Any]) -> dict[str, Any]:
    """Restore the pre-shuffle row from its provenance block.  Exact inverse."""
    prov = row.get("shuffle")
    if not prov:
        raise ShuffleError("row carries no shuffle provenance")
    perm: list[int] = prov["permutation"]
    inv = {new: old for new, old in enumerate(perm)}
    crit = row["question"]["criteria"]
    new_ids, new_texts = list(crit), list(crit.values())
    old_ids = prov["original_order"]
    old_texts: list[str | None] = [None] * len(perm)
    for new, old in inv.items():
        old_texts[old] = new_texts[new]
    out = copy.deepcopy(row)
    del out["shuffle"]
    out["question"]["criteria"] = dict(zip(old_ids, old_texts))
    if prov["gold_index_before"] is not None:
        out["label"] = prov["label_before"]
    if "teacher_probs" in prov["remapped"]:
        rev = {v: k for k, v in prov["id_map"].items()}
        back = [0] * len(perm)
        for new, old in inv.items():
            back[old] = new
        out["teacher_probs"] = _remap_probs(row["teacher_probs"], rev, back)
    return out


def check_row_shuffle(row: dict[str, Any]) -> None:
    """Assert every invariant of a shuffled row; raise :class:`ShuffleError` otherwise."""
    prov = row.get("shuffle")
    if not prov:
        raise ShuffleError("no shuffle provenance")
    crit = row["question"]["criteria"]
    n = prov["n_options"]
    perm = prov["permutation"]

    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise ShuffleError(msg)

    need(len(crit) == n == len(perm), "option count mismatch")
    need(sorted(perm) == list(range(n)), "permutation is not a bijection")
    need(sorted(prov["original_order"]) == sorted(prov["permuted_order"]), "id sets differ")
    need(prov["permuted_order"] == [prov["original_order"][old] for old in perm], "permuted order does not follow the permutation")
    need(len(set(crit.values())) == n, "duplicate option texts after shuffle")
    if prov["scheme"] == "semantic":
        need(list(crit) == prov["permuted_order"], "semantic ids moved away from their text")
    else:
        need(list(crit) == canonical_ids(prov["scheme"], n), "positional ids are not canonical")
    restored = unshuffle_row(row)
    need(criteria_sha256(restored["question"]["criteria"]) == prov["criteria_sha256_before"], "criteria hash differs after inverse")
    gi = prov["gold_index_before"]
    if gi is None:
        need(row.get("label") == prov["label_before"], "label changed on a row without a gold option")
    else:
        old_text = restored["question"]["criteria"][prov["label_before"]]
        need(crit.get(row["label"]) == old_text, "label no longer points at the gold text")
        need(list(crit).index(row["label"]) == prov["gold_index_after"], "gold index mismatch")


# ------------------------------------------------------------------------- batch API


def balanced_targets(rows: list[dict[str, Any]], master_seed: int | str) -> dict[str, int]:
    """Exactly balanced gold positions: block-randomised per option count.

    Rows are ordered by a seeded hash of their id and dealt shuffled blocks of
    ``range(n)``.  For each option count the per-position counts differ by at most 1.
    """
    groups: dict[int, list[str]] = defaultdict(list)
    for r in rows:
        crit = r["question"]["criteria"]
        label = r.get("label")
        if isinstance(label, str) and label in crit:
            groups[len(crit)].append(str(r["id"]))
    targets: dict[str, int] = {}
    for n, ids in sorted(groups.items()):
        ids.sort(key=lambda i: hashlib.sha256(f"optshuffle-order|{master_seed}|{i}".encode()).hexdigest())
        schedule: list[int] = []
        block = 0
        while len(schedule) < len(ids):
            blk = list(range(n))
            random.Random(f"optshuffle-block|{master_seed}|{n}|{block}").shuffle(blk)
            schedule += blk
            block += 1
        targets.update(zip(ids, schedule))
    return targets


def shuffle_choice_rows(
    rows: Iterable[dict[str, Any]],
    master_seed: int | str,
    *,
    mode: str = "balanced",
    on_order_dependent: str = "skip",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Shuffle every choice row in a batch.  Returns ``(rows_out, skipped)``.

    ``rows_out`` keeps the input order and includes unchanged noul/score rows.
    ``skipped`` lists ``{"id", "reason"}`` for order-dependent choice rows, which are
    left out of ``rows_out`` (``on_order_dependent="skip"``) or raise (``"raise"``).
    """
    rows = list(rows)
    if mode not in MODES:
        raise ShuffleError(f"unknown mode {mode!r}")
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        raise ShuffleError("duplicate row ids in batch")
    keep: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for r in rows:
        reason = order_dependent_reason(r) if _is_choice(r) else None
        if reason:
            if on_order_dependent == "raise":
                raise OrderDependent(f"{r.get('id')}: {reason}")
            skipped.append({"id": r.get("id"), "reason": reason})
        else:
            keep.append(r)
    targets = balanced_targets([r for r in keep if _is_choice(r)], master_seed) if mode == "balanced" else {}
    out = [shuffle_choice_row(r, master_seed, target=targets.get(str(r.get("id"))), mode=mode) for r in keep]
    return out, skipped


# ----------------------------------------------------------------------------- gates


def chi2_uniform_p(counts: list[int]) -> float | None:
    """Chi-square goodness-of-fit p-value against a uniform split, 2 to 6 cells."""
    n, k = sum(counts), len(counts)
    if n == 0 or k < 2:
        return None
    x = sum((c - n / k) ** 2 / (n / k) for c in counts)
    df = k - 1
    if df % 2 == 1:  # odd df: closed form
        s = math.erfc(math.sqrt(x / 2))
        term = math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
        total = term
        for j in range(3, df, 2):
            term *= x / j
            total += term
        return s + total if df > 1 else s
    return math.exp(-x / 2) * sum((x / 2) ** j / math.factorial(j) for j in range(df // 2))


def position_gate(rows: Iterable[dict[str, Any]], *, mode: str = "balanced", alpha: float = 0.001) -> dict[str, Any]:
    """Gate on gold-position balance of shuffled choice rows.

    ``balanced`` passes when counts differ by at most 1 per option count; ``uniform``
    passes when the chi-square p-value exceeds ``alpha``.  Every shuffled row must also
    pass :func:`check_row_shuffle`.
    """
    by_n: dict[int, Counter] = defaultdict(Counter)
    n_rows = n_bad = n_unshuffled = 0
    for r in rows:
        if not _is_choice(r):
            continue
        n_rows += 1
        if "shuffle" not in r:
            n_unshuffled += 1
            continue
        try:
            check_row_shuffle(r)
        except ShuffleError:
            n_bad += 1
            continue
        if r["shuffle"]["gold_index_after"] is not None:
            by_n[r["shuffle"]["n_options"]][r["shuffle"]["gold_index_after"]] += 1
    detail = {}
    ok = n_bad == 0 and n_unshuffled == 0
    for n, c in sorted(by_n.items()):
        counts = [c.get(i, 0) for i in range(n)]
        p = chi2_uniform_p(counts)
        passed = (max(counts) - min(counts) <= 1) if mode == "balanced" else (p is None or p > alpha)
        detail[str(n)] = {"counts": counts, "chi2_p": None if p is None else round(p, 4), "pass": passed}
        ok = ok and passed
    return {"ok": ok, "mode": mode, "choice_rows": n_rows, "unshuffled": n_unshuffled, "failed_invariants": n_bad, "by_option_count": detail}


# ------------------------------------------------------------------------------- CLI


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sh = sub.add_parser("shuffle", help="shuffle the choice rows of a JSONL file")
    sh.add_argument("--input", required=True)
    sh.add_argument("--output", required=True)
    sh.add_argument("--seed", required=True)
    sh.add_argument("--mode", choices=MODES, default="balanced")
    sh.add_argument("--skipped", help="write skipped (order-dependent) rows here")
    ve = sub.add_parser("verify", help="check provenance invariants and the position gate")
    ve.add_argument("--input", required=True)
    ve.add_argument("--mode", choices=MODES, default="balanced")
    args = ap.parse_args(argv)
    rows = _read(Path(args.input))
    if args.cmd == "shuffle":
        seed: int | str = int(args.seed) if args.seed.lstrip("-").isdigit() else args.seed
        out, skipped = shuffle_choice_rows(rows, seed, mode=args.mode)
        Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
        if args.skipped:
            Path(args.skipped).write_text("".join(json.dumps(s) + "\n" for s in skipped), encoding="utf-8")
        report = position_gate(out, mode=args.mode)
        report["skipped_order_dependent"] = len(skipped)
        print(json.dumps(report, indent=1))
        return 0 if report["ok"] else 1
    report = position_gate(rows, mode=args.mode)
    print(json.dumps(report, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
