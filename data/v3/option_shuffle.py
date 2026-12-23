"""Programmatic choice-option shuffling, applied AFTER generation (stdlib only).

Generators put the gold in position ``d`` zero times and favour ``a``/``b`` (note 71), so the
gold position is set by program.  Each row gets a deterministic permutation from
``sha256(seed | row_id)``; texts, the gold key, semantic option ids and any vector of per-option
values (teacher probabilities) are remapped through the same permutation.

``perm[i]`` is the ORIGINAL index of the option now at position ``i``.  The record kept in
``row["shuffle"]`` holds the original order, the permutation and the seed.  It is provenance and is
never part of ``row["question"]``, which is all a teacher or model is shown.
"""

from __future__ import annotations

import hashlib
import random
from typing import Sequence

from data.generator_bakeoff.prompts import option_keys

KEYS = ("a", "b", "c", "d")
ALGO = "sha256-seeded-random-shuffle/v1"


def _rng(seed: str | int, row_id: str, tag: str = "") -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}|{row_id}|{tag}".encode()).hexdigest(), 16))


def option_id(row_id: str, text: str) -> str:
    """Semantic id of an option: depends on the row and the text, never on the position."""
    return "opt-" + hashlib.sha256(f"{row_id}|{text}".encode()).hexdigest()[:10]


def make_permutation(n: int, gold_index: int, seed: str | int, row_id: str, target_gold: int | None = None) -> list[int]:
    """perm[i] = original index now at position i.  Uniform over permutations, or uniform over
    those that put the gold at ``target_gold`` (balanced mode)."""
    rng = _rng(seed, row_id)
    if target_gold is None:
        perm = list(range(n))
        rng.shuffle(perm)
    else:
        rest = [i for i in range(n) if i != gold_index]
        rng.shuffle(rest)
        perm = []
        for pos in range(n):
            perm.append(gold_index if pos == target_gold else rest.pop())
    assert sorted(perm) == list(range(n)), "permutation is not a bijection"
    return perm


def invert(perm: Sequence[int]) -> list[int]:
    inv = [0] * len(perm)
    for new, old in enumerate(perm):
        inv[old] = new
    return inv


def permute_vector(vec: Sequence[float], perm: Sequence[int]) -> list[float]:
    """Original-order per-option values -> permuted order."""
    assert len(vec) == len(perm)
    return [vec[old] for old in perm]


def unpermute_vector(vec: Sequence[float], perm: Sequence[int]) -> list[float]:
    """Permuted-order per-option values -> original order."""
    assert len(vec) == len(perm)
    out = [0.0] * len(perm)
    for new, old in enumerate(perm):
        out[old] = vec[new]
    return out


def shuffle_choice(row_id: str, options: dict[str, str], gold_key: str, seed: str | int,
                   target_gold: str | int | None = None) -> dict:
    """Return permuted criteria for any explicit a..z option count."""
    orig_keys = list(options)
    keys = tuple(option_keys(len(orig_keys)))
    assert tuple(orig_keys) == keys, f"expected contiguous option keys, got {orig_keys}"
    assert gold_key in options
    texts = [options[k] for k in orig_keys]
    assert len(set(texts)) == len(texts), "options must be distinct for the gold to be recoverable"
    gold_index = orig_keys.index(gold_key)
    tg = target_gold if isinstance(target_gold, int) or target_gold is None else keys.index(target_gold)
    perm = make_permutation(len(texts), gold_index, seed, row_id, tg)
    new_texts = [texts[old] for old in perm]
    criteria = dict(zip(keys, new_texts))
    new_gold = keys[perm.index(gold_index)]
    assert criteria[new_gold] == options[gold_key], "gold text changed under permutation"
    assert unpermute_vector(permute_vector(list(range(len(keys))), perm), perm) == list(range(len(keys)))
    return {
        "criteria": criteria,
        "label": new_gold,
        "option_ids": {k: option_id(row_id, t) for k, t in criteria.items()},
        "shuffle": {"algo": ALGO, "seed": str(seed), "mode": "balanced_gold" if tg is not None else "uniform",
                    "original_order": orig_keys, "original_gold": gold_key, "original_texts": texts,
                    "perm": perm, "inverse_perm": invert(perm)},
    }


def balanced_targets(n: int, seed: str | int, k: int = 4) -> list[int]:
    """Balanced integer gold positions for an explicit option count."""
    rng = _rng(seed, f"goldpos|{k}")
    out: list[int] = []
    while len(out) < n:
        blk = list(range(k))
        rng.shuffle(blk)
        out += blk
    return out[:n]


def remap_teacher_probs(teacher_probs: dict[str, Sequence[float]], perm: Sequence[int]) -> dict[str, list[float]]:
    """Per-teacher probability vectors given in original option order -> permuted order."""
    return {t: permute_vector(v, perm) for t, v in teacher_probs.items()}


def check_row(row: dict) -> None:
    """Assert a shuffled row is internally consistent (used by the pipeline and the tests)."""
    q, sh = row["question"], row["shuffle"]
    perm = sh["perm"]
    keys = list(q["criteria"])
    texts = [q["criteria"][k] for k in keys]
    assert [sh["original_texts"][old] for old in perm] == texts
    assert q["criteria"][row["label"]] == sh["original_texts"][keys.index(sh["original_gold"])]
    assert invert(perm) == sh["inverse_perm"] and sorted(perm) == list(range(len(keys)))
    assert "shuffle" not in q and "option_ids" not in q, "provenance must not be visible to the model"
