"""Exact token and cost arithmetic for large option sets (K up to and past 256).

Torch-free. Everything here is arithmetic on token counts, so it can run before
a tokenizer or a model is loaded and can refuse an item instead of cutting it.

Layouts compared, for one item with a ``context_tokens``-token context and
candidates of ``cand_tokens[i]`` tokens:

* ``joint`` (Decision V1): one sequence ``context, c_0 [CEND], ..., c_{K-1} [CEND], [DECIDE]``.
  One forward over ``context + sum(len + 1) + 1`` tokens. All K scores come from
  that one pass at K marker positions, and every candidate sees the whole list
  that precedes it (the ``[DECIDE]`` state sees all of it).
* ``pointwise``: K independent sequences ``context + c_i``. K forwards, no
  candidate sees another.
* ``pointwise_shared_prefix``: the context is encoded once and its KV cache is
  reused by K short suffix forwards. The same context FLOPs as ``joint`` plus
  K suffix passes, but the candidates still do not see each other.

Attention cost is counted as causal query-key pairs, ``L * (L + 1) / 2`` for a
sequence of L tokens. It is a count, not a time: a fused kernel makes memory
linear in L, and a measured time is the only claim about speed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


class OptionBudgetError(ValueError):
    """The item does not fit the window. Never resolved by dropping options or option text."""


def _pairs(n: int) -> int:
    return n * (n + 1) // 2


@dataclass(frozen=True)
class OptionBudget:
    n_options: int
    context_tokens: int
    option_tokens: int  # sum of candidate token counts, markers excluded
    joint_tokens: int
    pointwise_tokens: int  # total tokens over the K forwards
    shared_prefix_tokens: int  # context once + every suffix
    joint_attention_pairs: int
    pointwise_attention_pairs: int
    shared_prefix_attention_pairs: int
    pointwise_forwards: int


def option_budget(context_tokens: int, cand_tokens: Sequence[int]) -> OptionBudget:
    """Token and attention-pair counts for the three layouts."""
    if context_tokens < 0 or any(c < 1 for c in cand_tokens):
        raise ValueError("context_tokens must be >= 0 and every candidate must have >= 1 token")
    k = len(cand_tokens)
    opt = sum(cand_tokens)
    joint = context_tokens + opt + k + 1  # +[CEND] each, +[DECIDE]
    pointwise = sum(context_tokens + c + 1 for c in cand_tokens)  # +1 for the readout token
    shared = context_tokens + sum(c + 1 for c in cand_tokens)
    # Shared prefix: the context is causal-attended once; each suffix of s tokens attends to
    # the cached context (C keys) and causally to itself.
    shared_pairs = _pairs(context_tokens) + sum(
        (c + 1) * context_tokens + _pairs(c + 1) for c in cand_tokens
    )
    return OptionBudget(
        n_options=k,
        context_tokens=context_tokens,
        option_tokens=opt,
        joint_tokens=joint,
        pointwise_tokens=pointwise,
        shared_prefix_tokens=shared,
        joint_attention_pairs=_pairs(joint),
        pointwise_attention_pairs=sum(_pairs(context_tokens + c + 1) for c in cand_tokens),
        shared_prefix_attention_pairs=shared_pairs,
        pointwise_forwards=k,
    )


def check_fits(context_tokens: int, cand_tokens: Sequence[int], window: int, *, min_context: int = 0) -> OptionBudget:
    """Raise ``OptionBudgetError`` unless the joint sequence fits ``window`` with ``min_context`` context.

    The error names the item's numbers. It never suggests, and callers must not
    perform, a cut of the option list or of any option text.
    """
    b = option_budget(context_tokens, cand_tokens)
    tail = b.joint_tokens - context_tokens
    if tail + min_context > window:
        raise OptionBudgetError(
            f"{b.n_options} options need {tail} tokens ({b.option_tokens} option text + {b.n_options} [CEND] + [DECIDE]); "
            f"with {min_context} context tokens that exceeds the window of {window}"
        )
    return b


def max_uniform_option_tokens(n_options: int, context_tokens: int, window: int) -> int:
    """Longest option (tokens each) such that ``n_options`` equal-length options fit ``window`` with the context."""
    room = window - context_tokens - 1  # [DECIDE]
    return max(0, room // n_options - 1)  # each option also carries a [CEND]


def max_options(option_tokens: int, context_tokens: int, window: int) -> int:
    """Most options of ``option_tokens`` tokens each that fit ``window`` alongside the context."""
    return max(0, (window - context_tokens - 1) // (option_tokens + 1))
