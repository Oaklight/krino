"""LM-head readouts for full-candidate-set awareness: layouts, ids, costs.

This module is torch-free so the runner and the tests share one definition.
It answers four design questions without touching a model:

* **What does each readout see?**  A layout is a list of text segments.  A
  *slot* is a segment at whose last token the LM head is read.  Visibility is
  derived from segment order and the mask mode, so "earlier markers lack later
  candidates" is a tested property rather than a diagram.
* **How are K candidates named?**  Panel-2 reads one next-token distribution
  over single-token codes, so it is capped by the number of single-token codes
  the tokenizer offers.  Marker layouts read yes/no at a slot and may use any
  unique, multi-token identifier, so they have no K cap except the context.
* **What does a layout cost?**  :func:`cost_model` gives forwards, tokens and
  attention pairs as a function of K and token lengths.
* **When must a run refuse?**  :func:`check_budget` raises rather than
  truncating a candidate or the rubric.

Arms (matching the owner's A-F):

``panel2``     A/D  one forward, one global read after the whole list.
``verbal``     B    panel-2 prompt, semantic verbalizer for noul and score.
``marker_causal``  C  one forward, a yes/no slot after each candidate.
``list_score_chain``  E  full list, then one compact slot per candidate in one
               causal sequence (slots see earlier slots).
``list_score_tree``  E  same layout, slots isolated by a tree mask so every
               slot sees exactly the prefix and itself (order invariant).
``pairwise``   F    bounded post-list comparison of a shortlist.
``native``     --   the reranker's own per-candidate yes/no, K forwards.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from model.evaluation.panel2 import CODES as _PANEL2_CODES

#: The panel-2 alphabet is 84 symbols (A-Z, a-z, 32 punctuation); this module
#: never silently falls back to it for larger K.
PANEL2_CODE_CAPACITY = len(_PANEL2_CODES)

ABSTAIN_TEXT = "None of the other options is correct."

TEMPLATES = (
    "plain",
    "structured",
    "rubric_first",
    "contrastive",
    "code_after",
    "list_then_query",
)
ORDERS = ("canonical", "reverse", "shuffle")
ARMS = (
    "native",
    "panel2",
    "verbal",
    "marker_causal",
    "list_score_chain",
    "list_score_tree",
    "list_score_cand_tree",
    "pairwise",
)


class PromptTooLong(ValueError):
    """Raised when a layout does not fit; the caller must never truncate."""


# --------------------------------------------------------------------------
# Identifiers
# --------------------------------------------------------------------------


def extended_code_pool() -> list[str]:
    """Panel-2 alphabet first, then scripts that tokenise to one token.

    Order is fixed so that selecting the first ``n`` codes is reproducible and
    equals the shipped panel-2 codes for ``n <= 84``.
    """
    ranges = (
        range(0xC0, 0x250),  # Latin-1 supplement and Latin extended
        range(0x370, 0x400),  # Greek
        range(0x400, 0x500),  # Cyrillic
        range(0x4E00, 0x9FFF),  # CJK ideographs
        range(0x3041, 0x30FF),  # Hiragana and Katakana
        range(0xAC00, 0xAC00 + 2000),  # Hangul syllables
    )
    return list(_PANEL2_CODES) + [chr(cp) for r in ranges for cp in r]


def count_single_token_codes(
    encode: Callable[[str], Sequence[int]], form: str = "space"
) -> int:
    """How many distinct single-token codes the extended pool yields."""
    try:
        return len(select_single_token_codes(encode, 10**9, form))
    except ValueError as exc:
        return int(str(exc).split("only ")[1].split(" ")[0])


def select_single_token_codes(
    encode: Callable[[str], Sequence[int]],
    n: int,
    form: str = "space",
    pool: Sequence[str] | None = None,
) -> list[str]:
    """The first ``n`` characters that are one token in the requested form.

    Args:
        encode: ``text -> token ids`` without special tokens.
        n: How many codes are needed.
        form: ``"space"`` encodes ``" c"`` (the form that follows ``Answer:``);
            ``"bare"`` encodes ``"c"``.
        pool: Candidate characters in priority order.  The default is the
            panel-2 alphabet first (so K <= 84 is identical to the shipped
            codes), then :func:`extended_code_pool`.

    Returns:
        ``n`` distinct characters, each one token, each a distinct token id.

    Raises:
        ValueError: If the tokenizer cannot supply ``n`` codes.  The caller
            must report the capacity instead of truncating the list.
    """
    if form not in ("space", "bare"):
        raise ValueError(f"form must be 'space' or 'bare', got {form!r}")
    if pool is None:
        pool = extended_code_pool()
    seen: set[int] = set()
    codes: list[str] = []
    for char in pool:
        ids = list(encode(f" {char}" if form == "space" else char))
        if len(ids) != 1 or ids[0] in seen:
            continue
        seen.add(ids[0])
        codes.append(char)
        if len(codes) == n:
            return codes
    raise ValueError(
        f"tokenizer offers only {len(codes)} single-token codes in form "
        f"{form!r}; {n} requested"
    )


def stable_ids(n: int, prefix: str = "C") -> list[str]:
    """Unique, zero-padded identifiers ``C001 .. C{n}`` bound to natural index.

    Multi-token on purpose: marker layouts read yes/no, not the id, so ids are
    labels and not vocabulary classes.  Zero padding keeps every id the same
    width so ids do not leak list position through length.
    """
    if n < 1:
        raise ValueError("n must be positive")
    width = max(3, len(str(n)))
    ids = [f"{prefix}{k + 1:0{width}d}" for k in range(n)]
    assert len(set(ids)) == n
    return ids


# --------------------------------------------------------------------------
# Orders and remapping
# --------------------------------------------------------------------------


def display_order(name: str, k: int, seed: int = 0) -> list[int]:
    """Natural index shown at each display position.

    ``name`` may also be an explicit permutation (a sequence of natural
    indices), which is validated and returned as a list.  The position-bias
    probe uses this to feed a pre-built battery of orders through the arms.
    """
    if not isinstance(name, str):
        explicit = [int(i) for i in name]
        if sorted(explicit) != list(range(k)):
            raise ValueError("explicit display order is not a permutation of range(k)")
        return explicit
    if name == "canonical":
        return list(range(k))
    if name == "reverse":
        return list(reversed(range(k)))
    if name == "shuffle":
        order = list(range(k))
        random.Random(f"{seed}:{k}").shuffle(order)
        return order
    raise ValueError(f"unknown order {name!r}; expected one of {ORDERS}")


def remap_scores(display_scores: Sequence[float], display_to_natural: Sequence[int]) -> list[float]:
    """Scores indexed by natural option, from scores in display order."""
    if len(display_scores) != len(display_to_natural):
        raise ValueError("score and order lengths differ")
    if sorted(display_to_natural) != list(range(len(display_to_natural))):
        raise ValueError("display_to_natural is not a permutation")
    natural = [0.0] * len(display_scores)
    for position, option in enumerate(display_to_natural):
        natural[option] = float(display_scores[position])
    return natural


def exact_vector_ok(scores: Sequence[float], k: int) -> bool:
    """Whether a score vector has exactly ``k`` finite entries."""
    return len(scores) == k and all(math.isfinite(float(s)) for s in scores)


def argmax_first(values: Sequence[float]) -> int:
    """Index of the first maximum, so ties never depend on display order."""
    return max(range(len(values)), key=values.__getitem__)


# --------------------------------------------------------------------------
# Layouts
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    """One run of text; ``cand`` is the natural index for candidate text."""

    text: str
    role: str  # "context" | "cand" | "slot" | "final"
    cand: int | None = None


@dataclass
class Layout:
    """Ordered segments plus how slots may attend."""

    segments: list[Segment]
    arm: str
    mask: str  # "causal" | "tree"
    template: str = "plain"
    k: int = 0
    display_to_natural: list[int] = field(default_factory=list)

    def slot_indices(self) -> list[int]:
        return [i for i, s in enumerate(self.segments) if s.role in ("slot", "final")]

    def text(self) -> str:
        return "".join(s.text for s in self.segments)


def _check_unique(texts: Sequence[str]) -> None:
    if not texts:
        raise ValueError("need at least one candidate")
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("candidate text must be a non-empty string")


def _option_block(texts: Sequence[str], ids: Sequence[str], bullet: bool = False) -> str:
    if bullet:
        return "\n".join(f"- {text}" for text in texts)
    return "\n".join(f"{ident}. {text}" for ident, text in zip(ids, texts))


def render_panel2_template(
    name: str,
    state: str,
    instructions: str,
    texts: Sequence[str],
    codes: Sequence[str],
) -> str:
    """One of the six declared prompt templates for the code readout.

    All templates carry the same state, question and every candidate in full;
    they differ only in wording and block order, so the comparison is a
    comparison of prompts at an equal (non-truncated) budget.
    """
    _check_unique(texts)
    if len(texts) != len(codes):
        raise ValueError(f"{len(texts)} texts but {len(codes)} codes")
    block = _option_block(texts, codes)
    if name == "plain":
        return f"State: {state}\nQuestion: {instructions}\nOptions:\n{block}\nAnswer:"
    if name == "structured":
        return (
            "## Situation\n" + state + "\n\n## Question\n" + instructions
            + "\n\n## Candidates\n" + block + "\n\n## Decision\nAnswer:"
        )
    if name == "rubric_first":
        return (
            f"Candidates (exactly one is correct):\n{block}\n\n"
            f"State: {state}\nQuestion: {instructions}\nAnswer:"
        )
    if name == "contrastive":
        return (
            f"State: {state}\nQuestion: {instructions}\n"
            "Several options below look plausible. Compare every option "
            "against all the others and pick the single best one.\n"
            f"Options:\n{block}\nAnswer:"
        )
    if name == "code_after":
        bullets = _option_block(texts, codes, bullet=True)
        labels = " ".join(codes)
        return (
            f"State: {state}\nQuestion: {instructions}\nOptions, in order:\n"
            f"{bullets}\nThe options above are labelled, in the same order: "
            f"{labels}\nAnswer:"
        )
    if name == "list_then_query":
        return f"State: {state}\nOptions:\n{block}\nQuestion: {instructions}\nAnswer:"
    raise ValueError(f"unknown template {name!r}; expected one of {TEMPLATES}")


def layout_panel2(
    state: str,
    instructions: str,
    texts: Sequence[str],
    codes: Sequence[str],
    display_to_natural: Sequence[int],
    template: str = "plain",
) -> Layout:
    """Arm A/D: one global read after the whole list.

    ``texts`` and ``codes`` are in natural order; the layout shows them in
    ``display_to_natural`` order.  Codes follow the display position, as in
    panel 2, so a permutation relabels the options.
    """
    shown = [texts[i] for i in display_to_natural]
    text = render_panel2_template(template, state, instructions, shown, codes[: len(shown)])
    return Layout(
        [Segment(text, "final")],
        "panel2",
        "causal",
        template,
        len(texts),
        list(display_to_natural),
    )


def layout_marker_causal(
    state: str,
    instructions: str,
    texts: Sequence[str],
    ids: Sequence[str],
    display_to_natural: Sequence[int],
) -> Layout:
    """Arm C: a yes/no slot directly after each candidate (causal)."""
    _check_unique(texts)
    segs = [
        Segment(
            f"State: {state}\nQuestion: {instructions}\nCandidates:\n", "context"
        )
    ]
    for natural in display_to_natural:
        segs.append(Segment(f"{ids[natural]}. {texts[natural]}\n", "cand", natural))
        segs.append(
            Segment(f"Is {ids[natural]} the correct answer? Answer:", "slot", natural)
        )
        segs.append(Segment("\n", "context"))
    return Layout(segs, "marker_causal", "causal", "plain", len(texts), list(display_to_natural))


def layout_list_score(
    state: str,
    instructions: str,
    texts: Sequence[str],
    ids: Sequence[str],
    display_to_natural: Sequence[int],
    mask: str,
    rubric_first: bool = False,
) -> Layout:
    """Arm E: whole list first, then one compact slot per candidate id.

    The slot repeats only the id (the text is already in context), so the
    second pass adds a few tokens per candidate rather than the candidate text.
    """
    if mask not in ("causal", "tree", "cand_tree"):
        raise ValueError("mask must be 'causal', 'tree' or 'cand_tree'")
    _check_unique(texts)
    head = f"State: {state}\nQuestion: {instructions}\nCandidates:\n"
    segs = [Segment(head, "context")]
    for natural in display_to_natural:
        segs.append(Segment(f"{ids[natural]}. {texts[natural]}\n", "cand", natural))
    segs.append(
        Segment(
            "Now judge each candidate against the whole list above.\n", "context"
        )
    )
    for natural in display_to_natural:
        segs.append(Segment(f"{ids[natural]} correct? Answer:", "slot", natural))
        if mask == "causal":
            segs.append(Segment("\n", "context"))
    arm = {
        "causal": "list_score_chain",
        "tree": "list_score_tree",
        "cand_tree": "list_score_cand_tree",
    }[mask]
    return Layout(segs, arm, mask, "list_then_score", len(texts), list(display_to_natural))


def visible_candidates(layout: Layout) -> dict[int, set[int]]:
    """For each slot (by natural index), the candidates whose text it can see.

    Causal: every candidate segment before the slot.  Tree: every candidate
    segment before the *first* slot (the shared prefix), and nothing between
    slots.  Panel-2's single ``final`` slot is keyed by ``-1``.
    """
    slots = layout.slot_indices()
    if not slots:
        return {}
    first_slot = slots[0]
    result: dict[int, set[int]] = {}
    for position in slots:
        seg = layout.segments[position]
        limit = position if layout.mask == "causal" else first_slot
        seen = {
            s.cand
            for s in layout.segments[:limit]
            if s.role == "cand" and s.cand is not None
        }
        key = -1 if seg.cand is None else seg.cand
        result[key] = seen
    return result


def set_awareness(layout: Layout) -> dict[str, float]:
    """Mean and minimum fraction of the K candidates a slot can see."""
    vis = visible_candidates(layout)
    if not vis or layout.k == 0:
        return {"mean": 0.0, "min": 0.0}
    fractions = []
    for key, seen in vis.items():
        if key == -1:
            fractions.append(1.0)  # the global read follows the whole list
        else:
            fractions.append(len(seen) / layout.k)
    return {"mean": sum(fractions) / len(fractions), "min": min(fractions)}


# --------------------------------------------------------------------------
# Budget and cost
# --------------------------------------------------------------------------


def check_budget(n_tokens: int, max_tokens: int, what: str = "prompt") -> None:
    """Raise instead of truncating.  Candidates and rubric are never cut."""
    if n_tokens > max_tokens:
        raise PromptTooLong(
            f"{what} needs {n_tokens} tokens but the limit is {max_tokens}; "
            "refusing to truncate candidates or rubric"
        )


def cost_model(
    arm: str,
    k: int,
    prefix_tokens: int,
    cand_tokens: int,
    slot_tokens: int = 8,
    pointwise_shared_tokens: int | None = None,
) -> dict[str, float]:
    """Forwards, tokens and attention pairs for one item.

    Args:
        arm: One of :data:`ARMS`.
        k: Candidate count.
        prefix_tokens: State plus question plus instruction tokens.
        cand_tokens: Mean tokens per candidate line (id + text).
        slot_tokens: Tokens in one marker/slot segment.
        pointwise_shared_tokens: Prefix shared across pointwise prompts
            (system + instruction + query) when a KV cache would be reused.

    Returns:
        ``forwards``, ``tokens`` (positions run through the network),
        ``attn_pairs`` (causal query-key pairs, a proxy for quadratic cost) and
        ``seq_len`` (longest single sequence, the context requirement).
    """
    if k < 1:
        raise ValueError("k must be positive")
    list_tokens = prefix_tokens + k * cand_tokens
    if arm == "native":
        seq = prefix_tokens + cand_tokens + 40  # template wrapper
        return {
            "forwards": float(k),
            "tokens": float(k * seq),
            "attn_pairs": float(k * seq * (seq + 1) / 2),
            "seq_len": float(seq),
        }
    if arm in ("panel2", "verbal"):
        n = list_tokens + 8
        return {
            "forwards": 1.0,
            "tokens": float(n),
            "attn_pairs": n * (n + 1) / 2,
            "seq_len": float(n),
        }
    if arm == "marker_causal":
        n = list_tokens + k * slot_tokens
        return {
            "forwards": 1.0,
            "tokens": float(n),
            "attn_pairs": n * (n + 1) / 2,
            "seq_len": float(n),
        }
    if arm == "list_score_chain":
        n = list_tokens + 12 + k * slot_tokens
        return {
            "forwards": 1.0,
            "tokens": float(n),
            "attn_pairs": n * (n + 1) / 2,
            "seq_len": float(n),
        }
    if arm == "list_score_tree":
        base = list_tokens + 12
        n = base + k * slot_tokens
        pairs = base * (base + 1) / 2 + k * (slot_tokens * base + slot_tokens * (slot_tokens + 1) / 2)
        return {
            "forwards": 1.0,
            "tokens": float(n),
            "attn_pairs": float(pairs),
            "seq_len": float(n),
        }
    if arm == "list_score_cand_tree":
        # Candidates attend to the head and themselves only; slots attend to
        # the head, every candidate and themselves.  ``list_tokens`` is the
        # head plus candidates, so the head is approximated by 12 tokens.
        head = 12
        cand = max(0, list_tokens - head)
        per_cand = cand / k if k else 0.0
        n = list_tokens + 12 + k * slot_tokens
        pairs = (
            head * (head + 1) / 2
            + k * (per_cand * head + per_cand * (per_cand + 1) / 2)
            + 12 * (head + cand)
            + k * (slot_tokens * (head + cand + 12) + slot_tokens * (slot_tokens + 1) / 2)
        )
        return {
            "forwards": 1.0,
            "tokens": float(n),
            "attn_pairs": float(pairs),
            "seq_len": float(n),
        }
    if arm == "pairwise":
        raise ValueError("pairwise cost depends on the shortlist; see pairwise_cost")
    raise ValueError(f"unknown arm {arm!r}")


def pairwise_cost(shortlist: int, list_tokens: int, both_orders: bool = True) -> dict[str, float]:
    """Extra forwards for a round-robin over a shortlist of size ``shortlist``."""
    pairs = shortlist * (shortlist - 1) // 2
    forwards = pairs * (2 if both_orders else 1)
    return {"forwards": float(forwards), "tokens": float(forwards * (list_tokens + 24))}


def max_k_for_context(
    context: int, prefix_tokens: int, cand_tokens: int, slot_tokens: int, arm: str
) -> int:
    """Largest K whose single sequence fits ``context`` for a one-forward arm."""
    per = cand_tokens + (slot_tokens if arm in ("marker_causal", "list_score_chain", "list_score_tree", "list_score_cand_tree") else 0)
    room = context - prefix_tokens - 20
    return max(0, room // per) if per else 0


# --------------------------------------------------------------------------
# Item construction for the K sweep and the interaction tests
# --------------------------------------------------------------------------


def build_k_item(
    base_texts: Sequence[str],
    gold: int,
    pool: Sequence[str],
    k: int,
    seed: int,
    long_factor: int = 1,
    abstain: bool = False,
    drop_gold: bool = False,
) -> tuple[list[str], int, dict[str, Any]]:
    """Grow an item to exactly ``k`` candidates with distractors from ``pool``.

    The base options are kept in front.  Pool texts equal to any base option
    are removed so a distractor can never duplicate the gold (leakage guard);
    pool texts are de-duplicated.  ``long_factor`` > 1 joins that many pool
    texts into each distractor (adversarial long candidates).  With
    ``abstain`` the last candidate is :data:`ABSTAIN_TEXT`; with
    ``drop_gold`` the gold option is removed and the abstain candidate becomes
    gold (an unanswerable variant).

    Returns:
        ``(texts, gold_index, info)``.  ``info`` records how many distractors
        were added.

    Raises:
        ValueError: If ``pool`` cannot supply enough distinct distractors; the
            caller must not pad or repeat.
    """
    if drop_gold and not abstain:
        raise ValueError("drop_gold needs abstain=True")
    base = list(base_texts)
    banned = set(base)
    rng = random.Random(f"{seed}:{k}:{long_factor}")
    clean = sorted({t for t in pool if t not in banned and t.strip()})
    rng.shuffle(clean)
    texts = list(base)
    gold_text = base[gold]
    if drop_gold:
        texts = [t for i, t in enumerate(base) if i != gold]
    reserve = 1 if abstain else 0
    need = k - reserve - len(texts)
    if need < 0:
        raise ValueError(f"k={k} is smaller than the {len(texts) + reserve} base candidates")
    cursor = 0
    added = []
    for _ in range(need):
        parts = clean[cursor : cursor + long_factor]
        if len(parts) < long_factor:
            raise ValueError("distractor pool exhausted; refusing to repeat candidates")
        cursor += long_factor
        added.append(" ".join(parts) if long_factor > 1 else parts[0])
    texts += added
    if abstain:
        texts.append(ABSTAIN_TEXT)
    if drop_gold:
        gold_index = len(texts) - 1
    else:
        gold_index = texts.index(gold_text)
    if len(texts) != k or len(set(texts)) != k:
        raise ValueError("constructed item is not k distinct candidates")
    return texts, gold_index, {"added": need, "long_factor": long_factor}


def interaction_delta(
    scores_before: Sequence[float], scores_after: Sequence[float], changed: int
) -> float:
    """Largest absolute change in a candidate's score other than ``changed``.

    Used with a perturbation of one later candidate: a purely causal slot that
    precedes it must give 0.0; a set-aware slot gives a nonzero delta.  Large
    deltas on their own are not evidence of better reasoning.
    """
    if len(scores_before) != len(scores_after):
        raise ValueError("score vectors differ in length")
    return max(
        (abs(a - b) for i, (a, b) in enumerate(zip(scores_before, scores_after)) if i != changed),
        default=0.0,
    )


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def softmax(values: Sequence[float]) -> list[float]:
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    """Equal-width ECE over top-label confidence."""
    if len(confidences) != len(correct):
        raise ValueError("length mismatch")
    n = len(confidences)
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        members = [
            i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)
        ]
        if not members:
            continue
        acc = sum(1 for i in members if correct[i]) / len(members)
        conf = sum(confidences[i] for i in members) / len(members)
        total += len(members) / n * abs(acc - conf)
    return total


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    p = correct / total
    denom = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (centre - half, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p from discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    lo = min(b, c)
    tail = sum(math.comb(n, i) for i in range(lo + 1)) / 2**n
    return min(1.0, 2 * tail)
