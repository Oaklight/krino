"""Unified, comparable architecture interface (torch-free).

One place that says what each readout *is*, so a comparison between model
families and readouts compares declared properties and not folklore:

* which forwards and sequences it costs (K pointwise sequences are not one
  joint sequence, even when they travel in one batch);
* what a candidate's score can see of the other candidates;
* which readout positions, which vocabulary, which mask;
* whether it is a primary arm or a diagnostic multistage arm (pairwise).

It does not duplicate layouts, orders, codes or costs. Those stay in
``model.evaluation.lmhead_readout`` (layouts, ids, remap, cost model) and
``model.src.option_budget`` (exact joint arithmetic). Torch kernels, the tree
mask and the forward guard live in ``model.src.readout_ops``.

Every readout produces one score per candidate, ``s(x, c)``, in natural
candidate order. A task is then only a transform of that vector:

* choice -- softmax over the K candidates (abstain is one more candidate);
* noul -- the two candidates ``[no, yes]``;
* score -- softmax over the ordered rubric levels, plus ``expected_level``.

``to_outputs`` returns the ``cand_logits`` dict that
``model.training.decision_v1_losses`` already consumes, so hard, soft,
fractional and abstain targets use the one existing loss.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

from model.evaluation import lmhead_readout as lh
from model.src.option_budget import OptionBudgetError


class ContextBudgetError(lh.PromptTooLong, OptionBudgetError):
    """An item does not fit the window. One class for both budget code paths.

    Subclasses ``PromptTooLong`` (layout library) and ``OptionBudgetError``
    (joint arithmetic) so existing ``except`` clauses keep working.
    Callers must never answer it by dropping options or option text.
    """


def check_window(n_tokens: int, window: int, what: str) -> None:
    """Raise ``ContextBudgetError`` when ``n_tokens`` exceeds ``window``. Never truncates."""
    if n_tokens > window:
        raise ContextBudgetError(
            f"{what} needs {n_tokens} tokens but the window is {window}; "
            "refusing to truncate candidates, rubric or context"
        )


# --------------------------------------------------------------------------
# Families and readouts
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FamilySpec:
    """A backbone family. ``prompt_style`` is shared so family is not confounded with prompt."""

    name: str
    model_id: str
    role: str  # "base" | "reranker"
    prompt_style: str = "reranker_chat"
    window: int = 32768


FAMILIES: dict[str, FamilySpec] = {
    "base": FamilySpec("base", "Qwen/Qwen3-0.6B-Base", "base", window=32768),
    "reranker": FamilySpec(
        "reranker", "Qwen/Qwen3-Reranker-0.6B", "reranker", window=40960
    ),
}

# Candidate-visibility vocabulary. "sees" means the readout state that produces
# s(x, c) attends to that candidate's text.
VIS_SELF = "self_only"  # sees only its own candidate (pointwise)
VIS_PREFIX = (
    "earlier_candidates"  # sees candidates before it (marker after each candidate)
)
VIS_FULL = "full_set"  # sees every candidate (readout placed after the whole list)
VIS_FULL_VIA_DECIDE = "own_prefix_plus_decide_full"  # own state sees a prefix; [DECIDE] sees all, head mixes both


@dataclass(frozen=True)
class ReadoutSpec:
    """Declared properties of one readout. Counts are for one item with K candidates."""

    name: str
    description: str
    forwards: str  # "K" or "1" or "pairs"
    sequences: str  # sequences pushed through the backbone for one item
    visibility: str
    mask: str  # "causal" | "tree" | "none"
    vocabulary: str  # what the score is read from
    trained_head: bool  # needs a trained head to be meaningful
    single_joint: bool  # one sequence holds every candidate
    primary: (
        bool  # False: diagnostic multistage arm, excluded from the primary contrast
    )
    lmhead_arm: (
        str | None
    )  # arm name in model.evaluation.lmhead_readout, if it exists there

    def n_forwards(self, k: int, shortlist: int = 3) -> int:
        if self.forwards == "K":
            return k
        if self.forwards == "1":
            return 1
        if self.forwards == "pairs":
            return 1 + shortlist * (
                shortlist - 1
            )  # first-stage forward + both orders of every pair
        raise ValueError(self.forwards)

    def n_sequences(self, k: int, shortlist: int = 3) -> int:
        return (
            self.n_forwards(k, shortlist)
            if self.sequences == self.forwards
            else int(self.sequences)
        )


READOUTS: dict[str, ReadoutSpec] = {
    "pointwise": ReadoutSpec(
        "pointwise",
        "Native yes/no: K independent sequences context+candidate, margin of the yes/no logits at the last token.",
        "K",
        "K",
        VIS_SELF,
        "causal",
        "yes/no rows of the LM head",
        False,
        False,
        True,
        "native",
    ),
    "panel2": ReadoutSpec(
        "panel2",
        "One forward over the whole list; one next-token read over K single-token vocabulary codes.",
        "1",
        "1",
        VIS_FULL,
        "causal",
        "K single-token codes (84 shipped, 304 extended)",
        False,
        True,
        True,
        "panel2",
    ),
    "chain": ReadoutSpec(
        "chain",
        "Full list, then one compact yes/no slot per candidate in one causal sequence (slots see earlier slots).",
        "1",
        "1",
        VIS_FULL,
        "causal",
        "yes/no rows of the LM head",
        False,
        True,
        True,
        "list_score_chain",
    ),
    "tree": ReadoutSpec(
        "tree",
        "Full list, then one yes/no slot per candidate; a tree mask isolates slots (order invariant, one forward).",
        "1",
        "1",
        VIS_FULL,
        "tree",
        "yes/no rows of the LM head",
        False,
        True,
        True,
        "list_score_tree",
    ),
    "joint_marker": ReadoutSpec(
        "joint_marker",
        "Decision V1: context, c_i [CEND] for all i, [DECIDE]; shared scorer over [CEND_i, DECIDE, product].",
        "1",
        "1",
        VIS_FULL_VIA_DECIDE,
        "causal",
        "learned head on hidden states (no vocabulary)",
        True,
        True,
        True,
        None,
    ),
    "pairwise": ReadoutSpec(
        "pairwise",
        "Diagnostic multistage arm: a first-stage score list, then both orders of every pair in a short list.",
        "pairs",
        "pairs",
        VIS_FULL,
        "causal",
        "yes/no or code read per pair",
        False,
        False,
        False,
        "pairwise",
    ),
}

PRIMARY_READOUTS = tuple(n for n, r in READOUTS.items() if r.primary)


def candidate_visibility(readout: str, k: int) -> list[int]:
    """How many candidate texts each candidate's *own* readout state can see, in natural order.

    ``joint_marker`` is reported for the own state only; the ``[DECIDE]`` state, which the
    head concatenates in, sees all K (``VIS_FULL_VIA_DECIDE``).
    """
    spec = READOUTS[readout]
    if spec.visibility == VIS_SELF:
        return [1] * k
    if spec.visibility in (VIS_PREFIX, VIS_FULL_VIA_DECIDE):
        return list(range(1, k + 1))
    return [k] * k


# --------------------------------------------------------------------------
# Single task, single score vector
# --------------------------------------------------------------------------


def softmax(values: Sequence[float]) -> list[float]:
    return lh.softmax(values)


def to_outputs(task: str, scores: Sequence[float]) -> dict:
    """Transform one natural-order score vector s(x, c) into task outputs.

    Args:
        task: ``choice``, ``noul`` (scores ordered ``[no, yes]``) or ``score`` (ordered levels).
        scores: One finite float per candidate.

    Raises:
        ValueError: On a wrong candidate count for ``noul`` or any non-finite score.
    """
    if not lh.exact_vector_ok(scores, len(scores)) or not scores:
        raise ValueError("scores must be a non-empty vector of finite floats")
    if task == "noul" and len(scores) != 2:
        raise ValueError(f"noul has exactly 2 candidates [no, yes], got {len(scores)}")
    if task not in ("choice", "noul", "score"):
        raise ValueError(f"unknown task {task!r}")
    probs = softmax(scores)
    out = {"cand_logits": list(map(float, scores)), "cand_probs": probs}
    if task == "score":
        out["expected_level"] = sum(i * p for i, p in enumerate(probs))
    if task == "noul":
        out["p_yes"] = probs[1]
    return out


# --------------------------------------------------------------------------
# Factorial plan: family x readout at a matched budget
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchedBudget:
    """What every cell of a comparison must share. Compared field by field, never inferred."""

    data_sha256: str
    train_tokens: int
    steps: int
    batch_size: int
    optimizer: str
    learning_rate: float
    seed: int
    trainable_scope: str  # e.g. "head+markers" or "lora-r16-last8"


@dataclass
class Cell:
    family: str
    readout: str
    budget: MatchedBudget
    notes: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.family}/{self.readout}"

    @property
    def primary(self) -> bool:
        return READOUTS[self.readout].primary


class BudgetMismatch(ValueError):
    """Cells that are supposed to be compared do not share a budget."""


def build_plan(
    families: Sequence[str],
    readouts: Sequence[str],
    budget: MatchedBudget,
    include_diagnostic: bool = False,
) -> list[Cell]:
    """Full family x readout grid. Diagnostic arms are refused unless asked for."""
    cells = []
    for fam in families:
        if fam not in FAMILIES:
            raise ValueError(
                f"unknown family {fam!r}; expected one of {sorted(FAMILIES)}"
            )
        for ro in readouts:
            if ro not in READOUTS:
                raise ValueError(
                    f"unknown readout {ro!r}; expected one of {sorted(READOUTS)}"
                )
            if not READOUTS[ro].primary and not include_diagnostic:
                raise ValueError(
                    f"readout {ro!r} is a diagnostic arm; pass include_diagnostic=True"
                )
            cells.append(Cell(fam, ro, budget))
    return cells


def assert_matched(cells: Sequence[Cell]) -> None:
    """Raise ``BudgetMismatch`` naming the first field that differs between any two cells."""
    if not cells:
        return
    ref = asdict(cells[0].budget)
    for cell in cells[1:]:
        for name, value in asdict(cell.budget).items():
            if value != ref[name]:
                raise BudgetMismatch(
                    f"{cell.key}: {name}={value!r} differs from {cells[0].key}: {ref[name]!r}"
                )


def factorial_effects(
    acc: Mapping[tuple[str, str], float], reference_readout: str
) -> dict:
    """Family main effect per readout and the interaction against a reference readout.

    Args:
        acc: ``{(family, readout): accuracy}`` for both families on every readout in the grid.
        reference_readout: Readout the interaction is measured against.

    Returns:
        ``family_effect[readout]`` = reranker - base; ``interaction[readout]`` =
        ``family_effect[readout] - family_effect[reference_readout]``;
        ``readout_effect[family][readout]`` = acc - acc at the reference readout.
        Differences of point estimates only: the paired test is the caller's (``paired_counts``).
    """
    readouts = sorted({r for _, r in acc})
    if reference_readout not in readouts:
        raise ValueError(
            f"reference readout {reference_readout!r} not in grid {readouts}"
        )
    families = sorted({f for f, _ in acc})
    if set(families) != {"base", "reranker"}:
        raise ValueError(f"need both families, got {families}")
    for fam in families:
        for ro in readouts:
            if (fam, ro) not in acc:
                raise ValueError(f"missing cell {fam}/{ro}")
    fam_eff = {ro: acc[("reranker", ro)] - acc[("base", ro)] for ro in readouts}
    return {
        "family_effect": fam_eff,
        "interaction": {
            ro: fam_eff[ro] - fam_eff[reference_readout] for ro in readouts
        },
        "readout_effect": {
            f: {ro: acc[(f, ro)] - acc[(f, reference_readout)] for ro in readouts}
            for f in families
        },
    }


def paired_counts(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict:
    """Discordant counts and exact McNemar p for two arms scored on the same items in the same order."""
    if len(correct_a) != len(correct_b):
        raise ValueError("arms scored different numbers of items; pairing is undefined")
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    return {
        "a_only": b,
        "b_only": c,
        "n": len(correct_a),
        "mcnemar_p": lh.mcnemar_exact(b, c),
    }


def plan_to_json(cells: Sequence[Cell]) -> str:
    rows = []
    for c in cells:
        spec = READOUTS[c.readout]
        rows.append(
            {
                "cell": c.key,
                "primary": spec.primary,
                "single_joint": spec.single_joint,
                "visibility": spec.visibility,
                "mask": spec.mask,
                "budget": asdict(c.budget),
            }
        )
    return json.dumps(rows, indent=2, sort_keys=True)
