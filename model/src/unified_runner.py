"""One ``score_item`` call for every frozen LM-head readout, family-agnostic.

``UnifiedReader`` wraps a causal LM (base or reranker) and a tokenizer. ``score_item``
takes the same ``Item`` for every readout and returns scores in natural candidate order,
plus the measured cost (tokens, backbone calls, sequences). Layout text, ids, orders and
remapping come from ``model.evaluation.lmhead_readout``; kernels from
``model.src.readout_ops``; declared properties from ``model.src.unified_arch``.

Contracts enforced here, not assumed:

* a readout with ``single_joint`` runs under ``ForwardGuard`` and must be one call and
  one sequence (``strict_joint``, default on);
* pointwise must be exactly K sequences;
* nothing is truncated: a sequence longer than the family window raises
  ``ContextBudgetError`` before the model runs;
* scores are remapped from display order to natural order and returned as exactly K
  finite floats.

The trained ``joint_marker`` readout is not here: it needs a trained head and runs through
``model.src.joint_variants`` / ``model.training.joint_r1r3``. ``score_joint_marker`` is the
guarded entry point for it.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any

import torch

from model.evaluation import lmhead_readout as lh
from model.src import readout_ops as ro
from model.src.reranker_prompt import PREFIX, SUFFIX, build_query_doc, yes_no_token_ids
from model.src.unified_arch import READOUTS, ContextBudgetError, check_window


@dataclass(frozen=True)
class Item:
    """One typed question in the form every readout consumes.

    ``options`` are ``(label, text)`` in natural order. For ``noul`` they are ``[no, yes]``;
    for ``score`` they are the ordered rubric levels; an abstain candidate, if any, is an ordinary
    last option.
    """

    item_id: str
    q_type: str
    state: str
    instructions: str
    options: tuple[tuple[str, str], ...]


@dataclass
class ScoreResult:
    scores: list[float]  # natural order, length K
    n_tokens: int
    n_calls: int
    n_sequences: int
    readout: str


class UnifiedReader:
    """A causal LM, its tokenizer, the head matrix and the yes/no ids; one window for the family."""

    def __init__(
        self, model, tokenizer, window: int | None = None, strict_joint: bool = True
    ):
        self.model = model.eval()
        self.tok = tokenizer
        self.weight = ro.head_weight(model)
        self.window = int(window or model.config.max_position_embeddings)
        self.strict_joint = strict_joint
        self.yes_nsp, self.no_nsp = yes_no_token_ids(
            tokenizer
        )  # "yes"/"no": the reranker's own answer tokens
        self.yes_sp = self._single(" yes")
        self.no_sp = self._single(" no")
        self.device = self.weight.device

    def _single(self, text: str) -> int:
        out = self.enc(text)
        if len(out) != 1:
            raise ValueError(f"{text!r} is not one token: {out}")
        return out[0]

    def codes(self, k: int, form: str = "space") -> list[str]:
        """First ``k`` single-token codes, cached: the scan tokenizes thousands of characters
        and must not be inside a timed call. A shorter list is a prefix of a longer one."""
        cache = self.__dict__.setdefault("_codes", {})
        for (cached_form, n), codes in cache.items():
            if cached_form == form and n >= k:
                return codes[:k]
        codes = lh.select_single_token_codes(self.enc, k, form)  # raises if capacity < k
        cache[(form, k)] = codes
        return codes

    def enc(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))


def _seed(item_id: str) -> int:
    return zlib.crc32(item_id.encode())


def _tokenize(
    reader: UnifiedReader, layout: lh.Layout
) -> tuple[list[int], list[tuple[int, int]]]:
    ids: list[int] = []
    spans: list[tuple[int, int]] = []
    for seg in layout.segments:
        piece = reader.enc(seg.text)
        spans.append((len(ids), len(ids) + len(piece)))
        ids += piece
    check_window(len(ids), reader.window, f"{layout.arm} layout (K={layout.k})")
    return ids, spans


@torch.no_grad()
def _hidden_at(
    reader: UnifiedReader, ids: list[int], positions: list[int]
) -> torch.Tensor:
    h = ro.encode(reader.model, torch.tensor([ids], device=reader.device))[0]
    return h[positions]


def _items_texts(item: Item) -> list[str]:
    return [text for _, text in item.options]


def _pointwise(
    reader: UnifiedReader, item: Item, chunk: int
) -> tuple[list[float], int, int, int]:
    prefix, suffix = reader.enc(PREFIX), reader.enc(SUFFIX)
    seqs = []
    for label, text in item.options:
        body = reader.enc(
            build_query_doc(item.state, item.instructions, item.q_type, label, text)
        )
        seq = prefix + body + suffix
        check_window(len(seq), reader.window, f"pointwise prompt for option {label!r}")
        seqs.append(seq)
    margins: list[float] = []
    pad = getattr(reader.tok, "pad_token_id", None) or 0
    calls = 0
    for lo in range(0, len(seqs), chunk):
        batch = seqs[lo : lo + chunk]
        width = max(len(s) for s in batch)
        x = torch.full((len(batch), width), pad, dtype=torch.long, device=reader.device)
        m = torch.zeros(len(batch), width, dtype=torch.long, device=reader.device)
        for i, s in enumerate(
            batch
        ):  # right-pad: causal states of real tokens are unaffected
            x[i, : len(s)] = torch.tensor(s, device=reader.device)
            m[i, : len(s)] = 1
        with torch.no_grad():
            h = ro.encode(reader.model, x, m)
        last = torch.stack([h[i, len(s) - 1] for i, s in enumerate(batch)])
        margins += ro.yes_no_margin(
            last, reader.weight, reader.yes_nsp, reader.no_nsp
        ).tolist()
        calls += 1
    return margins, sum(len(s) for s in seqs), calls, len(seqs)


def _list_readout(
    reader: UnifiedReader, item: Item, readout: str, order: str, template: str
) -> tuple[list[float], int]:
    texts = _items_texts(item)
    k = len(texts)
    d2n = lh.display_order(order, k, _seed(item.item_id))
    if readout == "panel2":
        codes = reader.codes(k)  # raises past capacity; never falls back
        layout = lh.layout_panel2(
            item.state, item.instructions, texts, codes, d2n, template
        )
        ids, _ = _tokenize(reader, layout)
        h = _hidden_at(reader, ids, [len(ids) - 1])[0]
        code_ids = [reader.enc(f" {c}")[0] for c in codes]
        return lh.remap_scores(
            ro.read_logits(h, reader.weight, code_ids).tolist(), d2n
        ), len(ids)
    names = lh.stable_ids(k)
    if readout == "chain" or readout == "tree":
        layout = lh.layout_list_score(
            item.state,
            item.instructions,
            texts,
            names,
            d2n,
            "tree" if readout == "tree" else "causal",
        )
    else:
        raise ValueError(f"unknown list readout {readout!r}")
    ids, spans = _tokenize(reader, layout)
    slots = layout.slot_indices()
    if layout.mask == "tree":
        prefix_len = spans[slots[0]][0]
        widths = [spans[i][1] - spans[i][0] for i in slots]
        with torch.no_grad():
            h = ro.forward_tree(reader.model, ids, prefix_len, widths)
    else:
        h = _hidden_at(reader, ids, [spans[i][1] - 1 for i in slots])
    margins = ro.yes_no_margin(h, reader.weight, reader.yes_sp, reader.no_sp).tolist()
    natural = [0.0] * k
    for seg_index, value in zip(slots, margins):
        natural[layout.segments[seg_index].cand] = value
    return natural, len(ids)


@torch.no_grad()
def score_item(
    reader: UnifiedReader,
    item: Item,
    readout: str,
    order: str = "canonical",
    template: str = "plain",
    chunk: int = 16,
) -> ScoreResult:
    """Score one item with one readout. Natural-order scores, measured cost, contracts enforced."""
    if readout not in READOUTS or readout in ("joint_marker", "pairwise"):
        raise ValueError(
            f"{readout!r} is not a frozen LM-head readout here; "
            "joint_marker runs through joint_variants, pairwise is a diagnostic multistage arm"
        )
    spec, k = READOUTS[readout], len(item.options)
    if k < 1:
        raise ValueError("item has no options")
    if item.q_type == "noul" and k != 2:
        raise ValueError("noul items must carry exactly the two options [no, yes]")
    with ro.ForwardGuard(reader.model) as guard:
        if readout == "pointwise":
            scores, n_tokens, _, _ = _pointwise(reader, item, chunk)
        else:
            scores, n_tokens = _list_readout(reader, item, readout, order, template)
    if not lh.exact_vector_ok(scores, k):
        raise ValueError(
            f"{readout} returned {len(scores)} scores for {k} options, or a non-finite one"
        )
    if spec.single_joint and reader.strict_joint:
        guard.require_joint(n_items=1)
    if readout == "pointwise" and guard.stats.sequences != k:
        raise ro.JointForwardViolation(
            f"pointwise must be K={k} sequences, saw {guard.stats.sequences}"
        )
    return ScoreResult(
        scores, n_tokens, guard.stats.calls, guard.stats.sequences, readout
    )


def score_joint_marker(model, batch: dict[str, Any]) -> torch.Tensor:
    """Trained Decision V1 readout under the single-joint guard. ``model`` is a ``JointVariantModel``.

    Raises ``JointForwardViolation`` unless it was one backbone call and one sequence per item.
    """
    n_items = int(batch["input_ids"].shape[0])
    with ro.ForwardGuard(model.backbone) as guard:
        out = model(**batch)
    # a padded batch of N items is N sequences in one call; the joint contract is one sequence per item
    if guard.stats.calls != 1 or guard.stats.sequences != n_items:
        raise ro.JointForwardViolation(
            f"joint_marker saw {guard.stats.calls} calls, {guard.stats.sequences} sequences"
        )
    return out["cand_logits"]


__all__ = [
    "ContextBudgetError",
    "Item",
    "ScoreResult",
    "UnifiedReader",
    "score_item",
    "score_joint_marker",
]
