"""Tensor collator for decision-v1 items.

Builds one sequence per item: ``context, candidate_0 [CEND], candidate_1
[CEND], ..., candidate_{N-1} [CEND], [DECIDE]`` and tracks, by construction
(no substring search), the token position of every [CEND] and of the final
[DECIDE]. The model reads candidate i's hidden state at its own [CEND]
position and the whole item's hidden state at [DECIDE] -- one forward pass,
no per-candidate re-encoding.

Tensor contract (B = batch size, L = padded sequence length, Nmax = the
largest candidate count in the batch):

  input_ids           LongTensor [B, L]      right-padded token ids
  attention_mask       LongTensor [B, L]      1 for real tokens, 0 for padding
  candidate_positions  LongTensor [B, Nmax]   index of each candidate's [CEND]
                                               (0 at padded candidate slots)
  candidate_mask       BoolTensor [B, Nmax]   True where a candidate exists
  decision_positions   LongTensor [B]         index of [DECIDE]
  target_probs         FloatTensor [B, Nmax]  one-hot (hard_choice) or the
                                               given distribution (soft);
                                               0 at padded candidate slots
  target_mask          BoolTensor [B, Nmax]   same as candidate_mask
  abstain_labels       FloatTensor [B]        0/1; meaningless where
                                               abstain_mask is False
  abstain_mask         BoolTensor [B]         True only where the item carries
                                               an abstain label (not None) --
                                               a missing label is NEVER a
                                               negative, it is excluded
  ids                  list[str]              item ids, for traceability

Score items (ordered rubric; ``target.type == "score"``) add four tensors:

  score_mask           BoolTensor [B]         True on score rows
  score_values         FloatTensor [B]        gold (maybe fractional) level; 0 elsewhere
  fractional_mask      BoolTensor [B]         score rows whose value is not an integer
  context_tokens_dropped LongTensor [B]       context tokens cut from the LEFT to fit
                                               ``max_length`` (0 = nothing cut). Candidates
                                               and rubric levels are never cut: when they do
                                               not fit, collation raises.
  ce_mask              BoolTensor [B]         rows with a distribution target for the
                                               cross-entropy: every row except fractional
                                               score rows. A fractional mean does not
                                               determine a distribution, so no
                                               ``target_probs`` is fabricated for it
                                               (its row stays all-zero) and the loss
                                               matches the model's expected level instead.

An integer score value is a hard level: ``target_probs`` is one-hot at that level.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from data.decision_v1 import DecisionV1Item, score_label_kind

DEFAULT_CEND_TOKEN = "[CEND]"
DEFAULT_DECIDE_TOKEN = "[DECIDE]"


@dataclass
class DecisionV1Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    candidate_positions: torch.Tensor
    candidate_mask: torch.Tensor
    decision_positions: torch.Tensor
    target_probs: torch.Tensor
    target_mask: torch.Tensor
    abstain_labels: torch.Tensor
    abstain_mask: torch.Tensor
    ids: list[str]
    score_mask: torch.Tensor | None = None
    score_values: torch.Tensor | None = None
    fractional_mask: torch.Tensor | None = None
    ce_mask: torch.Tensor | None = None
    context_tokens_dropped: torch.Tensor | None = None

    def to(self, device) -> "DecisionV1Batch":
        return DecisionV1Batch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            candidate_positions=self.candidate_positions.to(device),
            candidate_mask=self.candidate_mask.to(device),
            decision_positions=self.decision_positions.to(device),
            target_probs=self.target_probs.to(device),
            target_mask=self.target_mask.to(device),
            abstain_labels=self.abstain_labels.to(device),
            abstain_mask=self.abstain_mask.to(device),
            ids=self.ids,
            score_mask=None if self.score_mask is None else self.score_mask.to(device),
            score_values=None if self.score_values is None else self.score_values.to(device),
            fractional_mask=None if self.fractional_mask is None else self.fractional_mask.to(device),
            ce_mask=None if self.ce_mask is None else self.ce_mask.to(device),
            context_tokens_dropped=(
                None if self.context_tokens_dropped is None else self.context_tokens_dropped.to(device)
            ),
        )


def _token_id(tokenizer, token: str) -> int:
    token_id = tokenizer.convert_tokens_to_ids(token)
    unk = getattr(tokenizer, "unk_token_id", None)
    if token_id is None or (unk is not None and token_id == unk):
        raise ValueError(
            f"{token!r} is not a known token id for this tokenizer -- add it as a "
            "special token and resize the model's embeddings before collating "
            "(see model.src.joint_decision_model.load_joint_backbone)"
        )
    return int(token_id)


def _encode(tokenizer, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    return list(ids)


def _build_sequence(
    item: DecisionV1Item,
    tokenizer,
    cend_id: int,
    decide_id: int,
    max_length: int | None,
    on_context_overflow: str = "left",
) -> tuple[list[int], list[int], int, int]:
    context_ids = _encode(tokenizer, item.context)

    candidate_token_runs = [_encode(tokenizer, c) for c in item.candidates]
    tail_len = sum(len(run) + 1 for run in candidate_token_runs) + 1  # +[CEND] each, +[DECIDE]

    dropped = 0
    if max_length is not None:
        budget = max_length - tail_len
        if budget < 0:
            raise ValueError(
                f"item {item.id!r}: candidates + [DECIDE] need {tail_len} tokens, "
                f"which already exceeds max_length={max_length}"
            )
        if len(context_ids) > budget:
            if on_context_overflow == "error":
                raise ValueError(
                    f"item {item.id!r}: context has {len(context_ids)} tokens but only {budget} fit "
                    f"(max_length={max_length}, {len(item.candidates)} candidates need {tail_len})"
                )
            dropped = len(context_ids) - budget
            context_ids = context_ids[-budget:] if budget else []  # keep the most recent context

    ids = list(context_ids)
    candidate_positions = []
    for run in candidate_token_runs:
        ids.extend(run)
        ids.append(cend_id)
        candidate_positions.append(len(ids) - 1)
    ids.append(decide_id)
    decision_position = len(ids) - 1

    return ids, candidate_positions, decision_position, dropped


def collate_decision_v1(
    items: list[DecisionV1Item],
    tokenizer,
    cend_token: str = DEFAULT_CEND_TOKEN,
    decide_token: str = DEFAULT_DECIDE_TOKEN,
    max_length: int | None = None,
    pad_token_id: int | None = None,
    on_context_overflow: str = "left",
) -> DecisionV1Batch:
    if not items:
        raise ValueError("collate_decision_v1 needs at least one item")

    if on_context_overflow not in ("left", "error"):
        raise ValueError("on_context_overflow must be 'left' (cut the oldest context, recorded in the batch) or 'error'")
    cend_id = _token_id(tokenizer, cend_token)
    decide_id = _token_id(tokenizer, decide_token)
    pad_id = pad_token_id if pad_token_id is not None else getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0

    built = [_build_sequence(item, tokenizer, cend_id, decide_id, max_length, on_context_overflow) for item in items]
    seq_len = max(len(b[0]) for b in built)
    n_max = max(len(b[1]) for b in built)

    batch_size = len(items)
    input_ids = torch.full((batch_size, seq_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, seq_len), dtype=torch.long)
    candidate_positions = torch.zeros((batch_size, n_max), dtype=torch.long)
    candidate_mask = torch.zeros((batch_size, n_max), dtype=torch.bool)
    decision_positions = torch.zeros((batch_size,), dtype=torch.long)
    target_probs = torch.zeros((batch_size, n_max), dtype=torch.float32)
    target_mask = torch.zeros((batch_size, n_max), dtype=torch.bool)
    abstain_labels = torch.zeros((batch_size,), dtype=torch.float32)
    abstain_mask = torch.zeros((batch_size,), dtype=torch.bool)
    score_mask = torch.zeros((batch_size,), dtype=torch.bool)
    score_values = torch.zeros((batch_size,), dtype=torch.float32)
    fractional_mask = torch.zeros((batch_size,), dtype=torch.bool)
    ce_mask = torch.ones((batch_size,), dtype=torch.bool)

    for row, (item, (ids, positions, decision_position, _)) in enumerate(zip(items, built)):
        length = len(ids)
        n = len(positions)
        input_ids[row, :length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row, :length] = 1
        candidate_positions[row, :n] = torch.tensor(positions, dtype=torch.long)
        candidate_mask[row, :n] = True
        decision_positions[row] = decision_position
        target_mask[row, :n] = True

        if item.target["type"] == "hard_choice":
            target_probs[row, item.target["index"]] = 1.0
        elif item.target["type"] == "score":
            value = float(item.target["value"])
            score_mask[row] = True
            score_values[row] = value
            if score_label_kind(item) == "level":
                target_probs[row, int(round(value))] = 1.0
            else:
                fractional_mask[row] = True
                ce_mask[row] = False
        else:
            target_probs[row, :n] = torch.tensor(item.target["probs"], dtype=torch.float32)

        if item.abstain is not None:
            abstain_mask[row] = True
            abstain_labels[row] = 1.0 if item.abstain else 0.0

    return DecisionV1Batch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        candidate_positions=candidate_positions,
        candidate_mask=candidate_mask,
        decision_positions=decision_positions,
        target_probs=target_probs,
        target_mask=target_mask,
        abstain_labels=abstain_labels,
        abstain_mask=abstain_mask,
        ids=[item.id for item in items],
        score_mask=score_mask,
        score_values=score_values,
        fractional_mask=fractional_mask,
        ce_mask=ce_mask,
        context_tokens_dropped=torch.tensor([b[3] for b in built], dtype=torch.long),
    )
