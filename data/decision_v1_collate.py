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
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from data.decision_v1 import DecisionV1Item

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
) -> tuple[list[int], list[int], int]:
    context_ids = _encode(tokenizer, item.context)

    candidate_token_runs = [_encode(tokenizer, c) for c in item.candidates]
    tail_len = sum(len(run) + 1 for run in candidate_token_runs) + 1  # +[CEND] each, +[DECIDE]

    if max_length is not None:
        budget = max_length - tail_len
        if budget < 0:
            raise ValueError(
                f"item {item.id!r}: candidates + [DECIDE] need {tail_len} tokens, "
                f"which already exceeds max_length={max_length}"
            )
        if len(context_ids) > budget:
            context_ids = context_ids[-budget:]  # keep the most recent context

    ids = list(context_ids)
    candidate_positions = []
    for run in candidate_token_runs:
        ids.extend(run)
        ids.append(cend_id)
        candidate_positions.append(len(ids) - 1)
    ids.append(decide_id)
    decision_position = len(ids) - 1

    return ids, candidate_positions, decision_position


def collate_decision_v1(
    items: list[DecisionV1Item],
    tokenizer,
    cend_token: str = DEFAULT_CEND_TOKEN,
    decide_token: str = DEFAULT_DECIDE_TOKEN,
    max_length: int | None = None,
    pad_token_id: int | None = None,
) -> DecisionV1Batch:
    if not items:
        raise ValueError("collate_decision_v1 needs at least one item")

    cend_id = _token_id(tokenizer, cend_token)
    decide_id = _token_id(tokenizer, decide_token)
    pad_id = pad_token_id if pad_token_id is not None else getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = 0

    built = [_build_sequence(item, tokenizer, cend_id, decide_id, max_length) for item in items]
    seq_len = max(len(ids) for ids, _, _ in built)
    n_max = max(len(positions) for _, positions, _ in built)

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

    for row, (item, (ids, positions, decision_position)) in enumerate(zip(items, built)):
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
    )
