"""Krino Architecture v0: single-forward joint candidate decision model.

One causal-LM forward pass sees the whole structured prompt -- context, every
candidate text each ending in a ``[CEND]`` marker, and a final ``[DECIDE]``
marker -- and the candidate/abstention heads read out from that one pass'
hidden states. There is no generation and no per-candidate re-forward: this is
the architectural delta from ``model.src.decision_model.DecisionModel``'s
option-marker readout, which uses a cached prefix plus one-or-more chunked
suffix forwards to bound memory on long candidate lists. v0 trades that
chunking for simplicity and makes one forward call per batch; it has not been
benchmarked against the chunked path at long N (see
``model/scripts/bench_decision_v1_latency.py``).

[CEND] and [DECIDE] are added as new special tokens (not reused existing
tokens like eos/sep, the convention in ``model.src.marker``) so the candidate
boundary and the decision point are unambiguous regardless of what the
backbone's own eos/sep/pad happen to be. Adding tokens means
``resize_token_embeddings`` must run before training or inference; this is the
first code path in this repo to do that (see ``load_joint_backbone``), so new
embedding rows start at the model's default init and are not pretrained on
these markers' positions -- expect them to need as much fine-tuning as any
newly initialized head.

One readout serves all three task types: choice scores each candidate, NoUL
scores "yes"/"no", and score scores the ordered rubric level descriptions and
adds ``expected_level`` (the softmax-weighted level index). There is no separate
regression or ordinal head.

Softmax over candidates is NOT a calibrated probability by construction, and
the readout sees the full left-to-right prompt so candidate order can affect
its logits by ordinary causal-attention position effects (it is not
permutation-invariant). See ``model/docs/decision-v1.md`` for the full
limitations list.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_CEND_TOKEN = "[CEND]"
DEFAULT_DECIDE_TOKEN = "[DECIDE]"
DEFAULT_BACKBONE = "Qwen/Qwen3-0.6B"


def load_joint_backbone(
    model_name: str = DEFAULT_BACKBONE,
    cend_token: str = DEFAULT_CEND_TOKEN,
    decide_token: str = DEFAULT_DECIDE_TOKEN,
    dtype: torch.dtype | None = None,
    device: str | torch.device | None = None,
):
    """Load a causal LM + tokenizer with [CEND]/[DECIDE] as real vocab tokens.

    Returns ``(model, tokenizer, cend_id, decide_id)``. Verifies the tokens
    are not aliased to ``unk`` and that the embedding matrix was actually
    resized to match the tokenizer -- a silent shape mismatch here would
    corrupt every candidate/decision readout.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    existing = set(tokenizer.get_vocab().keys())
    to_add = [t for t in (cend_token, decide_token) if t not in existing]
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})

    load_kwargs = {}
    if dtype is not None:
        # transformers>=4.49 (this repo's floor) only accepts torch_dtype;
        # newer transformers accept it too via a deprecation shim, so this
        # works across the pinned range without a version check.
        load_kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    if to_add:
        model.resize_token_embeddings(len(tokenizer))
    if device is not None:
        model = model.to(device)

    cend_id = tokenizer.convert_tokens_to_ids(cend_token)
    decide_id = tokenizer.convert_tokens_to_ids(decide_token)
    if cend_id == tokenizer.unk_token_id or decide_id == tokenizer.unk_token_id:
        raise RuntimeError("[CEND]/[DECIDE] resolved to the unk token; add_special_tokens failed")
    vocab_size = model.get_input_embeddings().weight.shape[0]
    if vocab_size != len(tokenizer):
        raise RuntimeError(
            f"embedding matrix has {vocab_size} rows but tokenizer has {len(tokenizer)} "
            "tokens -- resize_token_embeddings did not take effect"
        )
    return model, tokenizer, cend_id, decide_id


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax over ``logits`` restricted to ``mask``; masked-out entries get 0."""
    masked = logits.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(masked, dim=dim)
    return torch.nan_to_num(probs, nan=0.0)


class CandidateReadoutHead(nn.Module):
    """Vectorized MLP over [CEND state, DECIDE state, elementwise product] -> logit."""

    def __init__(self, hidden_size: int, mlp_hidden: int | None = None):
        super().__init__()
        mlp_hidden = mlp_hidden or hidden_size
        self.net = nn.Sequential(
            nn.Linear(hidden_size * 3, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(self, cend_hidden: torch.Tensor, decide_hidden: torch.Tensor) -> torch.Tensor:
        # cend_hidden: [B, Nmax, H]; decide_hidden: [B, H]
        decide_expand = decide_hidden.unsqueeze(1).expand_as(cend_hidden)
        features = torch.cat([cend_hidden, decide_expand, cend_hidden * decide_expand], dim=-1)
        return self.net(features).squeeze(-1)  # [B, Nmax]


class AbstentionHead(nn.Module):
    """Bernoulli q = P(abstain) from the final [DECIDE] global state."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, decide_hidden: torch.Tensor) -> torch.Tensor:
        return self.linear(decide_hidden).squeeze(-1)  # [B]


class JointDecisionModel(nn.Module):
    """One forward over (context, candidates, [CEND]s, [DECIDE]) -> candidate + abstain probs."""

    def __init__(self, backbone: nn.Module, hidden_size: int, abstention: bool = True, mlp_hidden: int | None = None):
        super().__init__()
        self.backbone = backbone
        self.candidate_head = CandidateReadoutHead(hidden_size, mlp_hidden)
        self.abstention_head = AbstentionHead(hidden_size) if abstention else None
        # Heads are plain float32 nn.Linear by default; a backbone loaded in
        # bfloat16/float16 (common for Qwen checkpoints, whose config pins a
        # non-float32 torch_dtype that transformers honors by default) would
        # otherwise fail at the first matmul with a dtype mismatch.
        backbone_params = list(backbone.parameters())
        if backbone_params:
            backbone_dtype = backbone_params[0].dtype
            self.candidate_head = self.candidate_head.to(dtype=backbone_dtype)
            if self.abstention_head is not None:
                self.abstention_head = self.abstention_head.to(dtype=backbone_dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_positions: torch.Tensor,
        candidate_mask: torch.Tensor,
        decision_positions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )
        hidden = outputs.hidden_states[-1]  # [B, L, H] -- the one and only forward call
        batch_size, n_max = candidate_positions.shape
        hidden_size = hidden.shape[-1]

        cand_idx = candidate_positions.unsqueeze(-1).expand(batch_size, n_max, hidden_size)
        cend_hidden = torch.gather(hidden, 1, cand_idx)

        decide_idx = decision_positions.view(batch_size, 1, 1).expand(batch_size, 1, hidden_size)
        decide_hidden = torch.gather(hidden, 1, decide_idx).squeeze(1)

        cand_logits = self.candidate_head(cend_hidden, decide_hidden)
        cand_logits = cand_logits.masked_fill(~candidate_mask, float("-inf"))
        cand_probs = masked_softmax(cand_logits, candidate_mask)

        # Expected position under the candidate softmax. Meaningful only for
        # score items, whose candidates are rubric levels in ascending order;
        # it is derived from the same shared candidate scorer, not a second head.
        levels = torch.arange(n_max, device=cand_probs.device, dtype=cand_probs.dtype)
        result = {
            "cand_logits": cand_logits,
            "cand_probs": cand_probs,
            "expected_level": (cand_probs * levels).sum(dim=-1),
        }

        if self.abstention_head is not None:
            abstain_logit = self.abstention_head(decide_hidden)
            q = torch.sigmoid(abstain_logit)
            result["abstain_logit"] = abstain_logit
            result["abstain_prob"] = q
            result["joint_candidate_probs"] = cand_probs * (1.0 - q).unsqueeze(-1)
            result["joint_abstain_prob"] = q

        return result
