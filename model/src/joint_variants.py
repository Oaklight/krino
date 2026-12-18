"""Arm builders for the R1-R3 controlled matrix (``model/docs/decision-v1-r1r3.md``).

All four arms share one single-forward readout over ``context, candidates
[CEND]..., [DECIDE]``; they differ only in the axes under test:

==========  =========  ====  =====================  ===========
arm         head       LoRA  candidate loss         role
==========  =========  ====  =====================  ===========
r1          linear     no    hard CE                baseline
r2          joint MLP  no    hard CE                head effect
r3          joint MLP  yes   hard CE                LoRA effect
r2_kl       joint MLP  no    KL to teacher soft     loss effect
==========  =========  ====  =====================  ===========

Differences from ``JointDecisionModel`` (kept untouched):

* The forward reads ``last_hidden_state`` from a bare transformer (``AutoModel``,
  no LM head), so no ``[B, L, vocab]`` logits tensor is built and
  ``output_hidden_states`` is not set. Both matter for the memory benchmark.
* Heads run in float32 on a float32 copy of the gathered states; the backbone
  may be bf16. LoRA factors are float32 already (``model.src.lora``).
* ``[CEND]``/``[DECIDE]`` embedding rows can be made trainable through
  ``MarkerEmbedding`` without unfreezing the 151k-row table. Their rows are
  otherwise untrained, so a fully frozen backbone could not tell them apart
  from the resize default.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from model.src.joint_decision_model import CandidateReadoutHead, masked_softmax
from model.src.lora import inject_lora, lora_parameters


@dataclass(frozen=True)
class ArmSpec:
    name: str
    head: str  # "linear" | "joint"
    lora: bool
    loss: str  # "hard_ce" | "soft_kl"


ARMS: dict[str, ArmSpec] = {
    "r1": ArmSpec("r1", "linear", False, "hard_ce"),
    "r2": ArmSpec("r2", "joint", False, "hard_ce"),
    "r3": ArmSpec("r3", "joint", True, "hard_ce"),
    "r2_kl": ArmSpec("r2_kl", "joint", False, "soft_kl"),
}


class LinearCandidateHead(nn.Module):
    """``nn.Linear(H, 1)`` on a candidate's own [CEND] state; ignores the global state.

    The state is still contextual (causal attention over everything before it),
    but the head itself has no access to the [DECIDE] global summary.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, cend_hidden: torch.Tensor, decide_hidden: torch.Tensor) -> torch.Tensor:
        return self.linear(cend_hidden).squeeze(-1)


class MarkerEmbedding(nn.Module):
    """Input embedding where only the listed token ids have trainable rows.

    Wraps the frozen table; rows for ``marker_ids`` come from a small float32
    parameter initialised from the table's current values, so the optimizer
    never sees the full vocabulary.
    """

    def __init__(self, base: nn.Embedding, marker_ids: list[int]):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        ids = torch.tensor(marker_ids, dtype=torch.long, device=base.weight.device)
        self.register_buffer("marker_ids", ids, persistent=False)
        self.marker_rows = nn.Parameter(base.weight.detach()[ids].float().clone())

    @property
    def weight(
        self,
    ) -> torch.Tensor:  # HF code reads embed_tokens.weight for dtype/device
        return self.base.weight

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.base(ids)
        is_marker = ids.unsqueeze(-1) == self.marker_ids  # [..., K]
        hit = is_marker.any(dim=-1)
        if bool(hit.any()):
            slot = is_marker.long().argmax(dim=-1)[hit]
            out = out.clone()
            out[hit] = self.marker_rows[slot].to(out.dtype)
        return out


class JointVariantModel(nn.Module):
    """Single forward over a bare backbone; heads in float32."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        head: str,
        mlp_hidden: int | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        if head == "linear":
            self.candidate_head: nn.Module = LinearCandidateHead(hidden_size)
        elif head == "joint":
            self.candidate_head = CandidateReadoutHead(hidden_size, mlp_hidden)
        else:
            raise ValueError(f"unknown head {head!r}")
        self.candidate_head.float()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        candidate_positions: torch.Tensor,
        candidate_mask: torch.Tensor,
        decision_positions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            hidden = outputs.hidden_states[-1]
        batch_size, n_max = candidate_positions.shape
        hidden_size = hidden.shape[-1]
        cand_idx = candidate_positions.unsqueeze(-1).expand(batch_size, n_max, hidden_size)
        cend_hidden = torch.gather(hidden, 1, cand_idx).float()
        decide_idx = decision_positions.view(batch_size, 1, 1).expand(batch_size, 1, hidden_size)
        decide_hidden = torch.gather(hidden, 1, decide_idx).squeeze(1).float()
        cand_logits = self.candidate_head(cend_hidden, decide_hidden)
        cand_logits = cand_logits.masked_fill(~candidate_mask, float("-inf"))
        return {
            "cand_logits": cand_logits,
            "cand_probs": masked_softmax(cand_logits, candidate_mask),
        }


def _resolved_revision(model_name: str) -> str | None:
    """Commit hash of the cached HF snapshot (the snapshot directory name), if resolvable."""
    import os

    try:
        from huggingface_hub import snapshot_download

        return os.path.basename(snapshot_download(model_name, local_files_only=True))
    except Exception:  # local path, offline cache miss, or no hub: record nothing rather than guess
        return None


def load_bare_backbone(model_name: str, marker_tokens: list[str], dtype: torch.dtype | None, device):
    """Load a bare transformer plus tokenizer with ``marker_tokens`` as real vocab tokens.

    Returns ``(backbone, tokenizer, marker_ids, info)``; ``info`` carries the
    resolved commit hash so a run can record the exact weights.
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    existing = set(tokenizer.get_vocab())
    to_add = [t for t in marker_tokens if t not in existing]
    if to_add:
        tokenizer.add_special_tokens({"additional_special_tokens": to_add})
    kwargs = {"torch_dtype": dtype} if dtype is not None else {}
    backbone = AutoModel.from_pretrained(model_name, **kwargs)
    if to_add:
        backbone.resize_token_embeddings(len(tokenizer))
    rows = backbone.get_input_embeddings().weight.shape[0]
    if rows != len(tokenizer):
        raise RuntimeError(f"embedding rows {rows} != tokenizer size {len(tokenizer)}")
    marker_ids = [tokenizer.convert_tokens_to_ids(t) for t in marker_tokens]
    if any(i is None or i == tokenizer.unk_token_id for i in marker_ids) or len(set(marker_ids)) != len(marker_ids):
        raise RuntimeError(f"marker tokens did not resolve to distinct ids: {marker_ids}")
    backbone = backbone.to(device)
    info = {
        "model_name": model_name,
        "commit_hash": _resolved_revision(model_name),
        "hidden_size": int(backbone.config.hidden_size),
        "num_layers": int(backbone.config.num_hidden_layers),
        "tie_word_embeddings": bool(getattr(backbone.config, "tie_word_embeddings", False)),
    }
    return backbone, tokenizer, marker_ids, info


def build_arm_model(
    arm: ArmSpec,
    backbone: nn.Module,
    hidden_size: int,
    marker_ids: list[int],
    *,
    seed: int,
    lora: dict | None = None,
    train_markers: bool = True,
    mlp_hidden: int | None = None,
    device=None,
) -> JointVariantModel:
    """Freeze ``backbone``, apply the arm's axes, and build the head from ``seed``.

    Mutates ``backbone`` (freeze, optional embedding wrapper and LoRA), so pass
    a freshly loaded one per arm.
    """
    for p in backbone.parameters():
        p.requires_grad_(False)
    if train_markers:
        backbone.set_input_embeddings(MarkerEmbedding(backbone.get_input_embeddings(), marker_ids))
    if arm.lora:
        torch.manual_seed(seed)  # LoRA init is also a function of the seed
        if lora is None:
            raise ValueError(f"arm {arm.name} needs a lora config")
        n = inject_lora(
            backbone,
            targets=tuple(lora["targets"]),
            rank=lora["rank"],
            alpha=lora["alpha"],
            dropout=lora.get("dropout", 0.0),
            last_n_layers=lora.get("last_n_layers"),
        )
        if n == 0:
            raise RuntimeError("LoRA injection adapted no layers")
    torch.manual_seed(seed)  # head init depends on (seed, arm head type) only
    model = JointVariantModel(backbone, hidden_size, arm.head, mlp_hidden)
    if device is not None:
        model.candidate_head.to(device)
    return model


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Everything an arm trains: head, marker rows, LoRA factors (and nothing else)."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def trainable_summary(model: nn.Module) -> dict:
    groups = {"head": 0, "marker": 0, "lora": 0, "other": 0}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = (
            "head"
            if n.startswith("candidate_head")
            else "marker"
            if "marker_rows" in n
            else "lora"
            if "lora_" in n
            else "other"
        )
        groups[key] += p.numel()
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return {
        **groups,
        "total_trainable": sum(groups.values()),
        "frozen": frozen,
        "lora_tensors": len(lora_parameters(model)),
    }
