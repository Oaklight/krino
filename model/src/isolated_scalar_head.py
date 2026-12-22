"""Scalar baseline head for P0-C factorial (shared linear)."""
from __future__ import annotations
import torch
from torch import nn
class ScalarHead(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.proj = nn.Linear(hidden_size, 1)
    def forward(self, states: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        logits = self.proj(states.float()).squeeze(-1)
        return logits.masked_fill(~valid, float("-inf"))
