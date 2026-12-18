"""CPU-friendly stub tokenizer/backbone for decision-v1 tests.

Follows the stub-module convention used across the repo's existing tests
(e.g. tests/test_answerable_head.py): a deterministic fake tokenizer and a
tiny torch.nn.Module backbone, no real model download.
"""

from __future__ import annotations

import torch
from torch import nn


class StubTokenizer:
    """Deterministic fake tokenizer: one id per (text, position) via char code."""

    pad_token_id = 0
    unk_token_id = 999

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._next_id = 10

    def convert_tokens_to_ids(self, token: str) -> int:
        """Only tokens registered via add_special_tokens resolve; anything
        else is unk -- this lets tests exercise the "token never added" path."""
        return self._vocab.get(token, self.unk_token_id)

    def add_special_tokens(self, mapping: dict) -> int:
        added = 0
        for token in mapping.get("additional_special_tokens", []):
            if token not in self._vocab:
                self._vocab[token] = self._next_id
                self._next_id += 1
                added += 1
        return added

    def __call__(self, text, add_special_tokens: bool = False, **kwargs):
        ids = [3 + (ord(ch) % 5) for ch in text]
        return {"input_ids": ids}

    def __len__(self) -> int:
        return self._next_id


class _Output:
    def __init__(self, hidden_states):
        self.hidden_states = hidden_states


class CallCountingBackbone(nn.Module):
    """Embedding + per-position linear mix; records how many times forward() ran."""

    def __init__(self, vocab_size: int = 64, hidden_size: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.mix = nn.Linear(hidden_size, hidden_size)
        self.call_count = 0

    def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
        self.call_count += 1
        hidden = self.mix(self.embedding(input_ids))
        return _Output(hidden_states=[hidden])


class CausalCumsumBackbone(nn.Module):
    """A real causal dependency: hidden[t] = running mean of embeddings[0..t].

    Token t's hidden state provably does not depend on any token after it, so
    this is enough to test for no-leakage without needing a real Qwen model.
    """

    def __init__(self, vocab_size: int = 64, hidden_size: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.call_count = 0

    def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
        self.call_count += 1
        embedded = self.embedding(input_ids)  # [B, L, H]
        cumsum = torch.cumsum(embedded, dim=1)
        counts = torch.arange(1, embedded.shape[1] + 1, device=embedded.device).view(1, -1, 1)
        hidden = cumsum / counts
        return _Output(hidden_states=[hidden])
