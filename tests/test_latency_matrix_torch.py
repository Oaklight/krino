"""Tensor-level validity tests for the latency matrix helpers (need torch).

Each property is what a benchmarked optimisation relies on: a tree-mask slot
equals its own prefix+slot sequence, padding is inert, and a shared-prefix KV
cache reproduces the full prompt.  A tiny random Qwen3 keeps them CPU-fast.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from model.evaluation import latency_matrix as lm  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    cfg = transformers.Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3Model(cfg).eval().to(torch.float32)
    return model


def _inner(model):
    def run(**kw):
        with torch.inference_mode():
            return model(**kw)

    return run


def test_tree_slots_equal_prefix_plus_slot_alone(tiny):
    prefix = [5, 6, 7, 8, 9, 10]
    slots = [[20, 21], [30, 31, 32], [40]]
    ids = prefix + [t for s in slots for t in s]
    spans, pos = [], len(prefix)
    for s in slots:
        spans.append((pos, pos + len(s)))
        pos += len(s)
    mask, positions = lm.tree_mask_positions(len(prefix), spans, len(ids), "cpu")
    out = _inner(tiny)(
        input_ids=torch.tensor([ids]),
        attention_mask=mask[None, None],
        position_ids=torch.tensor([positions]),
    ).last_hidden_state[0]
    for (start, end), s in zip(spans, slots):
        ref = _inner(tiny)(input_ids=torch.tensor([prefix + s])).last_hidden_state[0, -1]
        assert torch.allclose(out[end - 1], ref, atol=1e-5)


def test_tree_mask_differs_from_causal_for_later_slots(tiny):
    prefix = [5, 6, 7]
    ids = prefix + [20, 21, 30, 31]
    spans = [(3, 5), (5, 7)]
    mask, positions = lm.tree_mask_positions(3, spans, len(ids), "cpu")
    assert not mask[5:7, 3:5].any()  # second slot cannot see the first
    assert mask[5:7, :3].all()
    assert positions == [0, 1, 2, 3, 4, 3, 4]


def test_batched_right_padding_matches_individual_forwards(tiny):
    seqs = [[1, 2, 3, 4, 5], [9, 8, 7], [4, 4, 4, 4, 4, 4, 4]]
    got = lm.batched_last_hidden(_inner(tiny), seqs, pad_id=0, device="cpu")
    for i, s in enumerate(seqs):
        ref = _inner(tiny)(input_ids=torch.tensor([s])).last_hidden_state[0, -1]
        assert torch.allclose(got[i], ref, atol=1e-5)


def test_prefix_kv_matches_full_prompts_and_is_not_a_trivial_pass(tiny):
    prefix = [3, 4, 5, 6, 7, 8, 9, 10, 11]
    suffixes = [[20, 21, 22], [30, 31], [40, 41, 42, 43]]
    got = lm.prefix_kv_last_hidden(_inner(tiny), prefix, suffixes, pad_id=0, device="cpu")
    for i, s in enumerate(suffixes):
        ref = _inner(tiny)(input_ids=torch.tensor([prefix + s])).last_hidden_state[0, -1]
        assert torch.allclose(got[i], ref, atol=1e-5)
    # Mutation check: a different prefix must change the result.
    other = lm.prefix_kv_last_hidden(_inner(tiny), [t + 1 for t in prefix], suffixes, pad_id=0, device="cpu")
    assert not torch.allclose(got, other, atol=1e-3)


def test_chunked_prefix_kv_matches_single_batch(tiny):
    prefix = [3, 4, 5, 6, 7, 8]
    suffixes = [[20 + i, 30 + i, 40 + (i % 3)][: 2 + i % 2] for i in range(5)]
    whole = lm.prefix_kv_last_hidden(_inner(tiny), prefix, suffixes, pad_id=0, device="cpu")
    chunked = lm.prefix_kv_last_hidden(_inner(tiny), prefix, suffixes, pad_id=0, device="cpu", chunk=2)
    assert whole.shape == chunked.shape == (5, 32)
    assert torch.allclose(whole, chunked, atol=1e-5)
