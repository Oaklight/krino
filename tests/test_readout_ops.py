"""Kernels shared by every readout, checked on a tiny random Qwen3 (CPU, no downloads)."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import AutoModelForCausalLM, Qwen3Config

from model.src import readout_ops as ro


def tiny(attn: str = "sdpa", dtype=torch.float32, vocab: int = 300, tie: bool = True):
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=vocab,
        max_position_embeddings=8192,
        tie_word_embeddings=tie,
    )
    cfg._attn_implementation = attn
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(
        cfg, attn_implementation=attn, torch_dtype=dtype
    ).eval()


def ids(n: int, seed: int = 0, vocab: int = 300) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, vocab, (n,), generator=g).tolist()


@torch.no_grad()
def test_hidden_only_read_equals_full_logits_slice():
    model = tiny()
    x = torch.tensor([ids(40)])
    full = model(input_ids=x).logits[0, [5, 39]][:, [7, 11, 200]]
    h = ro.encode(model, x)[0, [5, 39]]
    got = ro.read_logits(h, ro.head_weight(model), [7, 11, 200])
    assert torch.allclose(full, got, atol=1e-5)


@torch.no_grad()
def test_hidden_only_path_builds_no_vocab_logits():
    model = tiny(vocab=2000)
    seen = []
    handle = model.lm_head.register_forward_hook(lambda m, a, o: seen.append(o.shape))
    ro.encode(model, torch.tensor([ids(64)]))
    handle.remove()
    assert seen == []  # the LM head never ran


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
@torch.no_grad()
def test_tree_one_forward_matches_replicated_causal(attn):
    model = tiny(attn)
    prefix, widths = 30, [3, 5, 4, 3]
    seq = ids(prefix + sum(widths))
    tree = ro.forward_tree(model, seq, prefix, widths)
    ref = ro.forward_tree_replicated(model, seq, prefix, widths, chunk=3)
    assert torch.allclose(tree, ref, atol=1e-4), float((tree - ref).abs().max())


@torch.no_grad()
def test_tree_slots_are_order_invariant_and_isolated():
    model = tiny()
    prefix, widths = 20, [4, 4, 4]
    seq = ids(prefix + 12)
    base = ro.forward_tree(model, seq, prefix, widths)
    swapped = (
        seq[:prefix]
        + seq[prefix + 8 :]
        + seq[prefix + 4 : prefix + 8]
        + seq[prefix : prefix + 4]
    )
    again = ro.forward_tree(model, swapped, prefix, widths)
    # slot j of the new sequence is slot 2-j of the old one
    assert torch.allclose(again[0], base[2], atol=1e-5)
    assert torch.allclose(again[1], base[1], atol=1e-5)
    assert torch.allclose(again[2], base[0], atol=1e-5)


@torch.no_grad()
def test_boolean_mask_is_wrong_under_eager_and_additive_is_right():
    """Why the mask is additive: eager adds the mask to the scores, so True adds +1 and False adds 0."""
    model = tiny("eager")
    prefix, widths = 20, [4, 4, 4]
    seq = ids(32)
    tree = ro.tree_inputs(prefix, widths)
    x = torch.tensor([seq])
    good = ro.encode(
        model, x, tree.attention_bias(torch.float32), tree.position_ids[None]
    )[0, tree.read_positions]
    bad = ro.encode(model, x, tree.allowed[None, None], tree.position_ids[None])[
        0, tree.read_positions
    ]
    ref = ro.forward_tree_replicated(model, seq, prefix, widths)
    assert torch.allclose(good, ref, atol=1e-4)
    assert not torch.allclose(
        bad, ref, atol=1e-2
    )  # the silent failure this module prevents


def test_flash_attention_refuses_tree_and_names_the_fallback(monkeypatch):
    model = tiny()
    monkeypatch.setattr(ro, "attn_implementation", lambda m: "flash_attention_2")
    with pytest.raises(NotImplementedError, match="forward_tree_replicated"):
        ro.forward_tree(model, ids(10), 6, [2, 2])


@torch.no_grad()
def test_causal_mask_later_tokens_never_change_earlier_states():
    model = tiny()
    a = ids(50)
    b = a[:30] + ids(20, seed=9)
    ha, hb = (
        ro.encode(model, torch.tensor([a]))[0],
        ro.encode(model, torch.tensor([b]))[0],
    )
    assert torch.equal(ha[:30], hb[:30])
    assert not torch.allclose(ha[30:], hb[30:])


@torch.no_grad()
def test_right_padded_batch_equals_solo_sequences():
    model = tiny()
    s1, s2 = ids(24, 1), ids(40, 2)
    batch = torch.zeros(2, 40, dtype=torch.long)
    mask = torch.zeros(2, 40, dtype=torch.long)
    batch[0, :24], batch[1] = torch.tensor(s1), torch.tensor(s2)
    mask[0, :24], mask[1] = 1, 1
    hb = ro.encode(model, batch, mask)
    h1 = ro.encode(model, torch.tensor([s1]))[0]
    h2 = ro.encode(model, torch.tensor([s2]))[0]
    assert torch.allclose(hb[0, :24], h1, atol=1e-5)
    assert torch.allclose(hb[1], h2, atol=1e-5)


@torch.no_grad()
def test_guard_accepts_one_joint_sequence():
    model = tiny()
    with ro.ForwardGuard(model) as g:
        ro.encode(model, torch.tensor([ids(64)]))
    g.require_joint(n_items=1)
    assert g.stats.calls == 1 and g.stats.sequences == 1


@torch.no_grad()
def test_guard_rejects_a_batch_of_k_pointwise_rows_even_though_it_is_one_call():
    model = tiny()
    k = 8
    with ro.ForwardGuard(model) as g:
        ro.encode(model, torch.tensor([ids(20, s) for s in range(k)]))
    assert g.stats.calls == 1 and g.stats.sequences == k
    with pytest.raises(ro.JointForwardViolation, match="8 sequence"):
        g.require_joint(n_items=1)


@torch.no_grad()
def test_guard_rejects_k_separate_calls_and_tree_replicated_is_not_joint():
    model = tiny()
    with ro.ForwardGuard(model) as g:
        for s in range(4):
            ro.encode(model, torch.tensor([ids(16, s)]))
    with pytest.raises(ro.JointForwardViolation):
        g.require_joint(1)
    with ro.ForwardGuard(model) as g2:
        ro.forward_tree_replicated(model, ids(20), 8, [4, 4, 4])
    with pytest.raises(ro.JointForwardViolation):
        g2.require_joint(1)
    with ro.ForwardGuard(model) as g3:
        ro.forward_tree(model, ids(20), 8, [4, 4, 4])
    g3.require_joint(1)


@torch.no_grad()
def test_guard_detaches_its_hook():
    model = tiny()
    with ro.ForwardGuard(model) as g:
        ro.encode(model, torch.tensor([ids(8)]))
    ro.encode(model, torch.tensor([ids(8)]))
    assert g.stats.calls == 1


@torch.no_grad()
def test_bf16_vs_fp32_parity_is_bounded_and_decision_stable():
    m32 = tiny()
    m16 = copy.deepcopy(m32).to(torch.bfloat16)
    x = torch.tensor([ids(96)])
    pos = torch.tensor([[10, 40, 70, 95]])
    ids_ = [5, 9, 100, 250]
    z32 = ro.read_logits(
        ro.gather_states(ro.encode(m32, x), pos), ro.head_weight(m32), ids_
    )
    z16 = ro.read_logits(
        ro.gather_states(ro.encode(m16, x), pos), ro.head_weight(m16), ids_
    )
    rep = ro.parity(z32, z16)
    assert rep["max_rel"] < 0.1, rep
    assert rep["argmax_agree"], rep


def test_mask_bytes_is_quadratic():
    assert ro.mask_bytes(1000, torch.bfloat16) == 2_000_000
    assert ro.mask_bytes(2000, torch.float32) == 16_000_000
