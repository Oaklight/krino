"""Decision V1 joint readout at K = 256 on a tiny random backbone: one forward, visibility, backward."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import AutoModel, Qwen3Config

from model.src import readout_ops as ro
from model.src.joint_variants import ARMS, build_arm_model

VOCAB, CEND, DECIDE = 300, 298, 299
K, CAND_LEN, CTX = 256, 3, 12


def bare(attn="sdpa"):
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=VOCAB,
        max_position_embeddings=8192,
    )
    torch.manual_seed(0)
    return AutoModel.from_config(
        cfg, attn_implementation=attn, torch_dtype=torch.float32
    )


def joint_item(k=K, seed=0):
    g = torch.Generator().manual_seed(seed)
    ctx = torch.randint(3, 250, (CTX,), generator=g).tolist()
    cands = [torch.randint(3, 250, (CAND_LEN,), generator=g).tolist() for _ in range(k)]
    return ctx, cands


def pack(ctx, cands):
    seq, pos = list(ctx), []
    for c in cands:
        seq += c + [CEND]
        pos.append(len(seq) - 1)
    seq.append(DECIDE)
    t = lambda v: torch.tensor([v])
    return {
        "input_ids": t(seq),
        "attention_mask": torch.ones(1, len(seq), dtype=torch.long),
        "candidate_positions": t(pos),
        "candidate_mask": torch.ones(1, len(pos), dtype=torch.bool),
        "decision_positions": torch.tensor([len(seq) - 1]),
    }


def model_for(arm="r3", attn="sdpa"):
    return build_arm_model(
        ARMS[arm],
        bare(attn),
        64,
        [CEND, DECIDE],
        seed=0,
        lora={"targets": ("q_proj", "v_proj"), "rank": 4, "alpha": 8, "dropout": 0.0},
        mlp_hidden=32,
    )


@torch.no_grad()
def test_k256_is_one_call_one_sequence_with_k_markers():
    m = model_for().eval()
    batch = pack(*joint_item())
    with ro.ForwardGuard(m.backbone) as g:
        out = m(**batch)
    g.require_joint(n_items=1)
    assert out["cand_logits"].shape == (1, K)
    assert batch["input_ids"].shape[1] == CTX + K * (CAND_LEN + 1) + 1


@torch.no_grad()
def test_own_cend_state_sees_only_earlier_candidates_but_decide_sees_all():
    m = model_for().eval()
    ctx, cands = joint_item()
    base = pack(ctx, cands)
    j = 200
    changed = [list(c) for c in cands]
    changed[j] = [t + 1 for t in changed[j]]
    other = pack(ctx, changed)
    h0 = ro.encode(m.backbone, base["input_ids"], base["attention_mask"])
    h1 = ro.encode(m.backbone, other["input_ids"], other["attention_mask"])
    pos = base["candidate_positions"][0]
    # exact: states before the change are bit-identical; at and after it they move
    assert torch.equal(h0[0, pos[:j]], h1[0, pos[:j]])
    assert not torch.allclose(h0[0, pos[j]], h1[0, pos[j]])
    # [DECIDE] sees every candidate, so a late change reaches the score of an early one
    o0, o1 = m(**base)["cand_logits"], m(**other)["cand_logits"]
    assert not torch.allclose(o0[0, :j], o1[0, :j])


def _grads(m, batch, target):
    for p in m.parameters():
        p.grad = None
    out = m(**batch)
    logp = torch.log_softmax(out["cand_logits"], -1)
    (-(target * logp).sum()).backward()
    return {
        n: p.grad.clone()
        for n, p in m.named_parameters()
        if p.requires_grad and p.grad is not None
    }


def test_k256_backward_reaches_head_markers_and_lora_and_is_finite():
    m = model_for().train()
    batch = pack(*joint_item())
    target = torch.zeros(1, K)
    target[0, 17] = 1.0
    grads = _grads(m, batch, target)
    groups = {"candidate_head": 0, "marker_rows": 0, "lora_": 0}
    for name, g in grads.items():
        assert torch.isfinite(g).all(), name
        for key in groups:
            if key in name and g.abs().sum() > 0:
                groups[key] += 1
    assert all(v > 0 for v in groups.values()), groups


def test_fractional_target_uses_existing_soft_loss_and_abstain_is_a_candidate():
    from model.training.decision_v1_losses import soft_distribution_loss

    m = model_for().train()
    batch = pack(*joint_item(k=33))
    soft = torch.full((1, 33), 0.0)
    soft[0, 4], soft[0, 5], soft[0, 32] = (
        0.5,
        0.25,
        0.25,
    )  # candidate 32 stands for abstain
    loss = soft_distribution_loss(
        m(**batch)["cand_logits"], soft, batch["candidate_mask"]
    )
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0


def test_gradient_checkpointing_gives_the_same_gradients():
    batch = pack(*joint_item(k=64))
    target = torch.zeros(1, 64)
    target[0, 3] = 1.0
    plain = model_for().train()
    ref = _grads(plain, batch, target)
    ck = model_for().train()
    ck.backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    assert ck.backbone.is_gradient_checkpointing
    got = _grads(ck, batch, target)
    assert ref.keys() == got.keys()
    for name in ref:
        assert torch.allclose(ref[name], got[name], atol=1e-5, rtol=1e-4), name


@torch.no_grad()
def test_batched_joint_with_right_padding_equals_solo_items():
    m = model_for().eval()
    a, b = pack(*joint_item(k=8, seed=1)), pack(*joint_item(k=20, seed=2))
    la, lb = a["input_ids"].shape[1], b["input_ids"].shape[1]
    L = max(la, lb)
    ids = torch.zeros(2, L, dtype=torch.long)
    att = torch.zeros(2, L, dtype=torch.long)
    ids[0, :la], ids[1, :lb] = a["input_ids"][0], b["input_ids"][0]
    att[0, :la], att[1, :lb] = 1, 1
    cp = torch.zeros(2, 20, dtype=torch.long)
    cm = torch.zeros(2, 20, dtype=torch.bool)
    cp[0, :8], cp[1] = a["candidate_positions"][0], b["candidate_positions"][0]
    cm[0, :8], cm[1] = True, True
    dec = torch.tensor([la - 1, lb - 1])
    both = m(ids, att, cp, cm, dec)["cand_logits"]
    assert torch.allclose(both[0, :8], m(**a)["cand_logits"][0], atol=1e-4)
    assert torch.allclose(both[1], m(**b)["cand_logits"][0], atol=1e-4)
    assert torch.isinf(both[0, 8:]).all()


@torch.no_grad()
def test_variant_model_never_runs_an_lm_head_but_v0_does():
    """Hidden-state-only matters at large K: v0 builds [B, L, vocab] logits and all hidden states."""
    from transformers import AutoModelForCausalLM

    from model.src.joint_decision_model import JointDecisionModel

    batch = pack(*joint_item(k=64))
    variant = model_for("r2").eval()
    assert not any(hasattr(m, "lm_head") for m in variant.modules())
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=VOCAB,
        max_position_embeddings=8192,
    )
    v0 = JointDecisionModel(
        AutoModelForCausalLM.from_config(cfg), 64, abstention=False, mlp_hidden=32
    ).eval()
    shapes = []
    v0.backbone.lm_head.register_forward_hook(
        lambda m, a, o: shapes.append(tuple(o.shape))
    )
    v0(**batch)
    assert shapes == [
        (1, batch["input_ids"].shape[1], VOCAB)
    ]  # full-sequence vocabulary logits were built


@torch.no_grad()
def test_joint_readout_bf16_backbone_matches_fp32_within_bound():
    m32 = model_for("r2").eval()
    m16 = model_for("r2").eval()
    m16.load_state_dict(m32.state_dict())
    m16.backbone.to(torch.bfloat16)  # heads stay float32 by construction
    batch = pack(*joint_item(k=64))
    z32, z16 = m32(**batch)["cand_logits"], m16(**batch)["cand_logits"]
    rep = ro.parity(z32, z16)
    assert rep["max_abs"] < 0.05 * max(1.0, float(z32.abs().max())), rep
