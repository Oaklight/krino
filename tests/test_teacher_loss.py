"""Soft-target loss and teacher attachment in the panel-2 trainer (needs torch)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from model.scripts.train_panel2_lora import build_rows, target_loss, teacher_kl  # noqa: E402


def test_kl_zero_at_teacher_and_positive_elsewhere():
    probs = [0.7, 0.2, 0.1]
    logits = torch.log(torch.tensor(probs))
    assert float(teacher_kl(logits, probs)) == pytest.approx(0.0, abs=1e-6)
    assert float(teacher_kl(torch.zeros(3), probs)) > 0.05


def test_kl_gradient_matches_soft_cross_entropy():
    probs = [0.6, 0.3, 0.1]
    a = torch.tensor([0.2, -0.1, 0.4], requires_grad=True)
    b = a.detach().clone().requires_grad_(True)
    teacher_kl(a, probs).backward()
    (-(torch.tensor(probs) * torch.log_softmax(b, 0)).sum()).backward()
    assert torch.allclose(a.grad, b.grad, atol=1e-6)


def test_one_hot_teacher_equals_ce():
    values = torch.tensor([0.3, 1.2, -0.5])
    assert float(teacher_kl(values, [0.0, 1.0, 0.0])) == pytest.approx(
        float(target_loss(values, 1, "onehot")), abs=1e-6)


def _plan(rows):
    out = []
    for n, (qt, texts, gold) in enumerate(rows):
        for i, text in enumerate(texts):
            out.append({"row_id": f"corpus:r-{n}", "q_type": qt, "option_index": i,
                        "label": int(i == gold), "polarity": None, "answerable": True,
                        "prefix": "State: s\nQuestion: q?", "suffix": f"Option: {text}\nDoes this option correctly answer the question? Answer:",
                        "internal_split": "train"})
    return "".join(json.dumps(r) + "\n" for r in out).encode()


def test_build_rows_attaches_teacher_and_checks_length():
    data = _plan([("choice", ["a", "b", "c"], 1)])
    rows, _, _ = build_rows(data, noul_gold="role", teacher_targets={"corpus:r-0": [0.1, 0.8, 0.1]})
    assert rows[0].teacher == [0.1, 0.8, 0.1]
    rows, _, _ = build_rows(data, noul_gold="role", teacher_targets={})
    assert rows[0].teacher is None
    with pytest.raises(ValueError):
        build_rows(data, noul_gold="role", teacher_targets={"corpus:r-0": [0.5, 0.5]})


def test_dispatch_route_sends_types_to_the_right_loss():
    from model.scripts.train_panel2_lora import dispatch_loss

    soft, gold = (lambda: "soft"), (lambda: "gold")
    kinds = {"choice"}
    assert dispatch_loss("route", "choice", 0.5, kinds, soft, gold) == "soft"
    assert dispatch_loss("route", "noul", 0.5, kinds, soft, gold) == "gold"
    assert dispatch_loss("route", "score", 0.5, kinds, soft, gold) == "gold"
    assert dispatch_loss("ce", "choice", 0.5, kinds, soft, gold) == "gold"
    assert dispatch_loss("kl", "noul", 0.5, kinds, soft, gold) == "soft"


def test_dispatch_hybrid_mixes_by_alpha():
    from model.scripts.train_panel2_lora import dispatch_loss

    out = dispatch_loss("hybrid", "choice", 0.25, set(), lambda: 4.0, lambda: 8.0)
    assert out == pytest.approx(0.25 * 8.0 + 0.75 * 4.0)


def test_load_checkpoint_state_adapter_is_strict():
    from model.scripts.train_panel2_lora import load_checkpoint_state

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Linear(2, 2)
            self.lora_a = torch.nn.Parameter(torch.zeros(2))

    model = Tiny()
    base_before = model.base.weight.clone()
    load_checkpoint_state(model, {"lora": {"lora_a": torch.ones(2)}})
    assert torch.equal(model.lora_a.data, torch.ones(2))
    assert torch.equal(model.base.weight, base_before)
    with pytest.raises(RuntimeError):
        load_checkpoint_state(model, {"lora": {}})
    with pytest.raises(RuntimeError):
        load_checkpoint_state(model, {"lora": {"lora_a": torch.ones(2),
                                               "lora_b": torch.ones(2)}})
