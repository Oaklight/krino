"""Teacher-target loss and plan reading (torch required; skipped without it)."""

import json
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.scripts import train_panel2_lora as t  # noqa: E402


def row(teacher, gold=1, q_type="choice"):
    n = 2 if teacher is None else len(teacher)
    return t.Row("r", "train", q_type, "s", "i", [str(i) for i in range(n)], gold,
                 list(t.CODES[:n]), "src", teacher)


def test_gold_mode_is_the_shipped_loss():
    values = torch.tensor([0.2, 1.0, -0.3])
    gold = t.target_loss(values, 1, "onehot")
    out = t.blend_target(gold, values, row([0.2, 0.7, 0.1]), "gold", 0.5)
    assert torch.equal(out, gold)


def test_teacher_kl_zero_when_model_matches_teacher():
    teacher = [0.2, 0.5, 0.3]
    values = torch.log(torch.tensor(teacher))
    assert abs(float(t.teacher_kl(values, teacher))) < 1e-6


def test_teacher_kl_matches_manual_value_and_is_nonnegative():
    teacher = [0.9, 0.1]
    values = torch.tensor([0.0, 0.0])
    manual = 0.9 * math.log(0.9 / 0.5) + 0.1 * math.log(0.1 / 0.5)
    assert abs(float(t.teacher_kl(values, teacher)) - manual) < 1e-5


def test_hybrid_is_the_weighted_mix_and_teacher_ignores_gold():
    values = torch.tensor([0.3, -0.1, 0.5], requires_grad=True)
    r = row([0.1, 0.8, 0.1], gold=2)
    gold = t.target_loss(values, 2, "onehot")
    kl = t.teacher_kl(values, r.teacher)
    hybrid = t.blend_target(gold, values, r, "hybrid", 0.25)
    assert abs(float(hybrid) - (0.75 * float(gold) + 0.25 * float(kl))) < 1e-6
    assert abs(float(t.blend_target(gold, values, r, "teacher", 0.25)) - float(kl)) < 1e-6
    hybrid.backward()
    assert values.grad is not None


def test_missing_teacher_is_an_error_not_a_fallback():
    values = torch.zeros(2)
    with pytest.raises(ValueError):
        t.blend_target(torch.zeros(()), values, row(None), "teacher", 0.5)


def test_build_rows_reads_and_validates_teacher_target():
    def plan(target):
        recs = []
        for i, text in enumerate(["alpha", "beta"]):
            recs.append({"row_id": "c:1", "split": "train", "q_type": "choice", "option_index": i,
                         "label": 1 if i == 1 else 0, "prefix": "State: x\nQuestion: q",
                         "suffix": f"Option: {text}", **({"teacher_target": target} if target else {})})
        return "\n".join(json.dumps(r) for r in recs).encode()
    rows, _, _ = t.build_rows(plan([0.25, 0.75]), noul_gold="role")
    assert rows[0].teacher == [0.25, 0.75]
    with pytest.raises(ValueError):
        t.build_rows(plan([0.9, 0.9]), noul_gold="role")
