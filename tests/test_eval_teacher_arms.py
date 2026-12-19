import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model" / "scripts"))
import eval_teacher_arms as ev  # noqa: E402


def test_position_bias_detects_slot_zero_preference(tmp_path):
    rows = []
    for i in range(400):
        gold = i % 4
        rows.append({"ok": int(gold == 0), "k": 4, "gold": gold, "pred": 0})
    bias = ev.position_bias(rows)["4"]
    assert bias["accuracy_spread"] == 1.0
    assert bias["pred_vs_gold_slot_tv"] == 0.75


def test_unbiased_model_has_zero_slot_tv():
    rows = [{"ok": 1, "k": 4, "gold": i % 4, "pred": i % 4} for i in range(400)]
    bias = ev.position_bias(rows)["4"]
    assert bias["pred_vs_gold_slot_tv"] == 0.0 and bias["accuracy_spread"] == 0.0


def test_end_to_end_paired_delta(tmp_path):
    plan = tmp_path / "plan.jsonl"
    plan.write_text("".join(json.dumps({"row_id": f"r{i}", "teacher_target": [0.1, 0.9]}) + "\n" for i in range(60)))
    def write(name, good):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps({"row_id": f"r{i}", "q_type": "noul", "source": "s", "gold": 1,
                                            "logits": [0.0, 2.0] if i < good else [2.0, 0.0]}) + "\n" for i in range(60)))
        return path
    out = tmp_path / "o.json"
    ev.main(["--plan", str(plan), "--arm", f"gold={write('g', 30)}", "--arm", f"teacher={write('t', 45)}", "--out", str(out)])
    res = json.loads(out.read_text())
    delta = res["paired_vs_reference"]["teacher"]["noul"]["ok"]
    assert math.isclose(delta["delta"], 0.25, abs_tol=1e-6)
    assert res["arms"]["teacher"]["by_type"]["noul"]["kl_teacher_to_model"] < res["arms"]["gold"]["by_type"]["noul"]["kl_teacher_to_model"]
