"""P0-C causal arms were trained and evaluated on different state types.

The original and val-only audits checked evaluator arithmetic, split integrity
and the isolated cache.  They did not compare the causal training cache with
the evaluator's state construction.  These tests pin the committed-artifact
anchor for that mismatch so the 2x2 factorial cannot be cited again without
an explicit repair.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = (
    ROOT / "experiments/rq3_p0c_representation_mismatch_invalidation_2026-12-22.json"
)
ARMS = ("scalar_causal", "set_causal", "scalar_isolated", "set_isolated")
SEEDS = (42, 43)


def _counts(root: Path) -> dict[str, dict[str, int]]:
    """Correct/139 for each arm, from the trainer cache vs the evaluator."""
    epochs = json.loads(
        (root / "results/p0c_isolated_set/valselect/epoch_comparison.json").read_text()
    )
    out: dict[str, dict[str, int]] = {}
    for seed in SEEDS:
        eval_doc = json.loads(
            (
                root / f"results/p0c_isolated_set/valselect/eval_s{seed}_hard.json"
            ).read_text()
        )
        native = eval_doc["metrics"]["native"]
        for arm in ARMS:
            key = f"{arm.split('_')[1]}_{arm.split('_')[0]}_s{seed}"
            train_correct = round(epochs[key]["val_eval_accuracy"] * 139)
            eval_correct = round(native[arm]["accuracy"] * 139)
            assert native[arm]["n"] == 139
            out[f"s{seed}:{arm}"] = {
                "train_states": train_correct,
                "eval_states": eval_correct,
            }
    return out


def _mismatched(counts: dict[str, dict[str, int]]) -> list[str]:
    return [
        key
        for key, value in counts.items()
        if value["train_states"] != value["eval_states"]
    ]


def test_audit_self_digest_and_bound_artifacts():
    raw = AUDIT.read_bytes()
    audit = json.loads(raw)
    assert audit["schema"] == "krino.p0c_representation_mismatch_invalidation/1"
    body = {k: v for k, v in audit.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == audit["report_sha256"]
    )
    for rel, want in audit["artifacts_sha256"].items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == want, rel
    assert audit["registered_design"]["matched"] is False
    assert audit["disposition"]["factorial_2x2"].startswith("INVALIDATED")


def test_causal_arms_differ_between_training_and_eval_states():
    """The committed files show the causal heads on two representations."""
    counts = _counts(ROOT)
    expected = {
        "s42:scalar_causal": (52, 29),
        "s42:set_causal": (64, 36),
        "s43:scalar_causal": (59, 44),
        "s43:set_causal": (58, 32),
    }
    for key, (train_correct, eval_correct) in expected.items():
        assert counts[key] == {
            "train_states": train_correct,
            "eval_states": eval_correct,
        }
    assert sorted(_mismatched(counts)) == sorted(expected)


def test_isolated_arms_are_the_matched_control():
    """Isolated arms use cand_tree states in both paths, so counts agree."""
    counts = _counts(ROOT)
    for seed in SEEDS:
        for arm in ("scalar_isolated", "set_isolated"):
            key = f"s{seed}:{arm}"
            assert counts[key]["train_states"] == counts[key]["eval_states"]


def test_mismatch_detector_fails_when_the_mismatch_is_hidden(tmp_path):
    """Mutation check: replacing the evaluator counts must hide the mismatch.

    A green mismatch test is only meaningful if it can fail.  This copies the
    two committed artifacts, overwrites the causal evaluator counts with the
    training-cache counts, and requires the detector to report no mismatch.
    """
    target = tmp_path / "results/p0c_isolated_set/valselect"
    target.mkdir(parents=True)
    for name in (
        "epoch_comparison.json",
        "eval_s42_hard.json",
        "eval_s43_hard.json",
    ):
        shutil.copy(ROOT / "results/p0c_isolated_set/valselect" / name, target / name)
    assert _mismatched(_counts(tmp_path))
    for seed in SEEDS:
        path = target / f"eval_s{seed}_hard.json"
        doc = json.loads(path.read_text())
        epochs = json.loads((target / "epoch_comparison.json").read_text())
        for arm in ("scalar_causal", "set_causal"):
            key = f"{arm.split('_')[1]}_{arm.split('_')[0]}_s{seed}"
            doc["metrics"]["native"][arm]["accuracy"] = epochs[key]["val_eval_accuracy"]
        path.write_text(json.dumps(doc))
    assert _mismatched(_counts(tmp_path)) == []


def test_evidence_documents_quarantine_the_factorial():
    """Docs must keep the invalid status until a matched repair lands."""
    expectations = {
        "paper/evidence-index.md": "representation mismatch",
        "paper/evidence-ledger.md": "representation mismatch",
        "paper/next-phase-experiments.md": "INVALIDATED",
        "research/413-p0c-isolated-set-factorial-results.md": "representation mismatch",
        "research/414-p0c-val-selection-correction.md": "representation mismatch",
        "research/350-p0c-val-only-verification.md": "representation mismatch",
    }
    for rel, phrase in expectations.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert phrase in text, rel


def test_p0a_compute_caveat_remains_registered():
    """P0-A is token-matched, not optimizer-step-matched."""
    plan = (ROOT / "paper/next-phase-experiments.md").read_text(encoding="utf-8")
    index = (ROOT / "paper/evidence-index.md").read_text(encoding="utf-8")
    for text in (plan, index):
        assert "P0-A compute caveat" in text or "Compute caveat" in text
        assert "948" in text and "974" in text
        assert "483" in text and "495" in text
        assert "200-step" in text
    exposure = json.loads(
        (ROOT / "results/p0a_curriculum_pilot/exposure.json").read_text()
    )
    seed43 = json.loads(
        (ROOT / "results/p0a_seed43_replication/exposure.json").read_text()
    )
    assert exposure["marker_natural4_long_s42"]["steps"] == 948
    assert exposure["marker_natural4_long_s42"]["forward_tokens"] == 3639922
    assert exposure["marker_varK_s42"]["steps"] == 200
    assert seed43["panel2_natural4_long_s43"]["steps"] == 495
    assert seed43["panel2_varK_s43"]["steps"] == 200


def test_registered_tree_states_are_not_panel2_states():
    """The repair target must be a different representation from the cache.

    This is the executable form of the invalidation: the causal training cache
    is the Panel-2 option-end template, while the registered causal cell is
    `layout_list_score(..., "tree")` slot states. A future repair must show
    that it trained on the latter.
    """
    import hashlib

    from model.evaluation import lmhead_readout as lh
    from model.evaluation.panel2 import PANEL2_TEMPLATE

    assert (
        hashlib.sha256(PANEL2_TEMPLATE.encode("utf-8")).hexdigest()
        == "5055b6f2c2649f674c45c3a8e9b7a2d9b854d455a01b3105dc5192ea2534dc87"
    )
    tree = lh.layout_list_score("s", "i", ["a", "b"], ["A", "B"], [0, 1], "tree")
    cand_tree = lh.layout_list_score(
        "s", "i", ["a", "b"], ["A", "B"], [0, 1], "cand_tree"
    )
    assert tree.arm == "list_score_tree"
    assert cand_tree.arm == "list_score_cand_tree"
    assert [seg.role for seg in tree.segments] == [
        "context",
        "cand",
        "cand",
        "context",
        "slot",
        "slot",
    ]
    assert tree.slot_indices() == cand_tree.slot_indices()
    # The two layouts share text and slot positions but use different masks.
    assert [seg.text for seg in tree.segments] == [
        seg.text for seg in cand_tree.segments
    ]
    assert tree.mask != cand_tree.mask


def test_code_fix_routes_both_paths_through_shared_extractor():
    """The repair commit must keep train/eval state construction shared."""
    import subprocess

    def show(rev, path):
        return subprocess.run(
            ["git", "show", f"{rev}:{path}"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=True,
        ).stdout

    fixed = "e98d3740"
    shared = show(fixed, "model/evaluation/state_extraction.py")
    extractor = show(fixed, "model/scripts/extract_p0c_states.py")
    evaluator = show(fixed, "model/scripts/p0c_equiv_eval.py")
    assert "def slot_hidden_states" in shared
    assert "slot_hidden_states(lp, reader, layout, mask)" in extractor
    assert "slot_hidden_states(lp, reader, layout, mask)" in evaluator
    assert "refusing to read a different representation" in shared
    assert "cand_tree_hidden(lp, reader, layout)" not in extractor
    assert (
        hashlib.sha256(shared.encode()).hexdigest()
        == "20cd57a00a61c56aa526c2e6f88106616ca56a187373c10e87459bebc342879d"
    )
