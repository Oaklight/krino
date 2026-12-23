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
        "research/415-p0c-representation-parity-correction.md": "shared helper",
        "research/416-p0c-repaired-tree-slot-results.md": "Corrected results",
        "research/417-p0c-representation-mismatch-invalidation.md": "stop rule fires",
    }
    for rel, phrase in expectations.items():
        path = ROOT / rel
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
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


REPAIR_COMMIT = "46632a2f"
REPAIR_FILES = {
    "results/p0c_isolated_set/repair/eval_s42_hard.json": "37012c4e93f29f9b6d8898329c38787bd7b9074a33c6672702b16b7cdcaa9fc1",
    "results/p0c_isolated_set/repair/eval_s42_random.json": "24539abe912d8f23f24f3931476687943f9c00b960baa33425f66c0027ce77bd",
    "results/p0c_isolated_set/repair/eval_s43_hard.json": "6f8405f4bb4ccc29ed37754117d22e1eba0aad753b97e24485552f3a9d75105c",
    "results/p0c_isolated_set/repair/eval_s43_random.json": "aa167e8583efe73c040cfb0a00daf9603d0a6f477f821a591d1f2bd259d502e3",
}


def _git_bytes(rev: str, path: str) -> bytes:
    import subprocess

    return subprocess.run(
        ["git", "show", f"{rev}:{path}"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout


def test_repaired_factorial_artifacts_are_bound_and_stop_rule_fires():
    """The repaired 2x2 is valid, and the preregistered stop rule fires."""
    for rel, want in REPAIR_FILES.items():
        assert hashlib.sha256(_git_bytes(REPAIR_COMMIT, rel)).hexdigest() == want, rel
    native = {}
    for rel in REPAIR_FILES:
        doc = json.loads(_git_bytes(REPAIR_COMMIT, rel))
        metrics = doc["metrics"]["native"]
        native[rel] = metrics
        assert metrics["scalar_isolated"]["n"] == 139
        assert metrics["set_isolated"]["n"] == 139
    # isolated set vs scalar: both intervals include zero
    for rel, metrics in native.items():
        pair = metrics["paired_scalar_isolated_minus_set_isolated"]
        assert pair["ci95"][0] <= 0 <= pair["ci95"][1], rel
    # scalar-isolated does not beat causal; seed 43 excludes zero negatively
    s42 = native["results/p0c_isolated_set/repair/eval_s42_hard.json"]
    s43 = native["results/p0c_isolated_set/repair/eval_s43_hard.json"]
    assert s42["paired_scalar_causal_minus_scalar_isolated"]["delta"] > 0
    assert (
        s42["paired_scalar_causal_minus_scalar_isolated"]["ci95"][0]
        <= 0
        <= s42["paired_scalar_causal_minus_scalar_isolated"]["ci95"][1]
    )
    assert s43["paired_scalar_causal_minus_scalar_isolated"]["ci95"][0] > 0
    assert s42["scalar_causal"]["correct"] == 54
    assert s42["set_causal"]["correct"] == 64
    assert s43["scalar_causal"]["correct"] == 59
    assert s43["set_causal"]["correct"] == 62
    # Set-causal is more accurate than scalar-causal in seed 42 only.
    pair42 = s42["paired_scalar_causal_minus_set_causal"]
    pair43 = s43["paired_scalar_causal_minus_set_causal"]
    assert pair42["delta"] < 0 and pair42["ci95"][1] < 0
    assert pair43["ci95"][0] <= 0 <= pair43["ci95"][1]


def test_repaired_eval_preserves_isolated_predictions():
    """Only the causal arms changed; isolated raw predictions stay equal."""
    for seed in (42, 43):
        for mode in ("hard", "random"):
            rel = f"results/p0c_isolated_set/repair/eval_s{seed}_{mode}.json"
            old_rel = f"results/p0c_isolated_set/valselect/eval_s{seed}_{mode}.json"
            repaired = json.loads(_git_bytes(REPAIR_COMMIT, rel))
            old = json.loads(_git_bytes("origin/main", old_rel))
            for k in ("native", "32", "256"):
                for arm in ("scalar_isolated", "set_isolated"):
                    assert [it[arm] for it in repaired["per_item"][k]] == [
                        it[arm] for it in old["per_item"][k]
                    ]


def test_merged_repair_artifacts_match_independent_recompute():
    """The merged repair files match the owner commit and raw recompute."""
    for rel, want in REPAIR_FILES.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == want, rel
        assert hashlib.sha256(_git_bytes(REPAIR_COMMIT, rel)).hexdigest() == want
    repaired = json.loads(
        (ROOT / "results/p0c_isolated_set/repair/eval_s42_hard.json").read_text()
    )
    assert repaired["metrics"]["native"]["scalar_causal"]["correct"] == 54
    assert repaired["metrics"]["native"]["set_causal"]["correct"] == 64
    assert repaired["metrics"]["native"]["scalar_isolated"]["correct"] == 40
    assert repaired["metrics"]["native"]["set_isolated"]["correct"] == 41


def test_stop_rule_reading_is_registered():
    """The plan must record the stop before any new architecture."""
    plan = (ROOT / "paper/next-phase-experiments.md").read_text(encoding="utf-8")
    assert "stop rule fires" in plan
    assert "Stop before widening architecture" in plan
    assert "54/59" in plan and "64/62" in plan


def test_high_k_cells_are_low_but_not_uniformly_at_chance():
    """K32/256 are diagnostic, with K-specific chance, not chance everywhere."""
    observed = {}
    for rel in REPAIR_FILES:
        doc = json.loads(_git_bytes(REPAIR_COMMIT, rel))
        for k in ("32", "256"):
            for arm in ARMS:
                observed[rel, k, arm] = doc["metrics"][k][arm]["accuracy"]
    assert min(observed.values()) == 0.0
    assert max(observed.values()) == 0.09352517985611511
    assert (
        observed[
            "results/p0c_isolated_set/repair/eval_s42_hard.json", "32", "set_causal"
        ]
        == 0.07913669064748201
    )
    assert (
        observed[
            "results/p0c_isolated_set/repair/eval_s43_random.json",
            "32",
            "scalar_causal",
        ]
        == 0.09352517985611511
    )
    assert (
        observed[
            "results/p0c_isolated_set/repair/eval_s42_random.json", "256", "set_causal"
        ]
        == 0.07194244604316546
    )
    assert 1 / 32 > 1 / 256
