"""Regression tests for the fail-closed canonical-v2 leakage gate."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_v2_leakage_gate import GateError, run_gate  # noqa: E402


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8")


def make_question(q_type: str, criteria=None) -> dict:
    q = {"type": q_type, "instructions": "Pick the answer."}
    if criteria is not None:
        q["criteria"] = criteria
    return q


LONG_TRAIN = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet "
              "kilo lima mike november oscar papa quebec romeo sierra tango")
LONG_NEAR = LONG_TRAIN.replace("tango", "tangx")  # one char differs; exact state changes


def base_fixture(tmp_path: Path):
    canon_rows = [
        {"id": "c-train-1", "state": LONG_TRAIN, "question": make_question("choice", {"a": "Alpha", "b": "Beta"}), "label": "a", "source": "toy", "split": "train", "group": "toy-1"},
        {"id": "c-train-2", "state": "short train state for noul", "question": make_question("noul"), "label": True, "source": "toy", "split": "train", "group": "toy-2"},
        {"id": "c-val-1", "state": "validation only state zeta omega", "question": make_question("choice", {"a": "Alpha", "b": "Beta"}), "label": "a", "source": "toy", "split": "train", "group": "toy-3"},
        {"id": "c-ext-1", "state": "external test state sigma tau", "question": make_question("score", ["low", "high"]), "label": 1.0, "source": "toy_eval", "split": "test", "group": "toy-4"},
    ]
    canon = tmp_path / "canon.jsonl"
    write_jsonl(canon, canon_rows)
    plan = tmp_path / "plan.jsonl"
    write_jsonl(plan, [
        {"row_id": "corpus:c-train-1", "answerable": True, "internal_split": "train", "q_type": "choice", "source": "toy"},
        {"row_id": "corpus:c-train-1", "answerable": True, "internal_split": "train", "q_type": "choice", "source": "toy"},
        {"row_id": "corpus:c-train-2", "answerable": True, "internal_split": "train", "q_type": "noul", "source": "toy"},
    ])
    eval_plan = tmp_path / "eval_plan.jsonl"
    write_jsonl(eval_plan, [
        {"row_id": "corpus:c-train-1", "answerable": True, "internal_split": "train"},
        {"row_id": "corpus:c-train-2", "answerable": True, "internal_split": "train"},
        {"row_id": "corpus:c-val-1", "answerable": True, "internal_split": "val"},
        {"row_id": "corpus:c-ext-1", "answerable": True, "internal_split": "external"},
    ])
    heldout = tmp_path / "heldout.json"
    heldout.write_text(json.dumps({"ids": []}), encoding="utf-8")
    dev = tmp_path / "dev.jsonl"
    write_jsonl(dev, [
        {"id": "dev-1", "state": "development item completely disjoint", "question": make_question("choice", {"a": "Alpha", "b": "Beta"}), "label": "a", "source": "dev", "split": "test"},
    ])
    jev_dir = tmp_path / "jevbench"
    for tier, rows in (("easy", [{"id": "easy-1", "state": "a public authored item that is disjoint", "question": {"type": "choice", "instructions": "Pick.", "criteria": {"a": "Alpha", "b": "Beta"}}, "expected": "a"}]),
                       ("hard", []), ("original", [])):
        write_jsonl(jev_dir / f"{tier}.jsonl", rows)
    src_dir = tmp_path / "src"
    write_jsonl(src_dir / "toy.jsonl", [
        {"id": "toy-test-1", "state": "source eval state disjoint from train", "question": make_question("choice", {"a": "Alpha", "b": "Beta"}), "label": "a", "source": "toy", "split": "test", "group": "toy-9"},
        {"id": "toy-train-1", "state": LONG_TRAIN, "question": make_question("choice", {"a": "Alpha", "b": "Beta"}), "label": "a", "source": "toy", "split": "train", "group": "toy-1"},
    ])
    config = {
        "canonical": {"path": str(canon), "sha256": sha_file(canon)},
        "plans": [{"name": "plan_a20k", "path": str(plan), "sha256": sha_file(plan)}],
        "eval_plan": {"path": str(eval_plan), "sha256": sha_file(eval_plan)},
        "include_eval_plan_train_as_training": True,
        "eval_sets": {
            "jevbench_public": {"kind": "jevbench_dir", "path": str(jev_dir)},
            "dev_800": {"kind": "jsonl", "path": str(dev)},
        },
        "eval_plan_sets": {
            "evalplan_val": {"split": "val"},
            "evalplan_external": {"split": "external"},
        },
        "source_benchmarks": {"path": str(src_dir)},
        "policy": {
            "exact": {"max_id_overlaps": 0, "max_identical_items": 0,
                      "max_label_conflicts": 0, "max_state_repeat_rate": 0.0},
            "jevbench": {"max_contaminated_items": 0},
            "near_dup": {"enabled": True, "jaccard_threshold": 0.7,
                         "num_perm": 128, "bands": 32},
        },
    }
    return {"config": config, "tmp": tmp_path, "canon": canon, "plan": plan,
            "eval_plan": eval_plan, "dev": dev, "jev_dir": jev_dir, "src_dir": src_dir}


def test_clean_fixture_passes(tmp_path):
    fx = base_fixture(tmp_path)
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "PASS", result["failures"]
    assert result["exact"]["dev_800"]["plan_a20k"]["identical_items"] == 0


def test_id_overlap_fails(tmp_path):
    fx = base_fixture(tmp_path)
    write_jsonl(fx["dev"], [{"id": "c-train-1", "state": "different state here", "question": make_question("noul"), "label": False, "source": "dev", "split": "test"}])
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "FAIL"
    assert any("id_hits" in f for f in result["failures"])


def test_identical_normalized_item_fails(tmp_path):
    fx = base_fixture(tmp_path)
    # same state after normalization (case/punctuation/whitespace), same question, same label
    write_jsonl(fx["dev"], [{"id": "dev-other", "state": "  ALPHA, bravo—charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango!  ",
                              "question": make_question("choice", {"b": "BETA", "a": " alpha "}), "label": "a", "source": "dev", "split": "test"}])
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "FAIL"
    assert any("identical_items" in f for f in result["failures"])


def test_label_conflict_fails(tmp_path):
    fx = base_fixture(tmp_path)
    write_jsonl(fx["dev"], [{"id": "dev-conflict", "state": LONG_TRAIN,
                              "question": make_question("choice", {"a": "Alpha", "b": "Beta"}),
                              "label": "b", "source": "dev", "split": "test"}])
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "FAIL"
    assert any("label_conflicts" in f for f in result["failures"])


def test_state_repeat_fails(tmp_path):
    fx = base_fixture(tmp_path)
    write_jsonl(fx["dev"], [{"id": "dev-repeat", "state": LONG_TRAIN,
                              "question": make_question("noul"), "label": False,
                              "source": "dev", "split": "test"}])
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "FAIL"
    assert any("state_repeat_rate" in f for f in result["failures"])


def test_jevbench_shingle_contamination_fails(tmp_path):
    fx = base_fixture(tmp_path)
    # shares many 8-word shingles with LONG_TRAIN but is not an exact state match
    jev_state = LONG_TRAIN.replace("alpha", "alphx").replace("kilo", "kilx")
    write_jsonl(fx["jev_dir"] / "easy.jsonl", [{
        "id": "easy-bad", "state": jev_state,
        "question": {"type": "choice", "instructions": "Pick.", "criteria": {"a": "Alpha", "b": "Beta"}},
        "expected": "a"}])
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "FAIL"
    assert any("jevbench" in f for f in result["failures"])


def test_near_duplicate_fails_and_requires_evidence(tmp_path):
    fx = base_fixture(tmp_path)
    write_jsonl(fx["dev"], [{"id": "dev-near", "state": LONG_NEAR,
                              "question": make_question("score", ["low", "high"]),
                              "label": 1.0, "source": "dev", "split": "test"}])
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "FAIL"
    assert any("near_dup" in f for f in result["failures"])
    # an allowance with a bad evidence hash still fails
    fx["config"]["policy"]["near_dup"]["allowance"] = {
        "justification": "approved", "evidence_path": str(fx["dev"]),
        "evidence_sha256": "0" * 64,
        "max_verified_near_dup_state_pairs": 10, "max_answer_exposed_pairs": 10,
    }
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "FAIL"
    assert any("evidence sha256" in f for f in result["failures"])
    # a valid, capped evidence-backed allowance passes
    evidence = tmp_path / "near-dup-evidence.txt"
    evidence.write_text("documented near-duplicate allowance\n")
    fx["config"]["policy"]["near_dup"]["allowance"].update({
        "evidence_path": str(evidence), "evidence_sha256": sha_file(evidence),
        "max_verified_near_dup_state_pairs": 10, "max_answer_exposed_pairs": 10,
    })
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "PASS", result["failures"]


def test_answerable_false_plan_row_is_masked(tmp_path):
    fx = base_fixture(tmp_path)
    # same content as eval dev row, but only a masked plan row carries it
    write_jsonl(fx["dev"], [{"id": "dev-x", "state": "masked only state abc def", "question": make_question("noul"), "label": True, "source": "dev", "split": "test"}])
    write_jsonl(fx["plan"], [{"row_id": "corpus:c-masked", "answerable": False, "internal_split": "train"}])
    # add the referenced id to canonical so plan validation succeeds
    with fx["canon"].open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "c-masked", "state": "masked only state abc def", "question": make_question("noul"), "label": True, "source": "toy", "split": "train", "group": "toy-m"}) + "\n")
    fx["config"]["canonical"]["sha256"] = sha_file(fx["canon"])
    fx["config"]["plans"][0]["sha256"] = sha_file(fx["plan"])
    result = run_gate(fx["config"], workers=1)
    assert result["verdict"] == "PASS", result["failures"]


def test_canonical_sha_mismatch_fails_closed(tmp_path):
    fx = base_fixture(tmp_path)
    fx["config"]["canonical"]["sha256"] = "f" * 64
    with pytest.raises(GateError, match="canonical sha256"):
        run_gate(fx["config"], workers=1)


def test_gate_cli_fails_closed_on_bad_json(tmp_path):
    cfg = tmp_path / "bad.json"
    cfg.write_text(json.dumps({"canonical": {"path": str(tmp_path / "missing.jsonl")}}))
    import subprocess
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_v2_leakage_gate.py"),
         "--config", str(cfg), "--json", str(tmp_path / "out.json")],
        capture_output=True, text=True,
    )
    assert proc.returncode == 1
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["verdict"] == "FAIL"
