"""Corpus-row -> decision-v1 conversion and the pinned pool builder. Torch-free."""

from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from data.decision_v1 import DecisionV1Item
from data.decision_v1_convert import convert_row, convert_rows, split_by_token_fit
from data.decision_v1_split import SplitGateError
from model.scripts.build_decision_v1_real import main as build_main


def _choice(i="c1", label="2", tp=None, criteria=None, **kw):
    row = {
        "id": i,
        "state": "The passage.",
        "question": {
            "type": "choice",
            "instructions": "Pick one.",
            "criteria": criteria or {"1": "red", "2": "green", "3": "blue"},
        },
        "label": label,
        "source": "src",
        "split": "train",
        "group": "g",
        "provenance": "gold",
    }
    if tp is not None:
        row["teacher_probs"] = {"jev": tp}
    row.update(kw)
    return row


def _noul(i="n1", label=True, tp=None):
    row = {
        "id": i,
        "state": "Premise.",
        "question": {"type": "noul", "instructions": "Is it true?"},
        "label": label,
        "source": "src",
        "split": "train",
        "provenance": "gold",
    }
    if tp is not None:
        row["teacher_probs"] = {"jev": tp}
    return row


def test_choice_mapping_keeps_option_order_and_gold():
    item, skip, treason = convert_row(_choice(label="3", tp={"1": 0.1, "2": 0.2, "3": 0.7}))
    assert skip is None and treason is None
    assert item.candidates == ["red", "green", "blue"]
    assert item.target == {"type": "hard_choice", "index": 2}
    assert item.metadata["option_keys"] == ["1", "2", "3"]
    assert item.metadata["teacher_probs"] == pytest.approx([0.1, 0.2, 0.7])
    assert item.context.endswith("Pick one.") and item.context.startswith("The passage.")
    DecisionV1Item.from_dict(json.loads(json.dumps(item.to_dict())))  # schema round-trip


def test_teacher_vector_follows_option_order_not_dict_order():
    # teacher dict listed in reverse; vector must still be in criteria order
    item, _, _ = convert_row(_choice(label="1", tp={"3": 0.2, "2": 0.3, "1": 0.5}))
    assert item.metadata["teacher_probs"] == pytest.approx([0.5, 0.3, 0.2])


def test_noul_is_two_candidate_yes_no():
    yes, _, _ = convert_row(_noul(label=True, tp={"true": 0.9, "false": 0.1}))
    no, _, _ = convert_row(_noul(label=False, tp={"false": 0.8, "true": 0.2}))
    assert yes.candidates == ["yes", "no"] and yes.target["index"] == 0
    assert no.target["index"] == 1
    assert yes.metadata["teacher_probs"] == pytest.approx([0.9, 0.1])
    assert no.metadata["teacher_probs"] == pytest.approx([0.2, 0.8])  # [P(true), P(false)] = index 0 is "yes"


@pytest.mark.parametrize(
    "row,reason",
    [
        ({"id": "s", "question": {"type": "score", "criteria": ["a", "b"]}, "label": 1.0}, "score_type_not_converted"),
        ({"id": "x", "question": {"type": "weird"}, "label": 1}, "unsupported_type"),
        (_choice(label="9"), "label_not_in_options"),
        (_choice(criteria={"1": "same", "2": "same"}, label="1"), "duplicate_candidate_text"),
        (_choice(criteria={"1": "only"}, label="1"), "fewer_than_two_options"),
        (_choice(criteria={"1": "a", "2": " "}, label="1"), "empty_candidate_text"),
        (_noul(label="yes"), "label_not_in_options"),
        (_noul(label="True"), "label_not_in_options"),  # only the exact strings true/false are accepted
        (_noul(label=1), "label_not_in_options"),
    ],
)
def test_unconvertible_rows_are_skipped_with_a_reason(row, reason):
    item, skip, _ = convert_row(row)
    assert item is None and skip == reason


@pytest.mark.parametrize(
    "tp",
    [
        {"1": 0.5, "2": 0.5},  # missing key
        {"1": 0.5, "2": 0.5, "3": 0.5, "4": 0.0},  # extra key
        {"1": 0.9, "2": 0.9, "3": 0.9},  # sums to 2.7
        {"1": float("nan"), "2": 0.5, "3": 0.5},
        {"1": -0.1, "2": 0.6, "3": 0.5},
        {"1": True, "2": 0.0, "3": 0.0},
    ],
)
def test_malformed_teacher_is_dropped_not_repaired(tp):
    item, skip, treason = convert_row(_choice(tp=tp))
    assert skip is None and treason == "malformed_teacher_probs"
    assert "teacher_probs" not in item.metadata  # never invented from gold


def test_missing_teacher_is_reported_and_optionally_required():
    rows = [_choice("a", tp={"1": 0.2, "2": 0.5, "3": 0.3}), _choice("b"), _noul("c")]
    items, stats = convert_rows(rows, require_teacher=False)
    assert [i.id for i in items] == ["a", "b", "c"]
    assert stats["with_teacher_by_type"] == {"choice": 1}
    items, stats = convert_rows(rows, require_teacher=True)
    assert [i.id for i in items] == ["a"]
    assert stats["dropped"] == {"no_teacher_probs": 2}


def test_teacher_agreement_is_measured_against_gold():
    rows = [
        _choice("a", label="2", tp={"1": 0.1, "2": 0.8, "3": 0.1}),  # agrees
        _choice("b", label="1", tp={"1": 0.1, "2": 0.8, "3": 0.1}),  # disagrees
    ]
    _, stats = convert_rows(rows, require_teacher=True)
    assert stats["teacher_argmax_equals_gold_by_type"] == {"choice": 1}
    assert stats["with_teacher_by_type"] == {"choice": 2}


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_token_fit_drops_items_whose_candidates_leave_no_context():
    short = DecisionV1Item("s", "w " * 5, ["a", "b"], {"type": "hard_choice", "index": 0})
    long_ctx = DecisionV1Item("l", "w " * 500, ["a", "b"], {"type": "hard_choice", "index": 0})
    many = DecisionV1Item("m", "w", [f"opt{i} x y" for i in range(40)], {"type": "hard_choice", "index": 0})
    fits, dropped, truncated = split_by_token_fit(
        [short, long_ctx, many], _Tok(), max_length=100, min_context_tokens=20
    )
    assert [i.id for i in fits] == ["s", "l"]
    assert dropped == ["m"]
    assert truncated == 1  # only long_ctx is cut


# --- builder ---------------------------------------------------------------


def _jl(rows):
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


def _plan_row(cid, split="train", answerable=True):
    return {"row_id": f"corpus:{cid}", "internal_split": split, "answerable": answerable}


def _whitelist(path, ids, set_name="ev"):
    payload = {
        "schema": "krino-clean-eval-whitelist/v1",
        "status": "exploratory",
        "use": "test",
        "cluster_disjoint_from_training": False,
        "sets": {
            set_name: {
                "rows": len(ids) + 1,
                "clean_rows": len(ids),
                "clean_ids": ids,
                "clean_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
            }
        },
    }
    raw = json.dumps(payload).encode()
    path.write_bytes(gzip.compress(raw))
    return hashlib.sha256(raw).hexdigest()


def _setup(tmp_path, *, eval_ids=("e1", "e2"), pool_extra=()):
    tp = {"1": 0.2, "2": 0.5, "3": 0.3}
    corpus = [
        _choice("t1", tp=tp),
        _choice("t2"),  # no teacher
        _noul("t3", tp={"true": 0.7, "false": 0.3}),
        {"id": "t4", "question": {"type": "score", "criteria": ["a", "b"]}, "label": 1.0},
        _choice("e1"),
        _noul("e2"),
        _choice("u1"),  # in the cross-check plan's train only
    ]
    cp = tmp_path / "corpus.jsonl"
    cp.write_bytes(_jl(corpus))
    plan = _jl(
        [_plan_row(i) for i in ("t1", "t2", "t3", "t4", *pool_extra)]
        + [_plan_row("m", answerable=False), _plan_row("v", split="val")]
    )
    pp = tmp_path / "plan.jsonl"
    pp.write_bytes(plan)
    xplan = _jl([_plan_row(i) for i in ("t1", "t2", "t3", "t4", "u1")])
    xp = tmp_path / "xplan.jsonl"
    xp.write_bytes(xplan)
    wp = tmp_path / "wl.json.gz"
    wsha = _whitelist(wp, list(eval_ids))
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    return [
        "--corpus", str(cp), "--corpus-sha256", sha(cp.read_bytes()),
        "--plan", str(pp), "--plan-sha256", sha(plan),
        "--xcheck-plan", str(xp), "--xcheck-plan-sha256", sha(xplan),
        "--whitelist", str(wp), "--whitelist-sha256", wsha, "--whitelist-set", "ev",
    ]  # fmt: skip


def test_builder_writes_pinned_outputs_and_manifest(tmp_path):
    argv = _setup(tmp_path) + ["--out-dir", str(tmp_path / "out"), "--require-teacher"]
    assert build_main(argv) == 0
    out = tmp_path / "out"
    man = json.loads((out / "build_manifest.json").read_text())
    train = [json.loads(line) for line in (out / "train.jsonl").read_text().splitlines()]
    ev = [json.loads(line) for line in (out / "eval.jsonl").read_text().splitlines()]
    assert [r["id"] for r in train] == ["t1", "t3"]  # t2 no teacher, t4 score, m masked, v is val
    assert [r["id"] for r in ev] == ["e1", "e2"]
    assert all("teacher_probs" in r["metadata"] for r in train)
    assert man["train"]["sha256"] == hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest()
    assert man["train"]["dropped"] == {"score_type_not_converted": 1, "no_teacher_probs": 1}
    assert man["plan"]["usable_rows"] == 4 and man["plan"]["masked_rows"] == 1
    assert man["eval"]["ids_in_plan_pool"] == 0 and man["eval"]["ids_in_xcheck_plan_train"] == 0
    assert man["status"] == "exploratory"


def test_builder_refuses_a_wrong_pin(tmp_path):
    argv = _setup(tmp_path)
    argv[argv.index("--corpus-sha256") + 1] = "0" * 64
    with pytest.raises(SplitGateError, match="pinned"):
        build_main(argv + ["--out-dir", str(tmp_path / "out")])


def test_builder_refuses_eval_ids_in_the_pool_or_crosscheck_plan(tmp_path):
    # eval id also usable in the training plan
    with pytest.raises(SplitGateError, match="overlap"):
        build_main(_setup(tmp_path, eval_ids=("e1", "t1")) + ["--out-dir", str(tmp_path / "o1")])
    # eval id usable only in the cross-check plan's train rows
    d = tmp_path / "x"
    d.mkdir()
    with pytest.raises(SplitGateError, match="overlap"):
        build_main(_setup(d, eval_ids=("e1", "u1")) + ["--out-dir", str(d / "o")])


def test_builder_refuses_ids_missing_from_the_corpus(tmp_path):
    with pytest.raises(SplitGateError, match="absent"):
        build_main(_setup(tmp_path, eval_ids=("e1", "ghost")) + ["--out-dir", str(tmp_path / "o")])


def test_builder_does_not_overwrite_an_existing_output(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert build_main(_setup(tmp_path) + ["--out-dir", str(out)]) == 2
    assert (out / "keep.txt").read_text() == "x" and not (out / "train.jsonl").exists()


def test_noul_string_labels_from_typed_decisions():
    t, _, _ = convert_row(_noul(label="true"))
    f, _, _ = convert_row(_noul(label="false"))
    assert (t.target["index"], f.target["index"]) == (0, 1)


def test_position_prior_baseline_uses_train_majority_position_only():
    from model.scripts.position_prior_baseline import position_prior_accuracy

    def mk(i, gold, n=3):
        return DecisionV1Item(f"i{i}", "ctx", [f"c{k}" for k in range(n)], {"type": "hard_choice", "index": gold})

    train = [mk(0, 2), mk(1, 2), mk(2, 0)]  # majority gold position for 3 candidates is 2
    evals = [mk(10, 2), mk(11, 2), mk(12, 0), mk(13, 1)]
    assert position_prior_accuracy(train, evals)["all"] == {"n": 4, "accuracy": 0.5}
    # a (type, n_candidates) cell unseen in training falls back to position 0, never to eval labels
    assert position_prior_accuracy(train, [mk(20, 1, n=4), mk(21, 0, n=4)])["all"]["accuracy"] == 0.5


def test_compare_runs_pairs_arms_across_two_roots(tmp_path):
    from model.scripts.compare_joint_r1r3_runs import compare

    def write(root, arm, oks, flip):
        d = tmp_path / root / arm
        d.mkdir(parents=True)
        with open(d / "eval_predictions.jsonl", "w") as f:
            for k, ok in enumerate(oks):
                f.write(json.dumps({"id": f"i{k}", "gold": 0, "probs": [0.9, 0.1] if ok else [0.1, 0.9]}) + "\n")
        (d / "result.json").write_text(
            json.dumps({"metrics": {"order": {"reversed": {"argmax_flip_rate": flip}}, "order_averaged_accuracy": 0.5}})
        )

    write("A", "r2", [1, 1, 1, 0], 0.2)
    write("B", "r2", [1, 0, 0, 0], 0.7)
    write("A", "r3", [1, 1, 1, 1], 0.1)  # r3 absent from B: skipped
    rows = compare(str(tmp_path / "A"), str(tmp_path / "B"))
    assert [r["arm"] for r in rows] == ["r2"]
    assert rows[0]["diff"] == 0.5 and rows[0]["flip_a"] == 0.2 and rows[0]["flip_b"] == 0.7
