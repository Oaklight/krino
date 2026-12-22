"""Regression tests from independent review 329 (fixtures copied from review 0deba7b).

Covers R4 (eval role equal to train role / train labels in eval), R2 (asymmetric
long ASCII vs long non-ASCII near-duplicate states), R6 (ordinal monotonicity
and beta sign in verified artifacts) and R1 (required_tasks narrowing).
"""

from __future__ import annotations

import copy
import hashlib

import pytest

from model.evaluation import output_semantics as osem
from model.scripts import rq2_calibration_gate as gate
from model.scripts import rq2_post_calibration as pc


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _state(rid: str) -> str:
    return f"{rid} state " + " ".join(
        f"{tag}{rid.replace('-', '')}{i}"
        for i, tag in enumerate(("aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh"))
    )


def _item(rid: str, q_type: str, split: str, *, texts=None, gold=0, state=None):
    if texts is None:
        texts = ["opt a", "opt b", "opt c"]
    return {
        "id": rid,
        "state": state or _state(rid),
        "instr": f"question for {rid}?",
        "texts": list(texts),
        "gold": gold,
        "q_type": q_type,
        "source": "review",
        "split": split,
        "state_key": None,
    }


def _pred(item: dict) -> dict:
    k = len(item["texts"])
    scores = [0.2 * (i + 1) + 0.05 * len(item["id"]) for i in range(k)]
    if item["q_type"] == "noul":
        scores = [0.1, 0.7 if item["gold"] else -0.7]
    return {
        "id": item["id"],
        "q_type": item["q_type"],
        "source": item["source"],
        "gold": item["gold"],
        "k": k,
        "scores": scores,
        "scores_rev": list(reversed(scores)),
        "levels": osem.parse_score_levels(item["texts"])
        if item["q_type"] == "score"
        else None,
    }


def _rubric(tag: str = "shared rubric", L: int = 3) -> list[str]:
    levels = list(reversed(range(L))) if L % 2 == 0 else (list(range(1, L)) + [0])
    return [f"Level {lv}: {tag} level {lv}" for lv in levels]


def _bundle(name: str, items: list[dict], sha: str, manifest=None) -> dict:
    out = {
        "name": name,
        "items": items,
        "source": {"sha256": sha, "kind": "review"},
    }
    if manifest is not None:
        out["manifest"] = manifest
    return out


def _clean_case():
    cal, ev, tr = [], [], []
    for lst, prefix, split in (
        (cal, "cal", "calibration"),
        (ev, "ev", "eval"),
        (tr, "tr", "train"),
    ):
        for i in range(pc.PREREG_MIN_SCORE_SCALE_ITEMS):
            lst.append(
                _item(
                    f"{prefix}-s{i}",
                    "score",
                    split,
                    texts=_rubric(),
                    gold=i % 3,
                )
            )
    for i in range(4):
        cal.append(_item(f"cal-n{i}", "noul", "calibration", texts=["no", "yes"], gold=i % 2))
        cal.append(
            _item(
                f"cal-c{i}",
                "choice",
                "calibration",
                texts=[f"cal x{i}-{j}" for j in range(3)],
                gold=i % 3,
            )
        )
        ev.append(_item(f"ev-n{i}", "noul", "eval", texts=["no", "yes"], gold=i % 2))
        ev.append(
            _item(
                f"ev-c{i}",
                "choice",
                "eval",
                texts=[f"ev x{i}-{j}" for j in range(3)],
                gold=i % 3,
            )
        )
    tr.append(_item("tr-n", "noul", "train", texts=["no", "yes"], gold=0))
    tr.append(_item("tr-c", "choice", "train", texts=["tr x-1", "tr x-2", "tr x-3"], gold=0))
    cal_sha = _sha("clean-cal-source")
    cal_bundle = _bundle(
        "cal", cal, cal_sha, {"leakage_gate": "PASS", "plan_sha256": cal_sha}
    )
    train_bundle = _bundle("train", tr, _sha("clean-train-source"))
    eval_bundle = _bundle("eval", ev, _sha("clean-eval-source"))
    forbidden = {"train": train_bundle, "eval": eval_bundle}
    report = gate.audit_calibration_split(cal_bundle, forbidden, model_selection_absent_attested=True)
    assert report["passed"] is True, report["reasons"]
    return {
        "cal_bundle": cal_bundle,
        "eval_bundle": eval_bundle,
        "train_bundle": train_bundle,
        "forbidden": forbidden,
        "report": report,
        "cal_preds": [_pred(i) for i in cal],
        "eval_preds": [_pred(i) for i in ev],
    }


def test_clean_control_roundtrip():
    case = _clean_case()
    art = pc.fit_calibrators(
        case["cal_preds"], case["cal_bundle"], gate_report=case["report"],
        forbidden=case["forbidden"],
    )
    pc.verify_artifact(art)
    applied = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    out = pc.evaluate_calibrated(art, applied, case["eval_preds"], case["eval_bundle"])
    assert out["calibration_stage"] == "performed_after_passed_gate"
    assert gate.verify_report_digest(out)


def test_r4_eval_role_cannot_equal_train_or_carry_train_labels():
    case = _clean_case()
    # Exact R4 fixture: the same bundle passed as both train and eval roles.
    rep = gate.audit_calibration_split(
        case["cal_bundle"],
        {"train": case["train_bundle"], "eval": case["train_bundle"]},
    model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("share identical split content digest" in r for r in rep["reasons"])
    assert rep["forbidden"]["train"]["passed"] is False
    assert rep["forbidden"]["eval"]["passed"] is False
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(rep, model_selection_absent_attested=True)
    with pytest.raises(gate.CalibrationGateError):
        pc.fit_calibrators(
            case["cal_preds"], case["cal_bundle"], gate_report=rep
        )
    # A differently-sourced bundle whose items are labelled split=train cannot
    # be accepted under the eval role either.
    fake_eval = copy.deepcopy(case["train_bundle"])
    fake_eval["name"] = "fake-eval"
    fake_eval["source"] = {"sha256": _sha("different-source"), "kind": "review"}
    rep2 = gate.audit_calibration_split(
        case["cal_bundle"], {"train": case["train_bundle"], "eval": fake_eval}
    , model_selection_absent_attested=True)
    assert rep2["passed"] is False
    assert any("eval" in r and "split label" in r for r in rep2["reasons"])
    # The same checks reject a gate report whose forbidden roles duplicate
    # split digests after consistency checking.
    forged = copy.deepcopy(case["report"])
    forged["forbidden"]["eval"]["split_sha256"] = forged["forbidden"]["train"][
        "split_sha256"
    ]
    forged["forbidden"]["eval"]["source_sha256"] = forged["forbidden"]["train"][
        "source_sha256"
    ]
    forged_body = {k: v for k, v in forged.items() if k != "report_sha256"}
    forged["report_sha256"] = gate.sha256_bytes(
        gate.canonical_json(forged_body).encode()
    )
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(forged, model_selection_absent_attested=True)


def test_r2_long_ascii_and_nonascii_near_duplicate_both_directions():
    case = _clean_case()
    words = [f"alpha{i:03d}betagamma" for i in range(60)]
    ascii_state = " ".join(words)
    nonascii_state = " ".join(
        w.replace("a", "á", 1) if i % 4 == 0 else w for i, w in enumerate(words)
    )
    for direction, (cal_state, train_state) in enumerate(
        (
            (ascii_state, nonascii_state),
            (nonascii_state, ascii_state),
        )
    ):
        cal = copy.deepcopy(case["cal_bundle"]["items"])
        cal[0]["state"] = cal_state
        sha = _sha(f"cal-asym-near-{direction}")
        cal_b = _bundle("cal", cal, sha, {"leakage_gate": "PASS", "plan_sha256": sha})
        train = list(case["train_bundle"]["items"]) + [
            _item(
                "tr-asym-near",
                "choice",
                "train",
                texts=["asym a", "asym b"],
                state=train_state,
            )
        ]
        rep = gate.audit_calibration_split(
            cal_b,
            {
                "train": dict(case["train_bundle"], items=train),
                "eval": case["eval_bundle"],
            },
        model_selection_absent_attested=True)
        assert rep["passed"] is False
        near = rep["forbidden"]["train"]["checks"]["token_5gram_jaccard"]
        assert near["n_pairs_ge_thresh"] >= 1
        pair = next(p for p in near["pairs"] if p["a"] == cal[0]["id"])
        assert pair["char5_jaccard"] >= 0.8


def test_r6_ordinal_params_must_be_monotone_and_positive_beta():
    case = _clean_case()
    art = pc.fit_calibrators(
        case["cal_preds"], case["cal_bundle"], gate_report=case["report"],
        forbidden=case["forbidden"],
    )
    scale = next(
        v
        for v in art["tasks"]["score"]["by_level_count"].values()
        if len(v["calibrators"]["ordinal_cumulative"]["params"]["alpha"]) >= 2
    )
    mutations = [
        lambda p: p.__setitem__("alpha", list(reversed(p["alpha"]))),
        lambda p: p.__setitem__("alpha", [p["alpha"][0], p["alpha"][0]]),
        lambda p: p.__setitem__("beta", 0.0),
        lambda p: p.__setitem__("beta", -1.0),
    ]
    for mutate in mutations:
        tampered = copy.deepcopy(art)
        entry = next(
            v
            for v in tampered["tasks"]["score"]["by_level_count"].values()
            if v["rubric_id"] == scale["rubric_id"]
        )["calibrators"]["ordinal_cumulative"]
        mutate(entry["params"])
        pc.seal_artifact(tampered)
        with pytest.raises(pc.CalibrationIsolationError):
            pc.verify_artifact(tampered)


def test_r1_required_tasks_cannot_be_narrowed():
    case = _clean_case()
    rep = gate.audit_calibration_split(
        case["cal_bundle"], case["forbidden"], required_tasks=("choice",)
    , model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("required_tasks must include all contract tasks" in r for r in rep["reasons"])
    rep_ok = gate.audit_calibration_split(
        case["cal_bundle"], case["forbidden"], required_tasks=("noul", "choice", "score")
    , model_selection_absent_attested=True)
    assert rep_ok["passed"] is True
