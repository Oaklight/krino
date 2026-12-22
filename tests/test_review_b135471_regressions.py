"""Regression tests from independent review 330 (fixtures from review b135471).

Covers R4b: identical train content relabelled split=eval must never pass as
eval (canonical content digest + forbidden cross-role overlap), end-to-end
through fit/apply/evaluate, and R7: duplicate-option eval rows can never enter
primary metrics even when the legacy exclude flag is passed as False.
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


def _rubric() -> list[str]:
    return [
        "Level 1: shared rubric level 1",
        "Level 2: shared rubric level 2",
        "Level 0: shared rubric level 0",
    ]


def _bundle(name: str, items: list[dict], sha: str, manifest=None) -> dict:
    out = {"name": name, "items": items, "source": {"sha256": sha, "kind": "review"}}
    if manifest is not None:
        out["manifest"] = manifest
    return out


def _clean_case(score_n: int = pc.PREREG_MIN_SCORE_SCALE_ITEMS):
    cal, ev, tr = [], [], []
    for lst, prefix, split in (
        (cal, "cal", "calibration"),
        (ev, "ev", "eval"),
        (tr, "tr", "train"),
    ):
        for i in range(score_n):
            lst.append(
                _item(f"{prefix}-s{i}", "score", split, texts=_rubric(), gold=i % 3)
            )
    for i in range(4):
        cal.append(
            _item(f"cal-n{i}", "noul", "calibration", texts=["no", "yes"], gold=i % 2)
        )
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
    tr.append(
        _item("tr-c", "choice", "train", texts=["tr x-1", "tr x-2", "tr x-3"], gold=0)
    )
    cal_sha = _sha("clean-cal-source")
    cal_b = _bundle(
        "cal", cal, cal_sha, {"leakage_gate": "PASS", "plan_sha256": cal_sha}
    )
    tr_b = _bundle("train", tr, _sha("clean-train-source"))
    ev_b = _bundle("eval", ev, _sha("clean-eval-source"))
    forbidden = {"train": tr_b, "eval": ev_b}
    report = gate.audit_calibration_split(cal_b, forbidden, model_selection_absent_attested=True)
    assert report["passed"] is True, report["reasons"]
    return {
        "cal_bundle": cal_b,
        "train_bundle": tr_b,
        "eval_bundle": ev_b,
        "forbidden": forbidden,
        "report": report,
        "cal_preds": [_pred(i) for i in cal],
        "eval_preds": [_pred(i) for i in ev],
    }


def _fit(case, **kw):
    art = pc.fit_calibrators(
        case["cal_preds"],
        case["cal_bundle"],
        gate_report=case["report"],
        forbidden=case["forbidden"],
        **kw,
    )
    pc.verify_artifact(art)
    return art


def test_clean_control_roundtrip():
    case = _clean_case()
    art = _fit(case)
    ap = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    out = pc.evaluate_calibrated(art, ap, case["eval_preds"], case["eval_bundle"])
    assert out["calibration_stage"] == "performed_after_passed_gate"
    assert gate.verify_report_digest(out)


def test_canonical_content_digest_ignores_split_source_and_role():
    case = _clean_case()
    items = case["eval_bundle"]["items"]
    relabelled = [dict(i, split="holdout-other", source="other-source") for i in items]
    assert gate.canonical_content_digest(items) == gate.canonical_content_digest(
        relabelled
    )
    assert gate.split_digest(items) != gate.split_digest(relabelled)


def test_r4b_relabelled_train_cannot_be_eval_end_to_end():
    case = _clean_case()
    relabelled = [
        dict(i, split="eval") for i in copy.deepcopy(case["train_bundle"]["items"])
    ]
    relabelled_b = dict(
        case["train_bundle"],
        name="eval-relabelled",
        items=relabelled,
        source={"sha256": _sha("eval-relabelled-source")},
    )
    rep = gate.audit_calibration_split(
        case["cal_bundle"], {"train": case["train_bundle"], "eval": relabelled_b}
    , model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("share identical canonical content digest" in r for r in rep["reasons"])
    assert rep["forbidden"]["eval"]["passed"] is False
    assert rep["forbidden"]["train"]["passed"] is False
    assert rep["forbidden_cross_role"]["eval|train"]["passed"] is False
    assert any("eval vs train" in r for r in rep["reasons"])
    # forged PASS after clearing top-level reasons still fails consistency
    forged = {k: v for k, v in rep.items() if k != "report_sha256"}
    forged["passed"] = True
    forged["status"] = "PASS"
    forged["reasons"] = []
    forged["report_sha256"] = gate.sha256_bytes(gate.canonical_json(forged).encode())
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(forged, model_selection_absent_attested=True)
    # fit refuses the refused gate report
    with pytest.raises(gate.CalibrationGateError):
        pc.fit_calibrators(
            case["cal_preds"], case["cal_bundle"], gate_report=rep
        )
    # even with an artifact fitted from the valid clean gate, apply/evaluate
    # reject the relabelled train content as held-out eval
    art = _fit(case)
    relabelled_preds = [_pred(i) for i in relabelled]
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, relabelled_preds, relabelled_b)
    clean_applied = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    with pytest.raises(pc.CalibrationIsolationError):
        pc.evaluate_calibrated(art, clean_applied, relabelled_preds, relabelled_b)


def test_cross_role_overlap_without_full_relabel_is_refused():
    case = _clean_case()
    leaked = dict(copy.deepcopy(case["train_bundle"]["items"][0]), split="eval")
    ev_b = dict(
        case["eval_bundle"],
        items=list(case["eval_bundle"]["items"]) + [leaked],
        source={"sha256": _sha("eval-with-train-leak")},
    )
    rep = gate.audit_calibration_split(
        case["cal_bundle"], {"train": case["train_bundle"], "eval": ev_b}
    , model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert rep["forbidden_cross_role"]["eval|train"]["passed"] is False
    cross_reasons = rep["forbidden_cross_role"]["eval|train"]["reasons"]
    assert any("eval vs train" in r and "overlap" in r for r in cross_reasons)


def test_r7_duplicate_option_eval_row_never_primary_with_false_flag():
    case = _clean_case()
    dup = _item("ev-dup", "choice", "eval", texts=["same", "same", "other"], gold=0)
    ev_items = list(case["eval_bundle"]["items"]) + [dup]
    ev_b = dict(
        case["eval_bundle"],
        items=ev_items,
        source={"sha256": _sha("eval-with-dup-row")},
    )
    rep = gate.audit_calibration_split(
        case["cal_bundle"], {"train": case["train_bundle"], "eval": ev_b}
    , model_selection_absent_attested=True)
    assert rep["passed"] is True
    art = pc.fit_calibrators(
        case["cal_preds"],
        case["cal_bundle"],
        gate_report=rep,
        forbidden={"train": case["train_bundle"], "eval": ev_b},
    )
    ev_preds = list(case["eval_preds"]) + [_pred(dup)]
    ap = pc.apply_calibrators(
        art, ev_preds, ev_b, exclude_duplicate_option_texts=False
    )
    assert ap["n_eval_primary"] == len(case["eval_bundle"]["items"])
    assert ap["exclude_duplicate_option_texts"] is True
    assert ap["exclude_duplicate_option_texts_requested"] is False
    assert ap["duplicate_option_policy"] == "excluded_from_primary"
    assert "ev-dup" in ap["excluded_duplicate_option_ids"]
    out = pc.evaluate_calibrated(art, ap, ev_preds, ev_b)
    assert out["n_eval_items"] == len(case["eval_bundle"]["items"])
    assert out["exclude_duplicate_option_texts"] is True
    assert out["exclude_duplicate_option_texts_requested"] is False
    assert out["duplicate_option_policy"] == "excluded_from_primary"
    assert "ev-dup" in out["excluded_duplicate_option_ids"]
    # tampering the effective policy flag is rejected even after rehashing
    tampered = copy.deepcopy(ap)
    tampered["exclude_duplicate_option_texts"] = False
    tampered["applied_sha256"] = pc._applied_digest(tampered)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.evaluate_calibrated(art, tampered, ev_preds, ev_b)
