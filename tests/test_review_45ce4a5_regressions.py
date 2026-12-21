"""Regression tests from independent review 332 (commit 45ce4a5 on 981ccdd).

Covers R9 normalized duplicate-option exclusion (case/whitespace), R10 pinned
near-duplicate threshold 0.8, and R5 prereg score-scale minimum 200 enforced
fail-closed without claiming calibration when scales are not fitted.
"""

from __future__ import annotations

import copy
import hashlib

import pytest

from model.evaluation import output_semantics as osem
from model.scripts import rq2_calibration_gate as gate
from model.scripts import rq2_contract_eval as ce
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
                f"cal-c{i}", "choice", "calibration",
                texts=[f"cal x{i}-{j}" for j in range(3)], gold=i % 3,
            )
        )
        ev.append(_item(f"ev-n{i}", "noul", "eval", texts=["no", "yes"], gold=i % 2))
        ev.append(
            _item(
                f"ev-c{i}", "choice", "eval",
                texts=[f"ev x{i}-{j}" for j in range(3)], gold=i % 3,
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
    report = gate.audit_calibration_split(cal_b, forbidden)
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


def _rehash_report(report: dict) -> dict:
    out = {k: v for k, v in report.items() if k != "report_sha256"}
    out["report_sha256"] = gate.sha256_bytes(gate.canonical_json(out).encode())
    return out


def test_clean_control_with_prereg_score_volume_roundtrips():
    case = _clean_case()
    assert pc.PREREG_MIN_SCORE_SCALE_ITEMS == 200
    art = _fit(case)
    assert art["min_score_scale_items"] == 200
    scale = next(iter(art["tasks"]["score"]["by_level_count"].values()))
    assert scale["n"] == 200
    applied = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    out = pc.evaluate_calibrated(art, applied, case["eval_preds"], case["eval_bundle"])
    assert out["calibration_stage"] == "performed_after_passed_gate"
    assert gate.verify_report_digest(out)


def test_r5_prereg_minimum_fail_closed_without_false_calibration_claim():
    small = _clean_case(score_n=2)
    with pytest.raises(pc.CalibrationIsolationError):
        _fit(small, min_score_scale_items=2)
    with pytest.raises(pc.CalibrationIsolationError):
        _fit(small, min_score_scale_items=199)
    art = _fit(small)
    assert art["min_score_scale_items"] == 200
    assert art["tasks"]["score"]["by_level_count"] == {}
    sid = pc.score_rubric_id(small["cal_bundle"]["items"][0]["texts"])
    nf = art["tasks"]["score"]["not_fitted"][sid]
    assert nf["n"] == 2 and nf["min_required"] == 200
    # Eval has score items and no fitted score scale -> apply fails closed; no
    # calibration evaluation or performed_after_passed_gate claim is produced.
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, small["eval_preds"], small["eval_bundle"])
    # Artifact with a lowered prereg minimum is rejected even after reseal.
    tampered = copy.deepcopy(art)
    tampered["min_score_scale_items"] = 2
    pc.seal_artifact(tampered)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(tampered)
    # CLI parser default is the prereg minimum; main refuses lower values.
    args = pc._parse_args(
        [
            "--cal-plan", "a", "--cal-manifest", "b", "--train-plan", "c",
            "--eval-plan", "d", "--cal-predictions", "e", "--eval-predictions", "f",
            "--artifact-out", "g", "--eval-out", "h",
        ]
    )
    assert args.min_score_scale_items == 200


def test_r9_normalized_duplicate_option_texts_excluded_everywhere():
    # Normalisation helper treats case and whitespace variants as duplicates.
    assert gate.has_duplicate_option_texts(["Same", " same ", "other"])
    assert not gate.has_duplicate_option_texts(["one", "two", "three"])
    # Calibration normalized duplicate row is flagged/excluded from fit ids.
    case = _clean_case()
    cal_dup = _item(
        "cal-dupn", "choice", "calibration", texts=["Dup", " dup ", "other"], gold=0
    )
    cal_items = list(case["cal_bundle"]["items"]) + [cal_dup]
    sha = _sha("cal-normalized-dup")
    cal_b = _bundle(
        "cal", cal_items, sha, {"leakage_gate": "PASS", "plan_sha256": sha}
    )
    rep = gate.audit_calibration_split(cal_b, case["forbidden"])
    assert rep["passed"] is True, rep["reasons"]
    assert rep["calibration"]["duplicate_option_text_ids"] == ["cal-dupn"]
    assert "cal-dupn" not in rep["calibration"]["eligible_ids"]
    preds = list(case["cal_preds"]) + [_pred(cal_dup)]
    art = pc.fit_calibrators(
        preds, cal_b, gate_report=rep, forbidden=case["forbidden"]
    )
    assert "cal-dupn" not in art["fit_ids"]
    assert "cal-dupn" in art["ignored_excluded_duplicate_ids"]
    pc.verify_artifact(art)
    # Eval normalized duplicate row is excluded from primary metrics.
    dup = _item("ev-dupn", "choice", "eval", texts=["Same", " same ", "other"], gold=0)
    ev_items = list(case["eval_bundle"]["items"]) + [dup]
    ev_b = dict(
        case["eval_bundle"],
        items=ev_items,
        source={"sha256": _sha("eval-dup-normalized")},
    )
    ev_forbidden = {"train": case["train_bundle"], "eval": ev_b}
    ev_rep = gate.audit_calibration_split(case["cal_bundle"], ev_forbidden)
    assert ev_rep["passed"] is True, ev_rep["reasons"]
    art = pc.fit_calibrators(
        case["cal_preds"], case["cal_bundle"], gate_report=ev_rep,
        forbidden=ev_forbidden,
    )
    ev_preds = list(case["eval_preds"]) + [_pred(dup)]
    ap = pc.apply_calibrators(
        art, ev_preds, ev_b, exclude_duplicate_option_texts=False
    )
    assert "ev-dupn" in ap["excluded_duplicate_option_ids"]
    assert ap["n_eval_primary"] == len(case["eval_bundle"]["items"])
    out = pc.evaluate_calibrated(art, ap, ev_preds, ev_b)
    assert "ev-dupn" in out["excluded_duplicate_option_ids"]
    assert out["n_eval_items"] == len(case["eval_bundle"]["items"])
    # Evaluator's excluded-id helper uses the same normalisation.
    rec = _pred(dup)
    excluded = ce.excluded_ids_for(
        [rec], {dup["id"]: dup}, extra_excluded_ids=()
    )
    assert excluded["duplicate_option_text"] == ["ev-dupn"]


def test_r10_near_dup_threshold_pinned_to_contract_08():
    case = _clean_case(score_n=4)
    long_state = " ".join(f"token{i}" for i in range(30))
    cal = copy.deepcopy(case["cal_bundle"]["items"])
    cal[0]["state"] = long_state
    sha = _sha("cal-near-threshold-bypass")
    cal_b = _bundle("cal", cal, sha, {"leakage_gate": "PASS", "plan_sha256": sha})
    train = list(case["train_bundle"]["items"]) + [
        _item(
            "tr-near", "choice", "train", texts=["near a", "near b"],
            state=long_state + " extra",
        )
    ]
    forbidden = {
        "train": dict(case["train_bundle"], items=train),
        "eval": case["eval_bundle"],
    }
    for threshold in (1.0, 0.9, 0.79, 1.01):
        rep = gate.audit_calibration_split(
            cal_b, forbidden, near_dup_threshold=threshold
        )
        assert rep["passed"] is False
        assert any("near_dup_threshold" in r for r in rep["reasons"])
        assert rep["policy"]["near_dup_threshold_effective"] == 0.8
        assert rep["policy"]["near_dup_threshold_required"] == 0.8
    # Contract threshold 0.8 passes clean splits and reports the pinned value.
    clean = _clean_case(score_n=4)
    assert clean["report"]["policy"]["near_dup_threshold"] == 0.8
    assert clean["report"]["policy"]["near_dup_threshold_effective"] == 0.8
    gate.assert_gate_passed(
        clean["report"], cal_bundle=clean["cal_bundle"], forbidden=clean["forbidden"]
    )
    # A rehashed PASS report changing the pinned threshold fails consistency.
    forged = copy.deepcopy(clean["report"])
    forged["policy"]["near_dup_threshold"] = 1.0
    forged = _rehash_report(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged, cal_bundle=clean["cal_bundle"], forbidden=clean["forbidden"]
        )
