"""Regression fixtures for independent review 331 (R8 forged eval binding).

Fixtures mirror tests/test_review_4bfb131.py: a rehashed gate report with
forbidden eval source/split/content hashes rebound to a train subset must be
refused when the gate report is verified against actual bundles, and
fit_calibrators must never seal an unverified forbidden eval binding.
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


def _rehash_report(report: dict) -> dict:
    out = {k: v for k, v in report.items() if k != "report_sha256"}
    out["report_sha256"] = gate.sha256_bytes(gate.canonical_json(out).encode())
    return out


def test_clean_control_requires_and_passes_bundle_verification():
    case = _clean_case()
    # A valid-looking report is not trusted without the actual bundles.
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(case["report"], model_selection_absent_attested=True)
    gate.assert_gate_passed(
        case["report"], cal_bundle=case["cal_bundle"], forbidden=case["forbidden"]
    , model_selection_absent_attested=True)
    art = pc.fit_calibrators(
        case["cal_preds"],
        case["cal_bundle"],
        gate_report=case["report"],
        forbidden=case["forbidden"],
    )
    pc.verify_artifact(art)
    ap = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    out = pc.evaluate_calibrated(art, ap, case["eval_preds"], case["eval_bundle"])
    assert out["calibration_stage"] == "performed_after_passed_gate"


def test_r8_forged_forbidden_eval_binding_refused_end_to_end():
    case = _clean_case()
    # R8 attack: target eval = train subset relabelled split=eval; rehash the
    # gate report with the target's forbidden eval source/split/content hashes.
    target_items = [
        dict(i, split="eval") for i in copy.deepcopy(case["train_bundle"]["items"][1:])
    ]
    target_b = dict(
        case["train_bundle"],
        name="target-eval",
        items=target_items,
        source={"sha256": _sha("target-eval-source")},
    )
    forged = copy.deepcopy(case["report"])
    forged["forbidden"]["eval"]["source_sha256"] = target_b["source"]["sha256"]
    forged["forbidden"]["eval"]["split_sha256"] = gate.split_digest(target_items)
    forged["forbidden"]["eval"]["content_sha256"] = gate.canonical_content_digest(
        target_items
    )
    forged = _rehash_report(forged)
    # Internal consistency alone cannot catch it; bundle re-audit must.
    gate._assert_report_basic(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged, cal_bundle=case["cal_bundle"], forbidden=case["forbidden"]
        , model_selection_absent_attested=True)
    # Even supplying forbidden bundles that include the forged target does not
    # help: cross-role overlap/role checks re-audit and refuse.
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged,
            cal_bundle=case["cal_bundle"],
            forbidden={"train": case["train_bundle"], "eval": target_b},
        model_selection_absent_attested=True)
    # fit_calibrators refuses both with actual bundles and without bundles.
    with pytest.raises(gate.CalibrationGateError):
        pc.fit_calibrators(
            case["cal_preds"],
            case["cal_bundle"],
            gate_report=forged,
            forbidden=case["forbidden"],
        )
    with pytest.raises(gate.CalibrationGateError):
        pc.fit_calibrators(
            case["cal_preds"], case["cal_bundle"], gate_report=forged
        )
    # A valid artifact fitted from the genuine report still refuses the target
    # train-subset as eval through its verified eval binding.
    art = pc.fit_calibrators(
        case["cal_preds"],
        case["cal_bundle"],
        gate_report=case["report"],
        forbidden=case["forbidden"],
    )
    preds = [_pred(i) for i in target_items]
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, preds, target_b)


def test_rehashed_report_forged_calibration_or_forbidden_hashes_refused():
    case = _clean_case()
    forged = copy.deepcopy(case["report"])
    forged["forbidden"]["train"]["source_sha256"] = "a" * 64
    forged = _rehash_report(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged, cal_bundle=case["cal_bundle"], forbidden=case["forbidden"]
        , model_selection_absent_attested=True)
    # Wrong bundle set with the genuine report also fails re-audit equality.
    target_items = [
        dict(i, split="eval") for i in copy.deepcopy(case["train_bundle"]["items"][1:])
    ]
    target_b = dict(
        case["train_bundle"],
        name="target-eval",
        items=target_items,
        source={"sha256": _sha("target-eval-source")},
    )
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            case["report"],
            cal_bundle=case["cal_bundle"],
            forbidden={"train": case["train_bundle"], "eval": target_b},
        model_selection_absent_attested=True)
