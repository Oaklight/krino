"""Regression tests from independent review 332 (commit 45ce4a5 on 981ccdd).

Covers R9 normalized duplicate-option exclusion (case/whitespace), R10 pinned
near-duplicate threshold 0.8, R5 prereg score-scale minimum 200 enforced
fail-closed without claiming calibration when scales are not fitted, R3 keyed
artifact/applied provenance, and R7 prereg coverage/model-selection/metadata
constraints.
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
    rep = gate.audit_calibration_split(cal_b, case["forbidden"], model_selection_absent_attested=True)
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
    ev_rep = gate.audit_calibration_split(case["cal_bundle"], ev_forbidden, model_selection_absent_attested=True)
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
        , model_selection_absent_attested=True)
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
    , model_selection_absent_attested=True)
    # A rehashed PASS report changing the pinned threshold fails consistency.
    forged = copy.deepcopy(clean["report"])
    forged["policy"]["near_dup_threshold"] = 1.0
    forged = _rehash_report(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged, cal_bundle=clean["cal_bundle"], forbidden=clean["forbidden"]
        , model_selection_absent_attested=True)


_TEST_PROVENANCE_KEY = (
    "krino-test-only-calibration-provenance-key-0123456789abcdef"
)


def test_r3_keyed_provenance_blocks_reseal_rebind_and_requires_key(monkeypatch):
    case = _clean_case()
    art = _fit(case)
    assert gate._is_hex64(art.get("artifact_hmac_sha256"))
    applied = pc.apply_calibrators(
        art,
        case["eval_preds"],
        case["eval_bundle"],
        exclude_duplicate_option_texts=False,
    )
    assert applied["exclude_duplicate_option_texts_requested"] is False
    assert applied["exclude_duplicate_option_texts"] is True
    assert gate._is_hex64(applied.get("applied_hmac_sha256"))
    out = pc.evaluate_calibrated(art, applied, case["eval_preds"], case["eval_bundle"])
    assert out["calibration_stage"] == "performed_after_passed_gate"
    # Review 334 R3 attack: rebind sealed gate/eval hashes and call the public
    # unkeyed reseal helper.  The stale HMAC is removed and verification fails.
    rebound = copy.deepcopy(art)
    rebound["sealed_against"]["gate_report_sha256"] = "0" * 64
    rebound["sealed_against"]["eval_binding"]["source_sha256"] = "3" * 64
    rebound["sealed_against"]["eval_binding"]["split_sha256"] = "4" * 64
    rebound["sealed_against"]["eval_binding"]["content_sha256"] = "5" * 64
    pc.seal_artifact(rebound)
    assert "artifact_hmac_sha256" not in rebound
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(rebound)
    # Re-signing with another key does not verify under the operator key.
    pc.seal_artifact(rebound, provenance_key="wrong-operator-key-0123456789abcdef")
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(rebound)
    # An old unkeyed artifact is refused even if its digest is recomputed.
    unkeyed = copy.deepcopy(art)
    unkeyed.pop("artifact_hmac_sha256")
    pc.seal_artifact(unkeyed)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(unkeyed)
    # Tampering mutable applied request metadata and rehashing is rejected.
    tampered = copy.deepcopy(applied)
    tampered["exclude_duplicate_option_texts_requested"] = True
    tampered["applied_sha256"] = pc._applied_digest(tampered)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.evaluate_calibrated(
            art, tampered, case["eval_preds"], case["eval_bundle"]
        )
    # Missing or weak operator key fails closed; explicit key still verifies.
    monkeypatch.delenv(pc.PROVENANCE_KEY_ENV, raising=False)
    with pytest.raises(pc.CalibrationIsolationError):
        _fit(case)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(art)
    pc.verify_artifact(art, provenance_key=_TEST_PROVENANCE_KEY)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(art, provenance_key="too-short")


def test_r7_prereg_task_coverage_and_model_selection_declaration(tmp_path):
    case = _clean_case(score_n=4)
    rep = case["report"]
    assert rep["policy"]["min_items_per_task_required"] == 1
    assert rep["policy"]["eval_forbidden_tasks_required"] == [
        "noul", "choice", "score"
    ]
    assert rep["forbidden"]["eval"]["per_task_eligible"] == {
        "choice": 4, "noul": 4, "score": 4
    }
    # Lowering the pinned task minimum below the prereg floor is refused.
    for bad in (0, -1, False, True):
        refused = gate.audit_calibration_split(
            case["cal_bundle"], case["forbidden"], min_items_per_task=bad
        , model_selection_absent_attested=True)
        assert refused["passed"] is False
        assert any("min_items_per_task must be an int >= 1" in r for r in refused["reasons"])
    # Raising the floor is allowed but any forged policy lowering is rejected.
    raised = gate.audit_calibration_split(
        case["cal_bundle"], case["forbidden"], min_items_per_task=2
    , model_selection_absent_attested=True)
    assert raised["passed"] is True
    forged = copy.deepcopy(raised)
    forged["policy"]["min_items_per_task"] = 0
    forged = _rehash_report(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged, cal_bundle=case["cal_bundle"], forbidden=case["forbidden"]
        , model_selection_absent_attested=True)
    # Prereg eval coverage: eval must carry all three tasks (after duplicate
    # option exclusion), not just noul+choice.
    ev_items = [
        item for item in case["eval_bundle"]["items"] if item["q_type"] != "score"
    ]
    ev_b = dict(
        case["eval_bundle"],
        items=ev_items,
        source={"sha256": _sha("eval-no-score-prereg-coverage")},
    )
    forbidden = {"train": case["train_bundle"], "eval": ev_b}
    no_score = gate.audit_calibration_split(case["cal_bundle"], forbidden, model_selection_absent_attested=True)
    assert no_score["passed"] is False
    assert any("eval split has 0 eligible score item(s)" in r for r in no_score["reasons"])
    # CLI refuses without explicit model-selection declaration/attestation.
    gate_out = tmp_path / "gate_no_decl.json"
    rc = gate.main(
        [
            "--cal-plan", str(tmp_path / "cal.jsonl"),
            "--cal-manifest", str(tmp_path / "manifest.json"),
            "--train-plan", str(tmp_path / "train.jsonl"),
            "--eval-plan", str(tmp_path / "eval.jsonl"),
            "--out", str(gate_out),
        ]
    )
    assert rc == 2 and not gate_out.exists()
    art_out = tmp_path / "artifact_no_decl.json"
    ev_out = tmp_path / "eval_no_decl.json"
    rc2 = pc.main(
        [
            "--cal-plan", str(tmp_path / "cal.jsonl"),
            "--cal-manifest", str(tmp_path / "manifest.json"),
            "--train-plan", str(tmp_path / "train.jsonl"),
            "--eval-plan", str(tmp_path / "eval.jsonl"),
            "--cal-predictions", str(tmp_path / "cal_preds.jsonl"),
            "--eval-predictions", str(tmp_path / "eval_preds.jsonl"),
            "--artifact-out", str(art_out),
            "--eval-out", str(ev_out),
        ]
    )
    assert rc2 == 2 and not art_out.exists() and not ev_out.exists()


def test_r7_direct_api_requires_model_selection_declaration():
    case = _clean_case(score_n=4)
    forbidden = case["forbidden"]
    # Direct Python API without a model_selection role and without explicit
    # attestation must refuse, unlike the old CLI-only guard.
    missing = gate.audit_calibration_split(case["cal_bundle"], forbidden)
    assert missing["passed"] is False
    assert any("model_selection" in r for r in missing["reasons"])
    false_attest = gate.audit_calibration_split(
        case["cal_bundle"], forbidden, model_selection_absent_attested=False
    )
    assert false_attest["passed"] is False
    bad_type = gate.audit_calibration_split(
        case["cal_bundle"], forbidden, model_selection_absent_attested="yes"
    )
    assert bad_type["passed"] is False
    assert any("model_selection_absent_attested must be a bool" in r for r in bad_type["reasons"])
    # Explicit bool attestation allows the clean split and records declaration.
    attested = gate.audit_calibration_split(
        case["cal_bundle"], forbidden, model_selection_absent_attested=True
    )
    assert attested["passed"] is True
    assert attested["policy"]["model_selection_declaration"] == "operator_attested_absent"
    assert attested["policy"]["model_selection_required_declaration"] is True
    # assert_gate_passed itself requires the explicit attestation as well.
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            attested, cal_bundle=case["cal_bundle"], forbidden=forbidden
        )
    gate.assert_gate_passed(
        attested,
        cal_bundle=case["cal_bundle"],
        forbidden=forbidden,
        model_selection_absent_attested=True,
    )
    # Forged report policy declaring an un-attested absence is rejected.
    forged = copy.deepcopy(attested)
    forged["policy"]["model_selection_declaration"] = "not_declared"
    forged = _rehash_report(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged,
            cal_bundle=case["cal_bundle"],
            forbidden=forbidden,
            model_selection_absent_attested=True,
        )
    # Supplying an audited model_selection role records audited_role without
    # requiring the absent-attestation flag.
    ms = _bundle(
        "ms",
        [
            _item(
                "ms-c1",
                "choice",
                "model_selection",
                texts=["ms opt a", "ms opt b", "ms opt c"],
                state="model selection unique state different words",
            ),
            _item(
                "ms-n1",
                "noul",
                "model_selection",
                texts=["no", "yes"],
                state="model selection unique noul state words",
            ),
            _item(
                "ms-s1",
                "score",
                "model_selection",
                texts=_rubric(),
                state="model selection unique score state words",
            ),
        ],
        _sha("model-selection-source"),
    )
    forbidden_ms = {**forbidden, "model_selection": ms}
    with_ms = gate.audit_calibration_split(case["cal_bundle"], forbidden_ms)
    assert with_ms["passed"] is True, with_ms["reasons"]
    assert with_ms["policy"]["model_selection_declaration"] == "audited_role"
    gate.assert_gate_passed(
        with_ms, cal_bundle=case["cal_bundle"], forbidden=forbidden_ms
    )
