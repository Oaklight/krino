"""Independent adversarial tests for contract-eval-wiring 4bfb131.

Passing tests verify R4b canonical content/relabeling, cross-role overlap,
R7 duplicate-option exclusion and forged calibration content SHA. Follow-up
fixtures for b37afaa/ded2193 verify normalized duplicate-option exclusion,
pinned near-duplicate threshold 0.8, prereg minimum 200 score-scale items,
keyed HMAC provenance for artifacts/applied payloads, and prereg task/role
coverage plus CLI model-selection declaration.
"""

from __future__ import annotations

import copy
import hashlib
import json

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


def _clean_case(score_n: int = 200):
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
    report = gate.audit_calibration_split(
        cal_b, forbidden, model_selection_absent_attested=True
    )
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


def test_clean_control_roundtrip():
    case = _clean_case()
    art = _fit(case)
    ap = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    out = pc.evaluate_calibrated(art, ap, case["eval_preds"], case["eval_bundle"])
    assert out["calibration_stage"] == "performed_after_passed_gate"
    assert gate.verify_report_digest(out)


def test_r4b_relabelled_train_and_subset_cross_role_refused():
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
        case["cal_bundle"],
        {"train": case["train_bundle"], "eval": relabelled_b},
        model_selection_absent_attested=True,
    )
    assert rep["passed"] is False
    assert any("canonical content digest" in r for r in rep["reasons"])
    assert rep["forbidden_cross_role"]["eval|train"]["passed"] is False
    # forged report clearing reasons still fails consistency
    forged = copy.deepcopy(rep)
    forged["passed"] = True
    forged["status"] = "PASS"
    forged["reasons"] = []
    forged = _rehash_report(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged,
            cal_bundle=case["cal_bundle"],
            forbidden=case["forbidden"],
            model_selection_absent_attested=True,
        )
    # clean artifact refuses relabelled train content as eval
    art = _fit(case)
    relabelled_preds = [_pred(i) for i in relabelled]
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, relabelled_preds, relabelled_b)
    assert gate.canonical_content_digest(
        case["eval_bundle"]["items"]
    ) == gate.canonical_content_digest(
        [
            dict(i, split="holdout-other", source="other")
            for i in case["eval_bundle"]["items"]
        ]
    )
    # subset with renamed id but same state is caught by cross-role leakage
    leaked = dict(
        copy.deepcopy(case["train_bundle"]["items"][0]),
        split="eval",
        id="renamed-subset-row",
    )
    ev_b = dict(
        case["eval_bundle"],
        items=list(case["eval_bundle"]["items"]) + [leaked],
        source={"sha256": _sha("eval-with-train-subset")},
    )
    rep2 = gate.audit_calibration_split(
        case["cal_bundle"],
        {"train": case["train_bundle"], "eval": ev_b},
        model_selection_absent_attested=True,
    )
    assert rep2["passed"] is False
    assert rep2["forbidden_cross_role"]["eval|train"]["passed"] is False


def test_r7_duplicate_option_exclusion_cannot_be_disabled():
    case = _clean_case()
    dup = _item("ev-dup", "choice", "eval", texts=["same", "same", "other"], gold=0)
    ev_items = list(case["eval_bundle"]["items"]) + [dup]
    ev_b = dict(
        case["eval_bundle"],
        items=ev_items,
        source={"sha256": _sha("eval-with-dup-row")},
    )
    forbidden = {"train": case["train_bundle"], "eval": ev_b}
    rep = gate.audit_calibration_split(
        case["cal_bundle"], forbidden, model_selection_absent_attested=True
    )
    assert rep["passed"] is True
    art = pc.fit_calibrators(
        case["cal_preds"],
        case["cal_bundle"],
        gate_report=rep,
        forbidden=forbidden,
    )
    ev_preds = list(case["eval_preds"]) + [_pred(dup)]
    ap = pc.apply_calibrators(art, ev_preds, ev_b, exclude_duplicate_option_texts=False)
    assert ap["exclude_duplicate_option_texts"] is True
    assert ap["exclude_duplicate_option_texts_requested"] is False
    assert ap["duplicate_option_policy"] == "excluded_from_primary"
    assert "ev-dup" in ap["excluded_duplicate_option_ids"]
    out = pc.evaluate_calibrated(art, ap, ev_preds, ev_b)
    assert out["n_eval_items"] == len(case["eval_bundle"]["items"])
    assert out["exclude_duplicate_option_texts"] is True
    assert "ev-dup" in out["excluded_duplicate_option_ids"]
    # tamper effective policy even after rehash -> rejected
    tampered = copy.deepcopy(ap)
    tampered["exclude_duplicate_option_texts"] = False
    tampered["applied_sha256"] = pc._applied_digest(tampered)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.evaluate_calibrated(art, tampered, ev_preds, ev_b)


def test_forged_calibration_content_sha_rejected_by_fit():
    case = _clean_case()
    forged = copy.deepcopy(case["report"])
    forbidden_hashes = {
        forged["forbidden"]["train"]["content_sha256"],
        forged["forbidden"]["eval"]["content_sha256"],
    }
    candidate = "f" * 64
    while candidate in forbidden_hashes:
        candidate = "e" * 64
    forged["calibration"]["content_sha256"] = candidate
    forged = _rehash_report(forged)
    # format/relation consistency alone cannot recompute cal content; fit must
    with pytest.raises(pc.CalibrationIsolationError):
        pc.fit_calibrators(
            case["cal_preds"],
            case["cal_bundle"],
            gate_report=forged,
            forbidden=case["forbidden"],
        )


def test_evaluate_rejects_rehashed_payload_metadata_and_scores():
    case = _clean_case()
    art = _fit(case)
    ap = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    mutations = [
        lambda a: a.__setitem__("duplicate_option_policy", "included"),
        lambda a: a.__setitem__("eval_content_sha256", "0" * 64),
        lambda a: a.__setitem__("n_eval_primary", a["n_eval_primary"] + 1),
        lambda a: a["tasks"]["noul"]["methods"]["temperature"][0].__setitem__(
            "scores", [9.0, 0.0]
        ),
    ]
    for mutate in mutations:
        tampered = copy.deepcopy(ap)
        mutate(tampered)
        tampered["applied_sha256"] = pc._applied_digest(tampered)
        with pytest.raises(pc.CalibrationIsolationError):
            pc.evaluate_calibrated(
                art, tampered, case["eval_preds"], case["eval_bundle"]
            )


def test_r8_forged_forbidden_eval_binding_refused_by_bundle_reaudit():
    case = _clean_case()
    # target eval = subset of train rows relabelled split=eval (content digest != full train)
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
    # missing bundles fail closed
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(forged)
    # supplied actual bundles fail re-audit equality/refusal
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged,
            cal_bundle=case["cal_bundle"],
            forbidden=case["forbidden"],
            model_selection_absent_attested=True,
        )
    with pytest.raises(gate.CalibrationGateError):
        pc.fit_calibrators(
            case["cal_preds"],
            case["cal_bundle"],
            gate_report=forged,
            forbidden=case["forbidden"],
        )
    # supplying the forged target bundles as forbidden is itself refused by
    # cross-role overlap/content audit (train subset relabelled eval)
    target_forbidden = {"train": case["train_bundle"], "eval": target_b}
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged,
            cal_bundle=case["cal_bundle"],
            forbidden=target_forbidden,
            model_selection_absent_attested=True,
        )


def test_assert_gate_passed_requires_bundles_and_accepts_clean():
    case = _clean_case()
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(case["report"])
    gate.assert_gate_passed(
        case["report"],
        cal_bundle=case["cal_bundle"],
        forbidden=case["forbidden"],
        model_selection_absent_attested=True,
    )


def test_r9_exact_duplicate_control_and_normalization_semantics():
    # norm_text collapses case and whitespace, and duplicate detection now uses it.
    assert gate.norm_text("Same") == gate.norm_text(" same ") == "same"
    assert gate.has_duplicate_option_texts(["Same", " same ", "other"])
    assert not gate.has_duplicate_option_texts(["one", "two", "three"])
    case = _clean_case()
    dup = _item(
        "ev-dup-exact", "choice", "eval", texts=["same", "same", "other"], gold=0
    )
    norm_dup = _item(
        "ev-dup-norm", "choice", "eval", texts=["Same", " same ", "other"], gold=0
    )
    ev_items = list(case["eval_bundle"]["items"]) + [dup, norm_dup]
    ev_b = dict(
        case["eval_bundle"], items=ev_items, source={"sha256": _sha("eval-dup-pair")}
    )
    forbidden = {"train": case["train_bundle"], "eval": ev_b}
    rep = gate.audit_calibration_split(
        case["cal_bundle"], forbidden, model_selection_absent_attested=True
    )
    assert rep["passed"] is True
    art = pc.fit_calibrators(
        case["cal_preds"], case["cal_bundle"], gate_report=rep, forbidden=forbidden
    )
    ev_preds = list(case["eval_preds"]) + [_pred(dup), _pred(norm_dup)]
    ap = pc.apply_calibrators(art, ev_preds, ev_b, exclude_duplicate_option_texts=False)
    assert "ev-dup-exact" in ap["excluded_duplicate_option_ids"]
    assert "ev-dup-norm" in ap["excluded_duplicate_option_ids"]
    out = pc.evaluate_calibrated(art, ap, ev_preds, ev_b)
    assert "ev-dup-exact" in out["excluded_duplicate_option_ids"]
    assert "ev-dup-norm" in out["excluded_duplicate_option_ids"]


def test_r10_threshold_control_semantics():
    case = _clean_case()
    long_state = " ".join(f"token{i}" for i in range(30))
    near = long_state + " extra"
    cal = copy.deepcopy(case["cal_bundle"]["items"])
    cal[0]["state"] = long_state
    sha = _sha("cal-near-threshold-control")
    cal_b = _bundle("cal", cal, sha, {"leakage_gate": "PASS", "plan_sha256": sha})
    train = list(case["train_bundle"]["items"]) + [
        _item("tr-near", "choice", "train", texts=["near a", "near b"], state=near)
    ]
    forbidden = {
        "train": dict(case["train_bundle"], items=train),
        "eval": case["eval_bundle"],
    }
    pair = gate.near_duplicate_pairs({"a": long_state}, {"b": near}, threshold=0.8)
    assert pair["n_pairs_ge_thresh"] == 1
    sim = pair["pairs"][0]["similarity"]
    assert 0.8 <= sim < 1.0
    # Contract threshold 0.8 refuses the near-duplicate pair; any other value
    # (including 1.0) is refused by policy and audited at the pinned 0.8.
    rep08 = gate.audit_calibration_split(
        cal_b, forbidden, near_dup_threshold=0.8, model_selection_absent_attested=True
    )
    assert rep08["passed"] is False and rep08["status"] == "REFUSED"
    for t in (0.9, 1.0, 0.79, 1.01):
        rep = gate.audit_calibration_split(
            cal_b, forbidden, near_dup_threshold=t, model_selection_absent_attested=True
        )
        assert rep["passed"] is False and rep["status"] == "REFUSED"
        assert any(
            "near_dup_threshold must equal the contract value 0.8" in r
            for r in rep["reasons"]
        )
        assert rep["policy"]["near_dup_threshold_effective"] == 0.8
        assert rep["policy"]["near_dup_threshold_required"] == 0.8
        assert rep["policy"]["near_dup_threshold_bounds"] == [0.8, 0.8]
        with pytest.raises(gate.CalibrationGateError):
            gate.assert_gate_passed(
                rep,
                cal_bundle=cal_b,
                forbidden=forbidden,
                model_selection_absent_attested=True,
            )


def test_r9_normalized_duplicate_option_texts_excluded():
    case = _clean_case()
    dup = _item("ev-dupn", "choice", "eval", texts=["Same", "same", "other"], gold=0)
    ev_items = list(case["eval_bundle"]["items"]) + [dup]
    ev_b = dict(
        case["eval_bundle"],
        items=ev_items,
        source={"sha256": _sha("eval-dup-normalized")},
    )
    forbidden = {"train": case["train_bundle"], "eval": ev_b}
    rep = gate.audit_calibration_split(
        case["cal_bundle"], forbidden, model_selection_absent_attested=True
    )
    assert rep["passed"] is True
    art = pc.fit_calibrators(
        case["cal_preds"],
        case["cal_bundle"],
        gate_report=rep,
        forbidden=forbidden,
    )
    ev_preds = list(case["eval_preds"]) + [_pred(dup)]
    ap = pc.apply_calibrators(art, ev_preds, ev_b, exclude_duplicate_option_texts=False)
    out = pc.evaluate_calibrated(art, ap, ev_preds, ev_b)
    assert "ev-dupn" in out["excluded_duplicate_option_ids"]


def test_r10_threshold_upper_bound_cannot_disable():
    case = _clean_case()
    long_state = " ".join(f"token{i}" for i in range(30))
    cal = copy.deepcopy(case["cal_bundle"]["items"])
    cal[0]["state"] = long_state
    sha = _sha("cal-near-threshold-bypass")
    cal_b = _bundle("cal", cal, sha, {"leakage_gate": "PASS", "plan_sha256": sha})
    train = list(case["train_bundle"]["items"]) + [
        _item(
            "tr-near",
            "choice",
            "train",
            texts=["near a", "near b"],
            state=long_state + " extra",
        )
    ]
    forbidden = {
        "train": dict(case["train_bundle"], items=train),
        "eval": case["eval_bundle"],
    }
    rep = gate.audit_calibration_split(
        cal_b, forbidden, near_dup_threshold=1.0, model_selection_absent_attested=True
    )
    assert rep["passed"] is False
    assert rep["policy"]["near_dup_threshold_effective"] == 0.8
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            rep,
            cal_bundle=cal_b,
            forbidden=forbidden,
            model_selection_absent_attested=True,
        )


def test_r3_keyed_artifact_and_applied_rebind_refused(monkeypatch):
    case = _clean_case()
    art = _fit(case)
    assert gate._is_hex64(art.get("artifact_hmac_sha256"))
    applied = pc.apply_calibrators(
        art,
        case["eval_preds"],
        case["eval_bundle"],
        exclude_duplicate_option_texts=False,
    )
    assert gate._is_hex64(applied.get("applied_hmac_sha256"))
    # Review 334 rebind attack: unkeyed public seal removes stale HMAC and fails.
    rebound = copy.deepcopy(art)
    rebound["sealed_against"]["gate_report_sha256"] = "0" * 64
    rebound["sealed_against"]["eval_binding"]["source_sha256"] = "3" * 64
    rebound["sealed_against"]["eval_binding"]["split_sha256"] = "4" * 64
    rebound["sealed_against"]["eval_binding"]["content_sha256"] = "5" * 64
    pc.seal_artifact(rebound)
    assert "artifact_hmac_sha256" not in rebound
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(rebound)
    # Signing with a wrong key does not verify under the operator key.
    pc.seal_artifact(rebound, provenance_key="wrong-operator-key-0123456789abcdef")
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(rebound)
    # Applied requested metadata is signed; unkeyed rehash and wrong-key sign fail.
    tampered = copy.deepcopy(applied)
    tampered["exclude_duplicate_option_texts_requested"] = True
    pc.seal_applied(tampered)
    assert "applied_hmac_sha256" not in tampered
    with pytest.raises(pc.CalibrationIsolationError):
        pc.evaluate_calibrated(art, tampered, case["eval_preds"], case["eval_bundle"])
    pc.seal_applied(tampered, provenance_key="wrong-operator-key-0123456789abcdef")
    with pytest.raises(pc.CalibrationIsolationError):
        pc.evaluate_calibrated(art, tampered, case["eval_preds"], case["eval_bundle"])
    # Missing/short key fails closed; correct explicit key verifies.
    monkeypatch.delenv(pc.PROVENANCE_KEY_ENV, raising=False)
    with pytest.raises(pc.CalibrationIsolationError):
        _fit(case)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(art)
    with pytest.raises(pc.CalibrationIsolationError):
        pc.evaluate_calibrated(art, applied, case["eval_preds"], case["eval_bundle"])
    monkeypatch.setenv(pc.PROVENANCE_KEY_ENV, "too-short")
    with pytest.raises(pc.CalibrationIsolationError):
        pc.verify_artifact(art)
    monkeypatch.undo()
    pc.verify_artifact(art)
    pc.evaluate_calibrated(art, applied, case["eval_preds"], case["eval_bundle"])


def test_r7_prereg_coverage_and_model_selection_declaration(tmp_path):
    case = _clean_case()
    rep = case["report"]
    assert rep["policy"]["min_items_per_task_required"] == 1
    assert rep["policy"]["min_items_per_task"] == 1
    assert rep["policy"]["eval_forbidden_tasks_required"] == [
        "noul",
        "choice",
        "score",
    ]
    assert rep["forbidden"]["eval"]["per_task_eligible"] == {
        "choice": 4,
        "noul": 4,
        "score": 200,
    }
    for bad in (0, -1, False, True):
        refused = gate.audit_calibration_split(
            case["cal_bundle"],
            case["forbidden"],
            min_items_per_task=bad,
            model_selection_absent_attested=True,
        )
        assert refused["passed"] is False
        assert any(
            "min_items_per_task must be an int >= 1" in r for r in refused["reasons"]
        )
    raised = gate.audit_calibration_split(
        case["cal_bundle"],
        case["forbidden"],
        min_items_per_task=2,
        model_selection_absent_attested=True,
    )
    assert raised["passed"] is True
    forged = copy.deepcopy(raised)
    forged["policy"]["min_items_per_task"] = 0
    forged = _rehash_report(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged,
            cal_bundle=case["cal_bundle"],
            forbidden=case["forbidden"],
            model_selection_absent_attested=True,
        )
    # Eval must cover all three tasks after duplicate-option exclusion.
    ev_items = [it for it in case["eval_bundle"]["items"] if it["q_type"] != "score"]
    ev_b = dict(
        case["eval_bundle"],
        items=ev_items,
        source={"sha256": _sha("eval-no-score-coverage")},
    )
    rep_ns = gate.audit_calibration_split(
        case["cal_bundle"],
        {"train": case["train_bundle"], "eval": ev_b},
        model_selection_absent_attested=True,
    )
    assert rep_ns["passed"] is False
    assert any(
        "eval split has 0 eligible score item(s)" in r for r in rep_ns["reasons"]
    )
    # A sole eval choice item with duplicate normalized option texts is excluded
    # from coverage and fails the prereg minimum.
    kept = [it for it in case["eval_bundle"]["items"] if it["q_type"] != "choice"]
    dup_choice = _item(
        "ev-dup-only", "choice", "eval", texts=["Same", " same ", "other"], gold=0
    )
    ev_dup_b = dict(
        case["eval_bundle"],
        items=kept + [dup_choice],
        source={"sha256": _sha("eval-dup-choice-only")},
    )
    rep_dup = gate.audit_calibration_split(
        case["cal_bundle"],
        {"train": case["train_bundle"], "eval": ev_dup_b},
        model_selection_absent_attested=True,
    )
    assert rep_dup["passed"] is False
    assert any(
        "eval split has 0 eligible choice item(s)" in r for r in rep_dup["reasons"]
    )
    # Both CLIs refuse without a model-selection plan or explicit attestation.
    args = [
        "--cal-plan",
        str(tmp_path / "cal.jsonl"),
        "--cal-manifest",
        str(tmp_path / "manifest.json"),
        "--train-plan",
        str(tmp_path / "train.jsonl"),
        "--eval-plan",
        str(tmp_path / "eval.jsonl"),
    ]
    gate_out = tmp_path / "gate.json"
    rc = gate.main(args + ["--out", str(gate_out)])
    assert rc == 2 and not gate_out.exists()
    art_out = tmp_path / "artifact.json"
    ev_out = tmp_path / "eval_out.json"
    rc2 = pc.main(
        args
        + [
            "--cal-predictions",
            str(tmp_path / "cal_preds.jsonl"),
            "--eval-predictions",
            str(tmp_path / "eval_preds.jsonl"),
            "--artifact-out",
            str(art_out),
            "--eval-out",
            str(ev_out),
        ]
    )
    assert rc2 == 2 and not art_out.exists() and not ev_out.exists()


def test_r5_two_item_score_scale_refused_and_not_fitted():
    case = _clean_case(score_n=2)
    with pytest.raises(pc.CalibrationIsolationError):
        _fit(case, min_score_scale_items=2)
    with pytest.raises(pc.CalibrationIsolationError):
        _fit(case, min_score_scale_items=199)
    art = _fit(case)
    assert art["min_score_scale_items"] == 200
    assert art["tasks"]["score"]["by_level_count"] == {}
    sid = pc.score_rubric_id(_rubric())
    assert art["tasks"]["score"]["not_fitted"][sid]["n"] == 2
    assert art["tasks"]["score"]["not_fitted"][sid]["min_required"] == 200
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])


def _write_plan(path, items):
    lines = []
    for it in items:
        prefix = f"State: {it['state']}\nQuestion: {it['instr']}\nAnswer:"
        if it["q_type"] == "noul":
            suffix = prefix
            lines.append(
                json.dumps(
                    {
                        "row_id": it["id"],
                        "source": it["source"],
                        "internal_split": it["split"],
                        "q_type": "noul",
                        "label": 1 if it["gold"] == 1 else 0,
                        "option_index": 0,
                        "n_options": 2,
                        "prefix": prefix,
                        "suffix": suffix,
                        "answerable": True,
                    }
                )
            )
            continue
        for j, text in enumerate(it["texts"]):
            suffix = (
                f"Option: {text}\n"
                "Does this option correctly answer the question? Answer:"
            )
            lines.append(
                json.dumps(
                    {
                        "row_id": it["id"],
                        "source": it["source"],
                        "internal_split": it["split"],
                        "q_type": it["q_type"],
                        "label": 1 if j == it["gold"] else 0,
                        "option_index": j,
                        "n_options": len(it["texts"]),
                        "prefix": prefix,
                        "suffix": suffix,
                        "answerable": True,
                    }
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_cli_refuses_lowered_minimum_and_fit_apply_failure_without_outputs(
    tmp_path, capsys
):
    case = _clean_case(score_n=2)
    cal = tmp_path / "cal.jsonl"
    tr = tmp_path / "train.jsonl"
    ev = tmp_path / "eval.jsonl"
    _write_plan(cal, case["cal_bundle"]["items"])
    _write_plan(tr, case["train_bundle"]["items"])
    _write_plan(ev, case["eval_bundle"]["items"])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "leakage_gate": "PASS",
                "plan_sha256": gate.sha256_bytes(cal.read_bytes()),
            }
        ),
        encoding="utf-8",
    )
    cal_pred = tmp_path / "cal_preds.jsonl"
    ev_pred = tmp_path / "ev_preds.jsonl"
    cal_pred.write_text(
        "\n".join(json.dumps(r) for r in case["cal_preds"]) + "\n",
        encoding="utf-8",
    )
    ev_pred.write_text(
        "\n".join(json.dumps(r) for r in case["eval_preds"]) + "\n",
        encoding="utf-8",
    )
    base = [
        "--cal-plan",
        str(cal),
        "--cal-manifest",
        str(manifest),
        "--train-plan",
        str(tr),
        "--eval-plan",
        str(ev),
        "--cal-split",
        "calibration",
        "--train-split",
        "train",
        "--eval-split",
        "eval",
        "--assert-no-model-selection-split",
        "--cal-predictions",
        str(cal_pred),
        "--eval-predictions",
        str(ev_pred),
    ]
    art = tmp_path / "artifact.json"
    out = tmp_path / "eval_out.json"
    # Lowering the prereg minimum is refused before reading inputs/writing outputs.
    rc = pc.main(
        base
        + [
            "--min-score-scale-items",
            "199",
            "--artifact-out",
            str(tmp_path / "early_art.json"),
            "--eval-out",
            str(tmp_path / "early_out.json"),
        ]
    )
    assert rc == 2
    assert "min_score_scale_items" in capsys.readouterr().out
    assert not (tmp_path / "early_art.json").exists()
    assert not (tmp_path / "early_out.json").exists()
    # Small clean score scale leaves score not_fitted; apply fails closed and
    # the CLI returns 2 without writing artifact or evaluation outputs.
    rc = pc.main(
        base
        + [
            "--artifact-out",
            str(art),
            "--eval-out",
            str(out),
        ]
    )
    assert rc == 2
    assert "no fitted score calibrator" in capsys.readouterr().out
    assert not art.exists()
    assert not out.exists()


def test_r7_direct_api_requires_explicit_model_selection_declaration():
    case = _clean_case()
    refused = gate.audit_calibration_split(case["cal_bundle"], case["forbidden"])
    assert refused["passed"] is False
    assert any("model_selection" in r for r in refused["reasons"])
    assert refused["policy"]["model_selection_declaration"] == "not_declared"
    non_bool = gate.audit_calibration_split(
        case["cal_bundle"],
        case["forbidden"],
        model_selection_absent_attested="yes",
    )
    assert non_bool["passed"] is False
    assert any(
        "model_selection_absent_attested must be a bool" in r
        for r in non_bool["reasons"]
    )
    ok = gate.audit_calibration_split(
        case["cal_bundle"],
        case["forbidden"],
        model_selection_absent_attested=True,
    )
    assert ok["passed"] is True
    assert ok["policy"]["model_selection_required_declaration"] is True
    assert ok["policy"]["model_selection_declaration"] == "operator_attested_absent"
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            ok, cal_bundle=case["cal_bundle"], forbidden=case["forbidden"]
        )
    gate.assert_gate_passed(
        ok,
        cal_bundle=case["cal_bundle"],
        forbidden=case["forbidden"],
        model_selection_absent_attested=True,
    )
    forged = copy.deepcopy(ok)
    forged["policy"]["model_selection_declaration"] = "audited_role"
    forged = _rehash_report(forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            forged,
            cal_bundle=case["cal_bundle"],
            forbidden=case["forbidden"],
            model_selection_absent_attested=True,
        )
    # Supplying an audited model-selection role records audited_role and passes.
    ms_items = [
        _item(
            f"ms-{j}",
            "choice",
            "model_selection",
            texts=[f"ms x{j}-{k}" for k in range(3)],
            gold=j % 3,
        )
        for j in range(2)
    ]
    ms_b = _bundle("model_selection", ms_items, _sha("model-selection-source"))
    ms_forbidden = dict(case["forbidden"], model_selection=ms_b)
    ms_rep = gate.audit_calibration_split(
        case["cal_bundle"], ms_forbidden, model_selection_absent_attested=True
    )
    assert ms_rep["passed"] is True
    assert ms_rep["policy"]["model_selection_declaration"] == "audited_role"
    assert ms_rep["forbidden"]["model_selection"]["passed"] is True
    gate.assert_gate_passed(
        ms_rep, cal_bundle=case["cal_bundle"], forbidden=ms_forbidden
    )
    ms_forged = copy.deepcopy(ms_rep)
    ms_forged["policy"]["model_selection_declaration"] = "operator_attested_absent"
    ms_forged = _rehash_report(ms_forged)
    with pytest.raises(gate.CalibrationGateError):
        gate.assert_gate_passed(
            ms_forged, cal_bundle=case["cal_bundle"], forbidden=ms_forbidden
        )
