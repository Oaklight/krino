"""CPU-only tests for gated fit/apply isolation in post-SFT calibration.

Covers noul Bernoulli (temperature, binary affine), choice categorical
(temperature only), score ordinal (per-level-count temperature and ordinal
cumulative-link), calibration split gate refusal, artifact sealing/tamper
detection, fit/eval isolation, permutation invariance, and fail-closed CLI.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from model.evaluation import output_semantics as osem
from model.scripts import rq2_calibration_gate as gate
from model.scripts import rq2_post_calibration as pc


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _choice_item(rid, split, tag, n=3, gold=1, state=None):
    return {
        "id": rid,
        "state": state or f"{tag} state {rid} unique alpha beta gamma delta epsilon",
        "texts": [f"{tag} option {i}" for i in range(n)],
        "gold": gold,
        "q_type": "choice",
        "source": "unit",
        "split": split,
        "state_key": None,
    }


def _noul_item(rid, split, tag, gold):
    return {
        "id": rid,
        "state": f"{tag} state {rid} unique alpha beta gamma delta epsilon",
        "texts": ["no", "yes"],
        "gold": gold,
        "q_type": "noul",
        "source": "unit",
        "split": split,
        "state_key": None,
    }


def _score_item(rid, split, tag, L, gold=0):
    # permuted option order; option j text Level lv[j]
    lv = list(reversed(range(L))) if L % 2 == 0 else (list(range(1, L)) + [0])
    texts = [f"Level {l}: {tag} level {l} wording" for l in lv]
    return {
        "id": rid,
        "state": f"{tag} state {rid} unique alpha beta gamma delta epsilon",
        "texts": texts,
        "gold": gold,
        "q_type": "score",
        "source": "unit",
        "split": split,
        "state_key": None,
    }


def _pred(item, *, scores=None, scores_rev=None):
    k = len(item["texts"])
    if scores is None:
        scores = [0.2 * (i + 1) + 0.1 * len(item["id"]) for i in range(k)]
    if scores_rev is None:
        scores_rev = [x + 0.05 for x in scores]
    return {
        "id": item["id"],
        "q_type": item["q_type"],
        "source": "unit",
        "gold": item["gold"],
        "k": k,
        "scores": list(scores),
        "scores_rev": list(scores_rev),
        "levels": osem.parse_score_levels(item["texts"]) if item["q_type"] == "score" else None,
    }


def _make_case(*, n_noul=16, n_choice=12, n_score3=15, n_score2=6):
    cal = []
    for i in range(n_noul):
        gold = 1 if i % 2 == 0 else 0
        cal.append(_noul_item(f"cal-n{i}", "calibration", "cal", gold))
        cal.append(None)
    cal = [x for x in cal if x is not None]
    for i in range(n_choice):
        cal.append(_choice_item(f"cal-c{i}", "calibration", "cal", n=3 if i % 2 == 0 else 4, gold=i % 3))
    for i in range(n_score3):
        cal.append(_score_item(f"cal-s3-{i}", "calibration", "cal", 3, gold=i % 3))
    for i in range(n_score2):
        cal.append(_score_item(f"cal-s2-{i}", "calibration", "cal", 2, gold=i % 2))
    eval_items = []
    for i in range(8):
        eval_items.append(_noul_item(f"ev-n{i}", "eval", "ev", 1 if i % 2 == 0 else 0))
    for i in range(6):
        ev = _choice_item(f"ev-c{i}", "eval", "ev", n=3, gold=i % 3)
        eval_items.append(ev)
    for i in range(5):
        eval_items.append(_score_item(f"ev-s3-{i}", "eval", "ev", 3, gold=i % 3))
    for i in range(3):
        eval_items.append(_score_item(f"ev-s2-{i}", "eval", "ev", 2, gold=i % 2))
    train_items = [
        _noul_item("tr-n0", "train", "tr", 1),
        _choice_item("tr-c0", "train", "tr", n=3, gold=0),
        _score_item("tr-s0", "train", "tr", 3, gold=1),
    ]
    cal_sha = _sha("cal-source-clean")
    cal_bundle = {
        "name": "cal",
        "items": cal,
        "source": {"sha256": cal_sha, "kind": "test"},
        "manifest": {"leakage_gate": "PASS", "plan_sha256": cal_sha},
    }
    train_bundle = {"name": "train", "items": train_items, "source": {"sha256": _sha("train-source")}}
    eval_bundle = {"name": "eval", "items": eval_items, "source": {"sha256": _sha("eval-source")}}
    forbidden = {"train": train_bundle, "eval": eval_bundle}
    report = gate.audit_calibration_split(cal_bundle, forbidden)
    assert report["passed"] is True, report["reasons"]

    cal_preds = []
    for item in cal:
        k = len(item["texts"])
        if item["q_type"] == "noul":
            gold = item["gold"]
            # over/under-confident-ish logits: gold side varies
            scores = [float(len(item["id"]) % 3) * 0.4, (1.0 if gold else -1.0) * 0.8 + 0.2]
            cal_preds.append(_pred(item, scores=scores))
        elif item["q_type"] == "choice":
            g = item["gold"]
            scores = [0.3 * ((i + g) % k) for i in range(k)]
            cal_preds.append(_pred(item, scores=scores))
        else:
            lv = osem.parse_score_levels(item["texts"])
            gl = lv[item["gold"]]
            scores = [float(gl * 0.7 + 0.1 * i + (len(item["id"]) % 3) * 0.2) for i in range(k)]
            cal_preds.append(_pred(item, scores=scores))
    eval_preds = []
    for item in eval_items:
        k = len(item["texts"])
        if item["q_type"] == "noul":
            scores = [0.1, (0.8 if item["gold"] else -0.8)]
        elif item["q_type"] == "choice":
            scores = [float((i + item["gold"]) % k) * 0.5 for i in range(k)]
        else:
            lv = osem.parse_score_levels(item["texts"])
            gl = lv[item["gold"]]
            scores = [float(gl + 0.1 * i) for i in range(k)]
        eval_preds.append(_pred(item, scores=scores))
    manifest_path = None
    return {
        "cal_bundle": cal_bundle,
        "train_bundle": train_bundle,
        "eval_bundle": eval_bundle,
        "forbidden": forbidden,
        "report": report,
        "cal_preds": cal_preds,
        "eval_preds": eval_preds,
    }


def _fit(case, **kw):
    return pc.fit_calibrators(
        case["cal_preds"], case["cal_bundle"], gate_report=case["report"], **kw
    )


def test_fit_task_specific_artifact_and_apply_metrics():
    case = _make_case()
    artifact = _fit(case)
    pc.verify_artifact(artifact)
    assert artifact["schema"] == pc.ARTIFACT_SCHEMA
    assert artifact["contract_version"] == osem.CONTRACT_VERSION
    assert artifact["sealed_against"]["gate_passed"] is True
    assert artifact["sealed_against"]["gate_status"] == "PASS"
    assert artifact["n_fit_items"] == len(case["cal_bundle"]["items"])
    # task-specific calibrators
    assert set(artifact["tasks"]["noul"]["calibrators"]) == {"temperature", "binary_affine"}
    assert set(artifact["tasks"]["choice"]["calibrators"]) == {"temperature"}
    assert set(artifact["tasks"]["score"]["by_level_count"]) == {"2", "3"}
    for L in ("2", "3"):
        assert set(artifact["tasks"]["score"]["by_level_count"][L]["calibrators"]) == {
            "temperature",
            "ordinal_cumulative",
        }
    assert artifact["tasks"]["score"]["not_fitted"] == {}

    applied = pc.apply_calibrators(artifact, case["eval_preds"], case["eval_bundle"])
    assert applied["schema"] == pc.APPLIED_SCHEMA
    assert applied["artifact_sha256"] == artifact["artifact_sha256"]
    assert applied["excluded_duplicate_option_ids"] == []
    # noul: exact Bernoulli semantics for both calibrators
    noul_params = artifact["tasks"]["noul"]["calibrators"]
    for pred_orig, pred_cal in zip(
        [p for p in case["eval_preds"] if p["q_type"] == "noul"],
        applied["tasks"]["noul"]["methods"]["binary_affine"],
    ):
        a = noul_params["binary_affine"]["params"]["a"]
        b = noul_params["binary_affine"]["params"]["b"]
        m = pred_orig["scores"][1] - pred_orig["scores"][0]
        p_yes = osem.softmax(pred_cal["scores"])[1]
        assert p_yes == pytest.approx(1.0 / (1.0 + math.exp(-(a * m + b))), abs=1e-12)
    for pred_orig, pred_cal in zip(
        [p for p in case["eval_preds"] if p["q_type"] == "noul"],
        applied["tasks"]["noul"]["methods"]["temperature"],
    ):
        T = noul_params["temperature"]["params"]["T"]
        assert osem.softmax(pred_cal["scores"]) == pytest.approx(
            osem.softmax([x / T for x in pred_orig["scores"]])
        )
    # choice: temperature only
    T_c = artifact["tasks"]["choice"]["calibrators"]["temperature"]["params"]["T"]
    pred_c0 = next(p for p in case["eval_preds"] if p["q_type"] == "choice")
    cal_c0 = applied["tasks"]["choice"]["methods"]["temperature"][0]
    assert osem.softmax(cal_c0["scores"]) == pytest.approx(
        osem.softmax([x / T_c for x in pred_c0["scores"]])
    )
    # score: per-scale params; ordinal output is the applied cumulative link
    temp_by_id = {r["id"]: r for r in applied["tasks"]["score"]["methods"]["temperature"]}
    ord_by_id = {r["id"]: r for r in applied["tasks"]["score"]["methods"]["ordinal_cumulative"]}
    for pred_orig in [p for p in case["eval_preds"] if p["q_type"] == "score"]:
        pred_temp = temp_by_id[pred_orig["id"]]
        pred_ord = ord_by_id[pred_orig["id"]]
        item = next(i for i in case["eval_bundle"]["items"] if i["id"] == pred_orig["id"])
        L = len(osem.parse_score_levels(item["texts"]))
        T_s = artifact["tasks"]["score"]["by_level_count"][str(L)]["calibrators"][
            "temperature"
        ]["params"]["T"]
        assert osem.softmax(pred_temp["scores"]) == pytest.approx(
            osem.softmax([x / T_s for x in pred_orig["scores"]])
        )
        lv = osem.parse_score_levels(item["texts"])
        base = osem.level_distribution(pred_orig["scores"], lv)
        ordp = artifact["tasks"]["score"]["by_level_count"][str(L)]["calibrators"][
            "ordinal_cumulative"
        ]["params"]
        exp = osem.apply_ordinal_cumulative(base, ordp)
        got = osem.level_distribution(pred_ord["scores"], lv)
        assert sum(got) == pytest.approx(1.0, abs=1e-9)
        assert got == pytest.approx(exp, abs=1e-9)

    evaluation = pc.evaluate_calibrated(
        artifact, applied, case["eval_preds"], case["eval_bundle"]
    )
    assert evaluation["schema"] == pc.EVAL_SCHEMA
    assert evaluation["calibration_stage"] == "performed_after_passed_gate"
    assert evaluation["n_eval_items"] == len(case["eval_bundle"]["items"])
    for task in ("noul", "choice", "score"):
        assert "pre" in evaluation["per_task"][task]
        assert "methods" in evaluation["per_task"][task]
    assert set(evaluation["per_task"]["noul"]["methods"]) == {"temperature", "binary_affine"}
    assert set(evaluation["per_task"]["choice"]["methods"]) == {"temperature"}
    assert set(evaluation["per_task"]["score"]["methods"]) == {
        "temperature",
        "ordinal_cumulative",
    }
    score_m = evaluation["per_task"]["score"]["methods"]["ordinal_cumulative"]
    assert "rps" in score_m["metrics"] and "level_mae" in score_m["metrics"]
    assert "by_level_count" in score_m["params_sha256"]
    assert gate.verify_report_digest(evaluation)


def test_fit_does_not_see_forbidden_splits_and_refuses_ungated_or_mismatch():
    case = _make_case()
    # refused gate report is never fitted
    bad_cal = dict(case["cal_bundle"])
    bad_cal["manifest"] = {"leakage_gate": "UNVERIFIED", "plan_sha256": case["cal_bundle"]["source"]["sha256"]}
    refused = gate.audit_calibration_split(bad_cal, case["forbidden"])
    assert refused["passed"] is False
    with pytest.raises(gate.CalibrationGateError):
        pc.fit_calibrators(case["cal_preds"], case["cal_bundle"], gate_report=refused)
    # bundle source sha mismatch vs passed gate report
    other = dict(case["cal_bundle"], source={"sha256": _sha("different"), "kind": "test"})
    with pytest.raises(pc.CalibrationIsolationError):
        pc.fit_calibrators(case["cal_preds"], other, gate_report=case["report"])
    # predictions from outside the calibration bundle / missing eligible ids
    extra = list(case["cal_preds"]) + [dict(case["cal_preds"][0], id="ev-n0")]
    with pytest.raises(pc.CalibrationIsolationError):
        pc.fit_calibrators(extra, case["cal_bundle"], gate_report=case["report"])
    with pytest.raises(pc.CalibrationIsolationError):
        pc.fit_calibrators(case["cal_preds"][:-1], case["cal_bundle"], gate_report=case["report"])
    # prediction gold must match the plan gold
    wrong_gold = [dict(p) for p in case["cal_preds"]]
    wrong_gold[0]["gold"] = 1 - wrong_gold[0]["gold"]
    with pytest.raises(pc.CalibrationIsolationError):
        pc.fit_calibrators(wrong_gold, case["cal_bundle"], gate_report=case["report"])


def test_duplicate_option_text_excluded_from_fit_and_artifact_is_deterministic():
    case = _make_case()
    dup = _choice_item("cal-dup", "calibration", "cal", n=3, gold=0)
    dup["texts"] = ["same", "same", "other"]
    items = case["cal_bundle"]["items"] + [dup]
    sha = _sha("cal-with-dup")
    bundle = {
        "name": "cal",
        "items": items,
        "source": {"sha256": sha, "kind": "test"},
        "manifest": {"leakage_gate": "PASS", "plan_sha256": sha},
    }
    report = gate.audit_calibration_split(bundle, case["forbidden"])
    assert report["passed"] is True
    assert report["calibration"]["excluded_duplicate_option_ids"] == ["cal-dup"]
    preds = list(case["cal_preds"]) + [_pred(dup)]
    art = pc.fit_calibrators(preds, bundle, gate_report=report)
    assert "cal-dup" not in art["fit_ids"]
    assert art["ignored_excluded_duplicate_ids"] == ["cal-dup"]
    assert art["n_fit_items"] == len(items) - 1
    # deterministic: same inputs -> same artifact sha
    art2 = pc.fit_calibrators(preds, bundle, gate_report=report)
    assert art2 == art
    assert art2["artifact_sha256"] == art["artifact_sha256"]


def test_artifact_tamper_source_and_overlap_fail_closed():
    case = _make_case()
    art = _fit(case)
    # tampered artifact detected
    tampered = json.loads(json.dumps(art))
    tampered["tasks"]["choice"]["calibrators"]["temperature"]["params"]["T"] += 1.0
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(tampered, case["eval_preds"], case["eval_bundle"])
    # a single plan file can hold disjoint splits, but identical split content
    # or overlapping fit ids are refused
    same_file_disjoint = dict(
        case["eval_bundle"], source=dict(case["cal_bundle"]["source"])
    )
    applied_same_file = pc.apply_calibrators(art, case["eval_preds"], same_file_disjoint)
    assert applied_same_file["n_eval_primary"] == len(case["eval_preds"])
    identical = dict(
        case["cal_bundle"],
        name="eval-copy",
        items=[dict(i, split="eval") for i in case["cal_bundle"]["items"]],
        source={"sha256": _sha("eval-copy-different-file")},
    )
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, case["cal_preds"], identical)
    # fit/eval id overlap refused
    eval_bundle = dict(case["eval_bundle"])
    overlap_items = list(eval_bundle["items"]) + [case["cal_bundle"]["items"][0]]
    overlap_preds = list(case["eval_preds"]) + [case["cal_preds"][0]]
    overlap_bundle = dict(
        eval_bundle, items=overlap_items, source={"sha256": _sha("eval-overlap")}
    )
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, overlap_preds, overlap_bundle)
    # missing / unknown eval predictions refused
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, case["eval_preds"][:-1], case["eval_bundle"])


def test_apply_and_evaluate_never_call_fitting_functions(monkeypatch):
    case = _make_case()
    art = _fit(case)
    applied = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])

    def _no_fit(*_a, **_k):
        raise AssertionError("fitting routine called during apply/evaluate")

    monkeypatch.setattr(osem, "fit_temperature", _no_fit)
    monkeypatch.setattr(osem, "fit_binary_affine", _no_fit)
    monkeypatch.setattr(osem, "fit_ordinal_cumulative", _no_fit)
    monkeypatch.setattr(osem, "fit_vector_choice", _no_fit)
    applied2 = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    assert applied2 == applied
    evaluation = pc.evaluate_calibrated(art, applied2, case["eval_preds"], case["eval_bundle"])
    assert evaluation["n_eval_items"] == len(case["eval_bundle"]["items"])
    # evaluating does not alter params or the artifact
    assert art["artifact_sha256"] == pc._artifact_digest(art)


def test_score_scale_below_minimum_not_fitted_and_unseen_scale_fails_closed():
    case = _make_case(n_score2=4)
    art = _fit(case, min_score_scale_items=5)
    assert set(art["tasks"]["score"]["by_level_count"]) == {"3"}
    assert art["tasks"]["score"]["not_fitted"]["2"]["n"] == 4
    assert art["tasks"]["score"]["not_fitted"]["2"]["min_required"] == 5
    with pytest.raises(pc.CalibrationIsolationError):
        pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])


def test_fitted_calibrators_are_invariant_to_display_permutation():
    case = _make_case()
    art = _fit(case)
    base_applied = pc.apply_calibrators(art, case["eval_preds"], case["eval_bundle"])
    # permute option order for choice and score eval items (noul is fixed)
    new_items = []
    new_preds = []
    for item, pred in zip(case["eval_bundle"]["items"], case["eval_preds"]):
        if item["q_type"] == "noul":
            new_items.append(item)
            new_preds.append(pred)
            continue
        k = len(item["texts"])
        p = [2, 0, 1] if item["q_type"] == "choice" else (list(range(1, k)) + [0])
        ni = dict(item)
        ni["texts"] = [item["texts"][j] for j in p]
        ni["gold"] = p.index(item["gold"])
        npred = dict(pred)
        npred["scores"] = [pred["scores"][j] for j in p]
        npred["scores_rev"] = [pred["scores_rev"][j] for j in p]
        npred["gold"] = ni["gold"]
        npred["k"] = len(ni["texts"])
        if item["q_type"] == "score":
            npred["levels"] = osem.parse_score_levels(ni["texts"])
        new_items.append(ni)
        new_preds.append(npred)
    perm_bundle = dict(case["eval_bundle"], items=new_items, source={"sha256": _sha("eval-perm")})
    applied = pc.apply_calibrators(art, new_preds, perm_bundle)
    # compare probability vectors by item id and option text (choice) or level (score)
    for task in ("choice", "score"):
        for mname in applied["tasks"][task]["methods"]:
            base_recs = {r["id"]: r for r in base_applied["tasks"][task]["methods"][mname]}
            new_recs = {r["id"]: r for r in applied["tasks"][task]["methods"][mname]}
            for rid in base_recs:
                bi = next(i for i in case["eval_bundle"]["items"] if i["id"] == rid)
                ni = next(i for i in new_items if i["id"] == rid)
                if task == "choice":
                    bp = osem.softmax(base_recs[rid]["scores"])
                    npb = osem.softmax(new_recs[rid]["scores"])
                    text_to_prob = {t: bp[j] for j, t in enumerate(bi["texts"])}
                    for j, t in enumerate(ni["texts"]):
                        assert npb[j] == pytest.approx(text_to_prob[t], abs=1e-7)
                else:
                    bp = osem.level_distribution(base_recs[rid]["scores"], osem.parse_score_levels(bi["texts"]))
                    npb = osem.level_distribution(new_recs[rid]["scores"], osem.parse_score_levels(ni["texts"]))
                    assert npb == pytest.approx(bp, abs=1e-7)


def test_cli_fails_closed_without_writing_artifact(tmp_path):
    # V2-style: calibration rows are split=val and manifest has no leakage_gate
    def plan_record(rid, q, split, texts, gold, idx=0):
        prefix = f"State: {rid} unique state words alpha beta gamma\nQuestion: q?\nAnswer:"
        suffix = f"Option: {texts[idx]}\nDoes this option correctly answer the question? Answer:"
        return {
            "row_id": f"corpus:{rid}",
            "source": "unit",
            "internal_split": split,
            "q_type": q,
            "label": 1 if idx == gold else 0,
            "option_index": idx,
            "n_options": len(texts),
            "prefix": prefix,
            "suffix": suffix,
            "answerable": True,
            "state_key": f"{rid}-sk",
        }

    def write_plan(path, prefix, split):
        recs = [plan_record(f"{prefix}-n", "noul", split, ["no", "yes"], 1)]
        recs[0]["suffix"] = f"State: {prefix} noul state unique\nQuestion: q?\nAnswer:"
        for i in range(3):
            recs.append(plan_record(f"{prefix}-c", "choice", split,
                                    [f"{prefix}a", f"{prefix}b", f"{prefix}c"], 1, idx=i))
        for i, texts in enumerate([[f"Level 2: {prefix}hi", f"Level 0: {prefix}lo", f"Level 1: {prefix}mid"]]):
            for j in range(3):
                recs.append(plan_record(f"{prefix}-s", "score", split, texts, 2, idx=j))
        path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")

    cal = tmp_path / "cal.jsonl"
    train = tmp_path / "train.jsonl"
    ev = tmp_path / "eval.jsonl"
    write_plan(cal, "cal", "val")  # wrong split label / no PASS manifest
    write_plan(train, "tr", "train")
    write_plan(ev, "ev", "val")
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"plan_sha256": gate.sha256_bytes(cal.read_bytes())}))
    cal_pred = tmp_path / "cal_preds.jsonl"
    ev_pred = tmp_path / "ev_preds.jsonl"
    cal_pred.write_text("")
    ev_pred.write_text("")
    art = tmp_path / "artifact.json"
    ev_out = tmp_path / "eval_out.json"
    rc = pc.main(
        [
            "--cal-plan", str(cal),
            "--cal-manifest", str(man),
            "--train-plan", str(train),
            "--eval-plan", str(ev),
            "--cal-split", "val",
            "--train-split", "train",
            "--eval-split", "val",
            "--cal-predictions", str(cal_pred),
            "--eval-predictions", str(ev_pred),
            "--artifact-out", str(art),
            "--eval-out", str(ev_out),
        ]
    )
    assert rc == 2
    assert not art.exists()
    assert not ev_out.exists()
