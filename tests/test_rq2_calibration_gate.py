"""CPU-only tests for the fail-closed calibration split provenance/leakage gate."""

from __future__ import annotations

import hashlib
import json

import pytest

from model.scripts import rq2_calibration_gate as g


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _item(rid, q_type="choice", split="calibration", state=None, texts=None, gold=0,
          state_key=None, source="synth"):
    if state is None:
        state = f"unique state for {rid} with enough distinct words alpha beta gamma delta"
    if texts is None:
        texts = ["opt a", "opt b", "opt c"]
    return {
        "id": rid,
        "state": state,
        "texts": list(texts),
        "gold": gold,
        "q_type": q_type,
        "source": source,
        "split": split,
        "state_key": state_key,
    }


def _bundle(name, items, *, sha=None, manifest=None):
    sha = sha or _sha(f"source-{name}")
    return {
        "name": name,
        "items": list(items),
        "source": {"sha256": sha, "kind": "test"},
        "manifest": manifest,
    }


def _pass_manifest(sha):
    return {"leakage_gate": "PASS", "plan_sha256": sha}


def _clean_inputs():
    cal = [
        _item("c1", "noul", texts=["no", "yes"], gold=1, state="cal state one unique words"),
        _item("c2", "choice", texts=["x1", "x2", "x3"], gold=2, state="cal state two unique words"),
        _item("c3", "score", texts=["Level 0: low", "Level 1: mid", "Level 2: high"], gold=1,
              state="cal state three unique words"),
    ]
    train = [
        _item("t1", "noul", split="train", texts=["no", "yes"], gold=0,
              state="train state one completely different words"),
        _item("t2", "choice", split="train", texts=["y1", "y2", "y3"], gold=1,
              state="train state two completely different words"),
    ]
    ev = [
        _item("e1", "noul", split="eval", texts=["no", "yes"], gold=1,
              state="eval state one separate unique words"),
        _item("e2", "choice", split="eval", texts=["z1", "z2", "z3"], gold=0,
              state="eval state two separate unique words"),
        _item("e3", "score", split="eval",
              texts=["Level 0: low", "Level 1: mid", "Level 2: high"], gold=1,
              state="eval state three separate unique words"),
    ]
    csha = _sha("clean-cal")
    cal_b = _bundle("cal", cal, sha=csha, manifest=_pass_manifest(csha))
    train_b = _bundle("train", train)
    ev_b = _bundle("eval", ev)
    return cal_b, {"train": train_b, "eval": ev_b}


def test_clean_split_passes_and_records_provenance_and_roles():
    cal, forbidden = _clean_inputs()
    rep = g.audit_calibration_split(cal, forbidden, model_selection_absent_attested=True)
    assert rep["passed"] is True
    assert rep["status"] == "PASS"
    assert rep["reasons"] == []
    assert g.verify_report_digest(rep)
    assert rep["calibration"]["n_items"] == 3
    assert rep["calibration"]["per_task_eligible"] == {"noul": 1, "choice": 1, "score": 1}
    assert rep["calibration"]["eligible_ids"] == ["c1", "c2", "c3"]
    assert rep["calibration"]["manifest_leakage_gate"] == "PASS"
    # role texts no/yes overlap but do not fail; report distinguishes role hits
    ov = rep["forbidden"]["train"]["checks"]["option_text_overlap"]
    assert ov["role_only_n"] >= 1
    assert ov["non_role_n"] == 0
    assert rep["forbidden"]["train"]["passed"] is True
    g.assert_gate_passed(rep, cal_bundle=cal, forbidden=forbidden, model_selection_absent_attested=True)


def test_manifest_and_split_label_fail_closed():
    cal, forbidden = _clean_inputs()
    sha = cal["source"]["sha256"]
    cases = {
        "missing_gate": {"plan_sha256": sha},
        "unverified": {"leakage_gate": "UNVERIFIED", "plan_sha256": sha},
        "fail": {"leakage_gate": "FAIL", "plan_sha256": sha},
        "wrong_digest": {"leakage_gate": "PASS", "plan_sha256": _sha("other")},
        "no_digest": {"leakage_gate": "PASS"},
        "exploratory": {"leakage_gate": "PASS", "plan_sha256": sha, "exploratory": True},
    }
    for name, man in cases.items():
        b = _bundle("cal", cal["items"], sha=sha, manifest=man)
        rep = g.audit_calibration_split(b, forbidden, model_selection_absent_attested=True)
        assert rep["passed"] is False, name
        assert rep["status"] == "REFUSED"
        with pytest.raises(g.CalibrationGateError):
            g.assert_gate_passed(rep, model_selection_absent_attested=True)
    # missing manifest entirely
    rep = g.audit_calibration_split(_bundle("cal", cal["items"], sha=sha), forbidden, model_selection_absent_attested=True)
    assert rep["passed"] is False
    # quarantined V2 plan sha refused even with a PASS manifest bound to it
    qsha = "86dae18afef172416555a1eed1b441f8b5283ad396b9ef297262e451ea9b23da"
    b = _bundle("cal", cal["items"], sha=qsha, manifest=_pass_manifest(qsha))
    rep = g.audit_calibration_split(b, forbidden, model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("quarantined V2" in r for r in rep["reasons"])
    # calibration rows carrying a val/train split label refused
    bad = [dict(i, split="val") for i in cal["items"]]
    b = _bundle("cal", bad, sha=sha, manifest=_pass_manifest(sha))
    rep = g.audit_calibration_split(b, forbidden, model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("expected one of" in r for r in rep["reasons"])


def test_leakage_checks_id_state_key_state_hash_near_dup_and_options():
    cal, forbidden = _clean_inputs()
    base_train = forbidden["train"]["items"]
    # exact id overlap
    f = {"train": _bundle("train", base_train + [_item("c2", split="train", texts=["u1", "u2", "u3"], state="other zzz qqq")]), "eval": forbidden["eval"]}
    rep = g.audit_calibration_split(cal, f, model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("exact id" in r for r in rep["reasons"])
    # canonical id overlap (corpus prefix)
    f = {"train": _bundle("train", base_train + [_item("corpus:c2", split="train", texts=["u1", "u2", "u3"], state="other zzz qqq")]), "eval": forbidden["eval"]}
    rep = g.audit_calibration_split(cal, f, model_selection_absent_attested=True)
    assert any("canonical id" in r for r in rep["reasons"])
    # state_key overlap
    cal_sk = [dict(cal["items"][0], state_key="sk-1")] + cal["items"][1:]
    cal_b = _bundle("cal", cal_sk, sha=cal["source"]["sha256"], manifest=_pass_manifest(cal["source"]["sha256"]))
    tr = base_train + [_item("t-same-sk", split="train", texts=["q1", "q2", "q3"], state="totally new state words xyz", state_key="sk-1")]
    rep = g.audit_calibration_split(cal_b, {"train": _bundle("train", tr), "eval": forbidden["eval"]}, model_selection_absent_attested=True)
    assert any("state_key" in r for r in rep["reasons"])
    # normalized state hash overlap (whitespace/case)
    tr = base_train + [_item("t-same-state", split="train", texts=["q1", "q2", "q3"],
                             state="CAL STATE   ONE unique words")]
    rep = g.audit_calibration_split(cal, {"train": _bundle("train", tr), "eval": forbidden["eval"]}, model_selection_absent_attested=True)
    assert any("normalised state sha256" in r for r in rep["reasons"])
    # token-5gram near-duplicate (one extra trailing token on a long state)
    long_state = " ".join(f"token{i}" for i in range(30))
    near_state = long_state + " extra"
    cal_long = [dict(cal["items"][0], state=long_state)] + cal["items"][1:]
    cal_long_b = _bundle("cal", cal_long, sha=cal["source"]["sha256"],
                         manifest=_pass_manifest(cal["source"]["sha256"]))
    tr = base_train + [_item("t-near", split="train", texts=["q1", "q2", "q3"], state=near_state)]
    rep = g.audit_calibration_split(cal_long_b, {"train": _bundle("train", tr), "eval": forbidden["eval"]}, model_selection_absent_attested=True)
    assert any("token-5gram near-duplicate" in r for r in rep["reasons"])
    near = rep["forbidden"]["train"]["checks"]["token_5gram_jaccard"]
    assert near["n_pairs_ge_thresh"] >= 1
    assert "char5_jaccard" in near["pairs"][0]
    # non-role option text overlap (state distinct)
    tr = base_train + [_item("t-opt", split="train", texts=["x1", "new x", "new y"], state="different train state zzz")]
    rep = g.audit_calibration_split(cal, {"train": _bundle("train", tr), "eval": forbidden["eval"]}, model_selection_absent_attested=True)
    assert any("non-role option-text overlap" in r for r in rep["reasons"])


def test_required_roles_task_minimum_duplicates_and_masked_counts():
    cal, forbidden = _clean_inputs()
    # missing train / eval roles
    rep = g.audit_calibration_split(cal, {"eval": forbidden["eval"]}, model_selection_absent_attested=True)
    assert rep["passed"] is False and any("train" in r for r in rep["reasons"])
    rep = g.audit_calibration_split(cal, {"train": forbidden["train"]}, model_selection_absent_attested=True)
    assert rep["passed"] is False and any("'eval' or 'test'" in r for r in rep["reasons"])
    # "test" role satisfies eval requirement
    rep = g.audit_calibration_split(cal, {"train": forbidden["train"], "test": forbidden["eval"]}, model_selection_absent_attested=True)
    assert rep["passed"] is True
    # model_selection forbidden role is checked when supplied
    ms = _bundle("ms", [_item("m1", split="model_selection", texts=["m1a", "m1b", "m1c"],
                              state="model selection state unique mmm", state_key="cal-sk")])
    cal_sk = [dict(cal["items"][0], state_key="cal-sk")] + cal["items"][1:]
    b = _bundle("cal", cal_sk, sha=cal["source"]["sha256"], manifest=_pass_manifest(cal["source"]["sha256"]))
    f = {**forbidden, "model_selection": ms}
    rep = g.audit_calibration_split(b, f, model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("state_key" in r for r in rep["forbidden"]["model_selection"]["reasons"])
    # too few eligible per task
    rep = g.audit_calibration_split(cal, forbidden, min_items_per_task=2, model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert sum("calibration split has" in r and "need at least 2" in r for r in rep["reasons"]) == 3
    assert sum("eval split has" in r and "need at least 2" in r for r in rep["reasons"]) == 3
    # duplicate option text: excluded from eligible ids and listed
    cal_dup = cal["items"] + [
        _item("cdup", "choice", texts=["dup", "dup", "other"], gold=0,
              state="duplicate option calibration state unique uuu")
    ]
    b = _bundle("cal", cal_dup, sha=cal["source"]["sha256"],
                manifest=_pass_manifest(cal["source"]["sha256"]))
    b["masked_by_split"] = {"calibration": 4}
    rep = g.audit_calibration_split(b, forbidden, model_selection_absent_attested=True)
    assert rep["passed"] is True
    assert rep["calibration"]["duplicate_option_text_ids"] == ["cdup"]
    assert rep["calibration"]["excluded_duplicate_option_ids"] == ["cdup"]
    assert "cdup" not in rep["calibration"]["eligible_ids"]
    assert rep["calibration"]["per_task_eligible"]["choice"] == 1
    assert rep["calibration"]["per_task_excluded"] == {"choice": 1}
    assert rep["calibration"]["masked_answerable_false"] == 4


def _plan_record(rid, q, split, state, texts, gold, *, option_index=0, label=None, source="synth",
                 state_key=None):
    prefix = f"State: {state}\nQuestion: q?\nAnswer:"
    suffix = f"Option: {texts[option_index]}\nDoes this option correctly answer the question? Answer:"
    if label is None:
        label = 1 if option_index == gold else 0
    rec = {
        "row_id": f"corpus:{rid}",
        "source": source,
        "split": split,
        "q_type": q,
        "label": label,
        "option_index": option_index,
        "n_options": len(texts),
        "prefix": prefix,
        "suffix": suffix,
        "answerable": True,
        "state_key": state_key,
        "internal_split": split,
    }
    return rec


def _write_plan(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")


def _plan_records_for(prefix, split, *, state_tag, opt_tag, noul_gold=1):
    filler = " ".join(f"{state_tag}word{i}" for i in range(14))
    noul_state = f"{state_tag} noul context {filler}"
    choice_state = f"{state_tag} choice context {filler}"
    score_state = f"{state_tag} score context {filler}"
    out = []
    out.append(_plan_record(f"{prefix}-n", "noul", split, noul_state, ["no", "yes"],
                            1, option_index=0, label=noul_gold,
                            state_key=f"{prefix}-n-sk"))
    # noul single-record branch uses suffix prompt; provide that form too:
    out[-1]["suffix"] = f"State: {noul_state}\nQuestion: q?\nAnswer:"
    for idx, opt in enumerate([f"{opt_tag} alpha", f"{opt_tag} beta", f"{opt_tag} gamma"]):
        out.append(_plan_record(f"{prefix}-c", "choice", split, choice_state,
                                [f"{opt_tag} alpha", f"{opt_tag} beta", f"{opt_tag} gamma"], 1,
                                option_index=idx, source="synth",
                                state_key=f"{prefix}-c-sk"))
    score_texts = [f"Level 2: {opt_tag} high", f"Level 0: {opt_tag} low", f"Level 1: {opt_tag} mid"]
    for idx, text in enumerate(score_texts):
        out.append(_plan_record(f"{prefix}-s", "score", split, score_state,
                                score_texts, 0,
                                option_index=idx, state_key=f"{prefix}-s-sk"))
    return out


def test_plan_loader_parses_masked_and_splits():
    raw = "\n".join(
        json.dumps(r)
        for r in _plan_records_for("cal", "calibration", state_tag="cal", opt_tag="calopt")
    ) + "\n"
    raw += json.dumps(
        {
            "row_id": "corpus:masked",
            "source": "synth",
            "internal_split": "calibration",
            "q_type": "choice",
            "answerable": False,
        }
    ) + "\n"
    parsed = g.parse_plan_bytes(raw.encode(), split="calibration")
    assert parsed["split_field"] == "internal_split"
    assert parsed["masked_total"] == 1
    assert parsed["masked_by_split"] == {"calibration": 1}
    assert parsed["available_splits"] == {"calibration": 4}
    ids = {i["id"]: i for i in parsed["items"]}
    assert ids["corpus:cal-n"]["gold"] == 1 and ids["corpus:cal-n"]["texts"] == ["no", "yes"]
    assert ids["corpus:cal-n"]["state"].startswith("cal noul context calword")
    assert ids["corpus:cal-c"]["gold"] == 1
    assert len(ids["corpus:cal-s"]["texts"]) == 3


def test_gate_cli_fail_closed_on_v2_style_and_pass_on_clean(tmp_path):
    cal_file = tmp_path / "cal_plan.jsonl"
    train_file = tmp_path / "train_plan.jsonl"
    eval_file = tmp_path / "eval_plan.jsonl"
    _write_plan(
        cal_file,
        _plan_records_for("cal", "val", state_tag="calstate", opt_tag="calopt"),
    )
    _write_plan(
        train_file,
        _plan_records_for("tr", "train", state_tag="trainstate", opt_tag="trainopt"),
    )
    _write_plan(
        eval_file,
        _plan_records_for("ev", "val", state_tag="evalstate", opt_tag="evalopt"),
    )
    # manifest lacks leakage_gate and cal split labels are val -> refused
    manifest = tmp_path / "cal_manifest.json"
    manifest.write_text(json.dumps({"plan_sha256": g.sha256_bytes(cal_file.read_bytes())}))
    out = tmp_path / "gate.json"
    rc = g.main(
        [
            "--cal-plan", str(cal_file),
            "--cal-manifest", str(manifest),
            "--train-plan", str(train_file),
            "--eval-plan", str(eval_file),
            "--cal-split", "val",
            "--eval-split", "val",
            "--train-split", "train",
            "--assert-no-model-selection-split",
            "--out", str(out),
        ]
    )
    assert rc == 2
    rep = json.loads(out.read_text())
    assert rep["passed"] is False
    assert any("leakage_gate must be PASS" in r for r in rep["reasons"])
    assert any("expected one of" in r for r in rep["reasons"])

    # clean calibration split + PASS manifest bound to the actual source sha
    cal_clean = tmp_path / "cal_clean.jsonl"
    _write_plan(
        cal_clean,
        _plan_records_for("cal", "calibration", state_tag="calstate", opt_tag="calopt"),
    )
    cal_sha = g.sha256_bytes(cal_clean.read_bytes())
    manifest.write_text(json.dumps({"leakage_gate": "PASS", "plan_sha256": cal_sha}))
    out2 = tmp_path / "gate_ok.json"
    rc2 = g.main(
        [
            "--cal-plan", str(cal_clean),
            "--cal-manifest", str(manifest),
            "--train-plan", str(train_file),
            "--eval-plan", str(eval_file),
            "--cal-split", "calibration",
            "--eval-split", "val",
            "--train-split", "train",
            "--assert-no-model-selection-split",
            "--out", str(out2),
        ]
    )
    assert rc2 == 0
    rep2 = json.loads(out2.read_text())
    assert rep2["passed"] is True
    assert rep2["contract_version"] == g.CONTRACT_VERSION
    assert rep2["forbidden"]["eval"]["passed"] is True


def test_gate_refuses_policy_bypass_rehashed_and_non_ascii_or_short_near_dups():
    cal, forbidden = _clean_inputs()
    # require_gate_pass=False cannot disable provenance
    rep = g.audit_calibration_split(cal, forbidden, require_gate_pass=False, model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("require_gate_pass" in r for r in rep["reasons"])
    # forged PASS by editing a refused report and recomputing its digest
    refused = g.audit_calibration_split(
        dict(cal, manifest={"plan_sha256": cal["source"]["sha256"]}), forbidden
    , model_selection_absent_attested=True)
    assert refused["passed"] is False and refused["reasons"]
    forged = {k: v for k, v in refused.items() if k != "report_sha256"}
    forged["passed"] = True
    forged["status"] = "PASS"
    forged["reasons"] = []
    forged["report_sha256"] = g.sha256_bytes(g.canonical_json(forged).encode())
    with pytest.raises(g.CalibrationGateError):
        g.assert_gate_passed(forged, model_selection_absent_attested=True)
    # threshold knobs cannot disable or weaken the 0.8 policy
    long_state = " ".join(f"token{i}" for i in range(30))
    near_state = long_state + " extra"
    cal_long = [dict(cal["items"][0], state=long_state)] + cal["items"][1:]
    cal_long_b = _bundle("cal", cal_long, sha=cal["source"]["sha256"],
                         manifest=_pass_manifest(cal["source"]["sha256"]))
    train_near = forbidden["train"]["items"] + [
        _item("t-near", split="train", texts=["q1", "q2", "q3"], state=near_state)
    ]
    f_near = {"train": _bundle("train", train_near), "eval": forbidden["eval"]}
    rep = g.audit_calibration_split(cal_long_b, f_near, near_dup_threshold=1.01, model_selection_absent_attested=True)
    assert rep["passed"] is False
    assert any("near_dup_threshold" in r for r in rep["reasons"])
    # short (<5 token) and non-ASCII near-duplicates are refused
    for cal_state, train_state in (
        ("alpha beta gamma delta", "alpha beta gamma delta epsilon"),
        ("这是一个完全不同的中文状态描述用于测试", "这是一个完全不同的中文状态描述用于测试额外"),
    ):
        citems = [dict(cal["items"][0], state=cal_state)] + cal["items"][1:]
        cb = _bundle("cal", citems, sha=cal["source"]["sha256"],
                     manifest=_pass_manifest(cal["source"]["sha256"]))
        titems = forbidden["train"]["items"] + [
            _item("t-near-text", split="train", texts=["q1", "q2", "q3"], state=train_state)
        ]
        rep = g.audit_calibration_split(cb, {"train": _bundle("train", titems), "eval": forbidden["eval"]}, model_selection_absent_attested=True)
        assert rep["passed"] is False
    # score rubric texts are shared scale vocabulary, not choice-option leakage
    score_texts = cal["items"][2]["texts"]
    train_score = forbidden["train"]["items"] + [
        _item("t-score", "score", split="train", texts=score_texts,
              state="train score state totally different long wording alpha beta gamma delta zeta")
    ]
    rep = g.audit_calibration_split(cal, {"train": _bundle("train", train_score), "eval": forbidden["eval"]}, model_selection_absent_attested=True)
    assert rep["passed"] is True, rep["reasons"]


def test_gate_level_parser_matches_canonical_and_rejects_degenerate_sets():
    bad_score = _item("s-bad", "score", texts=["Note Level 0: low", "Level 1: mid", "Level 2: high"])
    reasons: list[str] = []
    assert g._validate_item(bad_score, "calibration", reasons) is False
    one_choice = _item("c-one", "choice", texts=["only option"])
    reasons = []
    assert g._validate_item(one_choice, "calibration", reasons) is False
    one_level = _item("s-one", "score", texts=["Level 0: only"])
    reasons = []
    assert g._validate_item(one_level, "calibration", reasons) is False


def test_task_scoped_noul_choice_gate_is_real_and_not_full_contract():
    # R5 repair: Noul/Choice can be admitted independently of Score, but a
    # task-scoped report must not be usable as the full three-task gate.
    cal, forbidden = _clean_inputs()
    cal_nc = _bundle(
        "cal-nc",
        [dict(i) for i in cal["items"] if i["q_type"] != "score"],
        sha=_sha("nc-cal"),
    )
    cal_nc["manifest"] = _pass_manifest(cal_nc["source"]["sha256"])
    forbidden_nc = {
        "train": _bundle("train-nc", [dict(i) for i in forbidden["train"]["items"] if i["q_type"] != "score"]),
        "eval": _bundle("eval-nc", [dict(i) for i in forbidden["eval"]["items"] if i["q_type"] != "score"]),
    }
    rep = g.audit_task_scoped_split(
        cal_nc,
        forbidden_nc,
        task_scope=("noul", "choice"),
        scope_reason="Noul/Choice admission without Score coverage",
        model_selection_absent_attested=True,
    )
    assert rep["passed"] is True, rep["reasons"]
    assert rep["policy"]["gate_scope"] == "task_scoped"
    assert rep["policy"]["required_tasks"] == ["noul", "choice"]
    assert rep["policy"]["task_scope_reason"] == "Noul/Choice admission without Score coverage"
    assert rep["policy"]["full_contract_required_tasks"] == ["noul", "choice", "score"]
    assert rep["calibration"]["per_task_eligible"] == {"noul": 1, "choice": 1}
    assert "task_scope" not in g.audit_calibration_split(
        cal, forbidden, model_selection_absent_attested=True
    )["policy"]
    g.assert_task_scoped_gate_passed(
        rep,
        cal_bundle=cal_nc,
        forbidden=forbidden_nc,
        task_scope=("noul", "choice"),
        scope_reason="Noul/Choice admission without Score coverage",
        model_selection_absent_attested=True,
    )
    with pytest.raises(g.CalibrationGateError):
        g.assert_gate_passed(
            rep,
            cal_bundle=cal_nc,
            forbidden=forbidden_nc,
            model_selection_absent_attested=True,
        )
    # Scope must be explicit and honest.
    bad = g.audit_task_scoped_split(
        cal_nc,
        forbidden_nc,
        task_scope=("noul", "choice"),
        scope_reason="",
        model_selection_absent_attested=True,
    )
    assert bad["passed"] is False
    assert any("scope_reason" in r for r in bad["reasons"])
    # The full contract gate still refuses narrowed required_tasks.
    narrowed = g.audit_calibration_split(
        cal_nc,
        forbidden_nc,
        required_tasks=("noul", "choice"),
        model_selection_absent_attested=True,
    )
    assert narrowed["passed"] is False
    assert any("required_tasks must include all contract tasks" in r for r in narrowed["reasons"])
