import json
from collections import Counter

from data.generator_bakeoff import prompts as P
from data.generator_bakeoff import scale_cli as SC
from data.generator_bakeoff import verify as V
from data.v3 import admission as A
from data.v3 import gen_stage as G
from data.v3 import option_shuffle as OS


def row(domain="unicode", generator="nemochonk-flash", solver="ergo"):
    return {"id": "r1", "domain": domain, "generator": generator, "solver": solver,
            "provenance": "program_gold", "split": "train", "question": {"type": "noul"}}


def test_owner_scope_does_not_clear_v2_or_redistribution():
    decision = A.decision_record()
    assert decision["scope"]["redistribution"].startswith("not decided")
    assert "remain pending" in decision["legacy_v2"]
    assert decision["unresolved_sources"]["pkg"]


def test_filter_is_deterministic_and_requires_both_alcf_identities():
    rows = [row(), row(domain="pkg"), row(generator="gpt-4.1"), row(solver="unknown"), row(domain="zone")]
    kept, rejected = A.filter_rows(rows)
    assert [r["domain"] for r in kept] == ["unicode", "zone"]
    assert kept[0]["unicode_notice"].endswith("UNICODE-LICENSE.txt")
    assert [r["reason"] for r in rejected] == [
        "source_unresolved:pkg", "lineage_unconfirmed:generator", "lineage_unconfirmed:solver"]


def test_single_alcf_model_plan_excludes_pkg_and_has_paired_high_k():
    prompts = SC.build_scale_prompts({"choice": 12, "noul": 2, "score": 2}, 7, "t", G,
                                     domains_to_use=A.ALCF_DOMAIN_WEIGHTS,
                                     generators=("nemochonk-flash",))
    assert {p["domain"] for p in prompts} <= {"unicode", "zone"}
    assert {p["generator"] for p in prompts} == {"nemochonk-flash"}
    assert {p["solver"] for p in prompts} == {"nemochonk-flash"}
    choice = [p for p in prompts if p["task"] == "choice"]
    assert {p["option_count"] for p in choice} == {4, 8, 32}
    for k in (4, 8, 32):
        assert sum(p["option_count"] == k for p in choice) == 4


def test_high_k_schema_gold_and_balanced_shuffle():
    prompt = {"option_count": 8, "state": "alpha has value 3", "records": [{"name": "alpha", "value": 3}]}
    text = P.build_generation_prompt({"task": "choice", "state": "s", "records": [], "fields": [],
                                      "instr_len": "short", "difficulty": "easy", "option_count": 8})
    assert "exactly 8 options" in text and '"h": "<value>"' in text
    options = {chr(97 + i): str(i) for i in range(8)}
    obj = {"question": "Which value?", "options": options, "answer": "d", "check": "records[0]['value']"}
    verdict = V.verify("choice", prompt, obj)
    assert verdict["schema_ok"] and verdict["gold_verified"] and verdict["gold"] == "d"
    shuffled = OS.shuffle_choice("r", options, "c", 9, 5)
    assert shuffled["label"] == "f" and shuffled["criteria"]["f"] == "2"
    assert len(shuffled["criteria"]) == 8


def test_wave3_targets_are_ratios_not_pilot_caps():
    assert G.TARGET_QUOTAS == {"choice": 9000, "noul": 6000, "score": 5000}
    assert sum(G.TARGET_QUOTAS.values()) == 20000


def test_k32_uses_numeric_keys_and_verifies_gold():
    keys = P.option_keys(32)
    assert keys[:3] == ["0", "1", "2"] and keys[-1] == "31" and len(set(keys)) == 32
    prompt = {"option_count": 32, "state": "alpha has value 3", "records": [{"value": 3}]}
    options = {key: str(i) for i, key in enumerate(keys)}
    obj = {"question": "Which value?", "options": options, "answer": "3", "check": "records[0]['value']"}
    verdict = V.verify("choice", prompt, obj)
    assert verdict["schema_ok"] and verdict["gold_verified"] and verdict["gold"] == "3"
    shuffled = OS.shuffle_choice("r32", options, "3", 9, 31)
    assert shuffled["label"] == "31" and shuffled["criteria"]["31"] == "3"


def test_ngram_scan_reads_jsonl_fields_and_binds_hashes(tmp_path):
    import pytest
    ref = tmp_path / "refs"
    ref.mkdir()
    path = ref / "protected.jsonl"
    path.write_text('{"state":"unique protected state words here for leakage scanning", "question":{"instructions":"unique protected question words for leakage scanning"}}\n')
    import hashlib
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    candidate = [{"state":"unique protected state words here for leakage scanning", "question":{"instructions":"unique protected question words for leakage scanning"}}]
    report = G.ngram_leak(candidate, ref, expected_hashes={path.name:digest})
    assert report["checked"] and report["rows_with_hit"] == 1
    assert report["reference_sha256"][path.name] == digest
    with pytest.raises(ValueError, match="hash mismatch"):
        G.ngram_leak(candidate, ref, expected_hashes={path.name:"0"*64})


def test_high_effort_is_explicit_and_solver_can_differ():
    prompts = SC.build_scale_prompts({"choice": 3}, 7, "h", G,
                                     domains_to_use=A.ALCF_DOMAIN_WEIGHTS,
                                     generators=("nemochonk-flash",), solvers=("ergo",),
                                     generation_effort="high")
    assert {p["generation_effort"] for p in prompts} == {"high"}
    assert {p["generator"] for p in prompts} == {"nemochonk-flash"}
    assert {p["solver"] for p in prompts} == {"ergo"}


def test_mixed_k_position_balance_and_noul_quota_balance():
    items = []
    for i in range(24):
        k = (4, 8, 32)[i % 3]
        keys = P.option_keys(k)
        options = {key: f"value-{i}-{j}" for j, key in enumerate(keys)}
        p = {"prompt_id": f"choice:p{i}", "task": "choice", "domain": "zone", "state": "s",
             "generator": "nemochonk-flash", "solver": "ergo", "difficulty": "easy"}
        items.append({"prompt": p, "verdict": {"question": f"q{i}", "options": options, "answer": keys[0], "gold": keys[0]}, "repaired": False})
    rows = G.to_rows(items)
    for k in (4, 8, 32):
        positions = Counter(r["label"] for r in rows if r["option_count"] == k)
        assert max(positions.values()) - min(positions.values()) <= 1
    noul = []
    for i in range(16):
        p = {"prompt_id": f"noul:p{i}", "task": "noul", "domain": "zone", "state": "s",
             "generator": "nemochonk-flash", "solver": "ergo", "difficulty": "easy"}
        noul.append({"prompt": p, "verdict": {"question": f"q{i}", "gold": i < 10}, "repaired": False})
    old = G.QUOTAS.copy()
    try:
        G.QUOTAS["noul"] = 6
        selected = G.select_quota(G.to_rows(noul))
        assert Counter(r["label"] for r in selected) == {True: 3, False: 3}
    finally:
        G.QUOTAS.update(old)


def test_prior_source_records_are_excluded(tmp_path):
    first = SC.build_scale_prompts({"noul": 2}, 11, "a", G,
                                   domains_to_use={"unicode": 1.0},
                                   generators=("nemochonk-flash",), pool_size=100)
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(p)+"\n" for p in first))
    second = SC.build_scale_prompts({"noul": 2}, 11, "b", G,
                                    domains_to_use={"unicode": 1.0},
                                    generators=("nemochonk-flash",), pool_size=100,
                                    exclude_prompts=[path])
    old = {json.dumps(r, sort_keys=True) for p in first for r in p["records"]}
    new = {json.dumps(r, sort_keys=True) for p in second for r in p["records"]}
    assert old.isdisjoint(new)


def test_gateway_evidence_must_cover_every_active_alcf_generator(tmp_path):
    import pytest
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models":[{"id":m,"owned_by":"alcf-minerva"} for m in sorted(A.ALCF_GENERATORS)]}))
    evidence = A.validate_gateway_evidence(path)
    assert set(evidence["alcf_hosted_ids"]) == set(A.ALCF_GENERATORS)
    path.write_text(json.dumps({"models":[{"id":"ergo","owned_by":"alcf-minerva"}]}))
    with pytest.raises(ValueError, match="missing from hosting evidence"):
        A.validate_gateway_evidence(path)


def test_distinct_solver_filter_rejects_same_model_lineage():
    kept, rejected = A.filter_rows([row(solver="nemochonk-flash")], require_distinct_solver=True)
    assert not kept and rejected[0]["reason"] == "solver_not_independent"


def test_finalize_manifest_records_admission_and_quota_shortfalls(tmp_path):
    import hashlib
    prompt = {"prompt_id":"noul:p0", "task":"noul", "domain":"zone", "state":"s",
              "generator":"nemochonk-flash", "solver":"ergo", "difficulty":"easy",
              "records":[{"zone":"Europe/Oslo"}], "want_label":True}
    (tmp_path/"prompts.jsonl").write_text(json.dumps(prompt)+"\n")
    records = [
        {"key":"gen|noul:p0|nemochonk-flash", "ok":True, "content":json.dumps({
            "question":"Is the zone present?", "label":True, "check":"len(records) > 0"})},
        {"key":"solve|noul:p0|nemochonk-flash|ergo", "ok":True, "content":'{"answer":true}'},
    ]
    (tmp_path/"calls.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))
    corpus = tmp_path/"corpus.jsonl"
    corpus.write_text('{"id":"old", "state":"unrelated", "question":{"type":"noul","instructions":"Other?"}, "label":false}\n')
    (tmp_path/"dedup.json").write_text(json.dumps({corpus.name:hashlib.sha256(corpus.read_bytes()).hexdigest()}))
    refs = tmp_path/"refs"; refs.mkdir()
    ref = refs/"ref.jsonl"
    ref.write_text('{"state":"unrelated protected reference text", "question":{"instructions":"Other?"}}\n')
    (tmp_path/"references.json").write_text(json.dumps({ref.name:hashlib.sha256(ref.read_bytes()).hexdigest()}))
    policy = tmp_path/"policy.json"
    policy.write_text(json.dumps(A.decision_record()))
    rc = G.main(["finalize", "--dir",str(tmp_path), "--dedup-corpus",str(corpus),
                 "--dedup-manifest",str(tmp_path/"dedup.json"), "--reference-dir",str(refs),
                 "--reference-manifest",str(tmp_path/"references.json"),
                 "--admission-manifest",str(policy), "--require-distinct-solver",
                 "--quotas","choice=9,noul=6,score=5"])
    assert rc == 0
    manifest = json.loads((tmp_path/"manifest.json").read_text())
    assert manifest["admission"]["checked"] is True
    assert manifest["target_quotas"] == {"choice":9,"noul":6,"score":5}
    assert manifest["quota_shortfalls"] == {"choice":9,"noul":5,"score":5}
    assert manifest["selected_by_type"] == {"noul":1}
    assert manifest["ngram_leakage_scan"]["checked"] is True
