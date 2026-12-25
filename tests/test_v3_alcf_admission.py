import json
import pytest
from collections import Counter

from data.generator_bakeoff import prompts as P
from data.generator_bakeoff import scale_cli as SC
from data.generator_bakeoff import verify as V
from data.v3 import admission as A
from data.v3 import gates as VG
from data.v3 import gen_stage as G
from data.v3 import option_shuffle as OS
from tests.gateway_fixtures import write_gateway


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
    rows = G.balance_choice_positions(G.to_rows(items))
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
    path = tmp_path / "gateway_models.json"
    write_gateway(path)
    evidence = A.validate_gateway_evidence(path)
    assert set(A.ALCF_GENERATORS) <= set(evidence["alcf_hosted_ids"])
    assert "inkling" in evidence["alcf_hosted_ids"] and "inkling" not in A.ALCF_GENERATORS
    listing = json.loads(path.read_text())
    listing["models"] = [{"id":"ergo","owned_by":"alcf-minerva"}]
    path.write_text(json.dumps(listing))
    with pytest.raises(ValueError, match="missing from hosting evidence"):
        A.validate_gateway_evidence(path)


def test_gateway_evidence_rejects_http_failure_and_hash_mismatch(tmp_path):
    path = tmp_path / "gateway_models.json"
    write_gateway(path, http_status=500)
    with pytest.raises(ValueError, match="HTTP status"):
        A.validate_gateway_evidence(path)
    write_gateway(path)
    decision = dict(A.decision_record(), gateway_evidence_sha256="0"*64)
    with pytest.raises(ValueError, match="sha256 is not pinned"):
        A.validate_gateway_evidence(path, decision)


def test_distinct_solver_filter_rejects_same_model_lineage():
    kept, rejected = A.filter_rows([row(solver="nemochonk-flash")], require_distinct_solver=True)
    assert not kept and rejected[0]["reason"] == "solver_not_independent"


def test_finalize_manifest_records_admission_and_quota_shortfalls(tmp_path):
    import hashlib

    import pytest
    prompt = {"prompt_id":"noul:p0", "task":"noul", "domain":"zone", "state":"s",
              "generator":"nemochonk-flash", "solver":"ergo", "difficulty":"easy",
              "records":[{"zone":"Europe/Oslo"}], "want_label":True, "instr_len":"short", "fields":["zone"]}
    (tmp_path/"prompts.jsonl").write_text(json.dumps(prompt)+"\n")
    from data.generator_bakeoff.run import request_fingerprint
    generation_text = G.gen_text(prompt)
    generation_fp = request_fingerprint(generation_text, G.P_MAX, 0.7, None, model="nemochonk-flash", phase="gen")
    records = [
        {"key":"gen|noul:p0|nemochonk-flash", "ok":True, "phase":"gen", "prompt_id":"noul:p0",
         "request_sha256":generation_fp, "model":"nemochonk-flash", "content":json.dumps({
            "question":"Is the zone present?", "label":True, "check":"len(records) > 0"})},
        {"key":"solve|noul:p0|nemochonk-flash|ergo", "ok":True, "phase":"solve", "prompt_id":"noul:p0",
         "model":"ergo", "request_sha256":request_fingerprint(P.build_solve_prompt("noul", "s", {"question":"Is the zone present?", "gold":True}), 1500, 0.0, {"generator":"nemochonk-flash"}, model="ergo", phase="solve"),
         "content":'{"answer":true}'},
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
    gateway = tmp_path/"gateway_models.json"
    write_gateway(gateway)
    evidence = tmp_path/"generation_evidence.json"
    evidence.write_text(json.dumps({
        "prompts_sha256":hashlib.sha256((tmp_path/"prompts.jsonl").read_bytes()).hexdigest(),
        "ledger_sha256":hashlib.sha256((tmp_path/"calls.jsonl").read_bytes()).hexdigest(),
        "owner_decision_canonical_sha256":A.canonical_decision_sha256(A.decision_record()),
        "owner_decision_file_sha256":hashlib.sha256(policy.read_bytes()).hexdigest(),
        "gateway_evidence":A.validate_gateway_evidence(gateway),
    }))
    with pytest.raises(SystemExit, match="independent protected gate failed"):
        G.main(["finalize", "--dir",str(tmp_path), "--dedup-corpus",str(corpus),
                "--dedup-manifest",str(tmp_path/"dedup.json"), "--reference-dir",str(refs),
                "--reference-manifest",str(tmp_path/"references.json"),
                "--admission-manifest",str(policy), "--gateway-evidence",str(gateway), "--generation-evidence",str(evidence), "--require-distinct-solver",
                "--quotas","choice=9,noul=6,score=5"])
    assert not (tmp_path/"rows.jsonl").exists()


def test_two_model_routing_is_normalized_and_quality_gated():
    weights = G.routing_weights(("ergo", "nemochonk-flash"))
    for table in weights.values():
        assert sum(table.values()) == 1.0
        assert len(G._assign(20, table, __import__("random").Random(1))) == 20
    with __import__("pytest").raises(ValueError, match="no verified"):
        G.routing_weights(("muse-spark-open",))


def test_ledger_replay_rejects_changed_request_parameters(tmp_path):
    import asyncio

    import pytest

    from data.generator_bakeoff.client import CallResult
    from data.generator_bakeoff.run import Budget, CallStore, _call
    class Client:
        async def chat(self, model, text, *, max_tokens, temperature, extra=None):
            return CallResult(ok=True, content="new")
    async def go():
        store = CallStore(tmp_path/"calls.jsonl")
        await _call(Client(), store, Budget(100), key="gen|p|m", phase="gen", task="noul",
                    prompt_id="p", model="m", text="old", max_tokens=10, temperature=0)
        with pytest.raises(ValueError, match="different request parameters"):
            await _call(Client(), store, Budget(100), key="gen|p|m", phase="gen", task="noul",
                        prompt_id="p", model="m", text="new", max_tokens=10, temperature=0)
    asyncio.run(go())


def test_hash_manifest_missing_entry_is_refused(tmp_path):
    import pytest
    corpus = tmp_path/"corpus.jsonl"
    corpus.write_text('{"id":"old", "state":"s", "question":{"type":"noul","instructions":"q"}, "label":true}\n')
    with pytest.raises(ValueError, match="missing from hash manifest"):
        G.dedup_against_corpora([], [corpus], log=lambda *_:None, expected_hashes={})
    refs = tmp_path/"refs"; refs.mkdir()
    ref = refs/"ref.jsonl"; ref.write_text('{"state":"s", "question":{"instructions":"q"}}\n')
    with pytest.raises(ValueError, match="missing from hash manifest"):
        G.ngram_leak([], refs, expected_hashes={})


def test_wave2_parent_hash_is_required(tmp_path):
    import pytest
    source = tmp_path/"parent.json"
    source.write_text(json.dumps({"accepted":False,"files_sha256":{"train.jsonl":"0"*64,"dev.jsonl":"1"*64}}))
    train = tmp_path/"train.jsonl"; train.write_text(json.dumps(row())+"\n")
    dev = tmp_path/"dev.jsonl"; dev.write_text("")
    with pytest.raises(SystemExit, match="input hash does not match"):
        A.main(["filter-wave2", "--input",str(train), "--input",str(dev),
                "--source-manifest",str(source), "--out",str(tmp_path/"out")])


def test_run_require_alcf_plan_has_gateway_argument(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv("LLM_API_KEY", "test-only")
    policy = tmp_path/"policy.json"
    policy.write_text(json.dumps(A.decision_record()))
    prompts = tmp_path/"prompts.jsonl"
    prompts.write_text(json.dumps({"prompt_id":"p", "domain":"zone", "generator":"nemochonk-flash", "solver":"ergo"})+"\n")
    with pytest.raises(SystemExit, match="gateway-evidence"):
        SC.main(["run", "--prompts",str(prompts), "--dir",str(tmp_path/"out"),
                 "--admission-manifest",str(policy), "--require-alcf-plan"])


def test_noul_shortfall_is_not_filled_with_majority_class():
    rows = []
    for i in range(20):
        rows.append({"id":f"t{i}", "label":True, "question":{"type":"noul"}})
    for i in range(100):
        rows.append({"id":f"f{i}", "label":False, "question":{"type":"noul"}})
    old = G.QUOTAS.copy()
    try:
        G.QUOTAS["noul"] = 60
        selected = G.select_quota(rows)
        assert Counter(r["label"] for r in selected) == {True:20, False:20}
    finally:
        G.QUOTAS.update(old)


def test_choice_balance_is_assigned_after_quota_truncation():
    items = []
    for i in range(20):
        options = {key:f"value-{i}-{j}" for j,key in enumerate(P.option_keys(4))}
        prompt = {"prompt_id":f"choice:q{i:02d}", "task":"choice", "domain":"zone", "state":"s",
                  "generator":"nemochonk-flash", "solver":"ergo", "difficulty":"easy"}
        items.append({"prompt":prompt, "verdict":{"question":f"q{i}", "options":options, "answer":"a", "gold":"a"}, "repaired":False})
    old = G.QUOTAS.copy()
    try:
        G.QUOTAS["choice"] = 7
        selected = G.balance_choice_positions(G.select_quota(G.to_rows(items)))
        assert len(selected) == 7
        positions = Counter(r["label"] for r in selected)
        assert max(positions.values()) - min(positions.values()) <= 1
        for row in selected:
            OS.check_row(row)
    finally:
        G.QUOTAS.update(old)


def test_decision_pin_is_independent_and_notice_is_verified(tmp_path, monkeypatch):
    import pytest
    record = A.decision_record()
    assert A.canonical_decision_sha256(record) == A.DECISION_CANONICAL_SHA256
    changed = dict(record, owner_statement="changed")
    with pytest.raises(ValueError, match="independent canonical"):
        A.require_pinned_decision(changed)
    monkeypatch.setattr(A, "__file__", str(tmp_path/"admission.py"))
    kept, rejected = A.filter_rows([row()])
    assert not kept and rejected[0]["reason"] == "unicode_notice_missing"


def test_finalize_requires_evidence_manifests(tmp_path):
    import pytest
    policy = tmp_path/"policy.json"
    policy.write_text(json.dumps(A.decision_record()))
    prompt = {"prompt_id":"noul:p0", "task":"noul", "domain":"zone", "generator":"nemochonk-flash", "solver":"ergo"}
    (tmp_path/"prompts.jsonl").write_text(json.dumps(prompt)+"\n")
    with pytest.raises(SystemExit, match="dedup-manifest"):
        G.main(["finalize", "--dir",str(tmp_path), "--admission-manifest",str(policy),
                "--dedup-corpus","x", "--reference-dir","y"])


def test_generated_rows_carry_training_cluster_for_protected_gate():
    prompt = {"prompt_id":"noul:p0", "task":"noul", "domain":"zone", "state":"s",
              "generator":"nemochonk-flash", "solver":"ergo", "difficulty":"easy"}
    accepted = [{"prompt":prompt, "verdict":{"question":"Is it present?", "gold":True}, "repaired":False}]
    rows = G.to_rows(accepted)
    assert rows[0]["cluster_id"].startswith("g:")
    assert rows[0]["cluster_id"] == VG.cluster_id(rows[0])


def test_source_identity_defaults_legacy_zone_year():
    legacy = {"zone":"Europe/Oslo", "countries":["NO"], "january_offset_h":1.0,
              "july_offset_h":2.0, "observes_dst":True}
    current = dict(legacy, year=2026)
    assert SC.source_identity("zone", legacy) == SC.source_identity("zone", current)


def test_unicode_pool_has_no_duplicate_codepoints():
    import random

    from data.generator_bakeoff import sources as S
    pool = S.load_unicode_pool(random.Random(20261221), 2500)
    identities = [SC.source_identity("unicode", r) for r in pool]
    assert len(identities) == len(set(identities))



def test_unicode_pool_expands_beyond_legacy_ranges_without_duplicates():
    import random
    import unicodedata

    from data.generator_bakeoff import sources as S
    legacy = {cp for lo, hi in S._LEGACY_UNICODE_RANGES for cp in range(lo, hi + 1)}
    pool = S.load_unicode_pool(random.Random(20261224), 20000)
    assert len(pool) == 20000
    codepoints = [r["codepoint"] for r in pool]
    assert len(codepoints) == len(set(codepoints))
    assert any(int(cp.removeprefix("U+"), 16) not in legacy for cp in codepoints)
    for record in pool:
        char = record["char"]
        assert unicodedata.name(char, "")
        assert unicodedata.category(char)[0] in "LNSP"
        assert not unicodedata.combining(char)
        assert record["category"] == unicodedata.category(char)
        assert record["name"] == unicodedata.name(char)


def test_unicode_pool_preserves_legacy_records_before_additional_blocks():
    import random
    import unicodedata

    from data.generator_bakeoff import sources as S
    legacy_cps = list({cp for lo, hi in S._LEGACY_UNICODE_RANGES for cp in range(lo, hi + 1)})
    expected_rng = random.Random(20261221)
    expected_rng.shuffle(legacy_cps)
    expected = []
    for cp in legacy_cps:
        char = chr(cp)
        category = unicodedata.category(char)
        name = unicodedata.name(char, "")
        if not name or category[0] not in "LNSP" or unicodedata.combining(char):
            continue
        expected.append(f"U+{cp:04X}")
        if len(expected) == 2500:
            break
    pool = S.load_unicode_pool(random.Random(20261221), 2500)
    assert [r["codepoint"] for r in pool] == expected
    larger = S.load_unicode_pool(random.Random(20261221), 20000)
    assert [r["codepoint"] for r in larger[:2500]] == expected


def _legacy_sources_namespace():
    """Load the pinned parent implementation without requiring Git metadata."""
    import hashlib
    from pathlib import Path

    fixture = Path(__file__).parent / "fixtures" / "legacy_sources_ba9fa55f.py"
    source = fixture.read_bytes()
    assert hashlib.sha256(source).hexdigest() == "c5aed65d78bc7590d2ff0e563a631a910eb7af4a6d078a9b5af0880c5d9cd09a"
    namespace = {}
    exec(compile(source, str(fixture), "exec"), namespace)  # noqa: S102 - pinned parent fixture
    return namespace


def test_unicode_pool_preserves_legacy_rng_and_rendered_prompt_bytes():
    import random

    from data.generator_bakeoff import sources as S
    namespace = _legacy_sources_namespace()
    for seed in (20261219, 20261221, 42):
        for n in (0, 1, 140, 500, 2500, 5135):
            old_rng = random.Random(seed)
            new_rng = random.Random(seed)
            old_pool = namespace["load_unicode_pool"](old_rng, n)
            new_pool = S.load_unicode_pool(new_rng, n)
            assert new_pool == old_pool
            assert new_rng.getstate() == old_rng.getstate()
            for size in ("short", "long"):
                old_state = namespace["render_state"]("unicode", old_pool[:3], size, old_rng)
                new_state = S.render_state("unicode", new_pool[:3], size, new_rng)
                assert new_state == old_state
                assert new_rng.getstate() == old_rng.getstate()


def test_legacy_compatibility_test_fails_when_additional_shuffle_precedes_return():
    import random
    from pathlib import Path

    from data.generator_bakeoff import sources as S

    original = Path(S.__file__).read_text()
    legacy_shuffle = "    rng.shuffle(legacy_cps)\n    pool = []\n"
    additional_shuffle = """    additional_cps = list({cp for lo, hi in _ADDITIONAL_UNICODE_RANGES for cp in range(lo, hi + 1)} - set(legacy_cps))
    rng.shuffle(additional_cps)
"""
    assert legacy_shuffle in original and additional_shuffle in original
    # Preserve the early return and record sequence, but consume the additional
    # RNG before it. This is the reviewer's exact prompt-compatibility failure.
    insert_at = original.index("    pool = []", original.index("def load_unicode_pool"))
    remove_at = original.index(additional_shuffle, insert_at)
    mutated = original[:insert_at] + additional_shuffle + original[insert_at:remove_at] + original[remove_at + len(additional_shuffle):]
    assert mutated != original
    namespace = {}
    exec(compile(mutated, "mutated_sources.py", "exec"), namespace)  # noqa: S102 - mutation fixture
    parent_namespace = _legacy_sources_namespace()
    old_rng = random.Random(20261221)
    new_rng = random.Random(20261221)
    old_pool = parent_namespace["load_unicode_pool"](old_rng, 140)
    new_pool = namespace["load_unicode_pool"](new_rng, 140)
    assert new_pool == old_pool  # Records alone do not detect the mutation.
    assert new_rng.getstate() != old_rng.getstate()
    old_state = parent_namespace["render_state"]("unicode", old_pool[:3], "short", old_rng)
    new_state = namespace["render_state"]("unicode", new_pool[:3], "short", new_rng)
    assert new_state != old_state


def test_unicode_pool_excludes_noncharacters_private_use_and_surrogates():
    import random
    import unicodedata

    from data.generator_bakeoff import sources as S
    pool = S.load_unicode_pool(random.Random(20261224), 100000)
    for record in pool:
        cp = int(record["codepoint"].removeprefix("U+"), 16)
        category = unicodedata.category(record["char"])
        assert category not in {"Cn", "Co", "Cs"}
        assert cp & 0xFFFF not in {0xFFFE, 0xFFFF}
        assert not 0xFDD0 <= cp <= 0xFDEF


def test_unicode_pool_is_deterministic_and_supports_large_capacity():
    import random

    from data.generator_bakeoff import sources as S
    first = S.load_unicode_pool(random.Random(42), 12000)
    second = S.load_unicode_pool(random.Random(42), 12000)
    assert first == second
    assert len(first) == 12000
    assert len({r["codepoint"] for r in first}) == 12000


def test_reordered_choice_options_are_normalized():
    prompt = {"option_count":4, "state":"alpha value 3", "records":[{"value":3}]}
    obj = {"question":"Which value?", "options":{"b":"1", "a":"0", "d":"3", "c":"2"},
           "answer":"d", "check":"records[0]['value']"}
    verdict = V.verify("choice", prompt, obj)
    assert verdict["schema_ok"] and verdict["gold_verified"]
    assert list(verdict["options"]) == ["a","b","c","d"]


def test_integration_preserves_admission_and_notice_metadata():
    from data.v3.integrate import prep
    original = row()
    original.update({"state":"source state", "provenance":"program_gold", "admission":"alcf_owner_2026-12-23", "unicode_notice":"notice",
                     "unicode_notice_sha256":"abc", "cluster_id":"g:test", "option_count":4,
                     "generation_effort":"high", "label":True})
    prepared = prep(original, "seed", 0.05)
    for key in ("admission", "unicode_notice", "unicode_notice_sha256", "cluster_id", "option_count", "generation_effort"):
        assert prepared[key] == original[key]


def test_large_default_assignment_has_exact_length():
    import random
    weights = G.routing_weights()["choice"]
    assert abs(sum(weights.values()) - 1.0) < 1e-9
    assert len(G._assign(10238, weights, random.Random(1))) == 10238


def _gate_candidate(state="completely different candidate state"):
    return {"id":"clean", "split":"train", "cluster_id":"g:clean", "state":state,
            "question":{"type":"noul", "instructions":"Is this clean?", "criteria":None}, "label":True}


def _gate_reference(state="reference state one"):
    return {"state":state, "question":{"type":"noul", "instructions":"Reference one?", "criteria":None}, "label":False}


def test_reference_only_duplicate_does_not_block_clean_candidate(tmp_path):
    import hashlib
    refs = tmp_path/"refs"; refs.mkdir()
    path = refs/"r.jsonl"
    reference = _gate_reference()
    path.write_text(json.dumps(reference)+"\n"+json.dumps(reference)+"\n")
    report = G.independent_protected_gate([_gate_candidate()], refs, {path.name:hashlib.sha256(path.read_bytes()).hexdigest()})
    assert report["checked"] is True and report["violations"] == 0
    assert report["reference_only_exact_duplicates_diagnostic"] == 1
    assert report["candidate_within_pool_exact_duplicates"] == 0


def test_candidate_reference_overlap_still_blocks(tmp_path):
    import hashlib
    refs = tmp_path/"refs"; refs.mkdir()
    path = refs/"r.jsonl"
    reference = _gate_reference("shared protected state")
    path.write_text(json.dumps(reference)+"\n")
    candidate = _gate_candidate("shared protected state")
    report = G.independent_protected_gate([candidate], refs, {path.name:hashlib.sha256(path.read_bytes()).hexdigest()})
    assert report["violations"] >= 1
    assert report["protected_item_hits"] == ["clean"] or report["cross_pool_exact_overlap"] >= 1


def test_candidate_within_pool_duplicate_still_blocks(tmp_path):
    import hashlib
    refs = tmp_path/"refs"; refs.mkdir()
    path = refs/"r.jsonl"
    path.write_text(json.dumps(_gate_reference())+"\n")
    first = _gate_candidate()
    second = dict(first, id="second", cluster_id="g:second")
    report = G.independent_protected_gate([first, second], refs, {path.name:hashlib.sha256(path.read_bytes()).hexdigest()})
    assert report["candidate_within_pool_exact_duplicates"] == 1
    assert report["violations"] >= 1


def test_legacy_fingerprint_backfill_is_explicit_and_verified(tmp_path):
    import asyncio

    import pytest

    from data.generator_bakeoff.client import CallResult
    from data.generator_bakeoff.run import Budget, CallStore, _call, request_fingerprint
    class Client:
        def __init__(self): self.calls = 0
        async def chat(self, model, text, *, max_tokens, temperature, extra=None):
            self.calls += 1
            return CallResult(ok=True, content="new")
    async def go():
        store = CallStore(tmp_path/"calls.jsonl")
        client = Client()
        store.put({"key":"gen|p|m", "ok":True, "content":"old"})
        with pytest.raises(ValueError, match="different request parameters"):
            await _call(client, store, Budget(100), key="gen|p|m", phase="gen", task="noul",
                        prompt_id="p", model="m", text="current", max_tokens=10, temperature=0)
        result = await _call(client, store, Budget(100), key="gen|p|m", phase="gen", task="noul",
                             prompt_id="p", model="m", text="current", max_tokens=10, temperature=0,
                             backfill_legacy=True)
        assert result["content"] == "old" and client.calls == 0
        assert result["request_sha256"] == request_fingerprint("current", 10, 0, None, model="m", phase="gen")
        assert result["fingerprint_provenance"] == "backfilled-from-current-request/v1"
        lines = (tmp_path/"calls.jsonl").read_text().splitlines()
        assert len(lines) == 1
        reread = CallStore(tmp_path/"calls.jsonl").records["gen|p|m"]
        assert reread["request_sha256"] == result["request_sha256"]
        with (tmp_path/"calls.jsonl").open("a") as handle:
            handle.write(json.dumps({"key":"gen|p|m", "ok":True, "content":"old"})+"\n")
        duplicate = CallStore(tmp_path/"calls.jsonl")
        before = (tmp_path/"calls.jsonl").read_bytes()
        with pytest.raises(ValueError, match="one missing fingerprint"):
            await _call(client, duplicate, Budget(100), key="gen|p|m", phase="gen", task="noul",
                        prompt_id="p", model="m", text="current", max_tokens=10, temperature=0,
                        backfill_legacy=True)
        assert (tmp_path/"calls.jsonl").read_bytes() == before
    asyncio.run(go())


def test_safe_store_backfill_reopens_append_descriptor(tmp_path):
    import asyncio

    from data.generator_bakeoff.run import Budget, _call

    path = tmp_path / "calls.jsonl"
    path.write_text(json.dumps({"key":"gen|p|m", "ok":True, "content":"old"})+"\n")
    from data.generator_bakeoff.scale import SafeStore

    store = SafeStore(path)
    try:
        asyncio.run(_call(None, store, Budget(100), key="gen|p|m", phase="gen", task="noul",
                          prompt_id="p", model="m", text="current", max_tokens=10, temperature=0,
                          backfill_legacy=True))
        store.put({"key":"gen|q|m", "ok":True, "content":"next"})
    finally:
        store.close()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["key"] for record in records] == ["gen|p|m", "gen|q|m"]
    assert all(record.get("request_sha256") for record in records[:1])


def test_finalize_fingerprint_validation_never_backfills_legacy(tmp_path):
    import pytest

    prompt = {"prompt_id":"noul:p0", "task":"noul", "domain":"zone", "state":"s",
              "generator":"nemochonk-flash", "solver":"ergo", "difficulty":"easy",
              "records":[{"zone":"Europe/Oslo"}], "want_label":True, "instr_len":"short", "fields":["zone"]}
    record = {"key":"gen|noul:p0|nemochonk-flash", "ok":True, "phase":"gen", "prompt_id":"noul:p0",
              "model":"nemochonk-flash", "content":json.dumps({"question":"Is the zone present?", "label":True, "check":"len(records) > 0"})}
    original = dict(record)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        G.validate_request_fingerprints([prompt], {record["key"]:record})
    assert record == original
