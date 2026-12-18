"""Spec validation, registry contract, arm design and manifest reproducibility."""

from __future__ import annotations

import copy
import json

import pytest

from model.evaluation.v3_batch.common import (
    ContractError,
    SpecError,
    V3BatchError,
    largest_remainder,
)
from model.evaluation.v3_batch.design import build_design
from model.evaluation.v3_batch.manifest import build_manifest, load_manifest
from model.evaluation.v3_batch.registry_contract import parse_registry
from model.evaluation.v3_batch.spec import parse_spec
from tests.v3_batch_fixtures import make_manifest, registry_doc, spec_doc


def test_spec_reports_every_problem_at_once():
    doc = spec_doc()
    doc["recipe"] = {
        **doc["recipe"],
        "task_mix": {"choice": "0.5", "noul": "0.3", "score": "0.3"},
        "tool_api_orthogonal": False,
    }
    doc["seeds"] = [1, 1]
    with pytest.raises(SpecError) as exc:
        parse_spec(doc)
    text = str(exc.value)
    assert (
        "sum to 1" in text
        and "tool_api_orthogonal" in text
        and "seeds must be unique" in text
    )


def test_spec_refuses_a_non_dev_selection_split():
    doc = spec_doc()
    doc["evaluation"] = {**doc["evaluation"], "selection_split": "protected_eval"}
    with pytest.raises(SpecError, match="development data only"):
        parse_spec(doc)


def test_spec_denylist_can_grow_but_never_shrink():
    spec = parse_spec(spec_doc(benchmark_denylist=["My-Bench"]))
    assert "mybench" in spec.benchmark_denylist
    assert {"arc", "mmlu", "boolq", "squad", "bfcl", "hellaswag"} <= set(
        spec.benchmark_denylist
    )


def test_tool_batch_is_a_tag_not_a_task_quota():
    spec = parse_spec(spec_doc())
    design = build_design(spec, None)
    for arm in design.arms.values():
        assert set(arm.task_tokens()) == {"choice", "noul", "score"}


def test_replace_arms_keep_budget_and_task_mix_exactly():
    spec, design, _ = make_manifest()
    base = design.arms["B0"]
    for arm_id in (
        "B1-replace",
        "B2-replace",
        "B3-replace",
        "B4-replace",
        "B5-replace",
    ):
        arm = design.arms[arm_id]
        assert arm.total_tokens == base.total_tokens == spec.base_tokens
        assert arm.optimizer_steps == base.optimizer_steps
        assert arm.task_tokens() == base.task_tokens()
        assert arm.comparator == "B0"


def test_expand_arms_get_a_matched_compute_control():
    spec, design, _ = make_manifest()
    arm = design.arms["B1-expand"]
    ctrl = design.arms[arm.comparator]
    assert ctrl.kind == "control" and ctrl.batches == ()
    assert ctrl.optimizer_steps == arm.optimizer_steps > spec.optimizer_steps
    assert ctrl.total_tokens == arm.total_tokens
    assert arm.tokens_per_step == ctrl.tokens_per_step == spec.tokens_per_step
    assert arm.total_tokens == arm.optimizer_steps * arm.tokens_per_step
    assert design.arms["B5-expand"].optimizer_steps == 300 + 30 + 30 + 30 + 15


def test_replacement_that_exceeds_the_task_share_is_refused():
    doc = spec_doc()
    doc["batches"][1]["budget_fraction"] = "0.35"  # noul is 30% of B0
    with pytest.raises(V3BatchError, match="exceeds the B0 share"):
        build_design(parse_spec(doc), None)


def test_candidates_and_arm_count():
    _, design, manifest = make_manifest()
    assert len(design.candidates) == 10
    assert len(manifest["runs"]) == len(design.arms) * 3
    assert design.registry_bound and design.pool_status["base_shortfall_rows"] == 0


def test_pool_shortfall_is_reported_not_padded():
    spec = parse_spec(spec_doc())
    reg = registry_doc()
    base = reg["batches"][0]
    base["rows"] = {"choice": 600, "noul": 400, "score": 200}
    base["eligible_rows"] = 1200
    base["tokens"] = {t: n * 400 for t, n in base["rows"].items()}
    design = build_design(spec, parse_registry(reg, spec))
    assert design.pool_status["base_eligible_rows"] == 1200
    assert design.pool_status["base_shortfall_rows"] == 18800
    assert design.arms["B0"].max_repeat_factor > 4


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda b: b.update(source_families=["arc", "ops"]), "benchmark families"),
        (lambda b: b.update(source_families=["Hella-Swag"]), "benchmark families"),
        (lambda b: b.update(source_families=["mmlu_train"]), "benchmark families"),
        (lambda b: b.update(source_families=["squad-v2"]), "benchmark families"),
        (lambda b: b.update(source_families=["common_sense_qa"]), "benchmark families"),
        (lambda b: b.update(source_families=["Winogrande_xl"]), "benchmark families"),
        (lambda b: b.pop("benchmark_family_audit"), "checked must be true"),
        (
            lambda b: b["benchmark_family_audit"].update(benchmark_family_rows=3),
            "must be 0",
        ),
        (
            lambda b: b["benchmark_family_audit"].update(checked=False),
            "checked must be true",
        ),
        (lambda b: b.pop("lineage"), "lineage block"),
        (
            lambda b: b["lineage"].update(synthetic_without_source_lineage=2),
            "synthetic_without_source_lineage",
        ),
        (lambda b: b.update(fabricated_rows=1), "fabricated_rows"),
        (lambda b: b.pop("overlap"), "overlap block"),
        (lambda b: b["overlap"].update(protected_eval_rows=1), "protected_eval_rows"),
        (lambda b: b["overlap"]["other_batches"].update(B1=5), "disjoint"),
        (lambda b: b.update(eligible_rows=1), "sum to"),
        (lambda b: b.update(source_families=[]), "non-empty"),
    ],
)
def test_registry_contract_fails_closed(mutate, needle):
    spec = parse_spec(spec_doc())
    reg = registry_doc()
    mutate(reg["batches"][0])
    with pytest.raises(ContractError, match=needle):
        parse_registry(reg, spec)


def test_registry_contract_checks_tokenizer_roles_and_missing_batches():
    spec = parse_spec(spec_doc())
    with pytest.raises(ContractError, match="tokenizer"):
        parse_registry(registry_doc(tokenizer={"id": "other", "revision": "r1"}), spec)
    reg = registry_doc()
    reg["batches"][1]["role"] = "score"
    with pytest.raises(ContractError, match="role"):
        parse_registry(reg, spec)
    reg = registry_doc(spec_batches=("B1", "B2", "B3"))
    with pytest.raises(ContractError, match="no batch 'B4'"):
        parse_registry(reg, spec)


def test_tool_batch_must_tag_every_row():
    spec = parse_spec(spec_doc())
    reg = registry_doc()
    reg["batches"][4]["tool_api_rows"] = 10
    with pytest.raises(ContractError, match="tag every row"):
        parse_registry(reg, spec)


def test_manifest_is_reproducible_and_tamper_evident():
    _, _, first = make_manifest()
    _, _, second = make_manifest()
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert not {"created", "created_at", "timestamp", "host", "cwd"} & set(first)
    load_manifest(first)
    edited = copy.deepcopy(first)
    edited["spec"]["thresholds"]["promote_min_delta_pp"] = 0.0
    with pytest.raises(V3BatchError, match="manifest_sha256"):
        load_manifest(edited)
    rehashed = copy.deepcopy(edited)
    rehashed.pop("manifest_sha256")
    from model.evaluation.v3_batch.common import sha256_json

    rehashed["manifest_sha256"] = sha256_json(rehashed)
    with pytest.raises(V3BatchError, match="spec_sha256"):
        load_manifest(rehashed)


def test_manifest_requires_a_code_commit():
    spec = parse_spec(spec_doc())
    with pytest.raises(V3BatchError, match="code_commit"):
        build_manifest(spec, build_design(spec, None), None, "")


def test_unbound_manifest_says_so():
    _, _, manifest = make_manifest(bound=False)
    assert manifest["registry_bound"] is False and manifest["assumptions"]


def test_largest_remainder_is_exact():
    out = largest_remainder(1001, {"a": "0.45", "b": "0.30", "c": "0.25"})
    assert sum(out.values()) == 1001


def test_family_matching_is_token_based_not_substring():
    from model.evaluation.v3_batch.common import family_hits

    deny = set(parse_spec(spec_doc()).benchmark_denylist)
    assert not family_hits("research_notes", deny)
    assert not family_hits("vendor_api_docs", deny)
    assert not family_hits("ops_runbooks", deny)
    assert family_hits("HellaSwag", deny) and family_hits("STS-B", deny)
