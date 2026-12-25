import json
from data.v3.v2_source_triage import build_manifest, classify_row


def _row(row_id, source, task="noul", label=True, provenance="gold", **extra):
    question = {"type": task, "instructions": "q"}
    if task == "choice":
        question["criteria"] = {"A": "a", "B": "b"}
        label = "A"
    elif task == "score":
        question["criteria"] = ["low", "high"]
        label = 1.0
    row = {
        "id": row_id,
        "source": source,
        "state": "state",
        "question": question,
        "label": label,
        "provenance": provenance,
        "split": "train",
        "group": row_id,
    }
    row.update(extra)
    return row


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_classify_owner_generator_authorization_is_internal_only():
    row = _row("synthetic-safety_moderation-0000-x", "synthetic")
    ledger = {"state": "eligible_pending_license", "reason": "license_unresolved:_generator_terms"}
    result = classify_row(
        row,
        ledger,
        {"_generator_terms": "unresolved", "synthetic:safety_moderation": "permissive"},
        ["TypedDecisions"],
        {
            "authorization_id": "owner-2026-12-24-internal-research-v2",
            "scope": "internal research training only",
            "models": ["gpt-5.6-luna", "deepseek-v4.1-flash"],
            "generator_terms_keys": ["_generator_terms"],
            "not_provider_license": True,
            "public_release": "not_cleared",
        },
        {"project": {"tier": "d_provider_terms_owner_decision"}},
    )
    assert result["classification"] == "clean"
    assert result["reason"] == "owner_internal_research_generator_authorization"
    assert result["internal_research_only"] is True
    assert result["public_release"] == "not_cleared"


def test_current_benchmark_family_overrides_old_pending_license():
    typed = _row("typed_decisions-train-0001", "typed_decisions", task="choice")
    code = _row("synthetic-code_review-0000-x", "synthetic")
    for row, expected in ((typed, "TypedDecisions"), (code, "CodeSearchNet")):
        result = classify_row(
            row,
            {"state": "eligible_pending_license", "reason": "license_unresolved:_generator_terms"},
            {"_generator_terms": "unresolved", "typed_decisions": "permissive"},
            ["TypedDecisions", "CodeSearchNet"],
            {
                "scope": "internal research training only",
                "models": ["gpt-5.6-luna"],
                "generator_terms_keys": ["_generator_terms"],
                "not_provider_license": True,
                "public_release": "not_cleared",
            },
            {"project": {"tier": "d_provider_terms_owner_decision"}},
        )
        assert result["classification"] == "quarantine"
        assert result["reason"] == f"benchmark_family:{expected}"


def test_invalid_label_can_rederive_only_with_research_use_evidence():
    row = _row("apigen-action-0001", "apigen_tool_action", provenance="teacher")
    result = classify_row(
        row,
        {"state": "rejected", "reason": "invalid_label:not_gold_or_unanswerable"},
        {},
        [],
        None,
        {"apigen": {"tier": "b_commercial_or_redistribution_restricted"}},
    )
    assert result["classification"] == "rederive"
    assert result["reason"].startswith("rederive:invalid_label")


def test_unknown_source_is_never_clean(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    ledger = tmp_path / "ledger.jsonl"
    manifest = tmp_path / "manifest.json"
    licenses = tmp_path / "licenses.json"
    recipe = tmp_path / "recipe.json"
    tiers = tmp_path / "tiers.json"
    rows = [_row("unknown-0001", "unknown_source")]
    _write_jsonl(corpus, rows)
    _write_jsonl(ledger, [{"old_id": "unknown-0001", "state": "eligible", "reason": None}])
    manifest.write_text(json.dumps({"split_seed": "s", "eval_fraction": 0.05}))
    licenses.write_text(json.dumps({"unknown_source": "permissive"}))
    recipe.write_text(json.dumps({"benchmark_exclusion": {"denylist_families": []}}))
    tiers.write_text(json.dumps({"groups": {}}))
    result, triage, clean = build_manifest(
        iter(rows),
        corpus=corpus,
        clean_manifest=manifest,
        clean_ledger=ledger,
        licenses_path=licenses,
        recipe_path=recipe,
        authorization=None,
        audit_refs={},
        research_tiers_path=tiers,
        enforce_pins=False,
    )
    assert result["by_class"] == {"quarantine": 1}
    assert triage[0]["classification"] == "quarantine"
    assert clean == []


def test_unknown_synthetic_domain_and_out_of_scope_authorization_are_quarantined():
    unknown = _row("synthetic-not_a_domain-0000-x", "synthetic")
    result = classify_row(
        unknown,
        {"state": "eligible_pending_license", "reason": "license_unresolved:_generator_terms"},
        {"_generator_terms": "unresolved"},
        [],
        {
            "scope": "internal research training only",
            "models": ["gpt-5.6-luna"],
            "generator_terms_keys": ["_generator_terms"],
            "not_provider_license": True,
            "public_release": "not_cleared",
        },
        {"project": {"tier": "d_provider_terms_owner_decision"}},
    )
    assert result["classification"] == "quarantine"
    assert result["reason"] == "unknown_synthetic_domain"

    row = _row("synthetic-safety_moderation-0000-x", "synthetic")
    result = classify_row(
        row,
        {"state": "eligible_pending_license", "reason": "license_unresolved:_generator_terms"},
        {"_generator_terms": "unresolved", "synthetic:safety_moderation": "permissive"},
        [],
        {
            "scope": "public release",
            "models": ["unlisted-model"],
            "generator_terms_keys": ["_generator_terms"],
            "not_provider_license": False,
            "public_release": "cleared",
        },
        {"project": {"tier": "d_provider_terms_owner_decision"}},
    )
    assert result["classification"] == "quarantine"
    assert result["owner_generator_authorized"] is False


def test_teacher_probs_keys_are_not_model_names():
    row = _row("synthetic-safety_moderation-0000-x", "synthetic", teacher_probs={"true": 0.8, "false": 0.2})
    result = classify_row(row, {"state": "rejected", "reason": "invalid_label:x"}, {}, [], None, {})
    assert result["label_model"] == "not_recorded"
    assert "label_model" in result["missing_lineage"]
