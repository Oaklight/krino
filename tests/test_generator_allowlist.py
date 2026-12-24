"""The V3 generator allowlist fails closed, and the confounder script obeys it."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from data.generator_allowlist import (
    ALLOWED_GENERATORS,
    DIRECTIVE_SPELLINGS,
    LEGACY_CONFOUNDER_MODEL,
    UNAVAILABLE_GENERATORS,
    GeneratorNotAllowed,
    require_allowed_generator,
)

SCRIPT = Path(__file__).resolve().parents[1] / "data" / "scripts" / "generate_llm_confounders.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("gen_conf_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_five_enabled_models_and_inkling_disabled_as_unavailable():
    assert "inkling" not in ALLOWED_GENERATORS and "inkling" in UNAVAILABLE_GENERATORS
    with pytest.raises(GeneratorNotAllowed, match="unavailable.*521"):
        require_allowed_generator("inkling")
    assert set(ALLOWED_GENERATORS) == {
        "inkling-2-small", "ergo", "muse-spark-open", "nemochonk-flash", "nemochonk-nano",
        "beam-1.0",
    }


@pytest.mark.parametrize("model", ALLOWED_GENERATORS)
def test_allowed_models_pass_unchanged(model):
    assert require_allowed_generator(model) == model


@pytest.mark.parametrize(
    "model",
    ["gpt-5.6-luna", "gpt-6-luna", "GPT-4.1-mini", "openai/gpt-oss-120b", "Qwen/Qwen3.8-27B", "qwen3.8-27b",
     "claude-sonnet-5.5", "", "  ", "Ergo", "ergo ", "inkling-3", "ink", "drex-v2.0-free"],
)
def test_everything_else_is_rejected(model):
    with pytest.raises(GeneratorNotAllowed):
        require_allowed_generator(model)


@pytest.mark.parametrize("spelling,gateway_id", DIRECTIVE_SPELLINGS.items())
def test_directive_spelling_is_rejected_with_the_gateway_id(spelling, gateway_id):
    with pytest.raises(GeneratorNotAllowed, match=gateway_id):
        require_allowed_generator(spelling)


def test_non_string_is_rejected():
    with pytest.raises(GeneratorNotAllowed):
        require_allowed_generator(None)  # type: ignore[arg-type]


def test_script_default_is_allowed_and_legacy_is_not():
    script = _load_script()
    assert script.DEFAULT_MODEL in ALLOWED_GENERATORS
    assert script.DEFAULT_MODEL != LEGACY_CONFOUNDER_MODEL


def test_legacy_default_stays_recorded_for_provenance():
    script = _load_script()
    assert script.LEGACY_DEFAULT_MODEL == "Qwen/Qwen3.8-27B"
    with pytest.raises(GeneratorNotAllowed):
        require_allowed_generator(script.LEGACY_DEFAULT_MODEL)


def test_payload_builder_refuses_a_forbidden_model_before_building():
    script = _load_script()
    with pytest.raises(GeneratorNotAllowed):
        script.build_chat_payload("gpt-5.6-luna", "x")
    payload = script.build_chat_payload("ergo", "x")
    assert payload["model"] == "ergo" and "chat_template_kwargs" not in payload


def test_cli_exits_nonzero_on_forbidden_model_without_touching_data(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--data-dir", str(tmp_path / "missing"), "--model", "Qwen/Qwen3.8-27B", "--apply"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 2
    assert "not allowed" in proc.stderr
    assert not (tmp_path / "missing").exists()


def test_endpoint_has_no_default_and_never_returns_the_key_in_the_url(monkeypatch):
    script = _load_script()
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    with pytest.raises(SystemExit):
        script.resolve_endpoint(None)
    monkeypatch.setenv("LLM_BASE_URL", "http://gateway.invalid:1")
    monkeypatch.setenv("LLM_API_KEY", "sk-secret")
    url, headers = script.resolve_endpoint(None)
    assert url == "http://gateway.invalid:1/v1/chat/completions"
    assert "sk-secret" not in url and headers["Authorization"] == "Bearer sk-secret"


def test_prompt_and_parser_are_unchanged_for_reproducibility():
    """Old rows were made with this exact prompt; a silent edit would orphan them."""
    script = _load_script()
    prompt = script._build_augment_prompt("S", "Q?", True, "lookup")
    assert "Generate exactly 3 additional answer options" in prompt
    assert "Each description should be 5-15 words" in prompt
    parsed = script._parse_augment_response('{"additional_options": {"a_b": "x y", "c_d": "z w"}}')
    assert set(parsed) == {"true", "false", "a_b", "c_d"}


def test_resume_logs_old_model_rows_instead_of_mixing_silently(tmp_path, caplog, monkeypatch):
    import asyncio
    import logging
    import urllib.request

    script = _load_script()
    real_sleep = asyncio.sleep

    async def fast_sleep(_seconds):
        await real_sleep(0)

    def no_network(*_a, **_k):
        raise OSError("no network in tests")

    monkeypatch.setattr(script.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setenv("LLM_BASE_URL", "http://gateway.invalid:1")
    fam = {"state": "s", "noul_questions": [{"instructions": "q1", "label": True}, {"instructions": "q2", "label": False}]}
    (tmp_path / "d_families.jsonl").write_text(json.dumps(fam) + "\n")
    old = {"id": "d-0000-0", "family_idx": 0, "nq_idx": 0, "augmented_options_llm": {}, "model": LEGACY_CONFOUNDER_MODEL}
    (tmp_path / "d_llm_confounders.jsonl").write_text(json.dumps(old) + "\n")

    with caplog.at_level(logging.WARNING, logger="generate_llm_confounders"):
        skipped, generated, failed = asyncio.run(
            script._generate_confounders_for_domain("d", tmp_path, "ergo", None, 1, 10)
        )
    assert (skipped, generated, failed) == (1, 0, 1)
    assert any("other models" in r.message and LEGACY_CONFOUNDER_MODEL in r.message for r in caplog.records)
    rows = (tmp_path / "d_llm_confounders.jsonl").read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])["model"] == LEGACY_CONFOUNDER_MODEL
