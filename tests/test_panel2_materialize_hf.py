"""Torch-free checks for the panel-2 HF materialisation request and manifest."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from model.scripts import panel2_materialize_hf as mat

ROOT = Path(__file__).resolve().parents[1]


def test_parse_targets_dedupes_and_drops_empty():
    assert mat.parse_targets("q_proj, v_proj,q_proj, ,o_proj") == (
        "q_proj", "v_proj", "o_proj",
    )
    assert mat.parse_targets("") == ()


def test_valid_lora_request_has_no_errors(tmp_path):
    out = tmp_path / "trainer_out"
    out.mkdir()
    (out / "lora.pt").write_bytes(b"adapter")
    errors = mat.validate_request(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        trainer_output=out,
        kind="lora",
        output=tmp_path / "merged",
    )
    assert errors == []


def test_valid_full_ft_request_checks_weights_file(tmp_path):
    out = tmp_path / "trainer_out"
    out.mkdir()
    (out / "weights.pt").write_bytes(b"weights")
    errors = mat.validate_request(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        trainer_output=out,
        kind="full_ft",
        output=tmp_path / "merged",
    )
    assert errors == []
    errors = mat.validate_request(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        trainer_output=out,
        kind="lora",
        output=tmp_path / "merged",
    )
    assert any("lora.pt" in error for error in errors)


def test_request_refuses_missing_checkpoint_empty_file_and_overwrite(tmp_path):
    out = tmp_path / "trainer_out"
    out.mkdir()
    errors = mat.validate_request(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        trainer_output=out,
        kind="full_ft",
        output=tmp_path / "merged",
    )
    assert any("weights.pt" in error for error in errors)

    (out / "lora.pt").write_bytes(b"")
    errors = mat.validate_request(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        trainer_output=out,
        kind="lora",
        output=tmp_path / "merged",
    )
    assert any("empty" in error for error in errors)

    (out / "lora.pt").write_bytes(b"adapter")
    existing = tmp_path / "merged"
    existing.mkdir()
    errors = mat.validate_request(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        trainer_output=out,
        kind="lora",
        output=existing,
    )
    assert any("refusing to overwrite" in error for error in errors)


def test_request_refuses_bad_kind_and_lora_hyperparameters(tmp_path):
    out = tmp_path / "trainer_out"
    out.mkdir()
    (out / "lora.pt").write_bytes(b"adapter")
    bad_kind = mat.validate_request(
        base_model="",
        trainer_output=out,
        kind="other",
        output=tmp_path / "merged",
    )
    text = " | ".join(bad_kind)
    assert "base_model" in text
    assert "kind must be" in text
    bad_lora = mat.validate_request(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        trainer_output=out,
        kind="lora",
        output=tmp_path / "merged",
        lora_rank=0,
        lora_alpha=0,
        lora_layers=0,
        lora_targets=" , ",
    )
    text = " | ".join(bad_lora)
    assert "lora_rank" in text
    assert "lora_alpha" in text
    assert "lora_layers" in text
    assert "lora_targets" in text


def test_build_manifest_records_hashes_and_verification():
    manifest = mat.build_manifest(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        kind="lora",
        checkpoint_name="lora.pt",
        checkpoint_sha256="a" * 64,
        checkpoint_bytes=123,
        output_name="merged",
        merged_layers=96,
        probe_max_abs_diff=0.001,
        tolerance=0.05,
        lora={"rank": 16, "alpha": 32, "layers": 8, "targets": ["q_proj"]},
        code_commit="deadbeef",
        created_utc="2026-12-18T00:00:00+00:00",
    )
    assert manifest["schema_version"] == 1
    assert manifest["verified"] is True
    assert manifest["merged_layers"] == 96
    assert manifest["checkpoint_sha256"] == "a" * 64
    json.dumps(manifest)  # serialisable

    failed = mat.build_manifest(
        base_model="Qwen/Qwen3-Reranker-0.6B",
        kind="full_ft",
        checkpoint_name="weights.pt",
        checkpoint_sha256="b" * 64,
        checkpoint_bytes=4,
        output_name="merged",
        merged_layers=None,
        probe_max_abs_diff=0.2,
        tolerance=0.05,
        lora=None,
        code_commit="deadbeef",
    )
    assert failed["verified"] is False


def test_cli_fails_before_importing_torch_on_invalid_request(tmp_path, capsys):
    out = tmp_path / "missing"
    code = mat.main([
        "--base-model", "Qwen/Qwen3-Reranker-0.6B",
        "--trainer-output", str(out),
        "--kind", "lora",
        "--output", str(tmp_path / "merged"),
    ])
    assert code == 2
    assert "trainer output is not a directory" in capsys.readouterr().err


def test_direct_script_invocation_imports_repo_modules(tmp_path):
    """Running the script by path from another cwd must reach model modules."""
    pytest.importorskip("torch")
    trainer = tmp_path / "trainer"
    trainer.mkdir()
    (trainer / "lora.pt").write_bytes(b"not-a-real-state-dict")
    env = {
        "PATH": "/usr/bin:/bin",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "model/scripts/panel2_materialize_hf.py"),
            "--base-model", "missing-model",
            "--base-snapshot", str(tmp_path / "missing-snapshot"),
            "--trainer-output", str(trainer),
            "--kind", "lora",
            "--output", str(tmp_path / "merged"),
            "--device", "cpu",
        ],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode != 0
    assert "No module named 'model" not in result.stderr
    assert "ModuleNotFoundError" not in result.stderr
