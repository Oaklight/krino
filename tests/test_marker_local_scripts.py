"""Offline checks for the marker-local extraction/evaluation scripts."""

from __future__ import annotations

import json
from typing import ClassVar

import pytest

torch = pytest.importorskip("torch")


class _FakeReader:
    def __init__(self, hidden=6):
        import types

        self.device = torch.device("cpu")
        self.model = types.SimpleNamespace(dtype=torch.float64)
        self.max_ctx = 100000
        self.hidden_size = hidden
        self.tok = types.SimpleNamespace(pad_token_id=0, eos_token_id=1)
        self.is_hybrid = False

    def enc(self, text):
        digest = __import__("hashlib").sha256(text.encode()).digest()
        return [digest[i] % 97 + 1 for i in range(1 + len(text) % 3)]

    def hidden(self, ids, attention_mask=None, position_ids=None):
        tokens = ids[0].to(torch.float64)
        positions = position_ids[0].to(torch.float64)
        base = torch.stack([tokens, positions, torch.ones_like(tokens)], dim=-1)
        visible = attention_mask[0, 0] == 0
        context = (base.unsqueeze(0) * visible.unsqueeze(-1)).sum(dim=1)
        return torch.cat([base, context], dim=-1).unsqueeze(0)


@pytest.fixture()
def rows(tmp_path):
    items = []
    for index in range(6):
        items.append(
            {
                "id": f"row-{index}",
                "state": f"state {index}",
                "instr": "pick one",
                "texts": [
                    f"{name}-{index}" for name in ("alpha", "beta", "gamma", "delta")
                ],
                "gold": index % 4,
                "split": "train" if index < 4 else "test",
            }
        )
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in items))
    return path


def test_extract_script_writes_p0c_compatible_cache(tmp_path, rows, monkeypatch):
    from model.scripts import marker_local_extract as ex

    reader = _FakeReader()
    monkeypatch.setattr(ex.lp, "Reader", lambda *a, **k: reader)
    out = tmp_path / "cache"
    ex.main_with_args = None  # no accidental CLI
    states, parity = ex.extract(
        "fake",
        [json.loads(l) for l in rows.read_text().splitlines()],
        "cpu",
        "float32",
        2,
        "marker_local",
    )
    written = ex.save_cache(
        states, [json.loads(l) for l in rows.read_text().splitlines()], out
    )
    assert written
    assert (out / "states_train_K4_natural.npz").exists()
    assert (out / "states_test_K4_natural.npz").exists()
    assert len(parity["parity"]) == 2
    assert all(item["exact"] for item in parity["parity"])


def test_candidate_end_control_and_marker_local_are_identical_on_fake():
    from model.scripts import marker_local_extract as ex

    rows = [{"id": "a", "state": "S", "instr": "Q", "texts": ["a", "b"], "gold": 1}]
    reader = _FakeReader()
    import model.scripts.marker_local_extract as ex_mod

    ex_mod.lp.Reader = lambda *a, **k: reader
    local, _ = ex.extract("fake", rows, "cpu", "float32", 0, "marker_local")
    control, _ = ex.extract(
        "fake", rows, "cpu", "float32", 0, "cand_tree_candidate_end"
    )
    assert torch.equal(local["a"][0], control["a"][0])


def test_evaluator_loads_heads_and_scores_all_arms(tmp_path, rows, monkeypatch):
    from model.scripts import marker_local_eval as ev

    reader = _FakeReader()
    monkeypatch.setattr(ev.lp, "Reader", lambda *a, **k: reader)
    hidden = reader.hidden_size
    head_paths = {}
    base_by_kind = {}
    for index, name in enumerate(
        [
            "local_scalar",
            "local_set",
            "candend_scalar",
            "candend_set",
            "p0c_causal_scalar",
            "p0c_causal_set",
            "p0c_isolated_scalar",
            "p0c_isolated_set",
        ]
    ):
        kind = "set" if name.endswith("set") else "scalar"
        torch.manual_seed(0)
        head = ev.SetHead(hidden) if kind == "set" else ev.ScalarHead(hidden)
        if kind in base_by_kind:
            head.load_state_dict(base_by_kind[kind])
        else:
            base_by_kind[kind] = {k: v.clone() for k, v in head.state_dict().items()}
        path = tmp_path / f"{name}.pt"
        torch.save(
            {
                "state_dict": head.state_dict(),
                "head": kind,
                "hidden": hidden,
                "epoch": 1,
                "selection_split": "val",
                "final_split": "test",
            },
            path,
        )
        head_paths[name] = str(path)
    out = tmp_path / "eval.json"
    argv = [
        "--rows",
        str(rows),
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--ks",
        "native,8",
        "--out",
        str(out),
    ]
    for name, path in head_paths.items():
        flag = "--" + name.replace("_", "-")
        argv += [flag, path]
    import sys

    old = sys.argv
    sys.argv = ["marker_local_eval.py", *argv]
    try:
        assert ev.main() == 0
    finally:
        sys.argv = old
    payload = json.loads(out.read_text())
    assert payload["meta"]["n_items"] == 2
    assert set(payload["metrics"]["native"]) >= {
        "local_scalar",
        "local_set",
        "candend_scalar",
        "candend_set",
        "p0c_causal_scalar",
        "p0c_isolated_set",
    }
    # Local and cand-tree candidate-end states are identical, so their logits
    # and predictions must agree exactly on this fake reader.
    for k_spec in ("native", "8"):
        for item in payload["per_item"][k_spec]:
            assert item["local_scalar"] == item["candend_scalar"]
            assert item["local_set"] == item["candend_set"]


def test_shared_prefix_does_not_match_dense_on_shape_changing_fake():
    """Regression guard for the evaluation-parity failure.

    The real-model failure is documented in research/418 and note 419: dense
    extraction matches the training cache on 139/139 test rows, while the
    shared-prefix path matches 0/139 and changes 25/556 predictions.  The
    production guard is the docstring warning on
    ``shared_prefix_candidate_states``; this test pins the intended
    consequence: the evaluator must use the dense functions, never the
    ``fast`` keyword.
    """
    from model.scripts import marker_local_eval as ev
    from model.scripts import marker_local_eval_new as new

    assert "fast" not in ev.states_for.__code__.co_varnames
    source = new.__loader__.get_source(new.__name__)
    assert "fast=True" not in source
    assert "shared_prefix_candidate_states" not in source


def test_latency_score_parity_reports_difference_without_quality_claim():
    from model.scripts.bench_latency_matrix import score_parity

    metrics = score_parity([0.1, 0.4, 0.2], [0.1, 0.3, 0.2])
    assert metrics["compared"]
    assert not metrics["exact_scores"]
    assert metrics["max_abs_score_diff"] == pytest.approx(0.1)
    assert metrics["dense_prediction"] == 1
    assert metrics["shared_prediction"] == 1
    assert metrics["prediction_equal"]
    assert not metrics["quality_claim_allowed"]


def test_latency_score_parity_reports_prediction_flip():
    from model.scripts.bench_latency_matrix import score_parity

    metrics = score_parity([0.1, 0.4], [0.5, 0.3])
    assert not metrics["prediction_equal"]
    assert metrics["dense_prediction"] == 1
    assert metrics["shared_prediction"] == 0
    assert not metrics["quality_claim_allowed"]


def test_latency_score_parity_rejects_nonfinite_scores():
    from model.scripts.bench_latency_matrix import score_parity

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            score_parity([0.1, bad], [0.1, 0.2])


def test_latency_score_parity_uses_canonical_tie_breaking():
    from model.scripts.bench_latency_matrix import score_parity

    metrics = score_parity([0.2, 0.2], [0.2, 0.2])
    assert metrics["dense_prediction"] == 0
    assert metrics["shared_prediction"] == 0
    assert metrics["exact_scores"]


def test_marker_resume_rejects_rows_without_parity_schema():
    from model.scripts.bench_latency_matrix import completed_cell_key

    old = {
        "arm": "marker_local",
        "ctx": 1024,
        "option_tokens": 64,
        "k": 4,
        "status": "ok",
    }
    assert completed_cell_key(old) is None
    current = {
        **old,
        "parity_status": "ok",
        "prediction_parity": {"compared": True},
    }
    assert completed_cell_key(current) == ("marker_local", 1024, 64, 4)
    unavailable = {**old, "parity_status": "window", "parity_error": "too long"}
    assert completed_cell_key(unavailable) is None
    assert (
        completed_cell_key({**current, "prediction_parity": {"compared": False}})
        is None
    )
    assert completed_cell_key({**old, "control": True}) is None
    assert completed_cell_key({**current, "status": "oom"}) is None
    assert completed_cell_key({"meta": True}) is None
    assert completed_cell_key({"meta_end": True}) is None


def _companion_error_cell(monkeypatch, failing_arm):
    from model.evaluation import lmhead_readout as lh
    from model.scripts import bench_latency_matrix as bench

    class Reader:
        vocab: ClassVar[list] = []

    def fake_run_once(reader, arm, inp, check=False):
        if arm == failing_arm and check:
            raise lh.PromptTooLong(f"{arm} companion exceeds context")
        return {
            "scores": [0.1, 0.2],
            "real_tokens": 2,
            "wall_ms": 1.0,
            "tokenize_ms": 0.0,
            "gpu_backbone_ms": 1.0,
            "host_other_ms": 0.0,
            "backbone_calls": 1,
            "sequences": 1,
            "processed_tokens": 2,
            "max_call_tokens": 2,
            "peak_vram_gib": 0.1,
            "stages": None,
        }

    monkeypatch.setattr(bench, "run_once", fake_run_once)
    monkeypatch.setattr(
        bench.lm,
        "build_cell_inputs",
        lambda *a, **k: {"state": "s", "instr": "i", "texts": ["a", "b"]},
    )
    monkeypatch.setattr(bench.lm, "choose_reps", lambda *a: 1)
    monkeypatch.setattr(bench, "split_for", lambda *a: {})
    monkeypatch.setattr(bench, "kernel_ms", lambda *a: None)
    monkeypatch.setattr(bench.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(bench.gc, "collect", lambda: None)
    args = type(
        "Args",
        (),
        {"cell_budget_s": 1, "min_reps": 1, "max_reps": 1, "profile_max_s": 0},
    )()
    return bench.measure_cell(
        Reader(),
        {"arm": "marker_local", "ctx": 8, "option_tokens": 2, "k": 2, "est_tokens": 4},
        args,
    )


def test_marker_parity_companion_error_does_not_fail_primary(monkeypatch):
    row = _companion_error_cell(monkeypatch, "marker_local_dense")
    assert row["status"] == "ok"
    assert row["parity_status"] == "window"
    assert "marker_local_dense companion" in row["parity_error"]
    assert row["n_reps"] == 1


def test_marker_parity_reverse_companion_error_does_not_fail_primary(monkeypatch):
    from model.scripts import bench_latency_matrix as bench

    original = bench.measure_cell

    def dense_primary(reader, spec, args):
        return original(reader, {**spec, "arm": "marker_local_dense"}, args)

    monkeypatch.setattr(bench, "measure_cell", dense_primary)
    row = _companion_error_cell(monkeypatch, "marker_local")
    assert row["arm"] == "marker_local_dense"
    assert row["status"] == "ok"
    assert row["parity_status"] == "window"
    assert "marker_local companion" in row["parity_error"]


def test_final_parity_artifact_binds_current_source_hashes():
    """Keep the final GPU evidence bound to the exact reviewed source."""
    import hashlib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    artifact = json.loads(
        (root / "results/next_prefix_parity/final_production_bf16.json").read_text()
    )
    meta = artifact["meta"]
    expected = {
        "model/evaluation/marker_local.py": meta["marker_local_sha256"],
        "model/scripts/bench_latency_matrix.py": meta["bench_latency_sha256"],
        "model/src/decision_model.py": meta["decision_model_sha256"],
    }
    for relative, recorded in expected.items():
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        assert actual == recorded, relative
