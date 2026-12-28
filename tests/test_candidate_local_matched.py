"""Offline tests for matched candidate-local training and role isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from model.scripts import train_candidate_local_matched as matched  # noqa: E402
from model.training import recipe as recipe_lib  # noqa: E402


@pytest.fixture(autouse=True)
def _registered_test_plan(monkeypatch):
    """Register each small fixture without weakening production pin checks."""
    pins = {
        role: {"sha256": "test-" + role, "rows": 0, "records": 0}
        for role in ("train", "model_selection", "eval", "calibration")
    }
    monkeypatch.setattr(matched, "R5_PLAN_PINS", pins)
    real_load_plan = matched.load_plan

    def register_fixture(path, role):
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
        pins[role] = {
            "sha256": digest,
            "rows": len({record["row_id"] for record in records}),
            "records": len(records),
        }
        return digest

    def load_with_fixture_pin(path, expected_sha256, role, **kwargs):
        digest = register_fixture(path, role)
        if expected_sha256 != digest:
            # Preserve the caller's invalid pin so the production mismatch fires.
            return real_load_plan(path, expected_sha256, role, **kwargs)
        return real_load_plan(path, digest, role, **kwargs)

    monkeypatch.setattr(matched, "load_plan", load_with_fixture_pin)
    monkeypatch.setattr(matched, "register_fixture_plan", register_fixture, raising=False)


def _write_plan(path: Path, role: str, items: list[dict]) -> str:
    records = []
    for item in items:
        q_type = item["q_type"]
        texts = item["texts"]
        if q_type == "noul" and len(texts) == 1:
            text = f"State: {item['state']}\nQuestion: {item['instr']}\nAnswer:"
            records.append(
                {
                    "row_id": item["id"],
                    "source": item.get("source", "synthetic"),
                    "split": role,
                    "q_type": q_type,
                    "text": text,
                    "label": int(item["gold"]),
                    "option_index": 0,
                    "n_options": 1,
                    "option_char_end": None,
                    "polarity": "true" if int(item["gold"]) else "false",
                    "prefix": "",
                    "suffix": text,
                    "answerable": True,
                    "state_key": item.get("state_key", item["id"]),
                    "group": item.get("group", item["id"]),
                }
            )
            continue
        prefix = f"State: {item['state']}\nQuestion: {item['instr']}\n"
        for index, text in enumerate(texts):
            suffix = f"Option: {text}\nDoes this option correctly answer the question? Answer:"
            records.append(
                {
                    "row_id": item["id"],
                    "source": item.get("source", "synthetic"),
                    "split": role,
                    "q_type": q_type,
                    "text": prefix + suffix,
                    "label": int(index == int(item["gold"])),
                    "option_index": index,
                    "n_options": len(texts),
                    "option_char_end": len(prefix) + len("Option: ") + len(text),
                    "polarity": ("true" if index == 0 else "false") if q_type == "noul" else None,
                    "prefix": prefix,
                    "suffix": suffix,
                    "answerable": True,
                    "state_key": item.get("state_key", item["id"]),
                    "group": item.get("group", item["id"]),
                }
            )
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _item(item_id: str, q_type: str = "choice", gold: int = 1, k: int = 4, **kwargs):
    if q_type == "noul":
        gold = 0 if int(gold) == 1 else 1  # canonical option index: true wording first
        texts = ["true wording", "false wording"]
    elif q_type == "score":
        texts = [f"Level {index}: level {index}" for index in range(k)]
    else:
        texts = [f"option {index}" for index in range(k)]
    return {
        "id": item_id,
        "state": f"state {item_id}",
        "instr": "choose",
        "texts": texts,
        "gold": gold,
        "q_type": q_type,
        "source": "synthetic",
        "group": kwargs.get("group", item_id),
        "state_key": kwargs.get("state_key", item_id),
        **kwargs,
    }


def test_plan_hash_role_and_subset_are_fail_closed(tmp_path):
    path = tmp_path / "train.jsonl"
    items = [_item(f"c{i}", gold=i % 4) for i in range(5)] + [
        _item("n0", "noul", gold=1),
        _item("s0", "score", gold=2, k=4),
    ]
    digest = _write_plan(path, "train", items)
    matched.register_fixture_plan(path, "train")
    loaded, report = matched.load_plan(path, digest, "train", per_type=2, subset_seed=42)
    assert len(loaded) == 4
    assert report["rows"] == 7
    assert report["selected_rows"] == 4
    assert report["selected_q_type"] == {"choice": 2, "noul": 1, "score": 1}
    assert report["role"] == "train"
    with pytest.raises(ValueError, match="not the registered R5 artifact"):
        matched.load_plan(path, "0" * 64, "train")
    with pytest.raises(ValueError, match="expected 'model_selection'"):
        matched.load_plan(path, digest, "model_selection")
    with pytest.raises(ValueError, match="full lowercase SHA-256"):
        matched.load_plan(path, digest[:16], "train")


def test_role_disjointness_rejects_group_and_state_overlap():
    train = [_item("a", group="shared")]
    selection = [_item("b", group="shared")]
    with pytest.raises(ValueError, match="protected role overlap"):
        matched.audit_role_disjoint({"train": train, "model_selection": selection})
    selection = [_item("b", state="state a")]
    train[0]["state"] = "State   A"
    with pytest.raises(ValueError, match="protected role overlap"):
        matched.audit_role_disjoint({"train": train, "model_selection": selection})


def test_resize_choice_preserves_gold_when_shrinking_and_growing():
    item = _item("c", gold=3, k=5)
    pool = [f"distractor {i}" for i in range(300)]
    shrunk = matched.resize_choice_item(item, 4, pool, __import__("random").Random(0), "random")
    assert len(shrunk["texts"]) == 4
    assert shrunk["texts"][shrunk["gold"]] == item["texts"][3]
    assert set(shrunk["source_indices"]).issubset(set(range(5)))
    grown = matched.resize_choice_item(item, 32, pool, __import__("random").Random(0), "random")
    assert len(grown["texts"]) == 32
    assert grown["gold"] == 3
    assert grown["texts"][:5] == item["texts"]
    large = matched.resize_choice_item(item, 256, pool, __import__("random").Random(0), "placeholder_lexicographic")
    assert len(large["texts"]) == 256
    assert len(set(large["texts"])) == 256
    with pytest.raises(ValueError, match="distractor pool"):
        matched.resize_choice_item(item, 256, pool[:10], __import__("random").Random(0), "random")


def test_only_choice_is_high_k_and_schedule_is_arm_independent():
    items = [
        _item("c0", gold=1, k=5),
        _item("c1", gold=2, k=4),
        _item("n0", "noul", gold=1),
        _item("s0", "score", gold=2, k=4),
    ]
    items.extend(_item(f"pool{i}", gold=0, k=4) for i in range(12))
    for index, item in enumerate(items[4:], start=4):
        item["texts"] = [f"unique {index} option {j}" for j in range(4)]
    schedule_a, report_a = matched.build_training_schedule(
        items, steps=3, batch_rows=4, n_perm=2, seed=42, choice_ks=(4, 32)
    )
    schedule_b, report_b = matched.build_training_schedule(
        list(reversed(items)), steps=3, batch_rows=4, n_perm=2, seed=42, choice_ks=(4, 32)
    )
    assert report_a["manifest_sha256"] == report_b["manifest_sha256"]
    assert report_a["content_sha256"] == report_b["content_sha256"]
    flat = [item for step in schedule_a for item in step]
    for item in flat:
        if item["q_type"] == "choice":
            assert len(item["texts"]) in (4, 32)
        else:
            assert item["construction"] == "native"
        assert item["texts"][item["gold"]]
        assert len(item["orders"]) == 2
    assert "state" not in json.dumps(report_a["manifest"])
    cells = matched.build_eval_cells(
        items[:4], pool=[f"pool {i}" for i in range(300)], choice_ks=(4, 32, 256), seed=42, distractors="random"
    )
    counts = {}
    for cell in cells:
        counts[cell["q_type"]] = counts.get(cell["q_type"], 0) + 1
        if cell["q_type"] == "choice":
            assert cell["eval_k"] in (4, 32, 256)
        else:
            assert cell["construction"] == "native"
    assert counts == {"choice": 6, "noul": 1, "score": 1}


def test_selection_uses_minimum_macro_nll_and_earliest_tie():
    history = [
        {"step": 6, "metrics": {"macro_nll": 0.8}},
        {"step": 0, "metrics": {"macro_nll": 1.0}},
        {"step": 12, "metrics": {"macro_nll": 0.8}},
    ]
    assert matched.select_best_checkpoint(history)["step"] == 6
    assert matched.select_best_checkpoint(list(reversed(history)))["step"] == 6


def test_checkpoint_config_contains_model_and_adaptation_contract():
    config = {
        "representation": matched.REPRESENTATION,
        "arm": "lora",
        "model_id": "Qwen/Qwen3-0.6B",
        "model_revision": "abc",
        "model_config_sha256": "def",
        "head_initial_sha256": "123",
    }
    assert config["representation"] == "candidate_local_independent_causal_v2"
    assert config["arm"] in matched.ARMS


def test_schedule_content_hash_detects_order_or_text_change():
    items = [_item("c", gold=1)]
    _, first = matched.build_training_schedule(
        items, steps=1, batch_rows=1, n_perm=1, seed=42, choice_ks=None
    )
    changed = [dict(items[0], texts=["option 0", "CHANGED", "option 2", "option 3"])]
    _, second = matched.build_training_schedule(
        changed, steps=1, batch_rows=1, n_perm=1, seed=42, choice_ks=None
    )
    assert first["content_sha256"] != second["content_sha256"]


def test_output_directory_refuses_overwrite(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "existing").write_text("keep")
    with pytest.raises(FileExistsError):
        matched._new_output_dir(out)
    assert (out / "existing").read_text() == "keep"


def test_task_filter_and_public_args_are_json_safe(tmp_path):
    path = tmp_path / "train.jsonl"
    items = [
        _item("c0", gold=1),
        _item("n0", "noul", gold=1),
        _item("s0", "score", gold=1, k=4),
    ]
    digest = _write_plan(path, "train", items)
    loaded, report = matched.load_plan(path, digest, "train", q_types=("choice",))
    assert [item["q_type"] for item in loaded] == ["choice"]
    assert report["q_types"] == ["choice"]
    args = matched.build_parser().parse_args(
        [
            "train", "--arm", "frozen", "--train-plan", str(path),
            "--train-plan-sha256", digest, "--selection-plan", str(path),
            "--selection-plan-sha256", digest, "--outdir", str(tmp_path / "out"),
            "--code-commit", "test", "--q-types", "choice",
        ]
    )
    public = matched._public_args(args)
    assert "func" not in public
    json.dumps(public)


def test_permutation_loss_matches_reference_and_detaches_diagnostics():
    scores = [torch.tensor([[0.2, 1.0, -0.3]], requires_grad=True)]
    scores.append(torch.tensor([[0.4, 0.5, 0.1]], requires_grad=True))
    loss, ce, js = matched.permutation_loss(scores, 1, 0.5)
    logp = [torch.log_softmax(value, -1) for value in scores]
    expected_ce = -torch.stack([value[0, 1] for value in logp]).mean()
    probs = torch.stack([value.exp() for value in logp])
    mean = probs.mean(0)
    expected_js = (probs * (probs.clamp_min(1e-12).log() - mean.clamp_min(1e-12).log())).sum(-1).mean()
    assert torch.allclose(ce, expected_ce)
    assert torch.allclose(js, expected_js)
    assert torch.allclose(loss, expected_ce + 0.5 * expected_js)
    loss.backward()
    assert all(value.grad is not None for value in scores)
    assert isinstance(float(ce.detach()), float)
    assert isinstance(float(js.detach()), float)


def test_registered_plan_rejects_self_hashed_unregistered_artifact(tmp_path, monkeypatch):
    path = tmp_path / "train.jsonl"
    digest = _write_plan(path, "train", [_item("c", gold=1)])
    monkeypatch.setattr(
        matched,
        "R5_PLAN_PINS",
        {"train": {"sha256": "0" * 64, "rows": 1, "records": 4}},
    )
    with pytest.raises(ValueError, match="not the registered R5 artifact"):
        matched.load_plan(path, digest, "train")


def test_noul_fixture_preserves_wording_polarity_and_correctness_label(tmp_path):
    for boolean_gold, option_gold in ((True, 0), (False, 1)):
        path = tmp_path / f"train-{boolean_gold}.jsonl"
        digest = _write_plan(path, "train", [_item("n", "noul", gold=boolean_gold)])
        matched.register_fixture_plan(path, "train")
        loaded, _ = matched.load_plan(path, digest, "train")
        assert loaded[0]["texts"] == ["no", "yes"]
        assert loaded[0]["gold"] == (1 if boolean_gold else 0)
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert [record["polarity"] for record in records] == ["true", "false"]
        assert [record["label"] for record in records] == [int(option_gold == 0), int(option_gold == 1)]


def test_high_k_gold_is_preserved_and_slots_are_not_mechanically_early():
    item = _item("c", gold=3, k=4)
    pool = matched.synthetic_distractor_pool(256)
    slots = []
    for seed in range(32):
        grown = matched.resize_choice_item(
            item, 256, pool, __import__("random").Random(seed), "random", randomize_gold_slot=True
        )
        assert grown["texts"][grown["gold"]] == item["texts"][3]
        assert len(grown["texts"]) == len(set(grown["texts"])) == 256
        assert sorted(i for i in grown["source_indices"] if i >= 0) == list(range(4))
        slots.append(grown["gold"])
    assert len(set(slots)) > 1
    assert max(slots) > 3


def test_roster_gold_slots_are_balanced_and_keep_gold_text():
    items = [_item(f"c{i}", gold=i % 4, k=4) for i in range(8)]
    cells = matched.build_eval_cells(
        items, pool=matched.synthetic_distractor_pool(32), choice_ks=(4, 32), seed=42, distractors="random"
    )
    for k in (4, 32):
        group = [cell for cell in cells if len(cell["texts"]) == k]
        counts = [0] * k
        for cell in group:
            original = items[int(cell["source_id"].split("c")[-1])]
            assert cell["texts"][cell["gold"]] == original["texts"][original["gold"]]
            counts[cell["gold"]] += 1
        assert max(counts) - min(counts) <= 1
        report = group[0]["roster_gold_assignment"][str(k)]
        assert report["balanced_max_difference"] <= 1
        assert report["slot_counts"] == counts


def test_option_overlap_guard_rejects_train_role_import():
    train = [_item("train", gold=0)]
    imported = [_item("eval", gold=0)]
    imported[0]["texts"] = ["unique eval", "option 0"]
    imported[0]["source_indices"] = [-1, -1]
    with pytest.raises(ValueError, match="protected non-role option-text overlap"):
        matched.audit_option_disjoint(train, imported, label="test")
    synthetic = [_item("eval", gold=0)]
    synthetic[0]["texts"] = ["option 0", matched.synthetic_distractor_pool(2)[0]]
    synthetic[0]["source_indices"] = [0, -1]
    report = matched.audit_option_disjoint(train, synthetic, label="test")
    assert report["imported_non_role_options"] == 0


def test_eval_parser_requires_reverse_and_checkpoint_dtype_default():
    parser = matched.build_parser()
    base = [
        "eval", "--checkpoint", "x", "--train-result", "r", "--train-result-sha256", "3" * 64, "--train-plan", "a",
        "--train-plan-sha256", "0" * 64, "--selection-plan", "b",
        "--selection-plan-sha256", "1" * 64, "--eval-plan", "c",
        "--eval-plan-sha256", "2" * 64, "--outdir", "d", "--code-commit", "test",
    ]
    args = parser.parse_args(base + ["--eval-orders", "canonical"])
    assert args.dtype is None
    assert args.eval_pool_provenance == "synthetic_content_free"
    with pytest.raises(ValueError, match="canonical and reverse"):
        matched.validate_eval_orders(args.eval_orders)


def test_train_argument_boundaries_are_enforced():
    parser = matched.build_parser()
    base = [
        "train", "--arm", "frozen", "--train-plan", "a",
        "--train-plan-sha256", "0" * 64, "--selection-plan", "b",
        "--selection-plan-sha256", "1" * 64, "--outdir", "d", "--code-commit", "test",
    ]
    for override, message in [
        (["--eval-every", "0"], "eval_every"),
        (["--max-grad-norm", "0"], "max_grad_norm"),
        (["--max-grad-norm", "-1"], "max_grad_norm"),
        (["--lam", "-0.1"], "lam"),
        (["--max-wall-seconds", "0"], "max_wall_seconds"),
    ]:
        args = parser.parse_args(base + override)
        with pytest.raises(ValueError, match=message):
            matched.validate_train_args(args)


def test_requested_permutations_cannot_exceed_distinct_orders():
    item = _item("n", "noul", gold=1)
    with pytest.raises(ValueError, match="only 2 distinct orders exist"):
        matched.build_training_schedule(
            [item], steps=1, batch_rows=1, n_perm=3, seed=42, choice_ks=None
        )
    schedule, report = matched.build_training_schedule(
        [item], steps=1, batch_rows=1, n_perm=1, seed=42, choice_ks=None
    )
    assert schedule[0][0]["actual_n_perm"] == 1
    assert report["manifest"]["steps_detail"][0][0]["actual_n_perm"] == 1


def test_parity_rejects_vacuous_bf16_and_loose_tolerance(tmp_path):
    path = tmp_path / "train.jsonl"
    digest = _write_plan(path, "train", [_item("c", gold=1)])
    matched.register_fixture_plan(path, "train")
    base = [
        "parity", "--plan", str(path), "--plan-sha256", digest,
        "--role", "train", "--outdir", str(tmp_path / "out"),
    ]
    parser = matched.build_parser()
    args = parser.parse_args(base + ["--items", "0", "--dtype", "float32"])
    with pytest.raises(ValueError, match="at least one item"):
        matched.parity_command(args)
    args = parser.parse_args(base + ["--dtype", "bfloat16"])
    with pytest.raises(ValueError, match="must use float32"):
        matched.parity_command(args)
    args = parser.parse_args(base + ["--dtype", "float32", "--tolerance", "2.0"])
    with pytest.raises(ValueError, match="tolerance"):
        matched.parity_command(args)


def test_safe_checkpoint_loader_rejects_non_tensor_payload(tmp_path, monkeypatch):
    path = tmp_path / "bad.pt"
    torch.save({"format": "krino.candidate_local_tensors/v9", "config": {}}, path)
    real_load = torch.load
    calls = []
    def checking_load(*args, **kwargs):
        calls.append(kwargs.get("weights_only"))
        return real_load(*args, **kwargs)
    monkeypatch.setattr(matched.torch, "load", checking_load)
    with pytest.raises(ValueError, match="unsupported checkpoint schema"):
        matched.load_checkpoint(path, device="cpu")
    assert calls == [True]


def test_eval_default_pool_is_content_free_and_not_train_role():
    cells = matched.build_eval_cells(
        [_item("c", gold=2, k=4)],
        pool=matched.synthetic_distractor_pool(32),
        choice_ks=(32,),
        seed=42,
        distractors="random",
    )
    assert cells[0]["distractor_pool_provenance"] == "synthetic_content_free"
    assert all(
        text.startswith("__synthetic_distractor_")
        for text, source in zip(cells[0]["texts"], cells[0]["source_indices"])
        if source == -1
    )
    assert cells[0]["texts"][cells[0]["gold"]] == "option 2"


def test_train_wall_cap_writes_incomplete_result(tmp_path, monkeypatch):
    train_path = tmp_path / "train.jsonl"
    selection_path = tmp_path / "selection.jsonl"
    train_digest = _write_plan(train_path, "train", [_item("c", gold=1)])
    selection_digest = _write_plan(selection_path, "model_selection", [_item("v", gold=1)])
    matched.register_fixture_plan(train_path, "train")
    matched.register_fixture_plan(selection_path, "model_selection")

    class FakeModel:
        def __init__(self, *args, **kwargs):
            self.head_params = []
            self.backbone_params = []
            self.output_embedding_params = 0
            self.shared_embedding_initial_sha256 = "x"

        def checkpoint_config(self):
            return {"arm": "frozen"}

        def assert_shared_embeddings_unchanged(self):
            return None

        def set_mode(self, train):
            return None

        def scores(self, item, order, grad):
            raise TimeoutError("stop before optimizer")

    monkeypatch.setattr(matched, "CandidateLocalModel", FakeModel)
    monkeypatch.setattr(matched, "build_optimizers", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(matched, "selection_metrics", lambda *a, **k: {"macro_nll": 1.0})
    monkeypatch.setattr(matched, "save_checkpoint", lambda model, path, **kwargs: "abc")
    out = tmp_path / "run"
    args = matched.build_parser().parse_args(
        [
            "train", "--arm", "frozen", "--q-types", "choice",
            "--train-plan", str(train_path), "--train-plan-sha256", train_digest,
            "--selection-plan", str(selection_path), "--selection-plan-sha256", selection_digest,
            "--steps", "1", "--batch-rows", "1", "--n-perm", "1",
            "--outdir", str(out), "--code-commit", "test", "--device", "cpu",
        ]
    )
    rc = matched.train_command(args)
    assert rc == 2
    result = json.loads((out / "train_result.json").read_text())
    assert result["status"] == "incomplete_wall_cap"
    assert result["failure"]["type"] == "TimeoutError"
    assert result["eval_split_used"] is False
    config = json.loads((out / "run_config.json").read_text())
    assert config["status"] == "incomplete_wall_cap"


def test_shared_embedding_mutation_guard_fails():
    class Fake:
        shared_embedding_initial_sha256 = "before"
        shared_embedding_tensors = [torch.tensor([1.0])]
    fake = Fake()
    fake.shared_embedding_initial_sha256 = matched.state_digest(
        {"shared_embedding_0": fake.shared_embedding_tensors[0]}
    )
    fake.assert_shared_embeddings_unchanged = lambda: matched.CandidateLocalModel.assert_shared_embeddings_unchanged(fake)
    fake.assert_shared_embeddings_unchanged()
    fake.shared_embedding_tensors[0].add_(1.0)
    with pytest.raises(RuntimeError, match="changed during the run"):
        fake.assert_shared_embeddings_unchanged()


def _selection_payload(path: Path, step: int, macro_nll: float, arm="frozen", seed=42):
    metrics = {"macro_nll": macro_nll, "per_type": {"choice": {"nll": macro_nll, "n": 1}}, "n": 1}
    payload = {
        "format": "krino.candidate_local_tensors/v9",
        "config": {
            "step": step,
            "implementation_sha256": matched.IMPLEMENTATION_SHA256,
            "representation": matched.REPRESENTATION,
            "arm": arm,
            "seed": seed,
            "model_id": "tiny",
            "model_revision": "tiny",
            "model_config_sha256": "config",
            "model_file_manifest_sha256": "files",
            "model_weight_manifest_sha256": "weights",
            "model_files": [],
            "dtype": "float32",
            "head_initial_sha256": "head",
            "lora": None,
            "train_subset": {"sha256": "train", "role": "train", "q_types": "all", "subset_per_type": None, "subset_seed": 42, "selected_rows": 1, "selected_q_type": {"choice": 1}, "selected_row_ids_sha256": "rows"},
            "selection_subset": {"sha256": "selection", "role": "model_selection", "q_types": "all", "subset_per_type": None, "subset_seed": 42, "selected_rows": 1, "selected_q_type": {"choice": 1}, "selected_row_ids_sha256": "rows"},
            "schedule_manifest_sha256": "manifest",
            "schedule_content_sha256": "content",
            "shared_embedding_initial_sha256": "shared",
        },
        "selection_metrics": metrics,
    }
    torch.save(payload, path)
    return metrics


def _identity_config(step=0, arm="frozen", seed=42):
    return {
        "step": step,
        "implementation_sha256": matched.IMPLEMENTATION_SHA256,
        "representation": matched.REPRESENTATION,
        "arm": arm,
        "seed": seed,
        "model_id": "tiny",
        "model_revision": "tiny",
        "model_config_sha256": "config",
        "model_file_manifest_sha256": "files",
        "model_weight_manifest_sha256": "weights",
        "model_files": [],
        "dtype": "float32",
        "head_initial_sha256": "head",
        "lora": None,
        "train_plan_sha256": "train",
        "selection_plan_sha256": "selection",
        "train_subset": {"sha256": "train", "role": "train", "q_types": "all", "subset_per_type": None, "subset_seed": 42, "selected_rows": 1, "selected_q_type": {"choice": 1}, "selected_row_ids_sha256": "rows"},
        "selection_subset": {"sha256": "selection", "role": "model_selection", "q_types": "all", "subset_per_type": None, "subset_seed": 42, "selected_rows": 1, "selected_q_type": {"choice": 1}, "selected_row_ids_sha256": "rows"},
        "schedule_manifest_sha256": "manifest",
        "schedule_content_sha256": "content",
        "shared_embedding_initial_sha256": "shared",
        "shared_embedding_final_sha256": "shared",
    }


def _result_model(arm="frozen", seed=42):
    config = _identity_config(arm=arm, seed=seed)
    return {
        key: config[key]
        for key in (
            "model_id",
            "model_revision",
            "model_config_sha256",
            "model_file_manifest_sha256",
            "model_weight_manifest_sha256",
            "model_files",
            "dtype",
            "head_initial_sha256",
        )
    }


def _result_hash(result):
    result = {key: value for key, value in result.items() if key != "train_result_sha256"}
    result["train_result_sha256"] = matched.canonical_digest(result)
    return result


def test_selected_checkpoint_binding_rejects_nonbest_and_schedule_mismatch(tmp_path):
    checkpoint = tmp_path / "step_000001.pt"
    metrics = _selection_payload(checkpoint, 1, 1.0)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    config = _identity_config(step=1)
    history = [{"path": str(checkpoint), "sha256": digest, "step": 1, "metrics": metrics}]
    # Contiguous history must start at zero; add a real step-zero payload.
    zero = tmp_path / "step_000000.pt"
    zero_metrics = _selection_payload(zero, 0, 2.0)
    zero_digest = hashlib.sha256(zero.read_bytes()).hexdigest()
    history.insert(0, {"path": str(zero), "sha256": zero_digest, "step": 0, "metrics": zero_metrics})
    result = {
        "status": "completed",
        "implementation_sha256": matched.IMPLEMENTATION_SHA256,
        "arm": "frozen",
        "seed": 42,
        "selection_history": history,
        "selected_checkpoint": {"path": str(checkpoint), "sha256": digest, "step": 1},
        "run_config": {
            "arm": "frozen",
            "seed": 42,
            "train_plan": {"sha256": "train"},
            "selection_plan": {"sha256": "selection"},
        },
        "args": {"steps": 1, "eval_every": 1},
        "model": _result_model(),
        "train_plan": {"sha256": "train", "role": "train", "q_types": "all", "subset_per_type": None, "subset_seed": 42, "selected_rows": 1, "selected_q_type": {"choice": 1}, "selected_row_ids_sha256": "rows"},
        "selection_plan": {"sha256": "selection", "role": "model_selection", "q_types": "all", "subset_per_type": None, "subset_seed": 42, "selected_rows": 1, "selected_q_type": {"choice": 1}, "selected_row_ids_sha256": "rows"},
        "actual_exposure": {
            "steps": 1,
            "schedule_manifest_sha256": "manifest",
            "schedule_content_sha256": "content",
        },
    }
    result = _result_hash(result)
    result_path = tmp_path / "train_result.json"
    result_path.write_text(json.dumps(result))
    result_digest = hashlib.sha256(result_path.read_bytes()).hexdigest()
    assert matched.validate_selected_checkpoint(checkpoint, result_path, result_digest, config)["status"] == "completed"
    other = tmp_path / "step_000002.pt"
    other.write_bytes(b"other")
    with pytest.raises(ValueError, match="not the recomputed val-selected best checkpoint"):
        matched.validate_selected_checkpoint(other, result_path, result_digest, config)
    bad_config = dict(config, schedule_content_sha256="different")
    with pytest.raises(ValueError, match="run identity mismatch"):
        matched.validate_selected_checkpoint(checkpoint, result_path, result_digest, bad_config)
    result["status"] = "failed"
    result = _result_hash(result)
    result_path.write_text(json.dumps(result))
    result_digest = hashlib.sha256(result_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="completed training result"):
        matched.validate_selected_checkpoint(checkpoint, result_path, result_digest, config)


def test_selection_history_rejects_nonfinite_duplicates_and_metric_mismatch(tmp_path):
    zero = tmp_path / "step_000000.pt"
    one = tmp_path / "step_000001.pt"
    zero_metrics = _selection_payload(zero, 0, 2.0)
    one_metrics = _selection_payload(one, 1, 1.0)
    records = [
        {"path": str(zero), "sha256": hashlib.sha256(zero.read_bytes()).hexdigest(), "step": 0, "metrics": zero_metrics},
        {"path": str(one), "sha256": hashlib.sha256(one.read_bytes()).hexdigest(), "step": 1, "metrics": one_metrics},
    ]
    assert len(matched.validate_selection_history(records)) == 2
    for bad in (float("nan"), float("inf"), float("-inf")):
        altered = [dict(records[0]), dict(records[1])]
        altered[1]["metrics"] = dict(one_metrics, macro_nll=bad)
        with pytest.raises(ValueError, match="non-finite"):
            matched.validate_selection_history(altered)
    with pytest.raises(ValueError, match="duplicate steps"):
        matched.validate_selection_history([records[0], records[0]])
    altered = [dict(records[0]), dict(records[1])]
    altered[1]["metrics"] = dict(one_metrics, macro_nll=123.0)
    with pytest.raises(ValueError, match="differs from checkpoint payload"):
        matched.validate_selection_history(altered)
    altered = [dict(records[0]), dict(records[1])]
    altered[1]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        matched.validate_selection_history(altered)
    with pytest.raises(ValueError, match="start at step zero"):
        matched.validate_selection_history(records[1:])


def test_train_result_hash_and_arm_identity_are_enforced(tmp_path):
    checkpoint = tmp_path / "step_000000.pt"
    metrics = _selection_payload(checkpoint, 0, 1.0, arm="full", seed=43)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    config = _identity_config(step=0, arm="full", seed=43)
    result = {
        "status": "completed", "implementation_sha256": matched.IMPLEMENTATION_SHA256,
        "arm": "frozen", "seed": 42,
        "selection_history": [{"path": str(checkpoint), "sha256": digest, "step": 0, "metrics": metrics}],
        "selected_checkpoint": {"path": str(checkpoint), "sha256": digest, "step": 0},
        "run_config": {"arm": "frozen", "seed": 42, "train_plan": {"sha256": "train"}, "selection_plan": {"sha256": "selection"}},
        "model": _result_model(arm="frozen", seed=42),
        "args": {"steps": 0, "eval_every": 1},
        "actual_exposure": {"steps": 0, "schedule_manifest_sha256": "manifest", "schedule_content_sha256": "content"},
    }
    result = _result_hash(result)
    path = tmp_path / "train_result.json"
    path.write_text(json.dumps(result))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="arm differs"):
        matched.validate_selected_checkpoint(checkpoint, path, digest, config)
    with pytest.raises(ValueError, match="file hash mismatch"):
        matched.validate_selected_checkpoint(checkpoint, path, "0" * 64, config)


def test_wall_cap_uses_real_monotonic_clock(tmp_path, monkeypatch):
    train_path = tmp_path / "train.jsonl"
    selection_path = tmp_path / "selection.jsonl"
    train_digest = _write_plan(train_path, "train", [_item("c", gold=1)])
    selection_digest = _write_plan(selection_path, "model_selection", [_item("v", gold=1)])
    matched.register_fixture_plan(train_path, "train")
    matched.register_fixture_plan(selection_path, "model_selection")

    class FakeModel:
        def __init__(self, *args, **kwargs):
            self.head_params = []
            self.backbone_params = []
            self.output_embedding_params = 0
            self.shared_embedding_initial_sha256 = "x"

        def checkpoint_config(self):
            return {"arm": "frozen"}

        def assert_shared_embeddings_unchanged(self):
            return None

        def set_mode(self, train):
            return None

        def scores(self, item, order, grad):
            value = torch.tensor([0.0, 1.0], requires_grad=True)
            return value, {"tokens": 2}

    class FakePrimordial:
        pass

    monkeypatch.setattr(matched, "CandidateLocalModel", FakeModel)
    monkeypatch.setattr(matched, "build_optimizers", lambda *a, **k: ({"head": torch.optim.AdamW([torch.nn.Parameter(torch.tensor(1.0))])}, {}))
    monkeypatch.setattr(matched, "selection_metrics", lambda *a, **k: {"macro_nll": 1.0})
    monkeypatch.setattr(matched, "save_checkpoint", lambda model, path, **kwargs: "abc")
    monkeypatch.setattr(matched, "optimizer_step", lambda *a, **k: 1.0)
    # Keep time at zero until the real wall-cap comparison, then advance.
    real_monotonic = matched.time.monotonic
    calls = {"n": 0}
    def controlled_clock():
        calls["n"] += 1
        # train start, step start, record elapsed, post-step cap, then result.
        return 2.0 if calls["n"] >= 4 else 0.0
    monkeypatch.setattr(matched.time, "monotonic", controlled_clock)
    out = tmp_path / "run"
    args = matched.build_parser().parse_args(
        [
            "train", "--arm", "frozen", "--q-types", "choice",
            "--train-plan", str(train_path), "--train-plan-sha256", train_digest,
            "--selection-plan", str(selection_path), "--selection-plan-sha256", selection_digest,
            "--steps", "1", "--batch-rows", "1", "--n-perm", "1", "--eval-every", "1",
            "--max-wall-seconds", "1", "--outdir", str(out), "--code-commit", "test", "--device", "cpu",
        ]
    )
    rc = matched.train_command(args)
    assert rc == 2
    result = json.loads((out / "train_result.json").read_text())
    assert result["status"] == "incomplete_wall_cap"
    assert "wall cap 1" in result["failure"]["message"]


def test_nonfinite_optimizer_arguments_are_rejected():
    parser = matched.build_parser()
    base = [
        "train", "--arm", "frozen", "--train-plan", "a",
        "--train-plan-sha256", "0" * 64, "--selection-plan", "b",
        "--selection-plan-sha256", "1" * 64, "--outdir", "d", "--code-commit", "test",
    ]
    for flag in ("--head-lr", "--backbone-lr", "--weight-decay"):
        for value in ("nan", "inf", "-inf"):
            args = parser.parse_args(base + [f"{flag}={value}"])
            with pytest.raises(ValueError, match="finite"):
                matched.validate_train_args(args)


def test_native_and_shrunk_k4_are_balanced_when_requested():
    for natural, target in ((4, 4), (5, 4)):
        items = [_item(f"c{i}", gold=natural - 1, k=natural) for i in range(8)]
        cells = matched.build_eval_cells(
            items, pool=matched.synthetic_distractor_pool(target), choice_ks=(target,), seed=42, distractors="random"
        )
        counts = [0] * target
        for cell in cells:
            source = items[int(cell["source_id"].split("c")[-1])]
            assert cell["texts"][cell["gold"]] == source["texts"][natural - 1]
            counts[cell["gold"]] += 1
        assert max(counts) - min(counts) <= 1


def test_model_file_manifest_hashes_weights_and_detects_change(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    weights = snapshot / "model.safetensors"
    weights.write_bytes(b"weights")
    manifest = matched.model_file_manifest(snapshot)
    assert manifest["weight_files"][0]["path"] == "model.safetensors"
    assert manifest["weight_manifest_sha256"]
    weights.write_bytes(b"changed")
    changed = matched.model_file_manifest(snapshot)
    assert changed["weight_manifest_sha256"] != manifest["weight_manifest_sha256"]


def test_parity_case_requires_prediction_identity(monkeypatch):
    class FakeHead:
        def __call__(self, states, valid):
            # Dense and independent paths receive different values below.
            return states[..., 0]

    class FakeModel:
        device = torch.device("cpu")
        head = FakeHead()

        def candidate_states(self, item, order, grad=False):
            # Canonical independent states favour candidate 1; reverse path is remapped.
            values = torch.tensor([[0.0], [2.0]])
            return values, {"tokens": 2}

    class FakeReader:
        pass

    # Dense reference favours candidate 0, independent favours candidate 1.
    monkeypatch.setattr(
        matched.ml,
        "candidate_states",
        lambda lp, reader, layout: torch.tensor([[2.0], [0.0]]),
    )
    item = {"id": "x", "q_type": "choice", "state": "S", "instr": "Q", "texts": ["a", "b"], "gold": 0}
    row = matched._parity_case(FakeModel(), FakeReader(), item, 1e-3)
    assert row["status"] == "FAIL"
    assert row["prediction_identity"] is False
    assert row["dense_prediction"] != row["independent_prediction"]


def test_expected_selection_steps_matches_eval_every():
    result = {
        "actual_exposure": {"steps": 12},
        "args": {"steps": 12, "eval_every": 6},
    }
    assert matched.expected_selection_steps(result) == [0, 6, 12]
    result["actual_exposure"]["steps"] = 7
    assert matched.expected_selection_steps(result) == [0, 6, 7]
    result["args"]["eval_every"] = 0
    with pytest.raises(ValueError, match="invalid steps/eval_every"):
        matched.expected_selection_steps(result)


def test_subset_identity_rejects_changed_population():
    subset = {
        "sha256": "plan", "role": "train", "q_types": ["choice"],
        "subset_per_type": 32, "subset_seed": 42, "selected_rows": 32,
        "selected_q_type": {"choice": 32}, "selected_row_ids_sha256": "ids",
    }
    config = {"train_subset": subset, "selection_subset": dict(subset, role="model_selection")}
    result = {"train_plan": subset, "selection_plan": dict(subset, role="model_selection")}
    matched.validate_subset_identity(config, result, subset, dict(subset, role="model_selection"))
    changed = dict(subset, selected_row_ids_sha256="different")
    with pytest.raises(ValueError, match="selected_row_ids_sha256"):
        matched.validate_subset_identity(config, result, changed, dict(subset, role="model_selection"))
    with pytest.raises(ValueError, match="subset_per_type"):
        matched.validate_subset_identity(config, result, dict(subset, subset_per_type=64), dict(subset, role="model_selection"))


def test_actual_train_result_schema_is_consumable(tmp_path, monkeypatch):
    train_path = tmp_path / "train.jsonl"
    selection_path = tmp_path / "selection.jsonl"
    train_digest = _write_plan(train_path, "train", [_item("c", gold=1)])
    selection_digest = _write_plan(selection_path, "model_selection", [_item("v", gold=1)])
    matched.register_fixture_plan(train_path, "train")
    matched.register_fixture_plan(selection_path, "model_selection")

    class TinyModel:
        def __init__(self, arm, model_id, device, dtype, seed, **kwargs):
            self.arm = arm
            self.seed = seed
            self.head_params = [torch.nn.Parameter(torch.tensor(0.0))]
            self.backbone_params = []
            self.trainable = self.head_params
            self.output_embedding_params = 0
            self.shared_embedding_tensors = []
            self.shared_embedding_params = set()
            self.shared_embedding_initial_sha256 = matched.state_digest({})
            self.dtype_name = dtype

        def checkpoint_config(self):
            return {
                "schema": matched.CHECKPOINT_SCHEMA,
                "implementation_sha256": matched.IMPLEMENTATION_SHA256,
                "representation": matched.REPRESENTATION,
                "arm": self.arm,
                "seed": self.seed,
                "dtype": self.dtype_name,
                "model_id": "tiny",
                "model_revision": "tiny",
                "model_config_sha256": "config",
                "model_file_manifest_sha256": "files",
                "model_weight_manifest_sha256": "weights",
                "model_files": [],
                "head_initial_sha256": "head",
                "lora": None,
                "train_subset": {"sha256": "train"},
                "selection_subset": {"sha256": "selection"},
                "schedule_manifest_sha256": "manifest",
                "schedule_content_sha256": "content",
                "shared_embedding_initial_sha256": self.shared_embedding_initial_sha256,
            }

        def assert_shared_embeddings_unchanged(self):
            return None

        def set_mode(self, train):
            return None

        def scores(self, item, order, grad):
            value = torch.tensor([0.0, 1.0], requires_grad=grad)
            return value, {"tokens": 2}

        def adaptation_state(self):
            return {}

        def load_adaptation_state(self, state):
            return None

        @property
        def head(self):
            return self

        def state_dict(self):
            return {"weight": self.head_params[0]}

        def load_state_dict(self, state, strict=True):
            return None

    monkeypatch.setattr(matched, "CandidateLocalModel", TinyModel)
    monkeypatch.setattr(matched, "resolve_model_snapshot", lambda model_id: (tmp_path, "tiny"))
    monkeypatch.setattr(matched, "model_file_manifest", lambda snapshot: {"manifest_sha256": "files", "weight_manifest_sha256": "weights", "files": []})
    out = tmp_path / "run"
    args = matched.build_parser().parse_args(
        [
            "train", "--arm", "frozen", "--q-types", "choice",
            "--train-plan", str(train_path), "--train-plan-sha256", train_digest,
            "--selection-plan", str(selection_path), "--selection-plan-sha256", selection_digest,
            "--train-per-type", "1", "--selection-per-type", "1",
            "--steps", "2", "--batch-rows", "1", "--n-perm", "1", "--eval-every", "1",
            "--outdir", str(out), "--code-commit", "test", "--device", "cpu",
        ]
    )
    assert matched.train_command(args) == 0
    result_path = out / "train_result.json"
    result = json.loads(result_path.read_text())
    assert result["status"] == "completed"
    assert "run_config" not in result  # successful producer uses top-level schema
    checkpoint = Path(result["selected_checkpoint"]["path"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    result_digest = hashlib.sha256(result_path.read_bytes()).hexdigest()
    validated = matched.validate_selected_checkpoint(
        checkpoint, result_path, result_digest, payload["config"]
    )
    assert validated["arm"] == "frozen"
    matched.validate_subset_identity(
        payload["config"], result, result["train_plan"], result["selection_plan"]
    )


def test_selection_history_rejects_mixed_run_identity(tmp_path):
    zero = tmp_path / "step_000000.pt"
    one = tmp_path / "step_000001.pt"
    zero_metrics = _selection_payload(zero, 0, 2.0, arm="frozen", seed=42)
    one_metrics = _selection_payload(one, 1, 1.0, arm="full", seed=43)
    records = [
        {"path": str(zero), "sha256": hashlib.sha256(zero.read_bytes()).hexdigest(), "step": 0, "metrics": zero_metrics},
        {"path": str(one), "sha256": hashlib.sha256(one.read_bytes()).hexdigest(), "step": 1, "metrics": one_metrics},
    ]
    identity = matched.checkpoint_run_identity(torch.load(zero, weights_only=True)["config"])
    with pytest.raises(ValueError, match="run identity mismatch"):
        matched.validate_selection_history(records, expected_identity=identity)
    # Same identity is accepted.
    one_metrics = _selection_payload(one, 1, 1.0, arm="frozen", seed=42)
    records[1]["metrics"] = one_metrics
    records[1]["sha256"] = hashlib.sha256(one.read_bytes()).hexdigest()
    assert len(matched.validate_selection_history(records, expected_identity=identity)) == 2


def test_memory_command_fails_closed_on_nonfinite_loss(tmp_path, monkeypatch):
    class FakeModel:
        def __init__(self, *args, **kwargs):
            self.shared_embedding_tensors = []

        def checkpoint_config(self):
            return {"arm": "frozen"}

        def set_mode(self, train):
            return None

        def scores(self, item, order, grad):
            return torch.tensor([float("nan"), 1.0], requires_grad=True), {"tokens": 2, "candidate_forwards": 1}

        def assert_shared_embeddings_unchanged(self):
            return None

    monkeypatch.setattr(matched, "CandidateLocalModel", FakeModel)
    monkeypatch.setattr(matched, "build_optimizers", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(matched.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(matched.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(matched.torch.cuda, "max_memory_allocated", lambda: 0)
    args = matched.build_parser().parse_args(
        ["memory", "--arm", "frozen", "--outdir", str(tmp_path / "memory"), "--device", "cuda:0"]
    )
    assert matched.memory_command(args) == 2
    result = json.loads((tmp_path / "memory" / "memory.json").read_text())
    assert result["status"] == "FAIL"
    assert result["failure"]["type"] == "FloatingPointError"


def test_memory_gate_uses_configured_accumulation_contract():
    import inspect
    source = inspect.getsource(matched.memory_command) + inspect.getsource(matched._run_memory_batch)
    assert "args.batch_rows" in source
    assert "args.n_perm" in source
    assert "args.lam" in source
    assert "(loss / len(items)).backward()" in source
    assert "permutation_loss(score_list, int(item[\"gold\"]), args.lam)" in source
    assert "optimizer_step(model, optimizers, args.max_grad_norm)" in source
    assert "memory_smoke_schedule(args)" in source


def test_mixed_memory_schedule_has_multiple_tasks_and_k_shapes():
    args = matched.build_parser().parse_args(
        ["memory", "--arm", "full", "--outdir", "unused", "--smoke-k", "256", "--batch-rows", "4", "--n-perm", "2", "--lam", "0.5", "--steps", "1", "--eval-every", "1"]
    )
    items = matched.memory_smoke_schedule(args)
    assert len(items) == 4
    assert {item["q_type"] for item in items} == {"noul", "choice", "score"}
    assert len({len(item["texts"]) for item in items}) >= 3
    assert all(len(item["orders"]) == 2 for item in items if len(item["texts"]) > 2)
    assert all(len(item["orders"]) == 2 for item in items)


def test_recipe_is_recorded_in_train_config_and_stage_events(tmp_path, monkeypatch):
    """End-to-end recipe resolution through the train command."""

    train_path = tmp_path / "train.jsonl"
    selection_path = tmp_path / "selection.jsonl"
    train_digest = _write_plan(train_path, "train", [_item("c", gold=1)])
    selection_digest = _write_plan(
        selection_path, "model_selection", [_item("v", gold=1)]
    )
    matched.register_fixture_plan(train_path, "train")
    matched.register_fixture_plan(selection_path, "model_selection")

    class TinyModel:
        def __init__(self, arm, model_id, device, dtype, seed, **kwargs):
            self.arm = arm
            self.seed = seed
            self.head_params = [torch.nn.Parameter(torch.tensor(0.0))]
            self.backbone_params = [torch.nn.Parameter(torch.tensor(0.5))]
            self.trainable = self.head_params + self.backbone_params
            self.output_embedding_params = 0
            self.shared_embedding_tensors = []
            self.shared_embedding_params = set()
            self.shared_embedding_initial_sha256 = matched.state_digest({})
            self.dtype_name = dtype
            self.backbone = type("Backbone", (), {"layers": []})()

        def checkpoint_config(self):
            return {
                "schema": matched.CHECKPOINT_SCHEMA,
                "implementation_sha256": matched.IMPLEMENTATION_SHA256,
                "representation": matched.REPRESENTATION,
                "arm": self.arm,
                "seed": self.seed,
                "dtype": self.dtype_name,
                "model_id": "tiny",
                "model_revision": "tiny",
                "model_config_sha256": "config",
                "model_file_manifest_sha256": "files",
                "model_weight_manifest_sha256": "weights",
                "model_files": [],
                "head_initial_sha256": "head",
                "lora": None,
                "train_subset": {"sha256": "train"},
                "selection_subset": {"sha256": "selection"},
                "schedule_manifest_sha256": "manifest",
                "schedule_content_sha256": "content",
                "shared_embedding_initial_sha256": self.shared_embedding_initial_sha256,
            }

        def assert_shared_embeddings_unchanged(self):
            return None

        def set_mode(self, train):
            return None

        def scores(self, item, order, grad):
            value = torch.tensor([0.0, 1.0], requires_grad=grad)
            return value, {"tokens": 2}

        def adaptation_state(self):
            return {}

        def load_adaptation_state(self, state):
            return None

        @property
        def head(self):
            return self

        def state_dict(self):
            return {"weight": self.head_params[0]}

        def load_state_dict(self, state, strict=True):
            return None

    monkeypatch.setattr(matched, "CandidateLocalModel", TinyModel)
    monkeypatch.setattr(
        matched, "resolve_model_snapshot", lambda model_id: (tmp_path, "tiny")
    )
    monkeypatch.setattr(
        matched,
        "model_file_manifest",
        lambda snapshot: {
            "manifest_sha256": "files",
            "weight_manifest_sha256": "weights",
            "files": [],
        },
    )
    out = tmp_path / "run"
    argv = [
        "train", "--arm", "lora", "--q-types", "choice",
        "--recipe", recipe_lib.RECIPE_NAME_DIRECT_JOINT,
        "--train-plan", str(train_path),
        "--train-plan-sha256", train_digest,
        "--selection-plan", str(selection_path),
        "--selection-plan-sha256", selection_digest,
        "--train-per-type", "1", "--selection-per-type", "1",
        "--steps", "2", "--eval-every", "1",
        "--outdir", str(out), "--code-commit", "test", "--device", "cpu",
    ]
    args = matched.build_parser().parse_args(argv)
    args._recipe_explicit_fields = matched.explicit_recipe_fields(argv)
    assert matched.train_command(args) == 0
    result = json.loads((out / "train_result.json").read_text())
    assert result["status"] == "completed"
    assert result["recipe"]["name"] == recipe_lib.RECIPE_NAME_DIRECT_JOINT
    assert result["gradient_accumulation"]["effective_batch_rows"] == 32
    assert result["stage_plan"] == [{"start_step": 1, "backbone": "all"}]
    assert result["stage_events"][0]["stage_index"] == 0
    assert result["args"]["backbone_lr"] == 3e-6
    log = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert log[0]["stage_index"] == 0
    assert log[0]["microbatches"] == 8


