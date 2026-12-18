"""R1-R3 matrix tests: split gate, permutation, arms, losses, training, checkpoint. CPU, stub backbone."""

from __future__ import annotations

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from data.decision_v1 import DecisionV1Item
from data.decision_v1_collate import (
    DEFAULT_CEND_TOKEN,
    DEFAULT_DECIDE_TOKEN,
    collate_decision_v1,
)
from data.decision_v1_split import (
    STATUS_SMOKE,
    STATUS_UNVERIFIED,
    SplitGateError,
    build_fixture,
    build_split_manifest,
    build_whitelist_split,
    check_split_integrity,
    gate_eval_data,
    gold_index,
    hash_split,
    load_clean_whitelist,
    load_items_pinned,
    permute_item,
    with_teacher_target,
)
from model.src.joint_variants import (
    ARMS,
    JointVariantModel,
    MarkerEmbedding,
    build_arm_model,
    trainable_summary,
)
from model.training.decision_v1_losses import soft_distribution_loss, soft_kl_loss
from model.training.joint_r1r3 import (
    Budget,
    LoraConfig,
    _row_order,
    evaluate,
    load_checkpoint,
    run_arm,
    save_checkpoint,
    train,
    verify_batch_alignment,
)
from tests._decision_v1_stub import StubTokenizer


class _Out:
    def __init__(self, h):
        self.last_hidden_state = h


class TinyBackbone(nn.Module):
    """Embedding + two attention-like q/k/v/o linears per 'layer' so LoRA targets exist."""

    def __init__(self, vocab=64, hidden=8, layers=3):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList(
            nn.ModuleDict(
                {
                    "self_attn": nn.ModuleDict(
                        {k: nn.Linear(hidden, hidden) for k in ("q_proj", "k_proj", "v_proj", "o_proj")}
                    )
                }
            )
            for _ in range(layers)
        )
        self.forwards = 0

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, emb):
        self.embed_tokens = emb

    def forward(self, input_ids, attention_mask=None):
        self.forwards += 1
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            a = layer["self_attn"]
            counts = torch.arange(1, h.shape[1] + 1, device=h.device).view(1, -1, 1)
            past = torch.cumsum(h, dim=1) / counts  # causal mix: position t sees only 0..t
            h = h + a["o_proj"](torch.tanh(a["q_proj"](h) + a["k_proj"](past) + a["v_proj"](h)))
        return _Out(h)


def _tok():
    t = StubTokenizer()
    t.add_special_tokens({"additional_special_tokens": [DEFAULT_CEND_TOKEN, DEFAULT_DECIDE_TOKEN]})
    return t


def _ids(tok):
    return [
        tok.convert_tokens_to_ids(DEFAULT_CEND_TOKEN),
        tok.convert_tokens_to_ids(DEFAULT_DECIDE_TOKEN),
    ]


def _model(arm="r2", seed=7, train_markers=True):
    tok = _tok()
    torch.manual_seed(1234)  # the stand-in for "same pretrained weights" in every _model() call
    bb = TinyBackbone()
    m = build_arm_model(
        ARMS[arm],
        bb,
        8,
        _ids(tok),
        seed=seed,
        lora={
            "targets": ["q_proj", "v_proj"],
            "rank": 2,
            "alpha": 4,
            "last_n_layers": 2,
        },
        train_markers=train_markers,
    )
    return m, tok


# ---- split / gate ----------------------------------------------------------


def test_fixture_is_deterministic_and_has_gold_and_teacher():
    a, b = build_fixture(20, seed=1), build_fixture(20, seed=1)
    assert [i.to_dict() for i in a] == [i.to_dict() for i in b]
    for it in a:
        assert it.id.startswith("fx-")
        assert abs(sum(it.metadata["teacher_probs"]) - 1) < 1e-9
        assert 0 <= gold_index(it) < len(it.candidates)


def test_hash_split_is_order_independent_and_disjoint():
    items = build_fixture(60, seed=2)
    tr1, va1 = hash_split(items, 0.25, "s")
    tr2, va2 = hash_split(list(reversed(items)), 0.25, "s")
    assert [i.id for i in tr1] == [i.id for i in tr2] and [i.id for i in va1] == [i.id for i in va2]
    assert va1 and tr1 and check_split_integrity(tr1, va1)["shared_ids"] == 0
    assert hash_split(items, 0.25, "other")[1] != va1


def test_integrity_rejects_shared_content_under_different_ids():
    a = DecisionV1Item(
        id="a",
        context="Same  text",
        candidates=["x", "y"],
        target={"type": "hard_choice", "index": 0},
    )
    b = DecisionV1Item(
        id="b",
        context="same text",
        candidates=["y", "x"],
        target={"type": "hard_choice", "index": 1},
    )
    with pytest.raises(SplitGateError):
        check_split_integrity([a], [b])


def test_smoke_status_rejects_non_fixture_ids():
    real = DecisionV1Item(
        id="real-1",
        context="c1",
        candidates=["x", "y"],
        target={"type": "hard_choice", "index": 0},
    )
    real2 = DecisionV1Item(
        id="real-2",
        context="c2",
        candidates=["x", "y"],
        target={"type": "hard_choice", "index": 0},
    )
    with pytest.raises(SplitGateError):
        build_split_manifest(
            [real],
            [real2],
            status=STATUS_SMOKE,
            salt="s",
            val_fraction=0.5,
            source_sha256={},
        )


def _manifest(train, val, status):
    return build_split_manifest(train, val, status=status, salt="s", val_fraction=0.2, source_sha256={})


def test_gate_blocks_unverified_data_without_whitelist_and_never_trusts_fixture():
    real_tr = [
        DecisionV1Item(
            id="r1",
            context="c1",
            candidates=["x", "y"],
            target={"type": "hard_choice", "index": 0},
        )
    ]
    real_va = [
        DecisionV1Item(
            id="r2",
            context="c2",
            candidates=["x", "y"],
            target={"type": "hard_choice", "index": 0},
        )
    ]
    g = gate_eval_data(_manifest(real_tr, real_va, STATUS_UNVERIFIED), real_tr, real_va, None)
    assert not g.scored_eval_allowed and not g.comparative_conclusions_allowed
    fx_tr, fx_va = hash_split(build_fixture(40, seed=3), 0.25, "s")
    g = gate_eval_data(_manifest(fx_tr, fx_va, STATUS_SMOKE), fx_tr, fx_va, None)
    assert g.scored_eval_allowed and not g.comparative_conclusions_allowed


def test_gate_with_whitelist_requires_val_inside_and_train_outside(tmp_path):
    tr = [
        DecisionV1Item(
            id="r1",
            context="c1",
            candidates=["x", "y"],
            target={"type": "hard_choice", "index": 0},
        )
    ]
    va = [
        DecisionV1Item(
            id="r2",
            context="c2",
            candidates=["x", "y"],
            target={"type": "hard_choice", "index": 0},
        )
    ]
    m = _manifest(tr, va, STATUS_UNVERIFIED)
    wl = tmp_path / "wl.json"
    wl.write_text(json.dumps({"ids": ["r2"]}))
    g = gate_eval_data(m, tr, va, load_clean_whitelist(str(wl)))
    assert g.scored_eval_allowed and not g.comparative_conclusions_allowed  # bare list: unverified
    assert g.whitelist_sha256
    wl.write_text("r1\nr2\n")
    with pytest.raises(SplitGateError):  # train id leaked into the whitelist
        gate_eval_data(m, tr, va, load_clean_whitelist(str(wl)))
    wl.write_text("r9\n")
    with pytest.raises(SplitGateError):  # val id not whitelisted
        gate_eval_data(m, tr, va, load_clean_whitelist(str(wl)))


def test_pinned_loader_rejects_wrong_digest(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps(build_fixture(1, 0)[0].to_dict()) + "\n")
    items, digest = load_items_pinned(str(p))
    assert len(items) == 1
    assert load_items_pinned(str(p), digest)[1] == digest
    with pytest.raises(SplitGateError):
        load_items_pinned(str(p), "0" * 64)


# ---- permutation / order ---------------------------------------------------


def test_permute_item_moves_gold_and_teacher_together():
    it = build_fixture(1, 5, min_candidates=4, max_candidates=4)[0]
    perm = [2, 0, 3, 1]
    p = permute_item(it, perm)
    assert p.candidates[gold_index(p)] == it.candidates[gold_index(it)]
    for j, old in enumerate(perm):
        assert p.metadata["teacher_probs"][j] == it.metadata["teacher_probs"][old]
    with pytest.raises(ValueError):
        permute_item(it, [0, 0, 1, 2])


def test_with_teacher_target_is_soft_and_sums_to_one():
    it = build_fixture(1, 6)[0]
    v = with_teacher_target(it)
    assert v.target["type"] == "soft_distribution" and abs(sum(v.target["probs"]) - 1) < 1e-9


def test_batch_alignment_check_passes_and_catches_corruption():
    tok = _tok()
    cend, decide = _ids(tok)
    items = build_fixture(4, 1)
    batch = collate_decision_v1(items, tok)
    verify_batch_alignment(batch, cend, decide)
    batch.candidate_positions[0, 0] += 1
    with pytest.raises(AssertionError):
        verify_batch_alignment(batch, cend, decide)


def test_row_order_is_shared_across_arms_and_covers_epochs():
    a = _row_order(10, 6, 4, seed=1)
    assert a == _row_order(10, 6, 4, seed=1) and a != _row_order(10, 6, 4, seed=2)
    assert sorted(sum(a, [])[:10]) == list(range(10))


# ---- losses ----------------------------------------------------------------


def test_soft_kl_matches_soft_ce_minus_entropy_with_padding_and_zeros():
    logits = torch.tensor([[1.0, 0.5, float("-inf")], [0.2, 0.1, 0.3]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    p = torch.tensor([[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
    kl = soft_kl_loss(logits, p, mask)
    ent = -(torch.where(p > 0, p * p.clamp_min(1e-12).log(), torch.zeros_like(p))).sum(-1).mean()
    assert torch.isclose(kl, soft_distribution_loss(logits, p, mask) - ent, atol=1e-6)
    kl.backward()
    assert torch.isfinite(logits.grad).all()
    perfect = torch.log(torch.tensor([[0.2, 0.3, 0.5]]))
    assert soft_kl_loss(perfect, torch.tensor([[0.2, 0.3, 0.5]]), torch.ones(1, 3, dtype=torch.bool)).abs() < 1e-6


# ---- arms ------------------------------------------------------------------


def test_arm_axes_and_trainable_sets():
    s = {a: trainable_summary(_model(a)[0]) for a in ARMS}
    assert s["r1"]["lora"] == 0 and s["r2"]["lora"] == 0 and s["r2_kl"]["lora"] == 0 and s["r3"]["lora"] > 0
    assert s["r1"]["head"] == 8 + 1  # Linear(H,1)
    assert s["r2"]["head"] == s["r3"]["head"] == s["r2_kl"]["head"] > s["r1"]["head"]
    assert all(v["marker"] == 2 * 8 for v in s.values())  # only the two marker rows train
    assert all(v["other"] == 0 for v in s.values())


def test_frozen_arms_leave_backbone_weights_untouched_after_a_step():
    m, tok = _model("r2")
    before = {n: p.clone() for n, p in m.backbone.named_parameters() if not p.requires_grad}
    batch = collate_decision_v1(build_fixture(4, 1), tok)
    out = m(
        batch.input_ids,
        batch.attention_mask,
        batch.candidate_positions,
        batch.candidate_mask,
        batch.decision_positions,
    )
    out["cand_logits"].masked_fill(~batch.candidate_mask, 0).sum().backward()
    assert all(p.grad is None for p in m.backbone.parameters() if not p.requires_grad)
    assert before and all(torch.equal(before[n], p) for n, p in m.backbone.named_parameters() if n in before)
    assert m.backbone.embed_tokens.marker_rows.grad is not None


def test_same_seed_gives_same_head_init_across_r2_r3_r2kl_but_not_seeds():
    h = lambda a, s: _model(a, seed=s)[0].candidate_head.state_dict()  # noqa: E731
    a, b, c = h("r2", 1), h("r3", 1), h("r2_kl", 1)
    assert all(torch.equal(a[k], b[k]) and torch.equal(a[k], c[k]) for k in a)
    assert not torch.equal(h("r2", 2)["net.0.weight"], a["net.0.weight"])


def test_marker_embedding_only_replaces_marker_rows():
    base = nn.Embedding(10, 4)
    me = MarkerEmbedding(base, [7, 8])
    ids = torch.tensor([[1, 7, 8, 2]])
    with torch.no_grad():
        me.marker_rows.add_(1.0)
    out = me(ids)
    assert torch.equal(out[0, 0], base(ids)[0, 0]) and torch.equal(out[0, 3], base(ids)[0, 3])
    assert torch.allclose(out[0, 1], base.weight[7] + 1) and torch.allclose(out[0, 2], base.weight[8] + 1)


def test_single_forward_per_batch_and_probs_sum_to_one():
    m, tok = _model("r3")
    batch = collate_decision_v1(build_fixture(5, 1), tok)
    out = m(
        batch.input_ids,
        batch.attention_mask,
        batch.candidate_positions,
        batch.candidate_mask,
        batch.decision_positions,
    )
    assert m.backbone.forwards == 1
    assert torch.allclose(out["cand_probs"].sum(-1), torch.ones(5))
    assert bool((out["cand_probs"][~batch.candidate_mask] == 0).all())


def test_arms_can_fit_a_tiny_training_set(tmp_path):
    """Held-fixed eval NLL on the training rows must drop clearly (not just batch-to-batch noise).

    Uses a lexical cue every head type can read from the candidate's own state:
    the gold candidate is always the one spelled "good".
    """
    items = []
    for i in range(16):
        n = 2 + i % 3
        gold = (i * 7) % n
        cands = ["bad"] * n
        cands[gold] = "good"
        cands = [c + "x" * (j + 1) if c == "bad" else c for j, c in enumerate(cands)]
        items.append(
            DecisionV1Item(
                id=f"t{i}",
                context=f"row {i}",
                candidates=cands,
                target={"type": "hard_choice", "index": gold},
                metadata={"teacher_probs": [0.9 if j == gold else 0.1 / (n - 1) for j in range(n)]},
            )
        )
    ids = tuple(_ids(_tok()))
    for arm in ("r1", "r2", "r3", "r2_kl"):
        m, tok = _model(arm)
        before = evaluate(m, items, tok, ids, Budget(max_length=256), "cpu")["nll"]
        run_arm_on(m, arm, tok, items, tmp_path / arm, steps=150)
        after = evaluate(m, items, tok, ids, Budget(max_length=256), "cpu")["nll"]
        assert after < 0.8 * before, (arm, before, after)


def run_arm_on(model, arm, tok, items, out_dir, steps):
    from model.training.joint_r1r3 import train

    out_dir.mkdir(parents=True, exist_ok=True)
    budget = Budget(
        steps=steps,
        batch_size=8,
        max_length=256,
        lr_head=3e-2,
        lr_marker=3e-2,
        lr_lora=1e-2,
    )
    return {
        "train": train(
            model,
            ARMS[arm],
            items,
            tok,
            tuple(_ids(tok)),
            budget,
            "cpu",
            str(out_dir / "log.jsonl"),
        )
    }


def test_evaluate_reports_order_checks_and_ranges():
    m, tok = _model("r2")
    items = build_fixture(12, seed=9)
    res = evaluate(m, items, tok, tuple(_ids(tok)), Budget(max_length=256), "cpu")
    assert 0 <= res["accuracy"] <= 1 and res["nll"] > 0 and 0 <= res["ece_10bin"] <= 1
    assert sum(d["n"] for d in res["by_type"].values()) == 12  # fixture items carry no corpus_type -> one "all" bucket
    assert [r["id"] for r in res["per_item"]] == [i.id for i in items]
    assert all(abs(sum(r["probs"]) - 1) < 1e-4 for r in res["per_item"])
    for k in ("reversed", "shuffled"):
        o = res["order"][k]
        assert 0 <= o["argmax_flip_rate"] <= 1 and 0 <= o["mean_total_variation"] <= 1


def test_order_check_is_zero_for_a_permutation_invariant_scorer():
    """A backbone whose CEND state ignores position gives zero flips: the metric has no false positives."""

    class PositionFree(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64, 8)

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, attention_mask=None):
            # hidden at a [CEND] depends on the preceding token only (the candidate's last char), not on position.
            prev = torch.roll(input_ids, 1, dims=1)
            return _Out(self.emb(prev))

    tok = _tok()
    torch.manual_seed(0)
    m = JointVariantModel(PositionFree(), 8, "linear")
    items = build_fixture(20, seed=11)
    res = evaluate(m, items, tok, tuple(_ids(tok)), Budget(max_length=256), "cpu")
    assert res["order"]["reversed"]["argmax_flip_rate"] == 0.0
    assert res["order"]["reversed"]["mean_total_variation"] < 1e-6


def test_checkpoint_roundtrip_reproduces_predictions(tmp_path):
    m, tok = _model("r3", seed=3)
    items = build_fixture(6, seed=2)
    run_arm_on(m, "r3", tok, items, tmp_path, steps=3)
    batch = collate_decision_v1(items, tok)
    args = (
        batch.input_ids,
        batch.attention_mask,
        batch.candidate_positions,
        batch.candidate_mask,
        batch.decision_positions,
    )
    m.eval()
    ref = m(*args)["cand_probs"]
    path = str(tmp_path / "c.pt")
    sha = save_checkpoint(m, path, {"arm": "r3"})
    fresh, _ = _model("r3", seed=3)
    fresh.eval()
    assert not torch.allclose(fresh(*args)["cand_probs"], ref, atol=1e-4)
    load_checkpoint(fresh, path)
    assert torch.allclose(fresh(*args)["cand_probs"], ref, atol=1e-6) and len(sha) == 64
    other, _ = _model("r2", seed=3)
    with pytest.raises(ValueError):  # r2 has no LoRA tensors: wrong arm must not load silently
        load_checkpoint(other, path)


def test_run_arm_writes_provenance_and_respects_gate(tmp_path):
    items = build_fixture(20, seed=5)
    train_items, val_items = hash_split(items, 0.3, "s")
    manifest = _manifest(train_items, val_items, STATUS_SMOKE)
    tok = _tok()
    for allowed in (True, False):
        gate = gate_eval_data(manifest, train_items, val_items, None).to_dict()
        gate["scored_eval_allowed"] = allowed
        res = run_arm(
            "r2",
            backbone=TinyBackbone(),
            tokenizer=tok,
            marker_ids=_ids(tok),
            backbone_info={"hidden_size": 8, "model_name": "tiny"},
            train_items=train_items,
            val_items=val_items,
            budget=Budget(steps=2, batch_size=4, max_length=256),
            lora=LoraConfig(targets=["q_proj"], rank=2, alpha=4, last_n_layers=1),
            train_markers=True,
            out_dir=str(tmp_path / str(allowed)),
            device="cpu",
            data_provenance={"manifest": manifest},
            gate=gate,
            repo_root=".",
        )
        assert (res["metrics"] is not None) == allowed
        assert (tmp_path / str(allowed) / "eval_predictions.jsonl").exists() == allowed
        if allowed:
            assert "per_item" not in res["metrics"] and len(res["metrics"]["predictions_sha256"]) == 64
        assert res["gate"]["comparative_conclusions_allowed"] is False
        for f in ("config.json", "train_log.jsonl", "checkpoint.pt", "result.json"):
            assert (tmp_path / str(allowed) / f).exists()
        assert {"git_head", "git_dirty", "torch"} <= set(res["provenance"])


# ---- summary gate ----------------------------------------------------------


def _fake_result(arm, allowed, wl="w", budget_steps=10):
    return {
        "gate": {
            "comparative_conclusions_allowed": allowed, "reason": "r", "whitelist_sha256": wl,
            "scope": "exploratory_clean_subset", "whitelist": {"set_name": "s", "val_rows": 3, "cluster_disjoint_from_training": True},
        },
        "data": {"manifest": {"x": 1}},
        "config": {"budget": {"steps": budget_steps}, "train_markers": True, "trainable": {"total_trainable": 5}},
        "train": {"first_loss": 1.0, "last_loss": 0.5},
        "checkpoint_sha256": "a" * 64,
        "metrics": {
            "accuracy": 0.5, "chance_corrected_accuracy": 0.2, "nll": 1.0, "ece_10bin": 0.1,
            "order_averaged_accuracy": 0.5, "order": {"reversed": {"argmax_flip_rate": 0.1}},
        },
    }  # fmt: skip


def test_summary_withholds_comparison_unless_all_arms_clean_and_matched():
    from model.scripts.summarize_joint_r1r3 import comparison_blockers, render

    clean = {a: _fake_result(a, True) for a in ("r1", "r2")}
    assert comparison_blockers(clean) == [] and "acc " in render(clean)
    smoke = {a: _fake_result(a, False) for a in ("r1", "r2")}
    assert "WITHHELD" in render(smoke) and "ece10" not in render(smoke)
    mixed = {
        "r1": _fake_result("r1", True),
        "r2": _fake_result("r2", True, budget_steps=11),
    }
    assert any("budgets" in b for b in comparison_blockers(mixed))
    other_wl = {"r1": _fake_result("r1", True), "r2": _fake_result("r2", True, wl="z")}
    assert any("whitelists" in b for b in comparison_blockers(other_wl))


# ---- verified v1 whitelist (exploratory) -------------------------------------


def _write_v1(tmp_path, ids, *, cluster_disjoint=True, gz=False, tamper=None, name="wl.json"):
    import gzip as _gz

    entry = {
        "rows": len(ids) + 2,
        "clean_rows": len(ids),
        "clean_ids": sorted(ids),
        "clean_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
    }
    if tamper:
        entry.update(tamper)
    payload = {
        "schema": "krino-clean-eval-whitelist/v1",
        "status": "exploratory",
        "use": "Exploratory clean-subset evaluation only.",
        "cluster_disjoint_from_training": cluster_disjoint,
        "gate_verdict_of_source_run": "FAIL",
        "gate_near_dup_basis": "exact_char5_jaccard",
        "sets": {"setA": entry},
    }
    raw = json.dumps(payload).encode()
    path = tmp_path / (name + (".gz" if gz else ""))
    path.write_bytes(_gz.compress(raw) if gz else raw)
    return str(path), hashlib.sha256(raw).hexdigest()


def _mk(i):
    return DecisionV1Item(id=i, context=f"ctx {i}", candidates=["x", "y"], target={"type": "hard_choice", "index": 0})


def test_v1_whitelist_loads_gz_verifies_and_gives_exploratory_scope(tmp_path):
    path, digest = _write_v1(tmp_path, ["e1", "e2", "e3"], gz=True)
    wl = load_clean_whitelist(path, set_name="setA", expect_sha256=digest)
    assert wl.ids == {"e1", "e2", "e3"} and wl.sha256 == digest and wl.meta["cluster_disjoint_from_training"]
    train, val, info = build_whitelist_split(
        [_mk("t1"), _mk("t2")], [_mk("e1"), _mk("e2"), _mk("e3"), _mk("eflag")], wl
    )
    assert [i.id for i in val] == ["e1", "e2", "e3"] and info["eval_rows_dropped"] == 1
    g = gate_eval_data(_manifest(train, val, STATUS_UNVERIFIED), train, val, wl)
    assert g.comparative_conclusions_allowed and g.scope == "exploratory_clean_subset"
    assert g.to_dict()["whitelist"]["source_gate_verdict"] == "FAIL" and "P2" in g.reason


def test_v1_whitelist_rejects_bad_pin_digest_count_set_and_cluster_requirement(tmp_path):
    path, digest = _write_v1(tmp_path, ["e1", "e2"])
    with pytest.raises(SplitGateError):
        load_clean_whitelist(path, set_name="setA", expect_sha256="0" * 64)
    with pytest.raises(SplitGateError):
        load_clean_whitelist(path, set_name="nope", expect_sha256=digest)
    with pytest.raises(SplitGateError):
        load_clean_whitelist(path, expect_sha256=digest)  # a set must be named
    bad, d2 = _write_v1(tmp_path, ["e1", "e2"], tamper={"clean_ids_sha256": "0" * 64}, name="b.json")
    with pytest.raises(SplitGateError):
        load_clean_whitelist(bad, set_name="setA", expect_sha256=d2)
    bad, d3 = _write_v1(tmp_path, ["e1", "e2"], tamper={"clean_rows": 5}, name="c.json")
    with pytest.raises(SplitGateError):
        load_clean_whitelist(bad, set_name="setA", expect_sha256=d3)
    dup, d4 = _write_v1(tmp_path, ["e1", "e2"], tamper={"clean_ids": ["e1", "e1"], "clean_rows": 2}, name="d.json")
    with pytest.raises(SplitGateError):
        load_clean_whitelist(dup, set_name="setA", expect_sha256=d4)
    row, d5 = _write_v1(tmp_path, ["e1", "e2"], cluster_disjoint=False, name="r.json")
    assert load_clean_whitelist(row, set_name="setA").meta["cluster_disjoint_from_training"] is False
    with pytest.raises(SplitGateError):
        load_clean_whitelist(row, set_name="setA", require_cluster_disjoint=True)


def test_whitelist_split_refuses_train_pool_overlapping_whole_eval_file(tmp_path):
    path, _ = _write_v1(tmp_path, ["e1"])
    wl = load_clean_whitelist(path, set_name="setA")
    with pytest.raises(SplitGateError):  # a flagged, non-whitelisted eval row sits in the train pool
        build_whitelist_split([_mk("t1"), _mk("eflag")], [_mk("e1"), _mk("eflag")], wl)


def test_summary_banner_labels_exploratory_scope_and_blocks_mixed_scopes():
    from model.scripts.summarize_joint_r1r3 import comparison_blockers, render

    clean = {a: _fake_result(a, True) for a in ("r1", "r2")}
    text = render(clean)
    assert "EXPLORATORY_CLEAN_SUBSET" in text and "not a formal P2 result" in text
    other = {"r1": _fake_result("r1", True), "r2": _fake_result("r2", True)}
    other["r2"]["gate"]["whitelist"]["set_name"] = "different"
    assert any("scopes or eval sets" in b for b in comparison_blockers(other))


# --- exploratory-run additions: per-type metrics, saved predictions, paired differences, token-fit filter


def test_paired_accuracy_diff_counts_discordant_items_and_checks_alignment():
    from model.scripts.summarize_joint_r1r3 import paired_accuracy_diff

    def rows(correct):
        return [{"id": f"i{k}", "gold": 0, "probs": [0.9, 0.1] if ok else [0.1, 0.9]} for k, ok in enumerate(correct)]

    a = rows([True, True, True, False])
    b = rows([True, False, False, False])
    p = paired_accuracy_diff(a, b, resamples=200)
    assert p["diff"] == pytest.approx(0.5) and p["a_only_correct"] == 2 and p["b_only_correct"] == 0
    assert p["ci95"][0] <= p["diff"] <= p["ci95"][1]
    assert paired_accuracy_diff(a, a)["diff"] == 0.0
    with pytest.raises(ValueError, match="same items"):
        paired_accuracy_diff(a, list(reversed(b)))


def test_subset_report_uses_only_whitelisted_saved_predictions(tmp_path):
    from model.scripts.summarize_joint_r1r3 import subset_report

    ids = ["a", "b", "c", "d"]
    for arm, ok in (("r1", [1, 0, 0, 0]), ("r2", [1, 1, 1, 0])):
        d = tmp_path / "run" / arm
        d.mkdir(parents=True)
        with open(d / "eval_predictions.jsonl", "w") as f:
            for i, o in zip(ids, ok):
                f.write(json.dumps({"id": i, "gold": 0, "probs": [0.8, 0.2] if o else [0.2, 0.8]}) + "\n")
    wl, sha = _write_v1(tmp_path, ["b", "c", "zzz"], name="sub.json")
    out = subset_report(str(tmp_path / "run"), {"r1": {}, "r2": {}}, wl, sha, "setA")
    assert "2 of 4 evaluated rows" in out and "1 whitelist ids were not evaluated" in out
    assert "r2 - r1: +1.0000" in out  # on {b, c} r2 is right twice, r1 never


# --- H4 control: candidate-order-shuffled training


def test_shuffled_train_items_follow_gold_and_teacher_and_are_deterministic():
    from model.training.joint_r1r3 import shuffled_train_items

    base = []
    for k in range(40):
        it = DecisionV1Item(
            f"s{k}", "ctx", [f"cand{j}" for j in range(5)], {"type": "hard_choice", "index": k % 5},
            metadata={"teacher_probs": [0.1, 0.2, 0.3, 0.1, 0.3]},
        )  # fmt: skip
        base.append(it)
    a = shuffled_train_items(base, seed=1, step=0)
    assert [i.candidates for i in a] == [i.candidates for i in shuffled_train_items(base, seed=1, step=0)]
    assert [i.candidates for i in a] != [i.candidates for i in shuffled_train_items(base, seed=1, step=1)]
    assert sum(i.candidates != o.candidates for i, o in zip(a, base)) > 20  # most items really move
    for o, n in zip(base, a):
        assert n.candidates[n.target["index"]] == o.candidates[o.target["index"]]  # the gold text is unchanged
        gold_text = o.candidates[o.target["index"]]
        assert n.metadata["teacher_probs"][n.candidates.index(gold_text)] == o.metadata["teacher_probs"][o.candidates.index(gold_text)]


def test_training_with_shuffle_changes_what_the_model_sees_but_not_the_row_order(tmp_path):
    items = build_fixture(24, seed=3)
    seen = {}
    for flag in (False, True):
        m, tok = _model("r2")
        b = Budget(steps=3, batch_size=4, max_length=256, seed=5, shuffle_train_candidates=flag, lr_head=1e-2)
        train(m, ARMS["r2"], items, tok, tuple(_ids(tok)), b, "cpu", str(tmp_path / f"{flag}.jsonl"))
        seen[flag] = [json.loads(line) for line in open(tmp_path / f"{flag}.jsonl")]
    assert [r["rows"] for r in seen[False]] == [r["rows"] for r in seen[True]]  # same row order
    assert [r["loss"] for r in seen[False]] != [r["loss"] for r in seen[True]]  # different inputs
