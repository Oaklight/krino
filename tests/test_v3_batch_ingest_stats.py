"""Ingest fail-closed behaviour and the paired item-and-seed bootstrap."""

from __future__ import annotations

import json

import pytest

from model.evaluation.v3_batch.common import IngestError, SealedDataError, V3BatchError
from model.evaluation.v3_batch.ingest import parse_predictions, parse_run_records
from model.evaluation.v3_batch.stats import paired_bootstrap
from tests.v3_batch_fixtures import prediction_rows


def lines(rows):
    return [json.dumps(r) for r in rows]


def good_rows():
    return prediction_rows(
        "B0",
        0,
        acc={"choice": 0.5, "noul": 0.5, "score": 0.5, "tool_api": 0.5},
        n_items=10,
        n_tool=5,
    )


@pytest.mark.parametrize(
    "split",
    [
        "protected_eval",
        "heldout",
        "test",
        "official",
        "sealed",
        "train",
        "",
        None,
        "mystery",
    ],
)
def test_any_non_dev_split_refuses_the_whole_file(split):
    rows = good_rows()
    rows[3]["split"] = split
    with pytest.raises(SealedDataError, match="nothing ingested"):
        parse_predictions(lines(rows))


def test_dev_spelling_is_accepted():
    rows = good_rows()
    for r in rows:
        r["split"] = "dev"
    assert parse_predictions(lines(rows)).runs


def test_sealed_id_list_is_enforced():
    with pytest.raises(SealedDataError, match="sealed id list"):
        parse_predictions(lines(good_rows()), forbidden_ids=frozenset({"choice-3"}))


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda r: r.update(probs=[0.5, 0.2, 0.2, 0.2]), "not 1"),
        (lambda r: r.update(probs=[-0.1, 0.5, 0.3, 0.3]), "non-negative"),
        (lambda r: r.update(keys=["a", "b"]), "align"),
        (lambda r: r.update(label="zzz"), "does not map"),
        (lambda r: r.update(task="tool"), "not in"),
        (lambda r: r.update(capability="mystery"), "capability"),
        (lambda r: r.update(seed="0"), "seed"),
    ],
)
def test_malformed_rows_are_refused(mutate, needle):
    rows = good_rows()
    target = next(
        r for r in rows if r["task"] == "choice" and r["perm_id"] == "identity"
    )
    mutate(target)
    with pytest.raises(IngestError, match=needle):
        parse_predictions(lines(rows))


def test_duplicates_and_item_drift_are_refused():
    rows = good_rows()
    with pytest.raises(IngestError, match="duplicate"):
        parse_predictions(lines(rows + [rows[0]]))
    drift = [dict(rows[0], arm_id="B1-replace", capability="tool_api")]
    with pytest.raises(IngestError, match="changes task or capability"):
        parse_predictions(lines(rows + drift))


def test_run_records_reject_duplicates_and_garbage():
    rec = {
        "arm_id": "B0",
        "seed": 0,
        "tokens_seen": 1,
        "optimizer_steps": 1,
        "gpu_seconds": 1.0,
        "manifest_sha256": "x",
    }
    assert parse_run_records([json.dumps(rec)])
    with pytest.raises(IngestError, match="duplicate"):
        parse_run_records([json.dumps(rec)] * 2)
    with pytest.raises(IngestError, match="bad run record"):
        parse_run_records([json.dumps({"arm_id": "B0"})])


def series(values_by_seed):
    return {s: {"t": (list(v), None)} for s, v in values_by_seed.items()}


def test_bootstrap_is_deterministic_and_brackets_the_point():
    arm = series(
        {
            0: [1.0] * 30 + [0.0] * 10,
            1: [1.0] * 28 + [0.0] * 12,
            2: [1.0] * 29 + [0.0] * 11,
        }
    )
    ctl = series(
        {
            0: [1.0] * 20 + [0.0] * 20,
            1: [1.0] * 21 + [0.0] * 19,
            2: [1.0] * 19 + [0.0] * 21,
        }
    )
    a = paired_bootstrap(arm, ctl, "mean", scale=100, n_boot=400, seed=3)
    b = paired_bootstrap(arm, ctl, "mean", scale=100, n_boot=400, seed=3)
    assert a == b
    assert a.low <= a.delta <= a.high
    assert a.delta == pytest.approx(22.5)
    assert set(a.per_seed_deltas) == {0, 1, 2}


def test_identical_arms_give_a_zero_interval():
    s = series({0: [1.0, 0.0] * 10, 1: [1.0, 0.0] * 10})
    iv = paired_bootstrap(s, s, "mean", n_boot=200)
    assert iv.delta == iv.low == iv.high == 0.0


def test_seed_variance_widens_the_interval():
    base = [1.0] * 20 + [0.0] * 20
    stable = series({s: base for s in range(3)})
    noisy = series({0: [1.0] * 30 + [0.0] * 10, 1: base, 2: [1.0] * 10 + [0.0] * 30})
    ctl = series({s: base for s in range(3)})
    narrow = paired_bootstrap(stable, ctl, "mean", n_boot=500, seed=1)
    wide = paired_bootstrap(noisy, ctl, "mean", n_boot=500, seed=1)
    assert (wide.high - wide.low) > (narrow.high - narrow.low) == 0.0


def test_ece_kind_runs_and_mismatched_inputs_raise():
    conf = [0.9, 0.8, 0.7, 0.6] * 5
    s_a = {0: {"t": (conf, [1.0, 1.0, 0.0, 0.0] * 5)}}
    s_b = {0: {"t": (conf, [1.0, 0.0, 1.0, 0.0] * 5)}}
    assert paired_bootstrap(s_a, s_b, "ece", n_boot=200).n_items == 20
    with pytest.raises(V3BatchError, match="seeds"):
        paired_bootstrap(s_a, {1: s_b[0]}, "mean", n_boot=200)
    with pytest.raises(V3BatchError, match="differing item counts"):
        paired_bootstrap(
            series({0: [1.0, 0.0]}), series({0: [1.0, 0.0, 1.0]}), "mean", n_boot=200
        )
