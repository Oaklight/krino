"""Canonical V2 is quarantined: it must not reach V3 train, eval or export."""

from __future__ import annotations

import json

import pytest

from model.evaluation.v3_batch.common import (
    ContractError,
    QuarantinedDataError,
    SealedDataError,
    SpecError,
)
from model.evaluation.v3_batch.ingest import parse_predictions
from model.evaluation.v3_batch.registry_contract import parse_registry
from model.evaluation.v3_batch.spec import parse_spec
from tests.v3_batch_fixtures import prediction_rows, registry_doc, spec_doc

BASE = {"choice": 0.5, "noul": 0.5, "score": 0.5, "tool_api": 0.5}


def lines(rows):
    return [json.dumps(r) for r in rows]


@pytest.mark.parametrize(
    "dev_id",
    [
        "canonical_v2_heldout",
        "dev_800",
        "heldout_6400",
        "krino-canonical-243366",
        "Canonical",
    ],
)
def test_dev_set_named_after_a_quarantined_corpus_is_refused(dev_id):
    doc = spec_doc()
    doc["evaluation"] = {
        **doc["evaluation"],
        "dev_set": {**doc["evaluation"]["dev_set"], "id": dev_id},
    }
    with pytest.raises(SpecError, match="quarantined corpus"):
        parse_spec(doc)


@pytest.mark.parametrize("value", [True, None, "false"])
def test_dev_set_must_attest_it_is_not_v2_derived(value):
    doc = spec_doc()
    doc["evaluation"] = {
        **doc["evaluation"],
        "dev_set": {**doc["evaluation"]["dev_set"], "canonical_v2_derived": value},
    }
    with pytest.raises(
        SpecError, match="canonical_v2_derived must be explicitly false"
    ):
        parse_spec(doc)


def test_dev_set_block_is_required_and_hashed():
    doc = spec_doc()
    doc["evaluation"] = {k: v for k, v in doc["evaluation"].items() if k != "dev_set"}
    with pytest.raises(SpecError, match="dev_set"):
        parse_spec(doc)
    assert (
        parse_spec(spec_doc()).to_dict()["evaluation"]["dev_set"][
            "canonical_v2_derived"
        ]
        is False
    )


@pytest.mark.parametrize(
    "corpus", ["canonical_v2", "krino_canonical", "dev_800", "heldout_6400"]
)
def test_eval_rows_from_a_quarantined_corpus_refuse_the_whole_file(corpus):
    rows = prediction_rows("B0", 0, acc=BASE, n_items=5, n_tool=2)
    rows[2]["corpus"] = corpus
    with pytest.raises(QuarantinedDataError, match="nothing ingested"):
        parse_predictions(lines(rows))
    assert issubclass(QuarantinedDataError, SealedDataError)


def test_eval_rows_must_name_their_corpus():
    rows = prediction_rows("B0", 0, acc=BASE, n_items=5, n_tool=2)
    del rows[0]["corpus"]
    from model.evaluation.v3_batch.common import IngestError

    with pytest.raises(IngestError, match="corpus is required"):
        parse_predictions(lines(rows))


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda b: b.pop("quarantine_audit"), "quarantine_audit.checked"),
        (
            lambda b: b["quarantine_audit"].update(checked=False),
            "quarantine_audit.checked",
        ),
        (
            lambda b: b["quarantine_audit"].update(canonical_v2_rows=12),
            "canonical_v2_rows must be 0",
        ),
        (
            lambda b: b.update(source_families=["canonical_v2", "ops"]),
            "quarantined corpus",
        ),
    ],
)
def test_registry_batch_with_v2_content_is_refused(mutate, needle):
    reg = registry_doc()
    mutate(reg["batches"][0])
    with pytest.raises(ContractError, match=needle):
        parse_registry(reg, parse_spec(spec_doc()))


def test_clean_names_are_not_caught():
    parse_registry(registry_doc(), parse_spec(spec_doc()))
    assert parse_predictions(
        lines(prediction_rows("B0", 0, acc=BASE, n_items=5, n_tool=2))
    ).runs
