"""Offline public-seed recovery inventory tests."""

import copy
import json

import pytest

from data.v3.seeds.adapters import wikidata_from_rows
from data.v3.seeds.recovery_provenance import inspect_public_seed_copy
from data.v3.seeds.schema import sha256_json


def seed():
    return wikidata_from_rows(
        [{"label": "Example", "capital": "A", "continent": "B"}],
        "https://example.org/source", "revision-1", "2026-01-01T00:00:00Z",
    )[0]


def encode(item):
    return (json.dumps(item, sort_keys=True) + "\n").encode()


def test_repeatable_non_authorizing_inventory():
    data = encode(seed())
    result = inspect_public_seed_copy(data)
    assert result == inspect_public_seed_copy(data)
    assert result["seed_count"] == 1
    assert not result["admission_authorized"]
    assert not result["production_restore_authorized"]
    assert {"rights", "fresh_v3_lineage", "exact_and_near_dedup"} <= set(result["gates_pending"])


def test_bad_inputs_fail_closed():
    value = seed()
    with pytest.raises(ValueError, match="duplicate seed"):
        inspect_public_seed_copy(encode(value) * 2)
    with pytest.raises(ValueError, match="empty"):
        inspect_public_seed_copy(b"")
    with pytest.raises(ValueError, match="duplicate JSON"):
        inspect_public_seed_copy(b'{"x":1,"x":2}\n')
    bad = copy.deepcopy(value)
    bad["label"] = "tampered"
    with pytest.raises(ValueError, match="record_sha256 mismatch"):
        inspect_public_seed_copy(encode(bad))
    bad = copy.deepcopy(value)
    bad["source_kind"] = "synthetic_derived"
    bad["record_sha256"] = sha256_json({k: v for k, v in bad.items() if k != "record_sha256"})
    with pytest.raises(ValueError, match="derived seed"):
        inspect_public_seed_copy(encode(bad))
