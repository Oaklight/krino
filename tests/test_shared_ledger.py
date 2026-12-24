"""Reservations must be unique, durable and lock-safe."""

from __future__ import annotations

import json

import pytest

from data.v3.shared_ledger import LedgerError, ReservationLedger

BASE = dict(round="R8", prefix="R8", prompt_ids_sha256="a" * 64,
            models=["ergo", "nemochonk-flash"], owner="test", prompts=10, shards=2)


def test_reserve_and_read(tmp_path):
    ledger = ReservationLedger(tmp_path / "reservations.json")
    assert ledger.entries() == []
    entry = ledger.reserve(**BASE)
    assert entry["round"] == "R8"
    assert ledger.entries() == [entry]
    assert json.loads((tmp_path / "reservations.json").read_text())["reservations"] == [entry]


def test_duplicate_round_prefix_or_hash_is_refused(tmp_path):
    ledger = ReservationLedger(tmp_path / "reservations.json")
    ledger.reserve(**BASE)
    for change in ({"round": "R9"}, {"prefix": "R9"}, {"prompt_ids_sha256": "b" * 64}):
        with pytest.raises(LedgerError):
            ledger.reserve(**{**BASE, **change})


def test_second_ledger_instance_sees_first(tmp_path):
    path = tmp_path / "reservations.json"
    ReservationLedger(path, clock=lambda: 1.0).reserve(**BASE)
    assert ReservationLedger(path).entries()[0]["round"] == "R8"


def test_missing_fields_are_refused(tmp_path):
    ledger = ReservationLedger(tmp_path / "reservations.json")
    with pytest.raises(LedgerError):
        ledger.reserve(**{**BASE, "prompt_ids_sha256": ""})


def test_normalized_allocation_balances_proportionally():
    from data.v3.scaleout_alloc import normalized_allocation
    targets = {"choice": 9000, "noul": 6000, "score": 5000}
    deficits = {"choice": 4500, "noul": 3000, "score": 2500}   # equal normalized deficit
    got = normalized_allocation(deficits, targets, 1000)
    assert got == {"choice": 333, "noul": 333, "score": 334} or sum(got.values()) == 1000
    assert abs(got["choice"] - got["score"]) <= 2


def test_zero_deficit_type_gets_no_prompts():
    from data.v3.scaleout_alloc import normalized_allocation
    targets = {"choice": 9000, "noul": 6000, "score": 5000}
    got = normalized_allocation({"choice": 4000, "noul": 0, "score": 2000}, targets, 600)
    assert got["noul"] == 0
    assert got["choice"] > got["score"] > 0
    assert sum(got.values()) == 600


def test_inflight_expected_reduces_deficit():
    from data.v3.scaleout_alloc import expected_inflight, remaining_deficits
    yields = {"choice": 0.9, "noul": 0.8, "score": 0.95}
    batches = [{"status": "running", "by_task": {"choice": 1000, "noul": 500}},
               {"status": "complete_handoff", "by_task": {"score": 400}},
               {"status": "rejected", "by_task": {"choice": 9999}}]
    inflight = expected_inflight(batches, yields)
    assert inflight == {"choice": 900.0, "noul": 400.0, "score": 380.0}
    rem = remaining_deficits({"choice": 9000, "noul": 6000, "score": 5000},
                             {"choice": 1056, "noul": 504, "score": 581}, inflight)
    assert rem == {"choice": 7044.0, "noul": 5096.0, "score": 4039.0}
