"""Reservation uniqueness, model-phase exclusion, and release tests."""

import json
import pytest

from data.v3.shared_ledger import LedgerError, ReservationLedger
from data.v3.scaleout_alloc import normalized_allocation

BASE = dict(round="R8", prefix="R8", prompt_ids_sha256="a"*64,
            models=["ergo", "nemochonk-flash"], owner="test", prompts=10, shards=2)


def test_reserve_and_read(tmp_path):
    ledger = ReservationLedger(tmp_path/"reservations.json")
    entry = ledger.reserve(**BASE)
    assert ledger.entries() == [entry]
    assert json.loads((tmp_path/"reservations.json").read_text())["reservations"] == [entry]


@pytest.mark.parametrize("overrides, message", [
    ({"round":"R8", "prefix":"UNIQUE", "prompt_ids_sha256":"b"*64}, "round"),
    ({"round":"R9", "prefix":"R8", "prompt_ids_sha256":"b"*64}, "prefix"),
    ({"round":"R9", "prefix":"UNIQUE", "prompt_ids_sha256":"a"*64}, "prompt set"),
])
def test_each_namespace_duplicate_is_isolated(tmp_path, overrides, message):
    ledger = ReservationLedger(tmp_path/"reservations.json")
    ledger.reserve(**BASE)
    with pytest.raises(LedgerError, match=message):
        ledger.reserve(**dict(BASE, **overrides, models=["muse-spark-open"]))


def test_model_phase_overlap_is_refused_and_release_unblocks(tmp_path):
    ledger = ReservationLedger(tmp_path/"reservations.json")
    ledger.reserve(**BASE)
    with pytest.raises(LedgerError, match="model phase"):
        ledger.reserve(**dict(BASE, round="R9", prefix="R9", prompt_ids_sha256="b"*64, models=["ergo"]))
    # A different phase may share a model; the same phase may not.
    ledger.reserve(**dict(BASE, round="R9", prefix="R9", prompt_ids_sha256="b"*64,
                           models=["ergo"], phase="admission"))
    ledger.release(round="R8", owner="test")
    ledger.reserve(**dict(BASE, round="R10", prefix="R10", prompt_ids_sha256="d"*64, models=["ergo"]))


def test_second_instance_sees_first_and_missing_fields_fail(tmp_path):
    path = tmp_path/"reservations.json"
    ReservationLedger(path, clock=lambda: 1.0).reserve(**BASE)
    assert ReservationLedger(path).entries()[0]["round"] == "R8"
    with pytest.raises(LedgerError): ReservationLedger(path).reserve(**dict(BASE, prompt_ids_sha256=""))


def test_normalized_allocation_is_exact_when_uncapped():
    targets = {"choice":9000,"noul":6000,"score":5000}
    got = normalized_allocation({"choice":4500,"noul":3000,"score":2500}, targets, 1000)
    assert got == {"choice":334,"noul":333,"score":333}  # deterministic task-name tie break
    assert sum(got.values()) == 1000


def test_zero_deficit_type_gets_no_prompts():
    targets = {"choice":9000,"noul":6000,"score":5000}
    got = normalized_allocation({"choice":4000,"noul":0,"score":2000}, targets, 600)
    assert got["noul"] == 0 and got["choice"] > got["score"] > 0
    assert sum(got.values()) == 600


def test_cap_leftover_is_proportional_to_remaining_deficit():
    targets = {"choice":9000,"noul":60000,"score":50000}
    deficits = {"choice":10,"noul":3000,"score":2500}
    got = normalized_allocation(deficits, targets, 2000, slack=0.0, slack_floor=0)
    assert got == {"choice":10,"noul":995,"score":995}
    assert sum(got.values()) == 2000
