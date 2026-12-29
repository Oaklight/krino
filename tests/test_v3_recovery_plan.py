import copy

import pytest

from data.v3.recovery_plan import build_manifest, reconcile


def inputs():
    return dict(registry_records=[{"batch": "C007", "status": "pass", "accepted": 5},
                                  {"batch": "C007", "status": "held", "accepted": 0}],
                sources=[{"id": "s1", "lineage": "fresh_v3_public_seed", "rights_cleared": True, "remaining": 2}],
                reservations=[{"id": "r1", "checkpointed": True}],
                providers=["ergo"], available_providers=["ergo"])


def test_deterministic_and_held_precedence():
    args = inputs()
    before = copy.deepcopy(args)
    first = build_manifest(**args)
    args["registry_records"].reverse()
    assert first == build_manifest(**args)
    assert first["registry"][0]["disposition"] == "held"
    assert not first["production_restore_authorized"] and not first["admission_authorized"]
    assert list(reversed(args["registry_records"])) == before["registry_records"]


def test_outage_and_exhaustion_block():
    args = inputs()
    args["sources"][0]["remaining"] = 0
    args["available_providers"] = []
    assert build_manifest(**args)["blocked_reasons"][-2:] == ["sources_exhausted", "providers_unavailable"]


def test_reject_unsafe_inputs():
    args = inputs()
    args["sources"][0]["lineage"] = "v2_salvage"
    with pytest.raises(ValueError):
        build_manifest(**args)
    args = inputs()
    args["providers"] = ["deepseek"]
    with pytest.raises(ValueError):
        build_manifest(**args)
    args = inputs()
    args["reservations"][0]["checkpointed"] = False
    with pytest.raises(ValueError):
        build_manifest(**args)
    with pytest.raises(ValueError):
        reconcile([{"batch": "C015", "status": "pass", "accepted": 0}, {"batch": "C015", "status": "pass", "accepted": 1}])


def test_copied_state_binding_and_checkpoint_fail_closed():
    import hashlib
    import json
    from data.v3.recovery_plan import inspect_copied_state

    def encode(value):
        return json.dumps(value, sort_keys=True).encode()

    registry = encode({"batch_id": "r7", "row_count": 1, "rows": [{}]})
    report = encode({"batch_id": "r7", "final_manifest_file_sha256": hashlib.sha256(registry).hexdigest()})
    checkpoint = {"round": "b", "prompt_ids_sha256": "a" * 64, "exclusions_sha256": "b" * 64}
    ledger = encode({"schema": "krino.v3.shared_reservation_ledger/v2", "reservations": [{**checkpoint, "status": "released"}]})
    producer = encode({"batches": [{**checkpoint, "status": "complete"}]})
    result = inspect_copied_state(registry, report, ledger, producer)
    assert result == inspect_copied_state(registry, report, ledger, producer)
    assert not result["production_restore_authorized"] and not result["admission_authorized"]
    assert "fresh_v3_lineage" in result["gates_pending"]
    with pytest.raises(ValueError, match="hash mismatch"):
        inspect_copied_state(registry + b" ", report, ledger, producer)
    bad = encode({"batches": [{**checkpoint, "prompt_ids_sha256": "c" * 64}]})
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        inspect_copied_state(registry, report, ledger, bad)
    with pytest.raises(ValueError, match="duplicate JSON"):
        inspect_copied_state(registry, report, ledger, b'{"batches":[],"batches":[]}')


def test_manifest_does_not_authorize_even_with_claims():
    result = build_manifest(**inputs())
    assert set(result["blocked_reasons"]) >= {
        "unverified_rights", "unverified_lineage",
        "unverified_split_isolation", "unverified_dedup",
    }
    assert result["production_restore_authorized"] is False
    assert result["admission_authorized"] is False


def test_empty_or_duplicate_copied_reservations_fail_closed():
    import hashlib
    import json
    from data.v3.recovery_plan import inspect_copied_state

    def encode(value):
        return json.dumps(value, sort_keys=True).encode()

    registry = encode({"batch_id": "r", "row_count": 0, "rows": []})
    report = encode({"batch_id": "r", "final_manifest_file_sha256": hashlib.sha256(registry).hexdigest()})
    checkpoint = {"round": "a", "prompt_ids_sha256": "a" * 64, "exclusions_sha256": "b" * 64}
    producer = encode({"batches": [checkpoint]})
    ledger = encode({"schema": "krino.v3.shared_reservation_ledger/v2", "reservations": []})
    with pytest.raises(ValueError, match="missing matching reservation"):
        inspect_copied_state(registry, report, ledger, producer)
    ledger = encode({"schema": "krino.v3.shared_reservation_ledger/v2", "reservations": [checkpoint, checkpoint]})
    with pytest.raises(ValueError, match="duplicate reservation"):
        inspect_copied_state(registry, report, ledger, producer)
