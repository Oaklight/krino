"""The marker-local audit artifact must stay native-K only.

The independent merge loaded the K=4 training cache.  Labeling those
predictions as K=32/256 was a real evidence defect, so the corrected artifact
is pinned to native in both ``metrics`` and ``per_item`` and points to the
dense K=32/256 artifacts by hash.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "results/marker_local_hybrid_audit/correct_metrics_s42.json"
NEW_ARMS = ("local_scalar", "local_set", "candend_scalar", "candend_set")
P0C_ARMS = (
    "p0c_causal_scalar",
    "p0c_causal_set",
    "p0c_isolated_scalar",
    "p0c_isolated_set",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_artifact_is_native_only_in_metrics_and_per_item():
    audit = json.loads(AUDIT.read_text())
    assert set(audit["metrics"]) == {"native"}
    assert set(audit["per_item"]) == {"native"}
    assert audit["meta"]["scope"] == "native K=4 only, in both metrics and per_item"
    assert set(audit["meta"]["invalid_keys_removed"]) == {
        "random:32",
        "random:256",
        "hard:32",
        "hard:256",
    }
    for item in audit["per_item"]["native"]:
        assert item["K"] == 4


def test_native_metrics_and_p0c_baselines_reproduce():
    audit = json.loads(AUDIT.read_text())
    items = audit["per_item"]["native"]
    assert len(items) == 139
    for arm in NEW_ARMS + P0C_ARMS:
        correct = sum(int(item[arm] == item["gold"]) for item in items)
        assert correct == audit["metrics"]["native"][arm]["correct"]
        assert abs(correct / 139 - audit["metrics"]["native"][arm]["accuracy"]) < 1e-12
    repaired = json.loads(
        (ROOT / "results/p0c_isolated_set/repair/eval_s42_random.json").read_text()
    )["per_item"]["native"]
    isolated = json.loads(
        (ROOT / "results/p0c_isolated_set/valselect/eval_s42_random.json").read_text()
    )["per_item"]["native"]
    by_id = {item["id"]: item for item in items}
    p0c_keys = {
        "p0c_causal_scalar": "scalar_causal",
        "p0c_causal_set": "set_causal",
        "p0c_isolated_scalar": "scalar_isolated",
        "p0c_isolated_set": "set_isolated",
    }
    for source, arms in (
        (repaired, ("p0c_causal_scalar", "p0c_causal_set")),
        (isolated, ("p0c_isolated_scalar", "p0c_isolated_set")),
    ):
        for row in source:
            for arm in arms:
                assert by_id[row["id"]][arm] == row[p0c_keys[arm]]


def test_dense_high_k_artifacts_are_hash_bound_and_not_reused():
    audit = json.loads(AUDIT.read_text())
    hashes = audit["meta"]["dense_merged_sha256"]
    assert set(hashes) == {
        "merged_new_s42_hard.json",
        "merged_new_s42_random.json",
        "merged_new_s43_hard.json",
        "merged_new_s43_random.json",
    }
    for name, want in hashes.items():
        assert _sha(ROOT / "results/marker_local_hybrid/evals" / name) == want
    for name in hashes:
        payload = json.loads(
            (ROOT / "results/marker_local_hybrid/evals" / name).read_text()
        )
        assert set(payload["metrics"]) == {"native", "32", "256"}
        for k in ("32", "256"):
            assert all(item["K"] == int(k) for item in payload["per_item"][k])
            for arm in NEW_ARMS:
                # K=32/256 new-arm rows are real K rows, not native copies.
                assert payload["metrics"][k][arm]["n"] == 139
                native_by_id = {
                    item["id"]: item[arm] for item in payload["per_item"]["native"]
                }
                assert any(
                    item[arm] != native_by_id[item["id"]]
                    for item in payload["per_item"][k]
                ), (name, k, arm)
