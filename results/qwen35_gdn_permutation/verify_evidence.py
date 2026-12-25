#!/usr/bin/env python3
"""Independently verify raw-score CE/JS evidence for the GDN permutation probe.

Pure standard library.  The independent conclusion is limited to display to
natural remapping, CE, generalized JS, loss, fixture pairing, the display JS
gate, derived summaries, and executed-source/artifact hashes.  Backward
count, finite/nonzero gradients, gradient parity, and zero optimizer steps are
producer attestations, not facts established by this public verifier.

Optional ``--fixture`` checks the operator's bounded fixture.  Optional
``--private`` checks private/public raw-record consistency and a positive
private peak; neither is independent proof of execution or memory use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

# Strictly below the pre-registered 1e-6 display JS gate.  The gate itself uses
# recomputed JS, never the recorded value.
TOL = 5e-7
JS_GATE_NATS = 1e-6
ARMS = ("dense_batched", "functional_gdn")
MODES = ("native", "display")
R5_TRAIN_SHA256 = "af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139"
SCHEMA = "krino.qwen35_gdn_permutation_probe/v2"
SUMMARY_SCHEMA = "krino.qwen35_gdn_permutation_summary/v3"
PADDING_PROTOCOL = "one full candidate group per order; identical row set and maximum width across orders and arms"
REQUIRED_IMPLEMENTATIONS = frozenset(
    {"permutation_probe.py", "pilot.py", "functional_hybrid_cache.py"}
)
REQUIRED_ARTIFACTS = frozenset(
    {
        "probe_public.json",
        "fixture_provenance.json",
        "checks.txt",
        "verify_evidence.py",
        "executed/permutation_probe.py",
        "executed/pilot.py",
        "executed/functional_hybrid_cache.py",
        "tests/test_qwen35_gdn_permutation_probe.py",
        "research/94-qwen35-gdn-permutation-evidence-2026-12-25.md",
        "experiments/qwen35_gdn_functional/permutation_probe.py",
    }
)
INDEPENDENT_STATUS = "PASS_RAW_CE_JS"
VERIFICATION_SCOPE = {
    "independent": "raw display/natural remap, CE, generalized JS, loss, fixture pairing, display JS gate, derived summaries, and executed-source/artifact hashes",
    "producer_attested_not_independently_verified": [
        "one backward per item/arm",
        "finite backward",
        "nonzero GDN gradients",
        "gradient parity",
        "zero optimizer steps",
    ],
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_hash(value: Any) -> str:
    return sha256_bytes(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    )


def close(left: float, right: float, label: str) -> None:
    require(
        abs(float(left) - float(right))
        <= TOL * max(1.0, abs(float(left)), abs(float(right))),
        f"{label}: {left} != {right}",
    )


def score_vector(values: Any, label: str) -> list[float]:
    require(isinstance(values, list) and values, f"{label}: empty scores")
    require(
        all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in values
        ),
        f"{label}: non-finite scores",
    )
    return [float(value) for value in values]


def remap_display(display: list[float], order: list[int]) -> list[float]:
    require(len(display) == len(order), "score/order length mismatch")
    require(sorted(order) == list(range(len(order))), "order is not a permutation")
    natural = [0.0] * len(display)
    for slot, candidate in enumerate(order):
        natural[candidate] = display[slot]
    return natural


def log_softmax(row: list[float]) -> list[float]:
    maximum = max(row)
    normalizer = sum(math.exp(value - maximum) for value in row)
    return [value - maximum - math.log(normalizer) for value in row]


def recompute_entry(entry: dict[str, Any], lam: float, label: str) -> dict[str, Any]:
    """Recompute one item using raw scores, not its recorded metrics."""
    if "order_diagnostics" in entry:
        require(len(entry["order_diagnostics"]) == 1, f"{label}: diagnostic count")
        records = entry["order_diagnostics"][0]["orders"]
    else:
        records = entry["orders"]
    require(isinstance(records, list) and records, f"{label}: no orders")
    gold = int(entry["gold"])
    natural_rows = []
    order_keys = []
    for index, record in enumerate(records):
        order = [int(value) for value in record["order"]]
        display = score_vector(record["display_scores"], f"{label}/{index} display")
        recorded_natural = score_vector(
            record["natural_scores"], f"{label}/{index} natural"
        )
        natural = remap_display(display, order)
        require(len(natural) == len(recorded_natural), f"{label}/{index}: K mismatch")
        for slot, (left, right) in enumerate(zip(natural, recorded_natural)):
            close(left, right, f"{label}/{index} remap[{slot}]")
        natural_rows.append(natural)
        order_keys.append(tuple(order))
    k = len(natural_rows[0])
    require(all(len(row) == k for row in natural_rows), f"{label}: inconsistent K")
    require(0 <= gold < k, f"{label}: gold out of range")
    require(len(set(order_keys)) == len(order_keys), f"{label}: duplicate order")
    log_probs = [log_softmax(row) for row in natural_rows]
    ce = sum(-row[gold] for row in log_probs) / len(log_probs)
    probs = [[math.exp(value) for value in row] for row in log_probs]
    mean = [sum(row[index] for row in probs) / len(probs) for index in range(k)]
    js = sum(
        sum(
            probability
            * (math.log(max(probability, 1e-12)) - math.log(max(average, 1e-12)))
            for probability, average in zip(row, mean)
        )
        for row in probs
    ) / len(probs)
    return {
        "ce": ce,
        "js": js,
        "loss": ce + lam * js,
        "natural_rows": natural_rows,
    }


def recompute_arm(record: dict[str, Any], arm: str, lam: float) -> dict[str, Any]:
    """Recompute one arm and reconcile both recorded metric locations."""
    label = f"{record['id']}/{record['mode']}/{arm}"
    cell = record["arms"][arm]
    require(len(cell["order_diagnostics"]) == 1, f"{label}: diagnostic count")
    diagnostic = cell["order_diagnostics"][0]
    entry = dict(diagnostic)
    entry["gold"] = record["gold"]
    recomputed = recompute_entry(entry, lam, label)
    for field in ("ce", "js", "loss"):
        close(cell[field], recomputed[field], f"{label} cell {field}")
        close(diagnostic[field], recomputed[field], f"{label} diagnostic {field}")
    recorded_orders = [row["order"] for row in diagnostic["orders"]]
    require(recorded_orders == record["orders"], f"{label}: order identity")
    return recomputed


def recompute_between_arm(record: dict[str, Any], lam: float) -> float:
    dense = recompute_arm(record, "dense_batched", lam)["natural_rows"]
    functional = recompute_arm(record, "functional_gdn", lam)["natural_rows"]
    return max(
        abs(left - right)
        for dense_order, functional_order in zip(dense, functional)
        for left, right in zip(dense_order, functional_order)
    )


def check_record(record: dict[str, Any], config: dict[str, Any]) -> None:
    label = f"{record['id']}/{record['mode']}"
    require(record["mode"] in MODES, f"{label}: unknown mode")
    inputs = record["order_inputs"]
    require(len(inputs) == len(record["orders"]), f"{label}: order input count")
    widths = set()
    natural_texts = []
    for input_record, order in zip(inputs, record["orders"]):
        require(input_record["order"] == order, f"{label}: input order identity")
        display_hashes = input_record["display_row_sha256"]
        natural_hashes = input_record["natural_row_sha256"]
        require(
            len(display_hashes) == record["K"] == len(natural_hashes),
            f"{label}: input K",
        )
        for slot, candidate in enumerate(order):
            require(
                natural_hashes[candidate] == display_hashes[slot],
                f"{label}: input remap",
            )
        widths.add(input_record["suffix_width"])
        natural_texts.append(natural_hashes)
    require(len(widths) == 1, f"{label}: order widths differ")
    if record["mode"] == "native":
        require(
            all(text == natural_texts[0] for text in natural_texts[1:]),
            f"{label}: native text changed",
        )
    else:
        require(
            any(text != natural_texts[0] for text in natural_texts[1:]),
            f"{label}: display text did not change",
        )
    require(record["K"] == len(record["orders"][0]), f"{label}: K/order mismatch")
    require(0 <= record["gold"] < record["K"], f"{label}: gold")
    orders = record["orders"]
    require(
        len({tuple(order) for order in orders}) == len(orders),
        f"{label}: duplicate orders",
    )
    for order in orders:
        require(sorted(order) == list(range(record["K"])), f"{label}: invalid order")
    lam = float(config["lam"])
    for arm in ARMS:
        recompute_arm(record, arm, lam)
    close(
        record["between_arm_max_abs_score_diff"],
        recompute_between_arm(record, lam),
        f"{label} between-arm diff",
    )


def require_derived_equal(recorded: Any, recomputed: Any, label: str) -> None:
    """Compare derived summaries without hiding non-numeric tampering.

    Python versions can differ in the last bits of libm and summation.  Float
    fields use the same strict tolerance as raw metric reconciliation; integer
    counts, booleans, strings, keys, and container shapes remain exact.
    """
    if isinstance(recomputed, float):
        require(
            type(recorded) is float,
            f"{label}: expected float, got {type(recorded).__name__}",
        )
        close(recorded, recomputed, label)
        return
    if isinstance(recomputed, bool):
        require(type(recorded) is bool, f"{label}: expected bool")
        require(recorded == recomputed, f"{label}: boolean mismatch")
        return
    if isinstance(recomputed, int):
        require(
            type(recorded) is int,
            f"{label}: expected int, got {type(recorded).__name__}",
        )
        require(recorded == recomputed, f"{label}: integer mismatch")
        return
    if isinstance(recomputed, dict):
        require(isinstance(recorded, dict), f"{label}: not an object")
        require(set(recorded) == set(recomputed), f"{label}: key set")
        for key in recomputed:
            require_derived_equal(recorded[key], recomputed[key], f"{label}/{key}")
        return
    if isinstance(recomputed, list):
        require(isinstance(recorded, list), f"{label}: not a list")
        require(len(recorded) == len(recomputed), f"{label}: list length")
        for index, value in enumerate(recomputed):
            require_derived_equal(recorded[index], value, f"{label}/{index}")
        return
    require(
        type(recorded) is type(recomputed) and recorded == recomputed,
        f"{label}: {recorded!r} ({type(recorded).__name__}) != "
        f"{recomputed!r} ({type(recomputed).__name__})",
    )


def compute_summary(public: dict[str, Any]) -> dict[str, Any]:
    """Derive summary metrics from raw scores, not recorded JS or flags."""
    lam = float(public["config"]["lam"])
    gate = JS_GATE_NATS
    result = {}
    for mode in MODES:
        records = [record for record in public["records"] if record["mode"] == mode]
        require(records, f"{mode}: no records")
        arms = {}
        for arm in ARMS:
            recomputed = [recompute_arm(record, arm, lam) for record in records]
            js_values = [float(value["js"]) for value in recomputed]
            cells = [record["arms"][arm] for record in records]
            arms[arm] = {
                "items": len(cells),
                "max_js_nats": max(js_values),
                "mean_js_nats": sum(js_values) / len(js_values),
                "items_above_js_gate": sum(value > gate for value in js_values),
                "max_loss_ce_js_residual": max(
                    abs(
                        float(cell["loss"])
                        - (float(cell["ce"]) + lam * float(cell["js"]))
                    )
                    for cell in cells
                ),
            }
        result[mode] = {
            "items": len(records),
            "arms": arms,
            "max_between_arm_abs_score_diff": max(
                recompute_between_arm(record, lam) for record in records
            ),
        }
    return result


def check_fixture(
    public: dict[str, Any], provenance: dict[str, Any], fixture: Path | None
) -> None:
    recorded = public["fixture"]
    require(
        provenance["schema"] == "krino.qwen35_gdn_permutation_fixture/v1",
        "fixture schema",
    )
    require(
        provenance["source_sha256"] == R5_TRAIN_SHA256,
        "fixture source is not R5 train",
    )
    require(recorded["sha256"] == provenance["fixture_sha256"], "fixture hash mismatch")
    require(
        recorded["source_sha256"] == provenance["source_sha256"], "source hash mismatch"
    )
    require(recorded["row_ids"] == provenance["row_ids"], "fixture row IDs mismatch")
    require(recorded["q_types"] == provenance["q_types"], "fixture q_types mismatch")
    require(
        recorded["records"] == provenance["records"], "fixture record count mismatch"
    )
    row_ids = recorded["row_ids"]
    require(
        len(row_ids) == 6 and len(set(row_ids)) == 6, "fixture must have six unique IDs"
    )
    require(sum(recorded["q_types"].values()) == 6, "fixture q_type count")
    if fixture is not None:
        data = fixture.read_bytes()
        require(
            sha256_bytes(data) == provenance["fixture_sha256"], "actual fixture hash"
        )
        actual_ids = []
        for line in data.splitlines():
            if not line.strip():
                continue
            row_id = str(json.loads(line)["row_id"])
            if row_id not in actual_ids:
                actual_ids.append(row_id)
        require(actual_ids == row_ids, "actual fixture row IDs")


def check_implementation(public: dict[str, Any], root: Path) -> None:
    require(
        set(public["implementation"]) == REQUIRED_IMPLEMENTATIONS,
        "executed implementation key set",
    )
    for name, recorded in public["implementation"].items():
        path = root / "executed" / name
        require(path.is_file(), f"executed source missing: {name}")
        require(sha256_file(path) == recorded, f"executed source hash: {name}")


def check_summary(
    summary: dict[str, Any],
    public: dict[str, Any],
    root: Path,
    repo: Path,
    check_hashes: bool,
) -> None:
    require(summary["schema"] == SUMMARY_SCHEMA, "summary schema")
    require(summary["independent_status"] == INDEPENDENT_STATUS, "independent status")
    require(summary["verification_scope"] == VERIFICATION_SCOPE, "verification scope")
    require(
        summary["verification_scope"] == public["verification_scope"],
        "public verification scope",
    )
    for key in (
        "status",
        "blockers",
        "model",
        "fixture",
        "config",
        "implementation",
        "scope",
    ):
        require(summary[key] == public[key], f"summary {key}")
    require(
        summary["records_sha256"] == canonical_hash(public["records"]), "records hash"
    )
    computed_summary = compute_summary(public)
    require_derived_equal(summary["summary"], computed_summary, "summary metrics")
    require_derived_equal(
        public["summary"], computed_summary, "recorded summary metrics"
    )
    paths = {
        "probe_public.json": root / "probe_public.json",
        "fixture_provenance.json": root / "fixture_provenance.json",
        "checks.txt": root / "checks.txt",
        "verify_evidence.py": root / "verify_evidence.py",
        "executed/permutation_probe.py": root / "executed/permutation_probe.py",
        "executed/pilot.py": root / "executed/pilot.py",
        "executed/functional_hybrid_cache.py": root
        / "executed/functional_hybrid_cache.py",
        "tests/test_qwen35_gdn_permutation_probe.py": repo
        / "tests/test_qwen35_gdn_permutation_probe.py",
        "research/94-qwen35-gdn-permutation-evidence-2026-12-25.md": repo
        / "research/94-qwen35-gdn-permutation-evidence-2026-12-25.md",
        "experiments/qwen35_gdn_functional/permutation_probe.py": repo
        / "experiments/qwen35_gdn_functional/permutation_probe.py",
    }
    require(set(summary["artifacts"]) == REQUIRED_ARTIFACTS, "artifact key set")
    require(set(summary["artifacts"]) == set(paths), "artifact path key set")
    if not check_hashes:
        return
    for name, meta in summary["artifacts"].items():
        path = paths[name]
        require(path.is_file(), f"artifact missing: {name}")
        require(sha256_file(path) == meta["sha256"], f"artifact hash: {name}")


def verify(
    root: Path,
    *,
    check_hashes: bool = True,
    fixture: Path | None = None,
    private: Path | None = None,
) -> dict[str, Any]:
    public = json.loads((root / "probe_public.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    provenance = json.loads((root / "fixture_provenance.json").read_text())
    require(public["schema"] == SCHEMA, "probe schema")
    require(public["verification_scope"] == VERIFICATION_SCOPE, "verification scope")
    require(
        float(public["config"]["js_gate_nats"]) == JS_GATE_NATS,
        "recorded JS gate differs from the pre-registered 1e-6",
    )
    require(TOL < JS_GATE_NATS, "tolerance exceeds JS gate")
    require(public["config"]["modes"] == list(MODES), "mode grid")
    require(public["config"]["arms"] == list(ARMS), "arm grid")
    require(public["config"]["lam"] == 0.5, "lambda")
    require(
        public["config"]["backward_per_item_arm"] == 1, "recorded backward contract"
    )
    require(public["config"]["optimizer_steps"] == 0, "recorded optimizer contract")
    require(
        public["config"]["padding_protocol"] == PADDING_PROTOCOL,
        "matched padding contract",
    )
    require(public["config"]["one_group_per_order"] is True, "full-group contract")
    require(
        public["config"]["candidate_batch"]
        >= max(record["K"] for record in public["records"]),
        "candidate batch does not cover every K",
    )
    check_fixture(public, provenance, fixture)
    check_implementation(public, root)
    expected_ids = public["fixture"]["row_ids"]
    require(public["config"]["max_items"] == len(expected_ids) == 6, "bounded items")
    require(len(public["records"]) == 12, "record count")
    expected_identities = {(row_id, mode) for row_id in expected_ids for mode in MODES}
    for record in public["records"]:
        require(
            len({tuple(order) for order in record["orders"]}) == len(record["orders"]),
            f"{record['id']}/{record['mode']}: duplicate order",
        )
    identities = set()
    by_id: dict[str, dict[str, dict[str, Any]]] = {}
    for record in public["records"]:
        identity = (record["id"], record["mode"])
        require(identity in expected_identities, f"unregistered record {identity}")
        require(identity not in identities, f"duplicate record {identity}")
        identities.add(identity)
        by_id.setdefault(record["id"], {})[record["mode"]] = record
        check_record(record, public["config"])
    require(identities == expected_identities, "fixture item/mode pairing")
    for row_id in expected_ids:
        pair = by_id[row_id]
        require(set(pair) == set(MODES), f"{row_id}: missing mode pair")
        native = pair["native"]
        display = pair["display"]
        for field in ("K", "gold", "q_type", "orders"):
            require(native[field] == display[field], f"{row_id}: paired {field}")
    computed = compute_summary(public)
    require_derived_equal(public["summary"], computed, "summary recomputation")
    for arm in ARMS:
        display = computed["display"]["arms"][arm]
        require(
            display["items_above_js_gate"] >= 1,
            f"display/{arm}: recomputed JS gate not met",
        )
    if private is not None:
        raw = json.loads(private.read_text())
        # The executed private payload predates independent-review normalization.
        # Compare the immutable execution fields and raw order scores, not the
        # subsequently derived summary or attestation-only fields.
        for key in ("model", "fixture", "config", "implementation"):
            require(raw["public"][key] == public[key], f"private/public {key}")
        require(
            len(raw["public"]["records"]) == len(public["records"]),
            "private/public record count",
        )
        for executed, reviewed in zip(raw["public"]["records"], public["records"]):
            for key in ("id", "mode", "K", "gold", "q_type", "orders", "order_inputs"):
                require(executed[key] == reviewed[key], f"private/public record {key}")
            for arm in ARMS:
                executed_orders = executed["arms"][arm]["order_diagnostics"][0][
                    "orders"
                ]
                reviewed_orders = reviewed["arms"][arm]["order_diagnostics"][0][
                    "orders"
                ]
                require(
                    executed_orders == reviewed_orders,
                    f"private/public raw scores {arm}",
                )
        require(raw["private"]["peak_allocated_gib"] > 0, "private peak")
    repo = Path(__file__).resolve().parents[2]
    check_summary(summary, public, root, repo, check_hashes)
    return {
        "records": len(public["records"]),
        "status": INDEPENDENT_STATUS,
        "independent_scope": VERIFICATION_SCOPE["independent"],
        "producer_attestations_not_verified": VERIFICATION_SCOPE[
            "producer_attested_not_independently_verified"
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--private", type=Path)
    args = parser.parse_args()
    result = verify(Path(args.root), fixture=args.fixture, private=args.private)
    print(
        f"{result['status']}: {result['records']} item/mode records; raw CE/JS, pairing, gate, summaries, and hashes verified. "
        "Backward/GDN/optimizer claims remain producer-attested, not independently verified."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
