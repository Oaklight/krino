"""Independent consistency checks for existing RQ2/RQ3 artifacts and matrix rows."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MATRIX = ROOT / "experiments" / "evidence_matrix_2026-12-21.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _rows(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _matrix_row(row_id: str) -> dict:
    data = json.loads(MATRIX.read_text(encoding="utf-8"))
    return next(r for r in data["rows"] if r["id"] == row_id)


def test_rq2_scaling_artifact_and_source_hash_audit():
    merged_path = ROOT / "results/rq2_arch_scaling.json"
    assert _sha(merged_path) == (
        "cb527e7efd8550ab9294ba4280a87e064a8e16abfa0b6c06823dec2d1048375a"
    )
    merged = _json("results/rq2_arch_scaling.json")
    assert len(merged["probe_battery_100"]) == 48
    assert len(merged["paired_battery_100"]) == 72
    audit = merged["overlap_audit_state_field"]
    assert audit["pairs_ge_0.8"] == 2
    assert audit["probe_sample_100_pairs_ge_0.8"] == 0
    counts = Counter(
        (c["k"], c["seed"], c["n_items"]) for c in merged["probe_battery_100"]
    )
    assert all(n == (36 if k == "8" else 100) for (k, _seed, n) in counts)
    inputs = merged["inputs"]
    cells = ROOT / "results/v2_exploratory/cells_v2archplan.json"
    assert _sha(cells) == inputs["probe_export"]["sha256"]
    paired = ROOT / "results/v2_exploratory/paired_v2archplan.json"
    latency = ROOT / "results/v2_exploratory/latency_raw.json"
    # Committed copies differ from recorded host-input byte hashes; documented.
    assert _sha(paired) == (
        "d7aad3c1d7d3f9b95bbc476d513ded203e1fcb0547e76697b146a0d3ca1aa4c0"
    )
    assert _sha(paired) != inputs["probe_paired"]["sha256"]
    assert _sha(latency) == (
        "f81f20ef0bed2fade0066e95b63c8ecd621a68a1a18aa7ab4ec9b6a64d4521c6"
    )
    assert _sha(latency) != inputs["latency_raw"]["sha256"]
    lat = json.loads(latency.read_text(encoding="utf-8"))
    assert lat["v2arch"] == merged["latency"]["path_C_latency_matrix_80ae69a"]
    per_item = ROOT / "results/v2_exploratory/cells_v2archplan_per_item_canonical.jsonl"
    lines = [json.loads(line) for line in per_item.read_text().splitlines() if line]
    assert len(lines) == 4288
    assert len({r["cell"] for r in lines}) == 48
    assert len({r["sample_id"] for r in lines}) == 100
    for path, n_cells, rows_sha in (
        ("results/v2_exploratory/cells_choice.json", 40, "d1244b21"),
        ("results/v2_exploratory/cells_v2plan.json", 48, "a8842812"),
    ):
        data = json.loads((ROOT / path).read_text())
        assert len(data) == n_cells
        assert all(c["status"] == "ok" for c in data)
        assert all(c["rows_sha256"].startswith(rows_sha) for c in data)
    row = _matrix_row("rq2_architecture_scaling")
    joined = " ".join(row["raw_predictions"] + row["stats"])
    assert "cells_v2archplan_per_item_canonical.jsonl" in joined
    assert "d7aad3c1d7d3f9b95bbc476d513ded203e1fcb0547e76697b146a0d3ca1aa4c0" in joined
    assert "f81f20ef0bed2fade0066e95b63c8ecd621a68a1a18aa7ab4ec9b6a64d4521c6" in joined
    assert "cb527e7efd8550ab9294ba4280a87e064a8e16abfa0b6c06823dec2d1048375a" in joined


def test_rq3_trained_and_frozen_position_bias_artifacts_consistent():
    trained_rows = _rows("results/position_bias/trained_gated_v3/summary.tsv")
    assert len(trained_rows) == 32
    assert {r["cell_status"] for r in trained_rows} == {"FAIL"}
    trained_jsons = sorted(
        (ROOT / "results/position_bias/trained_gated_v3").glob("s*/**/gate_k*.json")
    )
    assert len(trained_jsons) == 32
    for r in trained_rows:
        f = (
            ROOT
            / f"results/position_bias/trained_gated_v3/s{r['seed']}/{r['readout']}/"
            f"gate_k{r['K']}.json"
        )
        d = json.loads(f.read_text())
        assert d["data"]["smoke"] is True
        assert d["data"]["rows_sha256"].startswith("d1244b21")
        assert d["_provenance"]["code_commit"] == "unresolved"
        arm_cell = next(c for c in d["cells"] if c["arm"] != "native")
        native_cell = next(c for c in d["cells"] if c["arm"] == "native")
        p = arm_cell["report"]["point"]
        assert abs(float(r["acc"]) - p["accuracy"]) < 1e-3
        assert abs(float(r["top1_flip"]) - p["top1_flip"]) < 1e-3
        assert (
            abs(float(r["native_acc"]) - native_cell["report"]["point"]["accuracy"])
            < 1e-3
        )
        verdict = next(iter(d["verdicts"].values()))
        assert verdict["cells"][r["K"]] == r["cell_status"]

    hard_rows = _rows("results/position_bias/hardgate_v3/summary.tsv")
    assert len(hard_rows) == 24
    assert {r["status"] for r in hard_rows} == {"ok"}
    assert {r["smoke"] for r in hard_rows} == {"True"}
    assert min(float(r["flip_ci_lo"]) for r in hard_rows) == 0.11
    hard_jsons = sorted(
        (ROOT / "results/position_bias/hardgate_v3").glob("s*/**/gate_*.json")
    )
    assert len(hard_jsons) == 24
    for f in hard_jsons:
        d = json.loads(f.read_text())
        assert d["data"]["smoke"] is True
        assert d["data"]["rows_sha256"].startswith("d1244b21")
        verdict = next(iter(d["verdicts"].values()))
        assert verdict["verdict"] == "STOP"
        assert set(verdict["cells"].values()) == {"FAIL"}

    smoke_rows = list(
        (ROOT / "results/position_bias/trained_smoke_v3").glob("*/gate_k*.json")
    )
    assert len(smoke_rows) == 16
    smoke_sha = set()
    for f in smoke_rows:
        d = json.loads(f.read_text())
        smoke_sha.add(d["data"]["rows_sha256"])
        assert d["data"]["smoke"] is True
        verdict = next(iter(d["verdicts"].values()))
        assert verdict["verdict"] == "STOP"
        assert set(verdict["cells"].values()) == {"FAIL"}
    assert smoke_sha == {
        "91e8dfd5becb2229402eca9d1c65c608d8c01861ee9f553ce8a64dcaa184ee4b"
    }

    small = _json("results/position_bias/rbh_run/pb_small.json")
    assert len(small["verdicts"]) == 7
    assert all(v["verdict"] == "STOP" for v in small["verdicts"].values())
    # The probe records natural K under verdict key "6".
    assert all(v["cells"]["6"] == "INSUFFICIENT" for v in small["verdicts"].values())
    k256 = _json("results/position_bias/rbh_run/pb_k256.json")
    assert all(v["verdict"] == "HOLD" for v in k256["verdicts"].values())
    assert all(v["cells"]["256"] == "INSUFFICIENT" for v in k256["verdicts"].values())

    offline = _json("results/position_bias/offline_jevbench_orders.json")
    assert len(offline["cells"]) == 33
    assert {len(c["orders"]) for c in offline["cells"]} == {2, 3}
    row = _matrix_row("rq3_position_bias")
    threats = " ".join(row["threats"])
    assert "V3-only" in threats and "UNVERIFIED" in threats
    assert "pb_small.json" in " ".join(row["raw_predictions"])


def test_rq3_lmhead_hashes_and_provenance_hygiene():
    expected = {
        "results/lmhead/zeroshot_reranker.json": "339f8f92",
        "results/lmhead/zeroshot_base_model.json": "ef805069",
        "results/lmhead/ksweep_canonical.json": "ef3d1fe3",
        "results/lmhead/ksweep_reverse.json": "902a9044",
        "results/lmhead/ksweep_shuffle.json": "0f076751",
        "results/lmhead/ksweep_panel2_cached.json": "0ac13077",
    }
    for rel, prefix in expected.items():
        assert _sha(ROOT / rel).startswith(prefix), rel
    reranker = _json("results/lmhead/zeroshot_reranker.json")
    base = _json("results/lmhead/zeroshot_base_model.json")
    assert len(reranker["configs"]) == 56
    assert len(base["configs"]) == 28
    assert all(len(c["rows"]) == 231 for c in reranker["configs"])
    assert all(len(c["rows"]) == 231 for c in base["configs"])

    def cell(data, arm, head="retained", template="plain", order="canonical"):
        return next(
            c
            for c in data["configs"]
            if c["arm"] == arm
            and c["head"] == head
            and c["template"] == template
            and c["order"] == order
        )

    assert cell(reranker, "panel2")["summary"]["correct"] == 110
    assert cell(reranker, "native")["summary"]["correct"] == 112
    assert cell(base, "panel2")["summary"]["correct"] == 119
    assert cell(base, "native")["summary"]["correct"] == 82
    assert len(_json("results/lmhead/ksweep_canonical.json")["cells"]) == 65
    assert len(_json("results/lmhead/ksweep_reverse.json")["cells"]) == 25
    assert len(_json("results/lmhead/ksweep_shuffle.json")["cells"]) == 35
    assert len(_json("results/lmhead/ksweep_panel2_cached.json")["cells"]) == 11
    # Hygiene finding: hardware detail remains in provenance despite redaction note.
    assert "device_name" in reranker["_provenance"]
    for rel in expected:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "/home/" not in text
    row = _matrix_row("rq3_lmhead_pilot")
    assert "default-yes" not in " ".join(row["threats"])
    assert "device_name" in " ".join(row["threats"])
    assert "ksweep_shuffle.json" in " ".join(row["raw_predictions"])
