"""P0-A c61c6b24 independent raw-per-item recompute and split integrity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "experiments/p0a_independent_audit_2026-12-22.json"


def test_p0a_raw_recompute_byte_identity_and_python_note():
    d = json.loads(AUDIT.read_text())
    rr = d["raw_recompute"]
    assert rr["independent_rerun"] is True
    assert rr["seed42_cells"] == 64 and rr["seed42_paired"] == 80
    assert rr["seed43_cells"] == 40 and rr["seed43_paired"] == 20
    assert rr["paired_mismatches"] == 0
    assert rr["orders_per_cell"] == 24
    assert rr["paired_bootstrap_resamples"] == 2000
    assert rr["interpreter"].startswith("Python 3.10")
    for seed in ("seed42", "seed43"):
        raw = rr["raw_roots"][seed]["metrics_sha256"]
        recomputed = rr["recomputed_hashes"][seed]
        assert raw == recomputed
        assert set(raw) == {
            "cells.json",
            "manifest.json",
            "paired.json",
            "per_item_metrics.jsonl",
        }
        for rel, want in raw.items():
            assert (
                hashlib.sha256(
                    (ROOT / f"results/p0a_{'curriculum_pilot' if seed == 'seed42' else 'seed43_replication'}/metrics/{rel}").read_bytes()
                ).hexdigest()
                == want
            )
    assert "last-bit" in rr["python314_float_note"]
    assert rr["raw_files_hashed"] == 202


def test_p0a_split_and_tail_ids_exact():
    d = json.loads(AUDIT.read_text())
    for seed in ("seed42", "seed43"):
        s = d["split_integrity_recheck"][seed]
        assert s["train_rows"] == 263 and s["train_unique"] == 263
        assert s["val_rows"] == 46 and s["val_unique"] == 46
        assert s["test_rows"] == 139 and s["test_unique"] == 139
        assert s["tail_rows"] == 39 and s["tail_unique"] == 39
        assert s["tail_is_remaining_39"] is True
        assert s["test_tail_overlap"] == 39  # tail is the remaining subset
        assert s["train_val_overlap"] == s["train_test_overlap"] == 0
        assert s["val_test_overlap"] == 0
        assert s["train_tail_overlap"] == s["val_tail_overlap"] == 0
        assert s["metrics_val_match_split"] is True
        assert s["metrics_test_match_first100"] is True
        assert s["metrics_tail_match_remaining39"] is True
        assert s["metrics_val_misassigned"] == 0
        assert s["metrics_test_misassigned"] == 0
        assert s["metrics_tail_misassigned"] == 0
        assert s["split_sha256"]["train"] == (
            "014dc5c4be8d9229ac5b48481175e77a40540699cbbda8953daf7990651634d1"
        )
        assert s["split_sha256"]["test"] == (
            "b165a50347a0df4bcb285655f65b7e9963c202caaec484a586375ae6e50457fe"
        )
        assert s["split_sha256"]["test_tail39"] == (
            "703371636e8cf7b144d70eb85dbd0b30b249ff518c1c111682807f3232c93a8a"
        )
    body = {k: v for k, v in d.items() if k != "report_sha256"}
    assert (
        hashlib.sha256(
            json.dumps(
                body, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode()
        ).hexdigest()
        == d["report_sha256"]
    )


def test_rq4_label_removed_and_resource_metrics_preserved():
    matrix = json.loads(
        (ROOT / "experiments/evidence_matrix_2026-12-21.json").read_text()
    )
    rows = {r["id"]: r for r in matrix["rows"]}
    assert "rq4_latency_scaling" not in rows
    r = rows["rq2_resource_scaling"]
    assert "no separate RQ4" in r["rq"]
    joined = " ".join(r["stats"] + r["threats"])
    assert "D20K throughput 6.6 -> 15.43 items/s" in joined
    assert "1127.1/1138.8" in joined and "5.15 GiB" in joined
    assert "no <100 ms pass/fail target" in joined
    text = (ROOT / "paper/evidence-index.md").read_text()
    assert "| RQ4 latency/throughput |" not in text
    assert "RQ2 resource scaling: latency/throughput/VRAM" in text
    assert "cand-tree K=256 p50 1,099.9/1,119.9 ms" in text
    assert "D20K 6.6 → 15.43 items/s" in text
