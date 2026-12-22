"""P0-A canonical raw per-item manifests map exactly to committed cells."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _eval_key(entry):
    ev = entry["eval"][len("eval_") :]
    if ev.startswith("test_tail39_"):
        return "test_tail39", ev[len("test_tail39_") :]
    if ev.startswith("test_"):
        return "test", ev[len("test_") :]
    if ev.startswith("val_"):
        return "val", ev[len("val_") :]
    raise AssertionError(ev)


def test_raw_manifest_hashes_and_cells_are_complete():
    expected = {
        "results/p0a_curriculum_pilot/raw_per_item_manifest.json": (
            "2235de4ddf314db714ac2a4a1db831843dbad55a284563907af67a305d4cc06f",
            32,
            109440,
        ),
        "results/p0a_seed43_replication/raw_per_item_manifest.json": (
            "fde90b6fcf9d5c08040fa0cd8e0d2fded892c4ff08a52efeafd31ea93baeb251",
            20,
            62208,
        ),
    }
    for rel, (want_sha, n_files, n_rows) in expected.items():
        path = ROOT / rel
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want_sha
        manifest = json.loads(path.read_text())
        assert manifest["root"] == "scratch/rq2_scale_20261221"
        assert manifest["n_files"] == len(manifest["entries"]) == n_files
        assert sum(e["item_rows"] for e in manifest["entries"]) == n_rows
        metrics_dir = path.parent / "metrics"
        cells = json.loads((metrics_dir / "cells.json").read_text())
        by_key = {
            (c["condition"], c["split"], c["distractors"], c["k"]): c
            for c in cells
        }
        covered = set()
        for e in manifest["entries"]:
            split, mode = _eval_key(e)
            for k, n in e["rows_by_k"].items():
                key = (e["condition"], split, mode, k)
                assert key not in covered, key
                covered.add(key)
                cell = by_key[key]
                assert cell["per_item_sha256"] == e["sha256"], key
                assert cell["per_item_rows"] == n, key
                assert cell.get("adapter_sha256") == e["adapter_sha256"], key
                assert cell.get("config_sha256") == e["config_sha256"], key
                assert cell["n_items"] == e["distinct_items"], key
                assert cell["n_orders"] == [24], key
            assert e["item_rows"] == sum(e["rows_by_k"].values())
            assert e["lines"] == e["item_rows"] + 1
            assert e["pool_rows_sha256"] == (
                "014dc5c4be8d9229ac5b48481175e77a40540699cbbda8953daf7990651634d1"
            )
            assert e["rows_sha256"] in {
                "b165a50347a0df4bcb285655f65b7e9963c202caaec484a586375ae6e50457fe",
                "6d9da649db754f6950fb644883fa4642805c466cee74fe866dcfed67374413f5",
                "703371636e8cf7b144d70eb85dbd0b30b249ff518c1c111682807f3232c93a8a",
            }
        assert covered == set(by_key)
        assert not set(by_key) - covered
