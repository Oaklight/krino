#!/usr/bin/env python3
"""Recompute the matched GDN scaling follow-up from its public artifacts.

Pure standard library.  Checks the registered R5 train plan, grid completeness,
positive wall times, wall and memory ratios, summary reconciliation and listed
artifact hashes.  ``--private`` recomputes each memory ratio from the
operator-private peak record.  The hash chain is self-consistency evidence, not
independent tamper proof; mutation tests live in
``tests/test_qwen35_gdn_functional_scaling.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

TOL = 1e-9
TRAIN_SHA256 = "af6cca9b5681ba65b85418fb19cbda30ab932ca925071ae8c7f0a67b01133139"
TRAIN_ROWS = 27896
ARMS = ("dense_batched", "functional_gdn")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(left, right, label):
    if abs(left - right) > TOL * max(1.0, abs(left), abs(right)):
        raise AssertionError(f"{label}: recorded {left} != recomputed {right}")


def expected_keys(config):
    return {
        f"K{k}_cb{candidate_batch}"
        for k in config["ks"]
        for candidate_batch in config["candidate_batches"]
    }


def check_cells(public, private_path=None):
    config = public["config"]
    cells = public["cells"]
    assert set(cells) == expected_keys(config), "scaling grid is incomplete"
    assert set(public["item_ids"]) == {str(k) for k in config["ks"]}
    private_cells = None
    if private_path is not None:
        raw = json.loads(private_path.read_text())
        private = raw.get("private", raw)
        private_cells = private["cells"]
        assert set(private_cells) == set(cells), "private grid differs"
    for key, cell in cells.items():
        assert cell["K"] in config["ks"]
        assert cell["candidate_batch"] in config["candidate_batches"]
        assert key == f"K{cell['K']}_cb{cell['candidate_batch']}"
        assert cell["item_id"] == public["item_ids"][str(cell["K"])]
        for arm in ARMS:
            assert cell[arm]["wall_s"] > 0, f"{key} {arm} wall"
            assert cell[arm]["samples"] == config["reps"], f"{key} {arm} samples"
        close(
            cell["wall_ratio_dense_over_functional"],
            cell["dense_batched"]["wall_s"] / cell["functional_gdn"]["wall_s"],
            f"{key} wall ratio",
        )
        ratio = cell["memory_ratio_functional_over_dense"]
        assert 0 < ratio < 4.0, f"{key} memory ratio bounds"
        if private_cells is not None:
            peaks = private_cells[key]
            assert peaks["dense_batched"] > 0 and peaks["functional_gdn"] > 0
            close(
                ratio,
                peaks["functional_gdn"] / peaks["dense_batched"],
                f"{key} private memory ratio",
            )


def check_summary(summary, public, root, repo, *, check_hashes, private_path=None):
    assert "no claims" in summary["status"]
    assert summary["model"] == public["model"]
    assert summary["data"] == public["data"]
    assert summary["config"] == public["config"]
    assert summary["item_ids"] == public["item_ids"]
    assert set(summary["cells"]) == set(public["cells"])
    for key, recorded in summary["cells"].items():
        cell = public["cells"][key]
        assert recorded["K"] == cell["K"]
        assert recorded["candidate_batch"] == cell["candidate_batch"]
        close(recorded["dense_wall_s"], cell["dense_batched"]["wall_s"], f"{key} dense")
        close(
            recorded["functional_wall_s"],
            cell["functional_gdn"]["wall_s"],
            f"{key} functional",
        )
        close(
            recorded["wall_ratio"],
            cell["wall_ratio_dense_over_functional"],
            f"{key} wall ratio",
        )
        close(
            recorded["memory_ratio"],
            cell["memory_ratio_functional_over_dense"],
            f"{key} memory ratio",
        )
    if not check_hashes:
        return
    paths = {
        "scaling_sweep_public.json": root / "scaling_sweep_public.json",
        "verify_scaling.py": root / "verify_scaling.py",
        "scaling_sweep.py": repo / "experiments/qwen35_gdn_functional/scaling_sweep.py",
        "functional_hybrid_cache.py": repo / "model/src/functional_hybrid_cache.py",
    }
    for name, meta in summary["artifacts"].items():
        path = paths.get(name)
        assert path is not None and path.is_file(), f"artifact {name} missing"
        assert sha256(path) == meta["sha256"], f"artifact {name} hash changed"


def verify(root: Path, *, check_hashes=True, private_path=None):
    public = json.loads((root / "scaling_sweep_public.json").read_text())
    summary = json.loads((root / "scaling_sweep_summary.json").read_text())
    assert public["schema"] == "krino.qwen35_gdn_functional.scaling_sweep/v1"
    assert public["model"]["id"] == "Qwen/Qwen3.5-0.8B-Base"
    data = public["data"]["train"]
    assert data["sha256"] == TRAIN_SHA256
    assert data["rows_total"] == TRAIN_ROWS
    assert data["selected_rows"] == public["config"]["train_per_type"] * 3
    assert data["subset_seed"] == public["config"]["seed"]
    check_cells(public, private_path)
    repo = Path(__file__).resolve().parents[2]
    check_summary(
        summary,
        public,
        root,
        repo,
        check_hashes=check_hashes,
        private_path=private_path,
    )
    return {"cells": len(public["cells"])}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--private", help="operator-private sweep record")
    args = parser.parse_args()
    result = verify(
        Path(args.root),
        private_path=Path(args.private) if args.private else None,
    )
    print(f"PASS: {result['cells']} matched scaling cells verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
